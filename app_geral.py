"""Aplicação local. Ajuda: python app_geral.py --help. Ver README.md."""
import argparse
import threading
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from deteccao.face_detector import DETECTORS, create_detector
from geral.galeria import Galeria
from geral.modelo import UNKNOWN, GeralEstimator
from geral.performance import Monitor
from multitarefa.temporal import Smoother, sharpness

SCENARIOS = ['uma_pessoa','varias_pessoas','entradas_saidas','pose_distancia_luz','duas_registadas','unknown']


class Worker:
    """Uma fila de tamanho 1; publica o frame efetivamente processado e as suas caixas."""
    def __init__(self, det, est, gal, smooth=False):
        self.det, self.est = det, est
        self.lock = threading.Lock()
        self.frame = self.result = None
        self.running = True
        self.gal, self.enabled, self.smooth = gal, (True, True, True), smooth
        self.revision = 0
        self.smoother = Smoother()
        self.error = None
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def configure(self, gal=None, enabled=None, smooth=None):
        with self.lock:
            if gal is not None:
                self.gal = gal
            if enabled is not None:
                self.enabled = tuple(enabled)
            if smooth is not None:
                self.smooth = smooth
            self.revision += 1
            self.result = self.frame = None

    def submit(self, frame, captured):
        with self.lock:
            self.frame = (frame, captured, self.revision)

    def take(self):
        with self.lock:
            result, self.result = self.result, None
            return result

    def loop(self):
        last_revision = -1
        while self.running:
            with self.lock:
                item, self.frame = self.frame, None
                gal, enabled, smooth, revision = self.gal, self.enabled, self.smooth, self.revision
            if item is None:
                time.sleep(.005)
                continue
            frame, captured, submitted_revision = item
            if submitted_revision != revision:
                continue
            try:
                if revision != last_revision:
                    self.smoother.reset()
                    last_revision = revision
                start = time.perf_counter()
                faces = self.det.detect(frame)
                detected = time.perf_counter()
                results = self.est.predict(frame, faces, gal, self.smoother if smooth else None, enabled=enabled)
                for face, result in zip(faces, results):
                    face['r'] = result
                end = time.perf_counter()
                with self.lock:
                    if revision == self.revision:
                        self.result = dict(frame=frame, faces=faces, captured=captured, done=end,
                                           det_ms=(detected-start)*1000, analysis_ms=(end-detected)*1000, enabled=enabled)
            except Exception as ex:
                with self.lock:
                    self.error = f'{type(ex).__name__}: {ex}'
                self.running = False

    def stop(self):
        self.running = False
        self.thread.join(timeout=5)


def put(img, text, org, color=(255,255,255), scale=.55):
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), 3, cv.LINE_AA)
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv.LINE_AA)


def draw(img, faces, enabled):
    for f in faces:
        x1,y1,x2,y2 = f['box']
        r = f.get('r')
        col = (0,210,0) if r and enabled[0] and r['name'] != UNKNOWN else (0,170,255)
        cv.rectangle(img,(x1,y1),(x2,y2),col,2)
        labels = [f"det {f['score']:.2f}"]
        if r:
            if enabled[0]:
                labels.append(f"{r['name']} cos {r['sim']:.2f}")
            if enabled[1] and 'age' in r:
                g = 'incerto' if r['gender_uncertain'] else f"{r['gender']} ({r['gender_conf']:.2f})"
                labels.append(f"Idade ~{r['age']:.0f} | genero visual: {g}")
            if enabled[2] and 'expr' in r:
                labels.append('Expressao incerta' if r['expr_uncertain'] else f"{r['expr']} ({r['expr_conf']:.2f})")
        elif any(enabled):
            labels.append(f.get('unavailable','indisponivel'))
        y = max(85, min(y2+18, img.shape[0]-20*len(labels)))
        x = max(0, min(x1, img.shape[1]-300))
        for label in labels:
            put(img,label,(x,y),col,.5)
            y += 19
    return img


def source_value(text):
    return int(text) if text.isdigit() else text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='0', help='índice da webcam ou caminho de vídeo')
    ap.add_argument('--detector', choices=list(DETECTORS), default='scrfd')
    ap.add_argument('--modelo', default=None)
    ap.add_argument('--galeria', choices=['media','clusters','vizinho'], default='clusters')
    ap.add_argument('--galeria-path', default=None)
    ap.add_argument('--suavizacao', action='store_true', help='extra experimental fora do núcleo do enunciado')
    ap.add_argument('--sem-suavizacao', action='store_true', help='compatibilidade; sem suavização é a omissão')
    ap.add_argument('--log', default='resultados_sistema/sessao.csv')
    ap.add_argument('--headless', action='store_true', help='vídeo sem janela para avaliação reproduzível')
    ap.add_argument('--max-frames', type=int, default=0)
    a = ap.parse_args()
    gal = Galeria.load(a.galeria, **({'path':a.galeria_path} if a.galeria_path else {}))
    est = GeralEstimator(a.modelo)
    enabled, smooth = [True]*3, a.suavizacao and not a.sem_suavizacao
    worker = Worker(create_detector(a.detector),est,gal,smooth)
    monitor = Monitor(a.log, {'detector':a.detector,'model':est.name,'gallery_mode':gal.mode,'smoothing':smooth})
    cap = None
    source, active, paused = a.source, True, False
    typing, text, message, enrol = None, '', '', None
    latest, shown, read_n, displayed = None, None, 0, 0
    last_display, display_fps = time.perf_counter(), 0.
    next_read, period, last_submitted = 0., 0., None

    def open_source():
        nonlocal cap, active, period, next_read, read_n, latest, shown
        if cap is not None:
            cap.release()
        cap = cv.VideoCapture(source_value(source))
        active = cap.isOpened()
        read_n, latest, shown = 0, None, None
        fps = cap.get(cv.CAP_PROP_FPS) if active else 0
        period = 1/fps if not source.isdigit() and fps > 0 else 0
        next_read = time.perf_counter()
        worker.configure()
        return active

    def change(action):
        nonlocal gal
        new = Galeria(gal.people, gal.mode, gal.path)
        value = action(new)
        new.save()
        gal = new
        worker.configure(gal=gal)
        return value

    try:
        if not open_source():
            raise RuntimeError(f'Não foi possível abrir a fonte {source}')
        eof = False
        while True:
            fresh = worker.take()
            if fresh is not None:
                latest = fresh
                shown = draw(fresh['frame'].copy(), fresh['faces'],fresh['enabled'])
                now = time.perf_counter()
                display_fps = 1/max(now-last_display,1e-6)
                last_display = now
                displayed += 1
                row = monitor.add(len(fresh['faces']),fresh['det_ms'],fresh['analysis_ms'],(now-fresh['captured'])*1000,display_fps)
                if enrol:
                    candidates = [f for f in fresh['faces'] if f.get('r') and 'emb' in f['r']]
                    if len(fresh['faces']) == 1 and len(candidates) == 1 and now-enrol['last'] >= .35:
                        from deteccao.face_alignment import align_face
                        f = candidates[0]
                        crop = align_face(fresh['frame'],f['landmarks'])[0]
                        e = f['r']['emb']
                        E = np.asarray(enrol['embs'])
                        ok = min(f['box'][2]-f['box'][0],f['box'][3]-f['box'][1]) >= 60 and f['score'] >= .7 and sharpness(crop) >= 40
                        if len(E):
                            avg = E.mean(0); avg /= max(np.linalg.norm(avg),1e-9)
                            ok = ok and float(avg@e) >= .35 and float((E@e).max()) < .995
                        if ok:
                            enrol['embs'].append(e)
                            enrol['last'] = now
                    if len(enrol['embs']) >= 10:
                        change(lambda g:g.add(enrol['name'],enrol['embs']))
                        message = 'Registado. Recalibrar limiar para esta galeria.'
                        enrol = None
                if a.headless:
                    print(f"frame={displayed} faces={len(fresh['faces'])} latency_ms={row['latency_ms']:.1f}", flush=True)
            if worker.error:
                raise RuntimeError(worker.error)
            if active and not paused and not eof and time.perf_counter() >= next_read:
                # Em headless, cada frame é processado; no modo interativo usa-se a imagem mais recente.
                if not a.headless or read_n == displayed:
                    ok, frame = cap.read()
                    captured = time.perf_counter()
                    if not ok:
                        eof = True
                    else:
                        worker.submit(frame,captured)
                        last_submitted = captured
                        read_n += 1
                        next_read = captured + period
                        if a.max_frames and read_n >= a.max_frames:
                            eof = True
            if eof:
                with worker.lock:
                    pending = worker.frame is not None
                if a.headless and displayed >= read_n:
                    break
                if not a.headless and latest and latest['captured'] == last_submitted and not pending:
                    break
                if not latest and read_n == 0:
                    break
            if a.headless:
                time.sleep(.005)
                continue
            view = shown.copy() if shown is not None else np.zeros((720,1280,3),np.uint8)
            if latest:
                put(view,f"{a.detector}: {latest['det_ms']:.0f} ms | analise: {latest['analysis_ms']:.0f} ms | atualizacoes: {display_fps:.1f}/s",(10,22),(255,255,0))
            put(view,'[1] id [2] idade/genero [3] expressao [n] registar [r] remover [L] limpar',(10,43),scale=.45)
            put(view,'[c] parar/iniciar [p] pausa [o] fonte [s] suavizar [t] cenario [x] cancelar registo [q] sair',(10,62),scale=.45)
            threshold, valid = est.threshold(gal)
            status = f"Galeria {len(gal.people)} | limiar {threshold:.3f} {'validado' if valid else 'PROVISORIO'} | {monitor.scenario}"
            put(view,status,(10,view.shape[0]-12),(0,200,255),.45)
            if typing:
                message = f'{typing}: {text}_ (Enter / Esc)'
            elif enrol:
                message = f"{enrol['name']}: {len(enrol['embs'])}/10; apenas uma pessoa, variar pose"
            if message:
                put(view,message,(10,83),(0,255,255),.48)
            cv.imshow('Analise facial local',view)
            key = cv.waitKey(1) & 0xff
            if key == 255:
                time.sleep(.003)
                continue
            if typing:
                if key == 27:
                    typing = None
                    text = ''
                    enrol = None
                    message = 'Operacao cancelada. Atalhos ativos; Q para sair.'
                    continue
                elif key in (8,127):
                    text = text[:-1]
                elif key in (10,13):
                    value, mode = text.strip(), typing
                    typing, text = None, ''
                    try:
                        if mode == 'Consentimento explicito? escrever SIM':
                            if value == 'SIM':
                                typing = 'Nome a registar'
                        elif mode == 'Nome a registar' and value:
                            enabled[0] = True
                            worker.configure(enabled=enabled)
                            enrol = dict(name=value,embs=[],last=0.)
                        elif mode == 'Nome a remover' and value:
                            change(lambda g:g.remove(value))
                            enrol = None
                            message = 'Removido; recalibrar galeria.'
                        elif mode == 'Limpar galeria? escrever SIM' and value == 'SIM':
                            change(lambda g:g.clear())
                            enrol = None
                            message = 'Galeria eliminada.'
                        elif mode == 'Fonte (indice ou caminho)' and value:
                            source = value
                            eof, enrol, paused = False, None, False
                            message = 'Fonte aberta' if open_source() else 'Nao foi possivel abrir; [o] outra fonte'
                    except (ValueError,OSError) as ex:
                        message = str(ex)
                elif 32 <= key < 127:
                    text += chr(key)
                continue
            ch = chr(key)
            if ch == 'q': break
            if ch == 'x': enrol = None
            if ch in '123':
                enabled[int(ch)-1] = not enabled[int(ch)-1]
                enrol = None
                worker.configure(enabled=enabled)
                shown = latest = None
            if ch == 's':
                smooth = not smooth
                worker.configure(smooth=smooth)
                message = 'Suavizacao experimental ' + ('ligada' if smooth else 'desligada')
            if ch == 'p':
                paused = not paused
                worker.configure()
            if ch == 'c':
                if active:
                    cap.release(); active = False
                    worker.configure(); enrol = None
                    message = 'Camara parada; [c] reiniciar'
                else:
                    eof = False
                    message = 'Camara iniciada' if open_source() else 'Erro ao abrir'
            if ch == 't':
                i = SCENARIOS.index(monitor.scenario) if monitor.scenario in SCENARIOS else -1
                monitor.scenario = SCENARIOS[(i+1)%len(SCENARIOS)]
            if ch in 'nrLo':
                typing = {'n':'Consentimento explicito? escrever SIM','r':'Nome a remover','L':'Limpar galeria? escrever SIM','o':'Fonte (indice ou caminho)'}[ch]
                text = ''
    finally:
        worker.stop()
        if cap is not None: cap.release()
        monitor.close()
        if not a.headless: cv.destroyAllWindows()


if __name__ == '__main__':
    main()
