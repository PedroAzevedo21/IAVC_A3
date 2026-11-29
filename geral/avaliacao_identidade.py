"""Avaliação de identidade a partir de manifest; não utiliza datasets públicos como galeria."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geral.galeria import Galeria
from geral.protocolo import calibrate, gallery_from, metrics, rotating_evaluation, score_records


def read_manifest(path):
    with path.open(encoding='utf-8-sig',newline='') as fp:
        rows = list(csv.DictReader(fp))
    if not rows: raise ValueError('Manifest vazio')
    hashes,groups = {},{}
    for r in rows:
        if r['split'] not in ('registo','validacao','teste'): raise ValueError('Partição inválida')
        file = (path.parent/r['path']).resolve()
        if path.parent.resolve() not in file.parents: raise ValueError('Caminho fora da pasta do manifest')
        from PIL import Image,ImageOps
        with Image.open(file) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            h=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        if h in hashes: raise ValueError('Imagem duplicada no manifest: '+r['path'])
        hashes[h] = r['split']
        group=(r['person'],r.get('group') or h)
        if group in groups and groups[group]!=r['split']: raise ValueError('Mesmo grupo/rajada em partições diferentes')
        groups[group]=r['split']
    return rows


def extract(path,rows):
    import cv2 as cv
    from PIL import Image,ImageOps
    from deteccao.face_detector import create_detector
    from deteccao.face_alignment import align_face
    from geral.modelo import GeralEstimator
    from multitarefa.temporal import sharpness
    est,det=GeralEstimator(),create_detector('scrfd')
    out=[]
    for r in rows:
        with Image.open(path.parent/r['path']) as im:
            frame=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))[:,:,::-1].copy()
        faces=det.detect(frame)
        row=dict(r,embedding=None,failure=None)
        if len(faces)!=1:
            row['failure']='sem_cara' if not faces else 'varias_caras_na_fotografia'
        else:
            f=faces[0]; b=f['box']
            if len(f.get('landmarks',[]))!=5:
                row['failure']='sem_landmarks'
            else:
                crop=align_face(frame,f['landmarks'])[0]
                if min(b[2]-b[0],b[3]-b[1])<est.min_size or sharpness(crop)<est.min_sharp:
                    row['failure']='qualidade_insuficiente'
                else:
                    row['embedding']=est.run(crop[None],enabled=(True,False,False))[0][0]
                    lm=np.asarray(f['landmarks'])
                    yaw=abs((lm[2,0]-lm[:2,0].mean())/max(np.linalg.norm(lm[1]-lm[0]),1e-9))
                    if row.get('pose','nao_anotado')=='nao_anotado': row['pose']='frontal_aproximada' if yaw<.15 else 'lateral_aproximada'
                    if row.get('distance','nao_anotado')=='nao_anotado': row['distance']='cara_grande' if min(b[2]-b[0],b[3]-b[1])>=120 else 'cara_pequena'
        out.append(row)
    return out,est


def pct(x): return 'n/a' if x is None else f'{100*x:.1f}%'


def write_report(dest,results,records,kind):
    dest.mkdir(parents=True,exist_ok=True)
    clean=[{k:v for k,v in r.items() if k!='embedding'} for r in records]
    payload={'protocol':kind,'samples':clean,'results':results}
    (dest/'identidade.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    lines=['# Avaliação da identidade','',f'Protocolo: {kind}. Limiar escolhido só na validação.',
           '','FRR = conhecidos rejeitados; troca = conhecidos aceites com nome errado; FNIR = FRR + troca.',
           'Rank-1 é condicional às caras processadas; taxa de identificação, FRR e FAR incluem falhas de aquisição como Unknown.',
           '','| Desconhecido | Estratégia | Fotos/pessoa | Limiar | Rank-1 | Identificação | FRR | Troca | FAR | Cobertura |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        m=r['test']
        lines.append(f"| {r.get('unknown_person','externo')} | {r['mode']} | {r['count']} | {r['threshold']:.4f} | {pct(m['rank1'])} | {pct(m['identification_rate'])} | {pct(m['frr'])} | {pct(m['misidentification_rate'])} | {pct(m['far'])} | {pct(m['coverage'])} |")
    lines+=['','## Limitações','',
            '- As repetições com subconjuntos são correlacionadas; não representam novos participantes.',
            '- Um alvo empírico FAR ≤1% na validação não demonstra uma taxa populacional ≤1%, sobretudo com poucas imagens.',
            '- Mesma luz e fundo: só foram avaliadas as condições disponíveis. Não há evidência de robustez a mudanças não observadas.',
            '- Rondas rotativas: a pessoa desconhecida tem imagens diferentes na validação e teste, mas é a mesma identidade. Não prova generalização para desconhecidos de identidades novas.',
            '- Com três participantes, cada ronda usa duas identidades registadas. O limiar transferido para uma galeria final de três continua provisório.',
            '- Sensibilidade ao limiar e métricas por pose/tamanho/condições encontram-se em identidade.json; não selecionar configurações pelo teste.']
    (dest/'identidade.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['rotativo','calibrar','testar','registar'])
    ap.add_argument('--manifest',type=Path,default=ROOT/'data/identidades/manifest.csv')
    ap.add_argument('--mode',choices=['media','clusters','vizinho'],default='clusters')
    ap.add_argument('--output',type=Path,default=ROOT/'geral/resultados/identidade')
    ap.add_argument('--far',type=float,default=.01)
    ap.add_argument('--usar-limiar-rotativo',action='store_true',help='apenas registar: transfere limiar da validação como PROVISÓRIO')
    a=ap.parse_args()
    consent=a.manifest.parent/'consentimento.json'
    if not consent.exists() or not json.loads(consent.read_text()).get('explicit_confirmation'):
        ap.error('Falta a confirmação de consentimento criada pelo preparador')
    rows=read_manifest(a.manifest)
    allowed = set(json.loads(consent.read_text()).get('participants', []))
    if not {r['person'] for r in rows}.issubset(allowed):
        ap.error('O consentimento não cobre todas as identidades do manifest')
    records,est=extract(a.manifest,rows)
    reg=[r for r in records if r['split']=='registo']
    val=[r for r in records if r['split']=='validacao']
    test=[r for r in records if r['split']=='teste']
    people=sorted({r['person'] for r in reg})
    from geral.modelo import config,save_config
    if a.action=='rotativo':
        results=rotating_evaluation(records,target=a.far)
        write_report(a.output,results,records,'uma identidade fora da galeria por ronda')
        print(a.output/'identidade.md')
        return
    if a.action=='registar':
        gal=gallery_from(reg,people,a.mode)
        gal.save()
        if a.usar_limiar_rotativo:
            # Usa apenas registo+validação: o teste não participa na transferência.
            thresholds=[]
            for held in people:
                g=gallery_from(reg,[p for p in people if p!=held],a.mode)
                thresholds.append(calibrate(g,val,a.far)[0])
            save_config(limiar_identidade=max(thresholds),origem_limiar='provisorio: transferido de galerias rotativas menores')
        print(f'{len(people)} pessoas registadas com imagens de registo; validação/teste não guardadas na galeria.')
        return
    gal=Galeria.load(a.mode)
    if set(gal.names)!=set(people): raise ValueError('Galeria e identidades de registo não coincidem; executar registar')
    if a.action=='calibrar':
        if not any(r['person'] not in gal.names for r in val):
            raise ValueError('Calibração da galeria completa exige um desconhecido externo; com 3 pessoas usar rotativo')
        thr,vm=calibrate(gal,val,a.far)
        cfg=config(); calibrations=cfg.get('calibracoes',{})
        calibrations[a.mode]={'threshold':thr,'fingerprint':gal.fingerprint(),'validation':vm,
                              'model_sha256':hashlib.sha256(Path(est.path).read_bytes()).hexdigest()}
        save_config(calibracoes=calibrations,origem_limiar='validacao_separada')
        print(json.dumps(calibrations[a.mode],indent=2))
        return
    thr,valid=est.threshold(gal)
    if not valid: raise ValueError('Galeria/estratégia não calibrada; executar calibrar')
    if not any(r['person'] not in gal.names for r in test): raise ValueError('Teste sem desconhecidos externos')
    scored=score_records(gal,test)
    result=dict(mode=a.mode,count='todas',threshold=thr,test=metrics(scored,thr))
    write_report(a.output,[result],records,'galeria completa e desconhecidos externos')
    print(a.output/'identidade.md')


if __name__=='__main__': main()
