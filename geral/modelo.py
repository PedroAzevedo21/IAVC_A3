"""Inferência do modelo geral (só onnxruntime): uma passagem por cara dá identidade, idade, género e expressão.

    est = GeralEstimator(); gal = Galeria.load()
    for face, r in zip(faces, est.predict(frame, faces, gal)):
        r["name"]                       # 'Ana' ou 'Unknown'
        r["age"], r["age_range"], r["gender"], r["expr"]

As notas éticas das fases 3 e 4 mantêm-se: idade aparente, rótulo visual de género e configuração facial visível.
"""
import json
import hashlib
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from expressao.comum import CLASSES, MODELS_DIR, ROOT, to7                          # noqa: E402
from deteccao.face_alignment import align_face                                               # noqa: E402
from idade_genero.age_gender import GENDER_LABELS, age_group, group_label           # noqa: E402

CONFIG = os.path.join(ROOT, "geral", "resultados", "config.json")
UNKNOWN = "Unknown"


def config():
    c = {"modelo": "multitarefa", "limiar_identidade": 0.40, "limiar_genero": 0.75, "limiar_expressao": 0.50}
    try:
        with open(CONFIG) as fp:
            c.update(json.load(fp))
    except (OSError, ValueError):
        pass
    return c


def save_config(**kw):
    c = config()
    c.update(kw)
    os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
    with open(CONFIG, "w", encoding="utf-8") as fp:
        json.dump(c, fp, indent=2)


class GeralEstimator:
    def __init__(self, model=None):
        self.cfg = config()
        self.name = model or self.cfg["modelo"]
        self.path = os.path.join(MODELS_DIR, self.name + ".onnx")
        self.model_sha256 = hashlib.sha256(open(self.path, "rb").read()).hexdigest()
        self._key = None
        self.s = None
        self.min_size = 40
        self.min_sharp = 20.0

    def _session(self, outputs):
        """Extrai só os ramos necessários: os ramos desligados não são executados.
        Mantém uma sessão, para não multiplicar memória ao trocar módulos.
        """
        key = tuple(outputs)
        if key != self._key:
            import onnx
            from onnx.utils import Extractor
            graph = onnx.load(self.path)
            if not set(outputs).issubset({o.name for o in graph.graph.output}):
                raise ValueError("Modelo sem as saídas esperadas: " + str(outputs))
            reduced = Extractor(graph).extract_model(["data"], list(outputs))
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.intra_op_num_threads = min(4, os.cpu_count() or 1)
            self.s = None
            self.s = ort.InferenceSession(reduced.SerializeToString(), so, providers=["CPUExecutionProvider"])
            self._key = key
        return self.s

    def run(self, crops, bs=64, enabled=(True, True, True)):
        """Compatível com os scripts antigos; saídas desligadas devolvem None.
        enabled: identidade, idade+género, expressão.
        """
        outputs = (["embedding"] if enabled[0] else []) + (["gender_prob", "age"] if enabled[1] else []) + (["expr_prob"] if enabled[2] else [])
        if not outputs:
            return None, None, None, None
        session = self._session(outputs)
        chunks = {k: [] for k in outputs}
        for i in range(0, len(crops), bs):
            x = np.asarray(crops[i:i + bs])[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32)
            for k, v in zip(outputs, session.run(outputs, {"data": x})):
                chunks[k].append(v)
        result = {k: np.concatenate(v) for k, v in chunks.items()}
        return result.get("embedding"), result.get("gender_prob"), (result["age"][:, 0] if "age" in result else None), result.get("expr_prob")

    def threshold(self, gallery):
        """Limiar validado apenas para a mesma galeria e estratégia; fallback explícito."""
        saved = self.cfg.get("calibracoes", {}).get(gallery.mode, {})
        valid = saved.get("fingerprint") == gallery.fingerprint() and saved.get("model_sha256") == self.model_sha256
        return (float(saved["threshold"]), True) if valid else (float(self.cfg.get("limiar_identidade", .4)), False)

    def predict(self, frame, faces, gallery=None, smoother=None, enabled=(True, True, True)):
        from multitarefa.temporal import quality, sharpness, identity
        result = [None] * len(faces)
        if not any(enabled):
            return result
        indices, crops = [], []
        for i, f in enumerate(faces):
            box = f["box"]
            if len(f.get("landmarks", [])) != 5 or min(box[2]-box[0], box[3]-box[1]) < self.min_size:
                f["unavailable"] = "cara pequena / sem landmarks"
                continue
            crop = align_face(frame, f["landmarks"])[0]
            if not np.isfinite(crop).all() or sharpness(crop) < self.min_sharp:
                f["unavailable"] = "imagem pouco nitida"
                continue
            indices.append(i)
            crops.append(crop)
        if not indices:
            if smoother is not None:
                smoother.step(faces, result, [0.] * len(faces))
            return result
        E, G, A, X = self.run(np.stack(crops), enabled=enabled)
        S = gallery.scores(E) if E is not None and gallery is not None and gallery.people else None
        thr, calibrated = self.threshold(gallery) if gallery is not None else (.4, False)
        obs, qualities = [None] * len(faces), [0.] * len(faces)
        for j, i in enumerate(indices):
            obs[i] = {}
            if G is not None:
                obs[i].update(g=G[j], a=[A[j]])
            if X is not None:
                obs[i]["x"] = X[j]
            if S is not None:
                obs[i]["sim"] = S[j]
            qualities[i] = quality(faces[i]["box"], faces[i].get("score", 1.), crops[j])
        tracks = smoother.step(faces, obs, qualities) if smoother is not None else [None] * len(faces)
        for j, i in enumerate(indices):
            track = tracks[i]
            v = track.s if track is not None else obs[i]
            r = {"name": UNKNOWN, "sim": 0., "calibrated": calibrated}
            if E is not None:
                r["emb"] = E[j]
            if S is not None:
                if track is not None:
                    r["name"], r["sim"] = identity(track, gallery.names, thr, UNKNOWN)
                else:
                    p = int(S[j].argmax())
                    r["sim"] = float(S[j, p])
                    r["name"] = gallery.names[p] if r["sim"] >= thr else UNKNOWN
            if G is not None:
                g, a = v["g"], float(np.clip(v["a"][0], 0, 116))
                k = int(np.argmax(g))
                r.update(age=a, age_range=group_label(age_group(round(a))), gender=GENDER_LABELS[k],
                         gender_conf=float(g[k]), gender_uncertain=bool(g[k] < self.cfg["limiar_genero"]))
            if X is not None:
                x = to7(np.asarray(v["x"])[None])[0]
                k = int(x.argmax())
                r.update(expr=CLASSES[k], expr_conf=float(x[k]), expr_uncertain=bool(x[k] < self.cfg["limiar_expressao"]))
            result[i] = r
        return result
