"""Detetores de caras com uma interface comum.

Modelos disponíveis (ver DETECTORS):
  - "retinaface"        RetinaFace ResNet50 (serengil/retinaface) — preciso mas pesado.
  - "retinaface_mobile" RetinaFace MobileNet0.25 (yakhyo/retinaface-pytorch, ONNX) — leve e rápido.
  - "scrfd"             SCRFD-500MF (deepinsight/insightface, ONNX) — leve e rápido.

Todos devolvem a mesma estrutura em detect():
    [{"score": float, "box": (x1, y1, x2, y2), "landmarks": [(x, y) * 5]}, ...]
com os 5 pontos: olho, olho, nariz, canto da boca, canto da boca.
"""
import os
from itertools import product

import cv2 as cv
import numpy as np
import onnxruntime as ort

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def _onnx_session(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modelo não encontrado: {path}")
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


class FaceDetector:
    """Classe base: cada detetor implementa _detect(frame) no frame já redimensionado."""

    name = "base"

    def __init__(self, threshold=0.9, scale=1.0):
        self.threshold = threshold
        self.scale = scale  # fator de redução do frame antes da deteção

    def _detect(self, img):
        raise NotImplementedError

    def detect(self, frame):
        small = cv.resize(frame, None, fx=self.scale, fy=self.scale) if self.scale != 1 else frame
        faces = self._detect(small)
        s = 1 / self.scale
        for f in faces:
            f["box"] = tuple(int(v * s) for v in f["box"])
            f["landmarks"] = [(int(x * s), int(y * s)) for x, y in f["landmarks"]]
        return faces

    @staticmethod
    def draw(frame, faces, color=(0, 255, 0)):
        """Desenha caixas, score e landmarks sobre o frame (in-place)."""
        for face in faces:
            x1, y1, x2, y2 = face["box"]
            cv.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv.putText(frame, f"{face['score']:.2f}", (x1, max(y1 - 8, 0)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            for point in face["landmarks"]:
                cv.circle(frame, point, 3, (0, 0, 255), -1)
        return frame


# --------------------------------------------------------------------------- #
# RetinaFace ResNet50 (biblioteca serengil/retinaface)
# --------------------------------------------------------------------------- #
class RetinaFaceResNet(FaceDetector):
    name = "retinaface"

    def __init__(self, threshold=0.9, scale=0.5):
        super().__init__(threshold, scale)
        from retinaface import RetinaFace  # import local: só carrega se for usado
        self._rf = RetinaFace
        self.model = RetinaFace.build_model()

    def _detect(self, img):
        resp = self._rf.detect_faces(img, threshold=self.threshold, model=self.model,
                                     allow_upscaling=False)
        if not isinstance(resp, dict):  # sem caras a biblioteca pode devolver uma tupla
            return []
        return [{
            "score": float(f["score"]),
            "box": tuple(f["facial_area"]),
            "landmarks": [tuple(f["landmarks"][k]) for k in
                          ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")],
        } for f in resp.values()]


# --------------------------------------------------------------------------- #
# RetinaFace MobileNet0.25 (ONNX de yakhyo/retinaface-pytorch)
# --------------------------------------------------------------------------- #
class RetinaFaceMobileNet(FaceDetector):
    name = "retinaface_mobile"
    MIN_SIZES = [[16, 32], [64, 128], [256, 512]]
    STEPS = [8, 16, 32]
    VARIANCE = (0.1, 0.2)
    MEAN = np.array([104, 117, 123], dtype=np.float32)  # BGR
    NMS_THRESHOLD = 0.4

    def __init__(self, threshold=0.9, scale=1.0,
                 model_path=os.path.join(MODELS_DIR, "retinaface_mv1_0.25.onnx")):
        super().__init__(threshold, scale)
        self.session = _onnx_session(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self._priors_cache = {}

    def _priors(self, h, w):
        """Anchors (cx, cy, w, h) normalizados, iguais ao PriorBox do treino."""
        if (h, w) not in self._priors_cache:
            anchors = []
            for step, min_sizes in zip(self.STEPS, self.MIN_SIZES):
                fh, fw = int(np.ceil(h / step)), int(np.ceil(w / step))
                for i, j in product(range(fh), range(fw)):
                    for m in min_sizes:
                        anchors.append([(j + 0.5) * step / w, (i + 0.5) * step / h, m / w, m / h])
            self._priors_cache[(h, w)] = np.array(anchors, dtype=np.float32)
        return self._priors_cache[(h, w)]

    def _detect(self, img):
        h, w = img.shape[:2]
        blob = (img.astype(np.float32) - self.MEAN).transpose(2, 0, 1)[None]
        loc, conf, landms = self.session.run(None, {self.input_name: blob})
        loc, scores, landms = loc[0], conf[0][:, 1], landms[0]

        keep = scores > self.threshold
        if not keep.any():
            return []
        priors, loc, scores, landms = self._priors(h, w)[keep], loc[keep], scores[keep], landms[keep]

        v0, v1 = self.VARIANCE
        centers = priors[:, :2] + loc[:, :2] * v0 * priors[:, 2:]
        sizes = priors[:, 2:] * np.exp(loc[:, 2:] * v1)
        boxes = np.hstack([centers - sizes / 2, centers + sizes / 2]) * [w, h, w, h]
        pts = landms.reshape(-1, 5, 2)
        pts = (priors[:, None, :2] + pts * v0 * priors[:, None, 2:]) * [w, h]

        xywh = np.hstack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]]).tolist()
        idx = cv.dnn.NMSBoxes(xywh, scores.tolist(), self.threshold, self.NMS_THRESHOLD)
        return [{
            "score": float(scores[i]),
            "box": tuple(boxes[i]),
            "landmarks": [tuple(p) for p in pts[i]],
        } for i in np.array(idx).flatten()]


# --------------------------------------------------------------------------- #
# SCRFD (insightface)
# --------------------------------------------------------------------------- #
class SCRFDDetector(FaceDetector):
    """Decoder para det_500m.onnx (3 escalas, 2 anchors, 5 landmarks).
    Contrato de saída SCRFD/InsightFace; execução local apenas com ONNX Runtime.
    Pré-processamento e NMS preservam a configuração usada no projeto original.
    """
    name = "scrfd"

    def __init__(self, threshold=0.5, scale=1.0, det_size=(640,640),
                 model_path=os.path.join(MODELS_DIR,"det_500m.onnx")):
        super().__init__(threshold,scale)
        self.det_size = det_size
        self.session = _onnx_session(model_path)
        self.input_name = self.session.get_inputs()[0].name
        if len(self.session.get_outputs()) != 9:
            raise ValueError("SCRFD: esperado modelo de 9 saídas com landmarks")

    def _detect(self, img):
        w,h = self.det_size
        ratio = img.shape[0] / img.shape[1]
        if ratio > h/w:
            nh,nw = h,int(h/ratio)
        else:
            nw,nh = w,int(w*ratio)
        scale = nh/img.shape[0]
        canvas = np.zeros((h,w,3),np.uint8)
        canvas[:nh,:nw] = cv.resize(img,(nw,nh))
        blob = cv.dnn.blobFromImage(canvas,1/128.,(w,h),(127.5,127.5,127.5),swapRB=True)
        values = self.session.run(None,{self.input_name:blob})
        boxes, scores, points = [],[],[]
        for i,stride in enumerate((8,16,32)):
            score = values[i].reshape(-1)
            delta = values[i+3].reshape(-1,4)*stride
            lm = values[i+6].reshape(-1,5,2)*stride
            yy,xx = np.mgrid[:h//stride,:w//stride]
            centers = np.repeat(np.stack((xx,yy),-1).reshape(-1,2)*stride,2,axis=0)
            keep = score >= self.threshold
            c,d = centers[keep],delta[keep]
            boxes.append(np.column_stack((c[:,0]-d[:,0],c[:,1]-d[:,1],c[:,0]+d[:,2],c[:,1]+d[:,3])))
            scores.append(score[keep]); points.append(lm[keep]+c[:,None,:])
        B,S,P = np.concatenate(boxes)/scale,np.concatenate(scores),np.concatenate(points)/scale
        order = S.argsort()[::-1]
        chosen = []
        while len(order):
            i = order[0]; chosen.append(i)
            rest = order[1:]
            if not len(rest): break
            lt = np.maximum(B[i,:2],B[rest,:2]); rb = np.minimum(B[i,2:],B[rest,2:])
            overlap = np.maximum(rb-lt+1,0).prod(1)
            area_i = np.maximum(B[i,2:]-B[i,:2]+1,0).prod()
            area_r = np.maximum(B[rest,2:]-B[rest,:2]+1,0).prod(1)
            iou = overlap/np.maximum(area_i+area_r-overlap,1e-9)
            order = rest[iou <= .4]
        return [{"score":float(S[i]),"box":tuple(B[i]),"landmarks":[tuple(p) for p in P[i]]} for i in chosen]


DETECTORS = {
    RetinaFaceResNet.name: RetinaFaceResNet,
    RetinaFaceMobileNet.name: RetinaFaceMobileNet,
    SCRFDDetector.name: SCRFDDetector,
}


def create_detector(name, **kwargs):
    if name not in DETECTORS:
        raise ValueError(f"Modelo desconhecido '{name}'. Opções: {list(DETECTORS)}")
    return DETECTORS[name](**kwargs)
