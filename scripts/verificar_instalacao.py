"""Verificação real de inferência; executar após instalar requirements.txt."""
import itertools
import json
import sys
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import cv2 as cv
    import numpy as np
    import onnx
    import onnxruntime as ort
    from deteccao.face_detector import create_detector
    from geral.modelo import GeralEstimator
    from geral.galeria import Galeria
    from app_geral import Worker
    import time
    report={'opencv':cv.__version__,'onnx':onnx.__version__,'onnxruntime':ort.__version__,'checks':[]}
    model=GeralEstimator()
    crops=np.random.default_rng(0).integers(0,256,(2,112,112,3),dtype=np.uint8)
    full=model.run(crops)
    assert [v.shape for v in full]==[(2,512),(2,2),(2,),(2,8)]
    assert np.allclose(np.linalg.norm(full[0],axis=1),1,atol=1e-4)
    report['checks'].append('batch de duas caras: formas e normalização corretas')
    for flags in itertools.product((False,True),repeat=3):
        result=model.run(crops,enabled=flags)
        expected=(flags[0],flags[1],flags[1],flags[2])
        for j,on in enumerate(expected):
            if on: assert np.allclose(result[j],full[j],rtol=1e-4,atol=1e-4),flags
            else: assert result[j] is None
        if any(flags): assert len(model.s.get_outputs())==sum(expected)
    report['checks'].append('8 configurações de módulos: saídas equivalentes; ramos excluídos do subgrafo')
    det=create_detector('scrfd');frame=np.zeros((480,640,3),np.uint8)
    assert det.detect(frame)==[]
    report['checks'].append('SCRFD: imagem vazia sem caras')
    worker=Worker(det,model,Galeria())
    try:
        stamp=time.perf_counter();worker.submit(frame,stamp)
        result=None;deadline=time.perf_counter()+20
        while result is None and time.perf_counter()<deadline:
            if worker.error: raise RuntimeError(worker.error)
            result=worker.take();time.sleep(.01)
        assert result is not None and result['captured']==stamp
        assert np.array_equal(result['frame'],frame)
        worker.configure(enabled=(False,False,False))
        assert worker.take() is None
    finally:worker.stop()
    report['checks'].append('worker: frame e resultado sincronizados; alteração invalida resultados')
    out=ROOT/'resultados_sistema'/'verificacao_inferencia.json';out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8');print(out)

if __name__=='__main__':main()
