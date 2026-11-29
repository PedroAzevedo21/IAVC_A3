"""Testes de concorrência com doubles: não executam redes nem OpenCV."""
import importlib.util
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class WorkerTests(unittest.TestCase):
    def load_worker(self):
        cv=types.ModuleType('cv2')
        detector=types.ModuleType('deteccao.face_detector');detector.DETECTORS={};detector.create_detector=None
        modelo=types.ModuleType('geral.modelo');modelo.UNKNOWN='Unknown';modelo.GeralEstimator=None
        temporal=types.ModuleType('multitarefa.temporal')
        class Smooth:
            def reset(self): pass
        temporal.Smoother=Smooth;temporal.sharpness=lambda x:100
        modules={'cv2':cv,'deteccao.face_detector':detector,'geral.modelo':modelo,'multitarefa.temporal':temporal}
        with patch.dict(sys.modules,modules):
            spec=importlib.util.spec_from_file_location('app_test',Path(__file__).resolve().parents[1]/'app_geral.py')
            mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        return mod.Worker

    def test_revision_discards_inflight_result(self):
        entered,release=threading.Event(),threading.Event()
        class Detector:
            def detect(self,frame):entered.set();release.wait(2);return []
        class Estimator:
            def predict(self,*args,**kwargs):return []
        worker=self.load_worker()(Detector(),Estimator(),object())
        try:
            worker.submit('frame_old',1.)
            self.assertTrue(entered.wait(1))
            worker.configure(enabled=(False,False,False))
            release.set()
            time.sleep(.05)
            self.assertIsNone(worker.take())
            worker.submit('frame_new',2.)
            deadline=time.perf_counter()+1;result=None
            while result is None and time.perf_counter()<deadline:
                result=worker.take();time.sleep(.005)
            self.assertEqual(result['frame'],'frame_new')
            self.assertEqual(result['captured'],2.)
            self.assertEqual(result['enabled'],(False,False,False))
        finally:release.set();worker.stop()

    def test_worker_exceptions_are_visible(self):
        class Detector:
            def detect(self,frame):raise RuntimeError('modelo falhou')
        worker=self.load_worker()(Detector(),object(),object())
        try:
            worker.submit('frame',1.)
            deadline=time.perf_counter()+1
            while worker.error is None and time.perf_counter()<deadline:time.sleep(.005)
            self.assertIn('modelo falhou',worker.error)
        finally:worker.stop()

if __name__=='__main__':unittest.main()
