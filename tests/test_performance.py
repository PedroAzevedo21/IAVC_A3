import json
import tempfile
import unittest
from pathlib import Path
from geral.performance import Monitor

class PerformanceTests(unittest.TestCase):
    def test_logging_warmup_and_no_biometrics(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'run.csv';monitor=Monitor(p)
            monitor.scenario='uma_pessoa'
            for i in range(8):monitor.add(1,10,20,35,20)
            monitor.close();monitor.close()
            d=json.loads(p.with_suffix('.json').read_text())
            self.assertEqual(d['scenarios']['uma_pessoa']['measured_updates'],3)
            self.assertEqual(d['scenarios']['uma_pessoa']['latency_ms']['median'],35)
            self.assertNotIn('embedding',p.read_text())

if __name__=='__main__':unittest.main()
