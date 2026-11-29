import csv
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from geral.avaliacao_identidade import read_manifest

class ManifestTests(unittest.TestCase):
    def test_duplicate_image_across_splits_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            Image.new('RGB',(20,20),'red').save(root/'a.png')
            Image.new('RGB',(20,20),'red').save(root/'b.png')
            with (root/'manifest.csv').open('w',newline='') as fp:
                w=csv.DictWriter(fp,fieldnames=['path','person','split','group']);w.writeheader()
                w.writerows([dict(path='a.png',person='A',split='registo',group='a'),dict(path='b.png',person='A',split='teste',group='b')])
            with self.assertRaisesRegex(ValueError,'duplicada'):read_manifest(root/'manifest.csv')

    def test_same_session_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            Image.new('RGB',(20,20),'red').save(root/'a.png');Image.new('RGB',(20,20),'blue').save(root/'b.png')
            with (root/'manifest.csv').open('w',newline='') as fp:
                w=csv.DictWriter(fp,fieldnames=['path','person','split','group']);w.writeheader()
                w.writerows([dict(path='a.png',person='A',split='registo',group='burst'),dict(path='b.png',person='A',split='teste',group='burst')])
            with self.assertRaisesRegex(ValueError,'grupo'):read_manifest(root/'manifest.csv')

if __name__=='__main__':unittest.main()
