import tempfile
import unittest
from pathlib import Path
import numpy as np
from geral.galeria import Galeria
from geral.protocolo import threshold_for_far, metrics, rotating_evaluation, score_records


def embedding(i):
    e=np.zeros(512,np.float32);e[i]=1;return e


class GalleryTests(unittest.TestCase):
    def test_fresh_install_atomic_save_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'missing'/'data'/'galeria.npz'
            g=Galeria(path=path,mode='clusters');g.add('A',[embedding(0),embedding(0)])
            before=g.fingerprint();g.save()
            loaded=Galeria.load('clusters',path)
            self.assertEqual(loaded.fingerprint(),before)
            self.assertEqual(loaded.match(embedding(0),.5)[0],'A')
            loaded.clear();loaded.save();self.assertFalse(path.exists())

    def test_random_embeddings_keep_fingerprint_after_reload(self):
        with tempfile.TemporaryDirectory() as td:
            g=Galeria(path=Path(td)/'g.npz',mode='clusters')
            g.add('A',np.random.default_rng(7).normal(size=(40,512)).astype(np.float32))
            expected=g.fingerprint()
            for _ in range(3):
                g.save();g=Galeria.load('clusters',g.path)
                self.assertEqual(g.fingerprint(),expected)

    def test_threshold_invalidated_by_gallery_or_mode(self):
        g=Galeria({'A':np.array([embedding(0)])},'clusters')
        base=g.fingerprint()
        self.assertNotEqual(base,Galeria(g.people,'media').fingerprint())
        g.add('B',embedding(1));self.assertNotEqual(base,g.fingerprint())

    def test_limit_and_invalid_vectors(self):
        g=Galeria()
        for i in range(19): g.add(f'p{i}',embedding(i))
        with self.assertRaises(ValueError):g.add('p20',embedding(20))
        with self.assertRaises(ValueError):Galeria().add('a',np.zeros(512))
        with self.assertRaises(ValueError):Galeria().add('a',[float('nan')]*512)

    def test_template_strategies(self):
        E=np.array([embedding(0)]*6+[embedding(1)]*6)
        for mode in ('media','clusters','vizinho'):
            g=Galeria({'A':E,'B':np.array([embedding(2)])},mode)
            self.assertEqual(g.match(embedding(0),.5)[0],'A')
            self.assertEqual(g.match(embedding(3),.5)[0],'Unknown')


class ProtocolTests(unittest.TestCase):
    def test_threshold_ties_and_one(self):
        for scores in ([.2,.2,.2],[1.,1.],[.1,.2,.3]):
            t=threshold_for_far(scores,0)
            self.assertEqual(np.mean(np.asarray(scores,dtype=np.float64)>=t),0)
        with self.assertRaises(ValueError):threshold_for_far([])

    def test_rejections_are_not_misidentifications(self):
        s=[dict(person='A',known=True,available=True,nearest='A',score=.8),
           dict(person='A',known=True,available=True,nearest='B',score=.8),
           dict(person='A',known=True,available=False,nearest=None,score=None),
           dict(person='U',known=False,available=True,nearest='A',score=.2)]
        m=metrics(s,.5)
        self.assertAlmostEqual(m['frr'],1/3)
        self.assertAlmostEqual(m['misidentification_rate'],1/3)
        self.assertAlmostEqual(m['fnir'],2/3)
        self.assertEqual(m['far'],0)

    def test_three_person_rotation_and_no_test_threshold_leakage(self):
        rows=[]
        for i,p in enumerate('ABC'):
            for split in ('registo','validacao','teste'):
                for j in range(3): rows.append(dict(person=p,split=split,embedding=embedding(i),path=f'{split}/{p}/{j}'))
        a=rotating_evaluation(rows,modes=('clusters',))
        for r in a:
            self.assertNotIn(r['unknown_person'],r['enrolled'])
            self.assertEqual(len(r['enrolled']),2)
            self.assertEqual(r['test']['far'],0)
            self.assertEqual(r['test']['identification_rate'],1)
        changed=[dict(r,embedding=embedding(0)) if r['split']=='teste' else r for r in rows]
        b=rotating_evaluation(changed,modes=('clusters',))
        self.assertEqual([r['threshold'] for r in a],[r['threshold'] for r in b])


if __name__=='__main__': unittest.main()
