"""Run with python -m unittest -v test_common_eval (CPU)."""
import tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from scipy.ndimage import distance_transform_edt
import common_eval as c

class CommonTests(unittest.TestCase):
    def test_ties(self):
        p=np.array([1.,2.,2.,4.]);n=np.array([0.,1.,2.,4.,4.]);
        self.assertAlmostEqual(c.exact_auc(p,np.sort(n),chunk=2),roc_auc_score(np.r_[np.ones(len(p)),np.zeros(len(n))],np.r_[p,n]))
    def test_path(self):
        self.assertEqual(c.sample_key(r'C:\old\MPDD\connector\test\good\000.png','connector'),'good/000.png')
        with self.assertRaises(ValueError):c.sample_key('/wrong/test/good/000.png','connector')
    def test_missing_mask(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'connector'/'test'/'bad';p.mkdir(parents=True);Image.new('RGB',(32,32)).save(p/'000.png')
            with self.assertRaisesRegex(ValueError,'missing GT'):c.index_samples(d,'connector')
    def test_map_and_mask_contract(self):
        m=np.zeros((c.SIZE,c.SIZE),bool);m[10:13,10:13]=True
        z=np.arange(784,dtype=np.float32)[None,:];cache={'final_patch':z,'gt_bits':np.packbits(m.ravel())[None,:],'sample_ids':['bad/0.png'],'labels':[1],'global_margin':[0.1],'gt_count':[9]}
        key,label,g,s,mask=next(c.iter_maps(cache));self.assertTrue(np.array_equal(m,mask));self.assertEqual(s.shape,(c.SIZE,c.SIZE));self.assertEqual(label,1);self.assertAlmostEqual(g,.1)
        self.assertAlmostEqual(c.pixel_auc(cache),roc_auc_score(m.ravel(),s.ravel()))
    def test_weighted_negative_split(self):
        p=np.array([1,2,3]);n0=np.array([0,1]);n1=np.array([2,3,4]);a=c.exact_auc(p,np.sort(n0));b=c.exact_auc(p,np.sort(n1));y=np.r_[np.ones(3),np.zeros(5)];s=np.r_[p,n0,n1]
        for q in (0,.25,.5,.75,1):
            w=np.r_[np.ones(3),np.full(2,q/2),np.full(3,(1-q)/3)]
            self.assertAlmostEqual(q*a+(1-q)*b,roc_auc_score(y,s,sample_weight=w))
    def test_annotation_dilation_preserves_empty(self):
        def dilate(mask,r):return distance_transform_edt(~mask)<=r if mask.any() else mask.copy()
        m=np.zeros((10,10),bool);self.assertFalse(dilate(m,2).any());m[5,5]=True;self.assertEqual(dilate(m,1).sum(),5);self.assertTrue(np.all(dilate(m,2)[m]))
    def test_demo(self):
        d=Path(__file__).parent/'demo'/'MPDD'/'connector'
        if not d.exists():self.skipTest('demo not packaged')
        import torch;torch.set_num_threads(2)
        with c.load_validated(d) as data:
            self.assertEqual(len(data['labels']),44);self.assertAlmostEqual(c.pixel_auc(data)*100,90.31984213713326,delta=1e-6)  # pp; float32 map rounding differs by platform (~2e-8 pp on Windows)
            self.assertAlmostEqual(roc_auc_score(data['labels'],data['global_margin'])*100,78.0952380952381,places=8)
if __name__=='__main__':unittest.main()
