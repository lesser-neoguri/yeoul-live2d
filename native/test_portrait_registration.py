"""Subpixel stroke and depth ownership in registered cutouts, CPU-only."""
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

import portrait_registration as reg


class RegisteredPaint(unittest.TestCase):
    def setUp(self):
        self.folder=TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path=Path(self.folder.name)/"isolated.png"
        self.mat=np.array([[.25,0.,14.],[0.,.25,9.]])
        self.raw=np.full((128,128,4),255,np.uint8)
        self.raw[:,44:45,:3]=0
        Image.fromarray(self.raw).save(self.path)
        self.info=(self.path,self.mat)

    def test_restored_lock_keeps_pigment_when_resampling_large_plate(self):
        from types import SimpleNamespace
        import portrait_detail as hd
        root=self.path.parent
        (root/"isolated").mkdir()
        (root/"pose").mkdir()
        p=SimpleNamespace(unit=16,w=64,h=64,cx=32,cy=32,registration=None)
        p.lock_source=np.zeros((64,64,4),np.uint8)
        p.lock_source[24:32,40:48]=(100,62,57,255)
        plate=np.full((64,64,4),255,np.uint8)
        plate[24:32,40:48]=0
        Image.fromarray(plate).save(root/"isolated/src_img.png")
        hi=plate.repeat(2,axis=0).repeat(2,axis=1)
        Image.fromarray(hi).save(self.path)
        hi[48:64,80:96]=(100,62,57,255)
        hi[55,82:96]=(31,16,21,255)
        hi[:20,:20]=(12,1,9,255)
        Image.fromarray(hi).save(root/"pose/dressed.png")
        source=self.path.with_suffix(".psd")
        ref=hd.reference(source,p)
        np.testing.assert_array_equal(ref[28,43],(100,62,57,255))
        sample,_,stats=hd.source_crop(source,p,ref)
        self.assertEqual(stats["source_scale"],2.)
        np.testing.assert_array_equal(sample[55,86],(31,16,21))
        np.testing.assert_array_equal(sample[6,8],(255,255,255))

    def test_hidden_ink_does_not_leak_back_after_rotating_head(self):
        import cv2
        import portrait_detail as hd
        mat=cv2.getRotationMatrix2D((64.,64.),23.,.72)
        colors=[]
        for hidden in [[0,0,255],[255,0,0]]:
            art=self.raw.copy()
            art[:,:60,:]=[*hidden,0]
            art[:,60:,:]=[166,50,124,255]
            aligned=hd._registered_rgba(Image.fromarray(art),mat,(128,128))
            colors.append(hd.pigment(aligned))
        np.testing.assert_array_equal(*colors)

    def test_prefilter_preserves_subpixel_line(self):
        thumb=reg.register(self.raw,self.mat,(64,64))
        self.assertLess(thumb[21,25,0],218)
        self.assertGreater(thumb[21,25,0],145)
        self.assertEqual(thumb[1,1,3],0)

    def test_atlas_re_reads_solo_paint_at_full_resolution(self):
        base=reg.register(self.raw,self.mat,(64,64))
        piece=dict(x=18,y=10,rgba=base[10:36,18:42])
        sample=reg.sample(piece,self.info)
        np.testing.assert_array_equal(sample,self.raw[4:108,16:112])

    def test_removed_pixels_do_not_reappear_on_both_rims(self):
        base=reg.register(self.raw,self.mat,(64,64))
        base[19:31,:,3]=0
        sample=reg.sample(dict(x=14,y=9,rgba=base[9:41,14:46]),self.info)
        self.assertFalse(sample[45:82,:,3].any())
        self.assertTrue((sample[11:36,:,3]==255).all())

    def test_no_new_paint_for_unregistered_layers(self):
        self.assertEqual(reg.sampling(None),1.)
        self.assertIs(reg.sample(dict(rgba=self.raw),None),self.raw)

    def test_transparent_background_cannot_tint_fine_paint(self):
        self.raw[:,:,:]=[255,0,0,0]
        self.raw[:,44:46]=[11,101,213,255]
        sm=reg.register(self.raw,self.mat,(64,64))
        self.assertLess(sm[:,:,0][sm[:,:,3]>90].max(),14)
        self.assertGreater(sm[:,:,2][sm[:,:,3]>90].min(),206)
