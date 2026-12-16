"""Registered lock repair stays separate from the occluding garment during SR."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from portrait_retouch import Retouch, load


class RetouchTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name)/"portrait.psd"
        self.root = self.file.with_suffix("")/"retouch"
        self.root.mkdir(parents=True)
        self.p = SimpleNamespace(w=68,h=68,unit=20.,chin=41)
        self.hair = np.zeros((68,68,4),np.uint8)
        self.hair[10:57,25:40] = (90,180,70,255)
        self.contours = {"FrontHair":SimpleNamespace(hair=self.hair)}
        self.to_canvas = np.array([[1.,0.,0.],[0.,1.,0.]])

    def load(self, **part):
        self.file.with_suffix(".psd.json").write_text(
            json.dumps({"parts":{"front hair":part}}), encoding="utf8")
        return load(self.file,self.p,self.to_canvas,self.contours)

    def test_legacy_collar_repair_excludes_only_separated_ends(self):
        self.assertFalse(load(self.file,self.p,self.to_canvas,self.contours))
        self.assertFalse(self.load(shoulder_lock=False))
        area = self.load(shoulder_lock=True)["FrontHair"]
        self.assertEqual(area.allow[47,30],0.)
        self.assertEqual(area.allow[17,30],1.)
        self.assertEqual(area.allow[48,10],1.)
        self.assertIsNone(area.art)

    def test_rotated_mask_excludes_source_and_ink_guide_in_local_frame(self):
        self.to_canvas = np.array([[0.,1.,0.],[-1.,0.,67.]])
        mask = np.zeros((68,68),np.uint8)
        mask[32:39,46:52] = 255
        Image.fromarray(mask).save(self.root/"FrontHair.png")
        stamp = self.load(isolated_pixels=int((mask>0).sum()))["FrontHair"]
        original = np.ones_like(mask,np.float32)
        visibility = {k:original for k in ("FrontHair","FrontHairZone","BackHair")}
        stamp.exclude_source("FrontHair",visibility)
        for k in ("FrontHair","FrontHairZone"):
            self.assertEqual(visibility[k][49,32],0.)
            self.assertEqual(visibility[k][35,50],1.)
        self.assertTrue(np.all(visibility["BackHair"] == 1.))
        guide = SimpleNamespace(box=(21,38,43,60),
                                paint=np.ones((44,44,4),np.float32),
                                shape=np.ones((44,44,2),np.float32))
        stamp.exclude_guide(guide)
        self.assertEqual(guide.paint[22,22,3],0.)
        self.assertEqual(guide.shape[22,22,1],0.)
        self.assertEqual(guide.paint[0,0,3],1.)
        self.assertTrue(np.all(guide.paint[:,:,:3]==1.))

    def test_detail_recovers_only_supported_rgb_without_changing_alpha(self):
        coverage = np.zeros((68,68),np.float32)
        coverage[40:52,30:36] = 1.
        stamp = Retouch(coverage,self.p.unit)
        original = np.full((24,24,4),[120,99,83,255],np.uint8)
        original[10:14,8:10] = (0,0,0,0)
        stamp.set_detail(Image.fromarray(original),(24,40,36,52),self.to_canvas)
        texels = np.full((24,24,4),[100,99,83,255],np.float32)
        texels[:4,:,3] = 0
        piece = dict(x=24,y=40,rgba=self.hair[40:52,24:36])
        before = texels.copy()
        self.assertGreater(stamp.recover(piece,texels),100)
        self.assertEqual(texels[9,19,0],115.)
        self.assertTrue(np.array_equal(texels[:,:,3],before[:,:,3]))
        np.testing.assert_array_equal(texels[:4],before[:4])
        np.testing.assert_array_equal(texels[:,:3],before[:,:3])
        np.testing.assert_array_equal(texels[11,9],before[11,9])

    def test_invalid_registration_is_rejected(self):
        Image.new("L",(32,32),255).save(self.root/"FrontHair.png")
        with self.assertRaisesRegex(ValueError,"map does not match"):
            self.load(isolated_pixels=1024)
        Image.new("L",(68,68),255).save(self.root/"FrontHair.png")
        Image.new("RGBA",(48,48)).save(self.root/"FrontHair-detail.png")
        with self.assertRaisesRegex(ValueError,"Invalid isolated"):
            self.load(isolated_pixels=42,isolated_crop=[-1,20,35,44])


if __name__ == "__main__":
    unittest.main()
