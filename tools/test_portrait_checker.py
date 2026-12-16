"""Small synthetic examples of screenshot alpha recovery. No GPU needed."""
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from portrait_checker import remove_grid


def screenshot(tile=10.5):
    y,x = np.mgrid[:230,:320]
    bits = (((x + 2.) // tile + (y + 6.) // tile) % 2).astype(bool)
    rgba = np.full(x.shape+(4,),255,np.uint8)
    rgba[bits,:3] = 239
    rgba[45:221,64:262,:3] = [229,170,188]
    rgba[128:210,85:240,:3] = 255  # white jacket, touches a pale gray cuff
    rgba[166:186,85:240,:3] = 239
    rgba[60:112,104:212,:3] = np.where(bits[60:112,104:212,None],239,255)
    rgba[74:112,151:154,:3] = (234,219,223)  # pink flyaway
    return rgba


class BakedTransparency(unittest.TestCase):
    def test_solid_inside_hole_and_translucent_edges(self):
        for scale in (3.5,7,10.5,15.3):
            with self.subTest(scale=scale):
                image = screenshot(scale)
                plate = image.copy()
                plate[:40,:,3] = 41
                plate[60:110,104:134,3] = 166
                out,n = remove_grid(image[:,:,:3],Image.fromarray(plate))
                result = np.asarray(out)
                self.assertGreater(n,9000)
                self.assertLess(result[64:107,109:208,3].mean(),23)
                self.assertTrue((result[74:112,151:154,3]==255).all())
                np.testing.assert_array_equal(result[128:210,85:240],image[128:210,85:240])
                np.testing.assert_array_equal(result[:,:,:3],image[:,:,:3])

    def test_stripes_flat_frame_and_local_plaid_do_not_count(self):
        original = screenshot()
        for bg in (255,np.where((np.arange(320)//10 % 2)[:,None],255,239)):
            img = original.copy()
            img[:,:,:3] = bg
            img[35:-35,35:-35] = original[35:-35,35:-35]
            plate = Image.fromarray(img)
            result,n = remove_grid(img[:,:,:3],plate)
            self.assertIs(result,plate)
            self.assertEqual(n,0)

    def test_keep_and_actual_transparency_are_unchanged(self):
        studio = runpy.run_path(str(Path(__file__).with_name("prepare-portrait.py")))["studio_matte"]
        for mode in ("keep","auto"):
            img = screenshot()
            if mode=="auto":
                img[:8,:,3] = 127
            with patch("portrait_checker.remove_grid",side_effect=AssertionError):
                out,method,_ = studio(Image.fromarray(img),mode)
            self.assertEqual(method,"preserved")
            np.testing.assert_array_equal(np.asarray(out), img)

    def test_colorless_frame_cannot_empty_the_canvas(self):
        img = screenshot()
        img[:,:,:3] = 255
        img[1::2,::2,:3] = 239
        plate = Image.fromarray(img)
        self.assertEqual(remove_grid(img[:,:,:3],plate)[1],0)
