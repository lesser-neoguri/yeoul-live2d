import unittest

import numpy as np
from PIL import Image

import regenerate_hair


class GroupExtraction(unittest.TestCase):
    def setUp(self):
        self.art=np.zeros((96,120,4),np.uint8)
        self.art[15:80,26:95]=[192,187,223,255]
        self.base=Image.fromarray(self.art)
        self.rgb=Image.new("RGB",self.base.size,(255,240,219))
        self.rgb.paste(self.base,mask=self.base.getchannel("A"))

    def test_isolate_flat_matte_and_reject_orphan(self):
        self.rgb.putpixel((18,18),(120,105,130))
        result,info=regenerate_hair.recover(self.base,self.rgb)
        self.assertGreater(info["iou"],.96)
        self.assertEqual(result.getpixel((18,18))[3],0)
        self.assertEqual(result.getpixel((60,60)),(192,187,223,255))

    def test_reject_resized_or_missing_hair(self):
        with self.assertRaisesRegex(ValueError,"canvas"):
            regenerate_hair.recover(self.base,self.rgb.resize((80,60)))
        with self.assertRaisesRegex(ValueError,"Shape drift"):
            regenerate_hair.recover(self.base,Image.new("RGB",self.base.size,"white"))
