"""Regression cases for independent hair guides from a single painted layer."""
import unittest
import cv2
import numpy as np

from draft_hair import split_hair


def sample(painted=False):
    image=np.zeros((168,148,4),np.uint8)
    cv2.ellipse(image,(74,82),(57,74),0,0,360,(185,151,130,255),-1,cv2.LINE_AA)
    if painted:
        for shift in range(-42,46,9):
            path=[[74+int(shift*q**.7),int(24+q*104)] for q in np.linspace(0,1,92)]
            cv2.polylines(image,[np.array(path,np.int32)],False,(60,42,43,255),2)
    return image


def split(image,kind="front hair"):
    return split_hair(image,kind,[32,40,116,138])


class HairStems(unittest.TestCase):
    def test_transparent_pixels_cannot_supply_strands(self):
        image=sample()
        image[:,:,3]=np.where(image[:,:,3]>128,255,0)
        image[image[:,:,3]>0,:3]=[185,151,130]
        base=split(image)
        image[image[:,:,3]==0,:3]=255
        white=split(image)
        def guides(parts):
            return [(p['root'],p['tip'],p['branch_of']) for p in parts]
        self.assertEqual(guides(base),guides(white))
        self.assertLess(len(base),len(split(sample(True))))

    def test_painted_stems_keep_parent_order_and_coverage(self):
        image=sample(True)
        for kind in ("front hair","back hair"):
            with self.subTest(kind=kind):
                parts=split(image,kind)
                stems=[p for p in parts if not p["fixed"] and not p["branch_of"]]
                self.assertGreaterEqual(len(stems),5)
                self.assertGreaterEqual(len(set(p["root"] for p in stems)),5)
                seen=set()
                transmission=np.ones(image.shape[:2])
                for part in parts:
                    name=part["name"]
                    self.assertNotIn(name,seen)
                    if part["branch_of"]:
                        self.assertIn(part["branch_of"],seen)
                    seen.add(name)
                    x,y=part["x"],part["y"]
                    alpha=part["rgba"][:,:,3]
                    h,w=alpha.shape
                    transmission[y:y+h,x:x+w]*=1.-alpha/255.
                np.testing.assert_allclose(255*(1.-transmission),image[:,:,3],atol=2)
