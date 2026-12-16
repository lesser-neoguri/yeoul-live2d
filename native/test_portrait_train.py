"""Keep the front of open skirts continuous across leg motion."""
from types import SimpleNamespace
import unittest

import numpy as np

from portrait_occlusion import continuous_drape


class OpenSkirt(unittest.TestCase):
    def setUp(self):
        self.stance=SimpleNamespace(unit=24.,center=110.,waist=48.,hem=284.,free_panel=True)
        self.whole=np.zeros((310,220,4),np.uint8)
        self.whole[42:285,20:200]=[119,131,175,255]
        self.whole[42:111,20:200]=[59,48,104,255]
        for sign in (1,-1):
            view=self.whole[:,::sign]
            for row in range(42,285):
                col=60-(row-42)//13
                view[row,20:col]=[35,31,69,255]
                view[row,col:col+3]=[237,187,102,255]
        leg=np.zeros_like(self.whole)
        leg[91:,69:101]=leg[91:,122:151]=[252,179,123,255]
        hide=leg[:,:,3]>0
        hide[:111]=False
        front=self.whole.copy()
        back=np.zeros_like(front)
        back[hide]=front[hide]
        front[hide]=0
        self.images={"bottomwear":front,"bottomwearBack":back,"legwear":leg}

    def test_pleats_stay_continuous_and_lining_is_unmasked(self):
        self.assertTrue(continuous_drape(self.images,self.stance))
        front=self.images["bottomwear"]
        back=self.images["bottomwearBack"]
        self.assertTrue(np.all(front[120:271,69:151,3]==0))
        self.assertTrue(np.all(back[120:271,69:151,3]==255))
        self.assertTrue(np.all(front[45:108,69:151,3]==255))
        for side in (1,-1):
            plate=front[:,::side]
            self.assertTrue(np.all(plate[85:268,21:40,3]==255))
            for y in range(112,262):
                edge=60-(y-42)//13
                self.assertGreater(plate[y,edge,3],160)
                self.assertEqual(plate[y,edge+7,3],0)
        # An opaque return covers the subpixel transition underneath.
        self.assertTrue(np.array_equal(np.maximum(front[:,:,3],back[:,:,3]),self.whole[:,:,3]))
        self.assertTrue(np.array_equal(front[front[:,:,3]==255],self.whole[front[:,:,3]==255]))

    def test_short_overlap_and_small_holes_do_not_move_depth(self):
        for case in ("fixed","sliver","second_panel"):
            with self.subTest(case=case):
                plates={k:v.copy() for k,v in self.images.items()}
                if case=="sliver":
                    plates["bottomwearBack"][115:]=0
                if case=="second_panel":
                    plates["bottomwear"][161:196]=self.whole[161:196]
                self.stance.free_panel=case!="fixed"
                before=plates["bottomwear"].copy()
                self.assertFalse(continuous_drape(plates,self.stance))
                self.assertTrue(np.array_equal(plates["bottomwear"],before))

    def test_no_line_does_not_invent_an_outer_pleat(self):
        for name in ("bottomwear","bottomwearBack"):
            im=self.images[name]
            im[im[:,:,3]>0,:3]=[101,109,137]
        self.assertTrue(continuous_drape(self.images,self.stance))
        self.assertEqual(self.images["bottomwear"][205,25,3],0)
        self.assertEqual(self.images["bottomwearBack"][205,25,3],255)
