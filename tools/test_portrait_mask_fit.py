"""The assembly must keep ink on the moving accessory and adjacent fabric intact."""
import unittest
import numpy as np

from portrait_mask_fit import complete
from portrait_cutline import protect_uncovered


class MaskFitTest(unittest.TestCase):
    def setUp(self):
        y,x=np.ogrid[:340,:340]
        self.a=(x>=105)&(x<128)&(y>=166)&(y<196)
        self.b=(x>=155)&(x<178)&(y>=165)&(y<196)
        self.missing=(x>=100)&(x<187)&(y>=135)&(y<169)
        self.full=self.a|self.b|self.missing
        self.seeds=[("wear",a.astype("uint8")) for a in (self.a,self.b)]
        self.raw=np.full((340,340,4),255,np.uint8)
        self.raw[self.full,:3]=[68,39,142]
        self.rgb=self.raw[:,:,:3].copy()
        self.change=self.full.astype("uint8")*140

    def predictor(self,shape,confidence=.91):
        def infer(image,points,labels):
            self.assertTrue(all(len(q)==2 for q in points))
            masks=np.where(shape,1.,-1.).astype("f")
            return np.tile(masks,(len(points),1,1,1)),np.full((len(points),1),confidence)
        return infer

    def test_two_tails_with_the_same_missing_knot_become_one(self):
        parts,info=complete(self.seeds,self.raw,self.rgb,self.change,self.predictor(self.full))
        self.assertEqual(len(parts),1)
        self.assertEqual(info["accepted"][0]["fragments"],2)
        self.assertTrue((parts[0][1][self.missing]>0).all())
        np.testing.assert_array_equal(self.seeds[0][1],self.a)

    def test_dont_take_a_hand_a_large_outfit_or_a_weak_prediction(self):
        for source,predictor in [
                (self.seeds,self.predictor(self.full,.51)),
                (self.seeds,self.predictor(np.ones_like(self.full))),
                ([self.seeds[0],("held",self.b.astype("uint8"))],self.predictor(self.full))]:
            parts,info=complete(source,self.raw,self.rgb,self.change,predictor)
            self.assertEqual(info['accepted'],[])
            self.assertEqual(len(parts),2)

    def test_unavailable_model_leaves_valid_pieces_in_place(self):
        def unavailable(*args):
            raise RuntimeError("No GPU in fixture")
        parts,info=complete(self.seeds,self.raw,self.rgb,self.change,unavailable)
        self.assertEqual(info['status'],"unavailable")
        self.assertEqual(len(parts),2)

    def test_no_ink_is_baked_back_under_a_removed_piece(self):
        cover=np.uint8(self.full)*255
        src=self.raw.copy()
        src[196,110]=[0,0,0,255]
        src[98,132]=[22,82,159,255]
        restored=np.full_like(src,255)
        restored[102,105]=[110,102,55,0]
        guard=protect_uncovered(src,restored,cover)
        self.assertGreater(guard["protected_px"],0)
        self.assertTrue((restored[self.full,:3]==255).all())
        self.assertEqual(tuple(restored[196,110]),(255,255,255,255))
        self.assertEqual(tuple(restored[98,132]),(22,82,159,255))
        self.assertEqual(int(restored[102,105,3]),0)


if __name__=="__main__":
    unittest.main()
