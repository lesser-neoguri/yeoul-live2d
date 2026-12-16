"""Palm order should follow the drawing, including a foreshortened sleeve."""
import unittest
from types import SimpleNamespace

import numpy as np

import portrait_palm as palm
from validate_auto import palm_check


def fixture(side="L"):
    arm = dict(shoulder=[29., 12.], elbow=[26.,51.], wrist=[38.,38.])
    skeleton = SimpleNamespace(arms={side:arm}, s=SimpleNamespace(unit=24.), fabric={})
    pts = np.zeros((133,3))
    pts[91] = [38.,38.,.9]
    pts[92:112] = [(39.+i*3,31.+j*2,.9) for i in range(5) for j in range(4)]
    if side == "R":
        pts[112:] = pts[91:112]
        pts[91:112] = 0
    portrait = SimpleNamespace(skeleton=skeleton, joints={side:{}}, structure=SimpleNamespace(k=pts))
    sleeve = np.zeros((65,70,4),np.uint8)
    sleeve[9:51,23:35] = (49,54,65,255)
    sleeve[26:45,33:56] = (233,175,151,255)
    coat = np.zeros_like(sleeve)
    coat[4:58,18:60] = (22,28,40,255)
    drawing = coat.copy()
    drawing[26:45,33:56] = sleeve[26:45,33:56]
    parts = [dict(name="handwear-"+("r" if side=="L" else "l"), x=0, y=0,
                  body_grid="Arm"+side, params=[], rgba=sleeve),
             dict(name="topwear",rgba=coat), dict(name="braid",on_shirt=True)]
    return portrait, {"topwear":coat}, parts, drawing


class TestPalm(unittest.TestCase):
    def test_protects_overlapping_shoulder_on_both_sides(self):
        for side in ("L","R"):
            p,images,parts,drawing = fixture(side)
            original = parts[0]["rgba"][:,:,3].copy()
            palm.place(p,images,parts,drawing)
            self.assertEqual(len(parts), 4)
            patch = parts[-1]
            self.assertEqual(patch["name"], "ContactHand"+side)
            self.assertEqual(patch["body_grid"], "Arm"+side)
            self.assertGreater(patch["y"], 19)
            self.assertIn("palm", p.joints[side])
            self.assertEqual(parts[0]["rgba"][13,29,3], 255)
            self.assertEqual(parts[0]["rgba"][34,44,3], 0)
            a = parts[0]["rgba"][:,:,3].copy()
            h,w = patch["rgba"].shape[:2]
            view = a[patch["y"]:patch["y"]+h,patch["x"]:patch["x"]+w]
            np.maximum(view,patch["rgba"][:,:,3],out=view)
            np.testing.assert_array_equal(a,original)

    def test_uncertain_or_occluded_hand_is_not_invented(self):
        for case in ("shirt", "absent", "unobserved", "grip", "wrist"):
            p,images,parts,drawing = fixture()
            if case == "shirt":
                drawing = images["topwear"]
            elif case == "absent":
                drawing = None
            elif case == "unobserved":
                p.structure.k[92:105,2] = 0
            elif case == "grip":
                p.skeleton.arms["L"]["grip"] = True
            elif case == "wrist":
                p.structure.k[91,0] += 32.
            before = parts[0]["rgba"].copy()
            palm.place(p,images,parts,drawing)
            self.assertEqual(len(parts),3,case)
            np.testing.assert_array_equal(parts[0]["rgba"],before)
            self.assertEqual(p.skeleton.fabric,{})

    def test_runtime_rejects_hidden_sample_in_gesture(self):
        neutral = [np.array([[0.,0.],[3.,0.],[0.,-3.]])]
        model = SimpleNamespace(ppu=SimpleNamespace(value=1.),origin=[0,0],
                                idx=[np.array([[0,1,2]])],xy=neutral,order=np.array([2,1]),
                                opacity=[1.,1.],index={"ParamGestureL":0})
        def pose(drive):
            model.order[0] = 0 if drive.get("ParamGestureL")==1 else 2
        model.pose = pose
        stance = dict(fabric=dict(palm_support={"L":dict(mesh="ContactHandL",probe=[1.,1.],observed=20)}))
        with self.assertRaisesRegex(ValueError,"hidden"):
            palm_check(model,{"ContactHandL":0,"topwear":1},neutral,stance)


if __name__ == "__main__":
    unittest.main()
