"""Exercise independent sleeve controls and reported motion at slider limits."""
from types import SimpleNamespace
import unittest

import numpy as np

from auto_export import pendulum
from portrait_fabric import _chain, sleeve_ease
from portrait_response import measure, _travel


class SecondaryResponse(unittest.TestCase):
    def test_shape_changes_release_without_a_character_name(self):
        arm = dict(shoulder=[90, 0], elbow=[90, 100], wrist=[90, 200])
        def opening(extra, angle):
            import cv2
            p = np.zeros((210, 210, 4), np.uint8)
            cv2.fillConvexPoly(p, np.array([[67,0],[113,0],[113,98],[113+extra,189],
                                           [67-extra,189],[67,98]]), (1,2,3,255))
            rotate = lambda a: [209-a[1], a[0]]
            pose = {k: rotate(v) for k,v in arm.items()} if angle else arm
            cap = dict(rgba=np.rot90(p,-1) if angle else p, x=0, y=0, name="ClothSleeveL")
            return sleeve_ease(cap, pose, 50)
        for turn in (True,False):
            self.assertLess(opening(0, turn), .05)
            self.assertGreater(opening(25, turn), .80)

    def test_only_same_side_arm_or_hand_drives_sleeve(self):
        def create(keys, delay=60, ease=0.):
            params = dict.fromkeys(keys)
            groups = []
            _chain("SleeveL", 2.4, params, groups, pendulum, delay, ease)
            return groups[0][1]
        tight = create(["ParamBodyArmL","ParamBodyArmR"])
        loose = create(["ParamBodyArmL","ParamGestureL","ParamBodyArmR"], 80, 1.)
        sources = lambda g: {i["Source"]["Id"] for i in g["Input"]}
        self.assertIn("ParamBodyArmL", sources(tight))
        self.assertNotIn("ParamBodyArmR", sources(tight))
        self.assertIn("ParamGestureL", sources(loose))
        self.assertNotIn("ParamBodyArmL", sources(loose))
        self.assertGreater(loose["Vertices"][-1]["Radius"], tight["Vertices"][-1]["Radius"])
        self.assertLess(loose["Vertices"][-1]["Delay"], tight["Vertices"][-1]["Delay"])
        self.assertNotIn("ParamBodyArmL", sources(create([])))

    def test_report_counts_finite_time_above_threshold(self):
        data = [[0., 0.], [12., 6.], [1., 1.], [0., 0.], [.3,.1], [0.,0.]]
        row = _travel(data, 10, .2, .25)
        self.assertEqual(row["settle_ms"], 300)
        self.assertEqual(row["peak_px"], 12.)
        self.assertEqual(row["median_peak_px"], 9.)
        self.assertEqual(row["residual_px"], 0.)

    def test_equal_and_opposite_jaw_displacements_are_detected(self):
        m = SimpleNamespace(index={"ParamHairPower":1,"ParamClothPower":2}, ppu=SimpleNamespace(value=10.),
                            names=["Mesh_jaw","Mesh_FrontHair02","Mesh_ClothSleeveR"])
        m.xy = [np.zeros((2,2)) for _ in m.names]
        def pose(frame):
            # Counter displacements cancel at both defaults and the centroid.
            hair = frame.get("ParamHairPower", 50.)/100.
            cloth = frame.get("ParamClothPower", 50.)/100.
            m.xy[0][:,1] = np.array([1.,-1.])*(hair-cloth)
            m.xy[1][:,0] = hair*frame.get("sway",0.)
            m.xy[2][:,1] = cloth*frame.get("sway",0.)
        m.pose = pose
        info = dict(hair=[dict(name="FrontHair02", fixed=False)],body_motion=dict(
            unit=40, fabric=dict(meshes=dict(ClothSleeveR="SleeveR"))))
        report = measure(m, info, [{"sway":1.},{},{}], 30, 1/30)
        self.assertEqual(report["jaw_peak_px"], 10.)
        self.assertEqual(report["regions"]["FrontHair"]["peak_px"], 5.)
        self.assertEqual(report["regions"]["SleeveR"]["settle_ms"], 0)
        self.assertTrue(all(not a.any() for a in m.xy))


if __name__ == "__main__":
    unittest.main()
