"""Recover missing cloth without painting the same line into three moving layers."""
from types import SimpleNamespace
import unittest

import numpy as np

import portrait_sleeves as sleeves


class HiddenSleeve(unittest.TestCase):
    def setUp(self):
        y, x = np.ogrid[:230, :230]
        self.d = 40
        self.puff = ((x-111)/28)**2+((y-87)/37)**2 < 1
        self.arm = dict(shoulder=[108, 66], elbow=[128, 170], wrist=[159, 72], measured=True)
        self.cuff = (x >= 138) & (x < 179) & (y > 52) & (y < 146)
        self.puff &= ~self.cuff
        self.ref = np.zeros((230, 230, 4), np.uint8)
        self.ref[32:184, 56:180] = [219, 187, 154, 255]
        self.ref[self.cuff] = [70, 40, 145, 255]
        self.arm_layer = self.ref.copy()
        self.arm_layer[:, :79] = 0
        self.layers = {"topwear": self.ref.copy(), "handwear-l": self.arm_layer}
        self.ref[self.puff] = [83, 143, 195, 255]
        self.logo = (x-117)**2+(y-74)**2 < 8**2
        self.ref[self.logo] = [62, 167, 208, 255]

    def locate(self):
        _, _, loss = sleeves.capture(self.ref, self.layers)
        return sleeves.locate(self.ref, loss, self.arm, self.d)

    def sample(self, q):
        logits = np.full((len(q["points"]), 3, *self.ref.shape[:2]), -1., dtype=np.float32)
        scores = np.zeros(logits.shape[:2])
        logits[:, 0, self.puff & ~self.logo] = 1
        logits[-3:, 0] = np.where(self.cuff, 1., -1.)
        logits[:, 1] = 1
        logits[:, 2, self.logo] = 1
        scores[:] = [.90, .99, .99]
        return logits, scores

    def test_preexisting_or_reordered_layer_is_not_missing(self):
        self.assertIsNotNone(self.locate())
        self.layers["topwear"][self.puff] = self.ref[self.puff]
        self.assertIsNone(self.locate())

    def test_measurement_and_broad_support_required(self):
        self.arm["measured"] = False
        self.assertIsNone(self.locate())
        self.arm["measured"] = True
        self.layers["topwear"][self.puff] = self.ref[self.puff]
        self.layers["topwear"][60:115, 115:118] = 0
        self.assertIsNone(self.locate())

    def test_rejects_whole_subject_and_isolated_logos(self):
        q = self.locate()
        logits, scores = self.sample(q)
        scores[:, 0] = .12
        self.assertIsNone(sleeves.select(q, logits, scores, self.ref.shape[:2]))

    def test_cuff_crosses_cap_but_only_arm_carries_the_gesture(self):
        q = self.locate()
        pick = sleeves.select(q, *self.sample(q), self.ref.shape[:2])
        self.assertIsNotNone(pick)
        item = sleeves.recover(q, pick, self.ref, self.arm_layer)
        self.assertTrue(item["report"]["folded"])
        self.assertGreater(item["report"]["underlap_px"], 0)
        logo = self.logo[item["box"]]
        self.assertTrue(item["covered"][logo].all())
        np.testing.assert_array_equal(item["paint"][logo], self.ref[self.logo])
        arm = dict(name="handwear-l", x=0, y=0, rgba=self.arm_layer.copy(),
                   cell=5, params=["ParamGestureR"], parent=13, body_grid="ArmR")
        parts = [arm, dict(name="topwear"), dict(name="objects")]
        rig = SimpleNamespace(s=SimpleNamespace(unit=self.d), start=11,
                              grids=[("BodyStance",), ("BodySpine",), ("ArmR",)])
        cap, field, reach = sleeves.insert(parts, arm, rig, self.arm, "R", item)
        self.assertEqual([p["name"] for p in parts],
                         ["UpperArmR", "topwear", "ClothSleeveCapR", "handwear-l", "objects"])
        for piece in (cap, parts[3]):
            for coord in ("x", "y"):
                self.assertIs(type(piece[coord]), int)
        self.assertEqual(cap["parent"], 12)
        self.assertEqual(cap["params"], [])
        self.assertEqual(parts[3]["params"], ["ParamGestureR"])
        self.assertEqual(parts[3]["parent"], 13)
        self.assertGreater(reach, .5)
        modes = field(np.array([108., 118.]), np.array([66., 114.]))
        for dx, dy in modes:
            self.assertEqual(dx[0], 0.)
            self.assertEqual(dy[0], 0.)
            self.assertGreater(abs(dx[1]), 0.)

    def test_clothing_already_on_a_folded_arm_needs_its_own_mesh(self):
        arm=self.ref.copy()
        q=sleeves.merged_cap(self.ref,arm,self.arm,self.d)
        self.assertIsNotNone(q)
        self.assertTrue(q["merged"])
        self.assertIsNone(sleeves.merged_cap(self.ref,arm,dict(self.arm,touch=True),self.d))
        self.assertIsNone(sleeves.merged_cap(self.ref,arm,dict(self.arm,wrist=[118,201]),self.d))
        bare=arm.copy()
        bare[bare[:,:,3]>0]=[227,186,155,255]
        self.assertIsNone(sleeves.merged_cap(bare,bare,self.arm,self.d))

    def test_extended_hand_is_not_cut_at_the_forearm_radius(self):
        # Deliberately merge the wrist into the sleeve by a short bridge.
        alpha = np.zeros((91, 140), np.uint8)
        alpha[17:81, 16:57] = 255
        alpha[28:57, 52:88] = 255
        alpha[30:38, 82:132] = 255
        alpha[19:31, 82:98] = 255
        # The segmentation only reached the cuff.
        fore = np.zeros_like(alpha, dtype=bool)
        fore[44:57, 65:88] = True
        center = np.zeros_like(fore)
        center[19:75, 18:56] = True
        allowed = np.ones_like(fore)
        allowed[:, 56:82] = False
        for step in [1, -1]:
            select, _ = sleeves._split_wrist(*(a[:, ::step] for a in
                                              (alpha, fore, center, allowed)), self.d)
            removed = select[:, ::step]
            self.assertTrue(removed[center].all())
            self.assertFalse(removed[:, 65:].any())

    def test_small_sleeve_tip_cannot_follow_a_gesture(self):
        alpha = np.zeros((80, 90), np.uint8)
        alpha[20:60, 12:46] = 255
        alpha[15:20, 22:29] = 255
        alpha[15:17, 37:41] = 255  # detached decoration
        center = np.zeros_like(alpha, dtype=bool)
        center[20:60, 12:46] = True
        select, seam = sleeves._split_wrist(alpha, np.zeros_like(center), center, center, 40)
        self.assertTrue(select[15:20, 22:29].all())
        self.assertTrue(seam[15:20, 22:29].all())
        self.assertFalse(select[15:17, 37:41].any())

    def test_sleeve_detection_is_reflection_equivariant(self):
        q = self.locate()
        mirrored = {k: [229-v[0], v[1]] if isinstance(v, list) else v for k,v in self.arm.items()}
        _, _, loss = sleeves.capture(self.ref, self.layers)
        other = sleeves.locate(self.ref[:, ::-1], loss[:, ::-1], mirrored, self.d)
        self.assertIsNotNone(other)
        self.assertLess(abs(q["points"][0][0][0] + other["points"][0][0][0]-229), 2.)


if __name__ == "__main__":
    unittest.main()
