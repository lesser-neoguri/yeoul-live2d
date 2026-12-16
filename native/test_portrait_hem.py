import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from portrait_hem import (arm_depth_votes, continue_short_lining, hidden_arms,
                          paired_hold, reclaim_flare, restore, waist_hold)
from portrait_occlusion import coat_lining


class CoatDepth(unittest.TestCase):
    def setUp(self):
        self.paint = np.full((105, 160, 4), 255, dtype=np.uint8)
        self.depth = np.full((105, 160), 175, dtype=np.uint8)
        self.depth[:, 28:133] = 235
        self.legs = np.zeros(self.depth.shape, bool)
        self.legs[12:90, 31:63] = self.legs[12:90, 90:128] = True
        self.front = np.zeros_like(self.legs)
        self.rear = self.legs.copy()

    def resolve(self):
        return coat_lining(self.paint, self.depth, self.legs, self.front, 25., self.rear)

    def test_connected_lining_but_keep_lapels_and_waist(self):
        self.assertGreater(self.resolve(), 0)
        self.assertTrue(self.rear[13:, 28:133].all())
        self.assertFalse(self.rear[:, :28].any())
        self.assertFalse(self.rear[:12].any())

    def test_unknown_or_flat_depth_keeps_original_order(self):
        for depth in (None, np.zeros_like(self.legs), self.depth[:-1]):
            self.depth = depth
            self.assertEqual(self.resolve(), 0)
            np.testing.assert_array_equal(self.rear, self.legs)

    def test_painted_foreground_vetoes_depth(self):
        self.front[20:60, 70:83] = True
        self.assertEqual(self.resolve(), 0)
        np.testing.assert_array_equal(self.rear, self.legs)


class DuplicateFlare(unittest.TestCase):
    def setUp(self):
        cloth = np.zeros((340, 280, 4), np.uint8)
        cv2.fillPoly(cloth, [np.array([[110, 110], [170, 110], [242, 248], [38, 248]])],
                     (225, 225, 228, 255))
        hair = cloth.copy()
        hair[30:153, 123:157] = (42, 50, 51, 255)
        hair[248:276, 80:200] = (24, 27, 42, 255)
        shirt = cloth.copy()
        shirt[70:120, 111:169] = (235, 235, 246, 255)
        shirt[218:] = 0
        cloth[169:199, 85:195, :3] = (45, 43, 40)
        self.images = {"topwear": shirt, "bottomwear": cloth, "back hair": hair,
                       "legwear": np.zeros_like(cloth)}
        self.ref = cloth.copy()
        self.ref[249:] = hair[249:]

    def test_reassign_hidden_duplicate_keep_lace_and_bow(self):
        parts = self.images
        count = reclaim_flare(parts, self.ref)
        self.assertGreater(count["rear_trim"], 0)
        self.assertGreater(count["apron"], 0)
        self.assertFalse(parts["back hair"][200:, :, 3].any())
        self.assertTrue(parts["back hair"][50, 130, 3])
        self.assertFalse(parts["topwear"][180, 115, 3])
        self.assertTrue(parts["topwear"][111, 125, 3])
        self.assertEqual(parts["bottomwear"][180, 115, 0], 45)
        self.assertEqual(parts["bottomwearBack"][254, 100, 3], 255)

    def test_bilateral_hold_needs_two_distinct_hands_on_a_wide_hem(self):
        cloth = self.images["bottomwear"]
        stance = SimpleNamespace(unit=24., waist=110, hem=248)
        hand = np.zeros_like(cloth)
        hand[90:207, 42:75] = (207, 140, 134, 255)
        self.images["handwear-r"] = hand
        self.assertEqual(paired_hold(self.images, stance), {})
        self.images["handwear-l"] = hand[:, ::-1].copy()
        holds = paired_hold(self.images, stance)
        self.assertCountEqual(holds, ("L", "R"))
        portrait = SimpleNamespace(structure=None, body_frame=SimpleNamespace(stance=stance))
        self.assertFalse(hidden_arms(self.images, self.ref, portrait,
                                     {"handwear-l": "bottomwear", "handwear-r": "bottomwear"}))
        for x, y in holds.values():
            self.assertTrue(cloth[int(y), int(x), 3])
        self.images["handwear-l"] = np.roll(hand[:, ::-1], 53, axis=0)
        self.assertEqual(paired_hold(self.images, stance), {})

    def test_rear_underlayer_cannot_leave_a_leg_stencil(self):
        cloth = self.images["bottomwear"]
        legs = self.images["legwear"]
        legs[228:, 94:133] = legs[228:, 150:189] = (239, 191, 158, 255)
        cut = legs[:, :, 3] > 0
        back = np.zeros_like(cloth)
        back[cut] = cloth[cut]
        cloth[cut] = 0
        self.images["bottomwearBack"] = back
        reclaim_flare(self.images, self.ref)
        self.assertFalse(cloth[243, 140, 3])
        self.assertTrue(back[243, 140, 3])
        self.assertTrue(cloth[207, 140, 3])

    def test_no_visible_trim_or_independent_trailing_lock(self):
        hair = self.images["back hair"]
        for long_lock in (False, True):
            ref = self.ref.copy()
            if long_lock:
                hair[170:330, 24:69] = (24, 27, 42, 255)
                ref[170:330, 24:69] = hair[170:330, 24:69]
            else:
                ref[249:] = 0
            original = hair.copy()
            self.assertNotIn("rear_trim", reclaim_flare(self.images, ref))
            np.testing.assert_array_equal(hair, original)


class ArmOrder(unittest.TestCase):
    def setUp(self):
        self.portrait = SimpleNamespace(structure=None, joints={}, cheek_contacts={})
        skirt = np.zeros((100, 100, 4), np.uint8)
        skirt[30:95, 10:90] = (33, 42, 47, 255)
        left, right = np.zeros_like(skirt), np.zeros_like(skirt)
        left[10:80, 16:26] = right[10:80, 75:85] = (240, 216, 190, 255)
        self.parts = {"bottomwear": skirt, "handwear-r": left, "handwear-l": right}
        self.ref = skirt.copy()
        self.ref[left[:, :, 3] > 0] = left[left[:, :, 3] > 0]

    def test_one_occluded_arm(self):
        self.assertEqual(hidden_arms(self.parts, self.ref, self.portrait), ("handwear-l",))
        del self.parts["handwear-r"]
        self.assertEqual(hidden_arms(self.parts, self.ref, self.portrait), ("handwear-l",))

    def test_sleeve_behind_both_shorts_and_leg(self):
        self.parts["bottomwear"][60:] = 0
        self.parts["legwear"] = np.zeros_like(self.ref)
        self.parts["legwear"][60:, 71:89] = (81, 71, 63, 255)
        self.ref[60:, 71:89] = self.parts["legwear"][60:, 71:89]
        self.assertEqual(hidden_arms(self.parts, self.ref, self.portrait), ("handwear-l",))
        self.assertEqual(self.portrait.hands_behind_legs, ("handwear-l",))

    def test_pale_cuff_votes_are_measured_before_colour_restore(self):
        skirt = self.parts["bottomwear"]
        arm = self.parts["handwear-l"]
        arm[30:80, 75:80, :3] = skirt[30:80, 75:80, :3] + 4
        ref = skirt.copy()
        votes = arm_depth_votes(self.parts, ref)
        arm[30:80, 75:85] = ref[30:80, 75:85]
        self.assertIn("handwear-l", hidden_arms(self.parts, ref, self.portrait, votes))

    def test_outward_elbows_require_two_actual_contacts(self):
        arms = {"L": dict(elbow=[3,38], wrist=[17,46]),
                "R": dict(elbow=[95,39], wrist=[79,46])}
        stance = SimpleNamespace(waist=48, center=50, unit=18.)
        upper = self.parts["bottomwear"]
        self.assertCountEqual(waist_hold(self.parts, upper, stance, arms), ("L","R"))
        arms["L"]["open_hand"] = True
        self.assertFalse(waist_hold(self.parts, upper, stance, arms))
        arms["L"].update(open_hand=False, elbow=[23,42])
        self.assertFalse(waist_hold(self.parts, upper, stance, arms))

    def test_single_waist_contact_needs_other_sleeve_lowered(self):
        arms = {"R": dict(elbow=[95,39], wrist=[79,46])}
        stance = SimpleNamespace(waist=48, center=50, unit=18.)
        upper = self.parts["bottomwear"]
        self.assertEqual(list(waist_hold(self.parts, upper, stance, arms)), ["R"])
        short = self.parts["handwear-r"].copy()
        short[60:] = 0
        self.assertFalse(waist_hold({**self.parts,"handwear-r":short},upper,stance,arms))
        upper[:,72:] = 0
        self.assertFalse(waist_hold(self.parts,upper,stance,arms))

    def test_short_diagonal_lining_agrees_with_hidden_pigment(self):
        for flipped in (False, True):
            cloth = np.zeros((210, 200, 4), np.uint8)
            cloth[30:182, 8:192] = (195, 173, 175, 255)
            for i in range(8, 192):
                cloth[91+int(.4*i):182, i] = (77, 28, 41, 255)
            legs = np.zeros_like(cloth)
            legs[80:, 39:91] = legs[80:, 112:164] = (244, 208, 213, 255)
            hidden = (legs[:,:,3]>0) & (cloth[:,:,0]==77)
            rear = np.zeros_like(cloth)
            rear[hidden] = cloth[hidden]
            cloth[hidden] = 0
            if flipped:
                rear[hidden] = (220, 220, 41, 255)
            changed = continue_short_lining(dict(bottomwear=cloth,bottomwearBack=rear,legwear=legs))
            self.assertEqual(bool(changed), not flipped)
            self.assertEqual(bool(cloth[175,102,3]), flipped)
            self.assertTrue(cloth[109,102,3])

    def test_both_or_neither(self):
        self.assertCountEqual(hidden_arms(self.parts, self.parts["bottomwear"], self.portrait),
                              ("handwear-r", "handwear-l"))
        self.assertFalse(hidden_arms(self.parts, None, self.portrait))
        self.assertFalse(hidden_arms(self.parts, np.zeros_like(self.ref), self.portrait))

    def test_returning_fingers(self):
        self.ref[73:80, 75:85] = self.parts["handwear-l"][73:80, 75:85]
        self.assertFalse(hidden_arms(self.parts, self.ref, self.portrait))

    def test_protected_contacts(self):
        self.portrait.structure = SimpleNamespace(linked="handwear-r")
        self.assertFalse(hidden_arms(self.parts, self.ref, self.portrait))
        self.portrait.structure = None
        self.portrait.joints["R"] = {"grip": [75, 80]}
        self.assertFalse(hidden_arms(self.parts, self.ref, self.portrait))

    def test_compiled_order_rejects_promoted_sleeve_and_false_grip(self):
        from validate_auto import grips
        stance = {"arms": {"R": {"behind_skirt": True, "contact": None}}}
        names = {"handwear-l": 0, "ClothSleeveR": 1, "bottomwear": 2}
        model = SimpleNamespace(order=[0, 1, 2])
        self.assertEqual(list(grips(model, names, [], stance)), [])
        model.order = [0, 2, 1]
        with self.assertRaisesRegex(ValueError, "ClothSleeveR"):
            list(grips(model, names, [], stance))
        stance["arms"]["R"]["contact"] = [72, 74]
        with self.assertRaisesRegex(ValueError, "rear arm"):
            list(grips(model, names, [], stance))


class CutHem(unittest.TestCase):
    def setUp(self):
        self.stance = SimpleNamespace(hem=171, trouser_legs=False, fitted_end=None)
        self.skirt = np.zeros((220, 240, 4), np.uint8)
        self.skirt[:, :, :3] = 255  # poisoned transparent RGB
        cv2.fillPoly(self.skirt, [np.array([[90, 20], [144, 20], [170, 85],
                                           [170, 163], [100, 170], [35, 163]])],
                     (31, 42, 54, 255))

    def test_mirrored_repair_preserves_pleats_and_alpha(self):
        results = []
        for step, side in ((1, "R"), (-1, "L")):
            ref = self.skirt[:, ::step].copy()
            layer = ref.copy()
            info = restore({"bottomwear": layer}, ref, self.stance)
            self.assertEqual(info["side"], side)
            out = layer[:, ::step]
            np.testing.assert_array_equal(out[:, :130], self.skirt[:, :130])
            np.testing.assert_array_equal(out[:75], self.skirt[:75])
            self.assertGreater(np.count_nonzero(out[:, 175:, 3]), 100)
            self.assertLessEqual(out[out[:, :, 3] > 0, :3].max(), 54)
            self.assertFalse(restore({"bottomwear": layer}, ref, self.stance))
            results.append(out)
        np.testing.assert_array_equal(*results)

    def test_reject_interior_cut_or_intact_drawing(self):
        original = self.skirt.copy()
        full = original.copy()
        cv2.fillPoly(full, [np.array([[155, 65], [200, 161], [160, 162]])], (31, 42, 54, 255))
        for ref in (None, full, original[:, :-5], np.zeros_like(original)):
            self.assertIsNone(restore({"bottomwear": self.skirt}, ref, self.stance))
        np.testing.assert_array_equal(original, self.skirt)

    def test_reject_straight_skirt_and_fitted_garments(self):
        straight = np.zeros_like(self.skirt)
        straight[20:171, 40:160] = (33, 42, 47, 255)
        self.assertIsNone(restore({"bottomwear": straight}, straight.copy(), self.stance))
        for field, value in (("trouser_legs", True), ("fitted_end", 185), ("hem", None)):
            stance = SimpleNamespace(**{**vars(self.stance), field: value})
            self.assertIsNone(restore({"bottomwear": self.skirt}, self.skirt.copy(), stance))
