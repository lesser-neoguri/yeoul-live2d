"""Regression checks for occlusion ordering and solid-edge restoration."""
from types import SimpleNamespace
import unittest

import numpy as np

from portrait_contact import put_in_hand, solid_rim


class SupportedProp(unittest.TestCase):
    def setUp(self):
        self.frame = SimpleNamespace(unit=45, face_box=(25, 5, 85, 70))
        self.p = SimpleNamespace(joints={"R": {"wrist": (155, 115)}}, body_frame=self.frame)
        self.plate = dict(name="objects", x=100, y=50, rgba=np.zeros((55, 105, 4), np.uint8),
                          limb="R", params=("ParamShowProp",))
        self.hair = dict(name="Hair")
        self.pieces = [self.plate, self.hair]

    def test_supported_prop_occludes_ribbon(self):
        self.assertTrue(put_in_hand(self.pieces, self.p))
        self.assertIs(self.pieces[-1], self.plate)
        self.assertIs(self.pieces[0], self.hair)

    def test_does_not_move_handheld_mic_or_unrelated_object_ahead(self):
        for edit in [dict(rgba=np.zeros((95, 26, 4))), dict(limb="L"), dict(params=()),
                     dict(y=110), dict(x=54), dict(x=75, y=9)]:
            with self.subTest(keys=list(edit)):
                obj = dict(self.plate, **edit)
                pieces = [obj, self.hair]
                self.assertFalse(put_in_hand(pieces, self.p))
                self.assertIs(pieces[0], obj)

    def test_disjoint_stencil_and_small_parts_untouched(self):
        a = np.zeros((160, 160, 4), np.uint8)
        a[40:47, 37:57] = [22, 47, 85, 255]
        old = a.copy()
        self.assertEqual(solid_rim(a, 80, prop=True), 0)
        np.testing.assert_array_equal(a, old)
        a[80:150, 40:146] = [202, 183, 175, 255]
        solid_rim(a, 80)
        np.testing.assert_array_equal(a[:60], old[:60])

    def test_removed_island_and_filled_notch_have_no_paper_matte(self):
        a = np.zeros((130, 156, 4), np.uint8)
        a[34:111, 18:137] = [148, 77, 30, 255]
        a[31, 41] = [255, 255, 255, 100]
        a[35, 70] = [255, 255, 255, 0]
        self.assertGreater(solid_rim(a, 80, prop=True), 0)
        self.assertLess(a[31, 41, 3], 8)
        self.assertGreater(a[35, 70, 3], 170)
        np.testing.assert_array_equal(a[35, 70, :3], [148, 77, 30])
        np.testing.assert_array_equal(a[85, 71], [148, 77, 30, 255])

    def test_narrow_fingertips_remain_apart(self):
        a = np.zeros((122, 124, 4), np.uint8)
        a[52:106, 20:96] = [223, 188, 150, 255]
        a[15:52, 38:41] = a[15:52, 45:48] = [223, 188, 150, 255]
        solid_rim(a, 115)
        self.assertEqual(a[22, 39, 3], 255)
        self.assertEqual(a[22, 46, 3], 255)
        self.assertEqual(a[22, 42, 3], 0)


if __name__ == "__main__":
    unittest.main()
