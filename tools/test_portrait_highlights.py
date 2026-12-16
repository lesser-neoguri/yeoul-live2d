"""Outpaint highlights must be distinguishable from cutouts on white."""
import runpy
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

prepare = runpy.run_path(str(Path(__file__).with_name("prepare-portrait.py")))


class HighlightTests(unittest.TestCase):
    def setUp(self):
        rgb = np.full((122, 134, 3), 255, np.uint8)
        rgb[20:96, 18:117] = [143, 103, 144]
        # Same geometry and uncertain borders; only the first is a garment highlight.
        rgb[35:80, 32:48] = [247, 249, 247]
        rgb[35:80, 62:78] = 255
        rgb[35:80, 92:108] = [247, 249, 247]
        prior = np.zeros(rgb.shape[:2], np.float32)
        prior[20:96, 18:117] = 1.
        for x in (32, 62):
            prior[35:80, x:x+16] = .91
        prior[35:80, 92:108] = .18
        self.rgb, self.prior = rgb, prior

    def test_enclosed_paint_requires_both_semantics_and_contrast(self):
        for k in range(4):
            rgb, prior = (np.rot90(a, k) for a in (self.rgb, self.prior))
            a, _ = prepare["flat_matte"](rgb, prior)
            a = np.rot90(a, -k)
            self.assertEqual(a[54, 39], 1.)
            self.assertEqual(a[54, 65], 0.)
            self.assertEqual(a[54, 98], 0.)
            self.assertEqual(a[2, 2], 0.)

    def test_ink_next_to_white_fabric_is_not_an_alpha_valley(self):
        rgb, prior = self.rgb, self.prior
        rgb[30:82, 115] = [245, 246, 244]
        rgb[30:82, 116] = [179, 178, 180]
        prior[30:82, 115] = .79
        prior[30:82, 116] = .56
        a, _ = prepare["flat_matte"](rgb, prior)
        self.assertGreater(a[51, 115], .91)
        self.assertEqual(a[51, 117], 0.)
        # A narrow slit between two locks really does reveal the backdrop.
        rgb[30:82, 115] = 255
        prior[30:82, 115] = .23
        a, _ = prepare["flat_matte"](rgb, prior)
        self.assertEqual(a[51, 115], 0.)

    def test_consensus_repairs_painted_gaps_only(self):
        recover = prepare["recover_painted_interiors"]
        rgb, prior = self.rgb.copy(), self.prior.copy()
        prior[20:96,18:117] = 1.
        rgb[35:80,32:48] = [226, 245, 253]
        rgb[35:80,92:108] = [226, 245, 253]
        base = prior.copy()
        for x in (32, 62, 92):
            base[35:80,x:x+16] = .09
        # A genuine white window may have a strong ink border and both
        # networks can still be uncertain about its interior.
        rgb[35:80,62:65] = [75, 81, 97]
        prior[35:80,92:108] = .21
        # The same missed colour on an outward-facing contour must not grow.
        base[33:56,18:26] = .08
        flat = np.ones_like(prior), np.array([255]*3, np.int16)
        for k in range(4):
            args = [np.rot90(a, k) for a in (rgb, base, prior)]
            fixed = np.rot90(recover(*args, (np.rot90(flat[0], k), flat[1])), -k)
            self.assertEqual(fixed[54, 39], 1.)
            self.assertAlmostEqual(fixed[54, 67], .09)
            self.assertAlmostEqual(fixed[54, 95], .09)
            self.assertAlmostEqual(fixed[46, 22], .08)
            self.assertAlmostEqual(base[54, 39], .09)
        self.assertIs(recover(rgb, base, prior, None), base)
        self.assertIs(recover(rgb, base, None, flat), base)

    def test_consensus_respects_colour_mask_and_existing_coverage(self):
        recover = prepare["recover_painted_interiors"]
        rgb, prior = self.rgb.copy(), self.prior.copy()
        rgb[35:80,32:48] = [60, 110, 98]
        prior[35:80,32:48] = 1.
        base = prior.copy()
        base[35:80,32:48] = .16
        blocked = prior.copy()
        blocked[35:80,32:48] = 0.
        fixed = recover(rgb, base, prior, (blocked, np.full(3,255,np.int16)))
        np.testing.assert_array_equal(fixed, base)
        solid = recover(rgb, base, prior, (prior, np.full(3,255,np.int16)))
        self.assertTrue(np.all(solid >= base))
        self.assertEqual(solid[54,39], 1.)

    def test_alpha_supplied_by_artist_is_byte_preserved(self):
        data = np.dstack((self.rgb, (self.prior * 255).astype(np.uint8)))
        result, method = prepare["prepare"](Image.fromarray(data), "auto")
        self.assertEqual(method, "preserved")
        np.testing.assert_array_equal(np.asarray(result), data)
