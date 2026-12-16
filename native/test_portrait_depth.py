"""Exercise the automatic hair profile without studio jobs or a GPU."""
import unittest

import cv2
import numpy as np

from auto_export import Portrait, FRONT, REAR, grid


def portrait(front_crown=False, tails=0, scale=1):
    def layer(x, y, w, h):
        rgba = np.zeros((320, 320, 4), np.uint8)
        cv2.ellipse(rgba, (x, y), (w, h), 0, 0, 360, (90, 90, 90, 255), -1)
        return rgba

    upper, lower = layer(160, 130, 87, 112), layer(160, 99, 70, 47)
    # An isolated wisp above the parting must not set the height of the skull.
    upper[:20, 160, 3] = 255
    front, back = (upper, lower) if front_crown else (lower, upper)
    for x in [265, 55][:tails]:
        back = np.maximum(back, layer(x, 151, 41, 120))
    layers = {"front hair":front, "back hair":back, "face":layer(160, 144, 64, 77),
              "eyewhite-r":layer(128, 150, 10, 6), "eyewhite-l":layer(192, 150, 10, 6),
              "mouth":layer(160, 194, 10, 2)}
    return Portrait({k:a.repeat(scale, 0).repeat(scale, 1) for k,a in layers.items()})


class HairProjection(unittest.TestCase):
    def test_fit_uses_both_layers_and_canvas_scale(self):
        for scale in (1, 2):
            for front in (False, True):
                p = portrait(front_crown=front, scale=scale)
                self.assertIsNone(p.tails)
                self.assertAlmostEqual(p.scalp.top / scale, 18, delta=3)
                self.assertAlmostEqual(p.scalp.x / scale, 160, delta=1)
                self.assertGreater(p.scalp.rx, p.unit)

    def test_ties_require_a_pair(self):
        self.assertIsNone(portrait(tails=1).tails)
        p = portrait(tails=2)
        self.assertIsNotNone(p.tails)
        self.assertIs(p.scalp, p.tails)
        self.assertEqual(len(p.scalp.knots), 2)

    def test_parting_follows_skull_but_nape_has_depth(self):
        for front in (False, True):
            p = portrait(front_crown=front)
            x = np.array([p.cx, p.cx])
            y = np.array([p.cy-p.dome_height*p.unit, p.cy])
            rest = p.local(x, y)
            for kind in FRONT+REAR:
                np.testing.assert_allclose(p.project(kind, x, y, 0, 0), rest, atol=1e-7)
            for a in (-1, 1):
                fringe = p.project("Crown", x, y, a, .6)
                back = p.project("BackVolume", x, y, a, .6)
                np.testing.assert_allclose(fringe[0], back[0], atol=1e-7)
                # At eye height the rear follows the head, with less travel.
                travel = a*(back[1,0]-rest[1,0])*p.w
                self.assertGreater(travel, 0)
                self.assertLess(travel, p.unit*p.head_carry(1, 0)[0])
                self.assertGreater(a*(fringe[1,0]-back[1,0])*p.w, p.unit*.15)

    def test_diagonal_turns_keep_grid_orientation(self):
        def area(z):
            u = z[:-1,1:] - z[:-1,:-1]
            v = z[1:,:-1] - z[:-1,:-1]
            return u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
        for p in (portrait(), portrait(front_crown=True), portrait(tails=1)):
            x,y = grid(0,0,p.w,p.h,36,36)
            rest = area(p.local(x,y).reshape(37,37,2))
            for kind in FRONT+REAR:
                for a,b in ((-1,1), (1,1), (-1,-1), (1,-1)):
                    z = p.project(kind,x,y,a,b).reshape(37,37,2)
                    for side in (z,z[::-1,::-1]):
                        self.assertTrue(np.all(area(side)*rest > 0), (kind,a,b))


if __name__ == "__main__":
    unittest.main()
