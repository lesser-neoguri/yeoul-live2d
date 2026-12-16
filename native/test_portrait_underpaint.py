"""Evidence for hidden scalp paint and for separate accessory components."""
import unittest
from types import SimpleNamespace

import numpy as np

from auto_export import discard_invented_trim
from portrait_stack import cover_painted_roots, turn_lining


class RibbonSeat(unittest.TestCase):
    def setUp(self):
        self.p=SimpleNamespace(cx=156,cy=116,unit=52.,chin=160)
        self.ribbon=dict(name="AutoHead01",x=89,y=120,
                         rgba=np.full((78,18,4),255,np.uint8),parent=1)
        def bend(points,values):
            a=values["Swing"]*(1.+values.get("ParamHairPower",0.)/100.)
            return points+np.column_stack((a*(points[:,1]-100.)*.1,np.full(len(points),a))),1.
        self.lock=dict(name="BackHair08", x=75,y=100, parent=12,
                       rgba=np.full((170,26,4),255,np.uint8), tip=[86,265],
                       deform=bend,params=["Swing","ParamHairPower"])

    def test_low_knot_inherits_its_local_support_and_gain(self):
        from portrait_pose import seat_rear_ribbon
        self.assertTrue(seat_rear_ribbon(self.ribbon,[self.lock],self.p))
        self.assertEqual(self.ribbon["parent"],12)
        self.assertEqual(self.ribbon["support"],"BackHair08")
        xy=np.array([self.ribbon["anchor"],[99.,196.]])
        for gain in (0,54,100):
            values=dict(Swing=-.7,ParamHairPower=gain)
            actual,_=self.ribbon["deform"](xy,values)
            expected,_=self.lock["deform"](xy,values)
            np.testing.assert_allclose(actual[0],expected[0])
            self.assertGreater(abs(actual[1,0]-xy[1,0]),abs(actual[0,0]-xy[0,0]))

    def test_center_pin_covered_knot_and_high_twin_tails_stay_on_existing_chain(self):
        from portrait_pose import seat_rear_ribbon
        for accessory in [dict(self.ribbon,x=151),dict(self.ribbon,y=32),dict(self.ribbon,name="Cap")]:
            self.assertFalse(seat_rear_ribbon(accessory,[self.lock],self.p))
        over=dict(self.ribbon,name="FrontHair06")
        self.assertFalse(seat_rear_ribbon(self.ribbon,[self.lock,over],self.p))
        self.p.tails=True
        self.assertFalse(seat_rear_ribbon(self.ribbon,[self.lock],self.p))
        self.assertEqual(self.ribbon["parent"],1)


class Underpainting(unittest.TestCase):
    def setUp(self):
        self.rgba = np.full((106, 125, 4), [178, 183, 202, 255], np.uint8)
        self.jaw = np.full_like(self.rgba, [239, 198, 172, 255])
        self.fill = np.ones(self.rgba.shape[:2], np.float32)
        self.rgb = np.tile(np.array([182, 182, 202], np.float32), (106, 125, 1))

    def test_enclosed_lock_colour_continues_without_painting_open_parting(self):
        self.fill[35:45, 48:55] = 0
        self.fill[39:, 67:71] = 0
        self.rgba[38,50,:3] -= 18
        self.assertEqual(cover_painted_roots(self.rgb, self.fill, self.rgba, self.jaw, 60), 70)
        self.assertEqual(self.fill[38, 50], 1)
        self.assertTrue(np.all(self.rgb[38,50] < self.rgb[38,49]))
        self.assertFalse(self.fill[39:,67:71].any())

    def test_closed_skin_patch_and_sky_get_no_hair(self):
        self.fill[10:20, 20:25] = self.fill[21:28, 63:69] = 0
        self.rgba[10:20, 20:25] = self.jaw[10:20, 20:25]
        self.rgba[21:28, 63:69, 3] = 0
        self.assertEqual(cover_painted_roots(self.rgb, self.fill, self.rgba, self.jaw, 60), 0)
        self.assertFalse(self.fill[10:20,20:25].any())
        self.assertFalse(self.fill[21:28,63:69].any())

    def test_turn_underlay_extends_behind_ears_but_stays_off_background(self):
        p = SimpleNamespace(w=125,h=106,cx=53,cy=39,unit=36)
        back = self.rgba.copy()
        back[23:70, 32:82] = 0
        self.jaw[:, :32, 3] = self.jaw[:, 82:, 3] = 0
        self.rgba[25:30, 21:35, 3] = 0
        layers = {"face":self.jaw, "front hair":np.zeros_like(back), "back hair":back}
        part = turn_lining(layers, p, self.rgba, 8)
        data = np.zeros_like(back)
        h, w = part["rgba"].shape[:2]
        y, x = part["y"], part["x"]
        data[y:y+h,x:x+w] = part["rgba"]
        self.assertEqual(part["parent"], 8)
        self.assertGreater(data[39,37,3], 200)
        self.assertFalse(data[25:30,21:35,3].any())
        self.assertLess(data[39,37,0], data[39,37,2])
        self.assertIsNone(turn_lining(layers, p, None, 8))
        layers["back hair"][:] = 0
        self.assertIsNone(turn_lining(layers, p, self.rgba, 8))

    def test_hallucinated_lace_and_true_ribbon_can_share_a_layer(self):
        piece = np.zeros_like(self.rgba)
        piece[25:53, 83:111, :3] = np.random.default_rng(6).integers(
            24, 148, size=(28, 28, 1), dtype=np.uint8)
        piece[25:53, 83:111, 3] = 255
        piece[19:42, 16:40] = [45, 52, 68, 255]
        source = self.rgba.copy()
        source[19:42,16:40] = piece[19:42,16:40]
        layers = {"headwear":piece, "face":self.jaw,
                  "front hair":self.rgba, "back hair":self.rgba}
        self.assertEqual(discard_invented_trim(layers,source), 1)
        self.assertFalse(layers["headwear"][25:53,83:111].any())
        np.testing.assert_array_equal(layers["headwear"][19:42,16:40],piece[19:42,16:40])
        # The same patch genuinely painted over the eye must survive.
        layers["headwear"] = piece
        source[25:53,83:111] = piece[25:53,83:111]
        self.assertEqual(discard_invented_trim(layers,source), 0)

    def test_registered_strokes_survive_colour_shift(self):
        source = self.rgba.copy()
        piece = np.zeros_like(source)
        patch = np.random.default_rng(7).integers(90, 185, size=(42, 24, 1), dtype=np.uint8)
        source[15:57, 57:81, :3] = patch
        piece[15:57, 57:81, :3] = patch-60
        piece[15:57, 57:81, 3] = 255
        layers = {"headwear":piece, "face":self.jaw, "front hair":source,
                  "back hair":self.rgba}
        self.assertEqual(discard_invented_trim(layers,source), 0)
