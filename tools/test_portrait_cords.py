"""Only recover cables supported by two terminals and visible line work."""
import unittest
import numpy as np
from portrait_cords import separate

def sample(mode="both", invert=False):
    src=np.full((326,236,4),255,np.uint8)
    src[:,:,:3]=232
    clip=np.zeros_like(src)
    clip[69:97,90:102]=(158,163,177,255)
    src[clip[:,:,3]>0]=clip[clip[:,:,3]>0]
    if mode!="empty":
        for row in range(0 if mode!="missing" else 97,324):
            x=96+int(5*np.sin((row-69)/29))
            if row>=181 and row<232:
                src[row,62:173,:3]=(241,190,156)
                continue
            if row in range(69,97):continue
            src[row,x-3:x+4,:3]=88
            if mode!="fold":
                src[row,x-2:x+3,:3]=248
    if invert:
        src[:,:,:3]=255-src[:,:,:3]
    return src,clip


class InlineCord(unittest.TestCase):
    def test_forearm_occlusion_reconstructs_stroke_behind_hand(self):
        for dark in (False, True):
            src,clip=sample(invert=dark)
            original=src.copy()
            wire,shirt,metrics=separate(src,src,clip,92,(98,201))
            self.assertEqual(len(metrics["lengths"]),3)
            self.assertGreater(metrics["hidden"],200)
            self.assertTrue(np.all(wire[181:232,:,3].max(axis=1)>160))
            # Hidden paint is inferred from the cable on each side. Skin
            # cannot be inpainted, lifted or darkened in the process.
            np.testing.assert_array_equal(src,original)
            np.testing.assert_array_equal(shirt[181:232],src[181:232])
            np.testing.assert_array_equal(wire[clip[:,:,3]>0],clip[clip[:,:,3]>0])
            self.assertLess(np.ptp(wire[202,:,:3],axis=1).max(),4)
            self.assertLess(np.ptp(shirt[131,82:107,0]),10)
            np.testing.assert_array_equal(shirt[:,:50],src[:,:50])

    def test_no_bridge_without_visible_arm(self):
        src,clip=sample()
        for wrist in (None,(225,291)):
            wire,shirt,metrics=separate(src,src,clip,92,wrist)
            self.assertEqual(metrics["hidden"],0)
            self.assertFalse(wire[195:,:,3].any())
            np.testing.assert_array_equal(shirt[205:],src[205:])

    def test_single_stroke_and_missing_terminal_do_not_consume_garment(self):
        for mode in ("missing","empty","fold"):
            src,clip=sample(mode)
            self.assertIsNone(separate(src,src,clip,92,(98,201)))

    def test_already_cut_lead_needs_paired_stroke_and_inline_control(self):
        from portrait_cords import cut_lead
        src=np.full((252,100,4),255,np.uint8)
        src[:,43:50,:3]=89
        src[:,44:49,:3]=230
        separated=np.zeros_like(src)
        separated[:,43:50]=src[:,43:50]
        self.assertIsNone(cut_lead(src,separated,115.))
        separated[71:99,40:53]=src[71:99,40:53]
        self.assertIsNotNone(cut_lead(src,separated,115.))
        src[:50,:,:3]=255
        self.assertIsNone(cut_lead(src,separated,115.))

    def test_sensitive_to_connector_size(self):
        src,clip=sample()
        clip[20:80,40:122,3]=255
        self.assertIsNone(separate(src,src,clip,92))
