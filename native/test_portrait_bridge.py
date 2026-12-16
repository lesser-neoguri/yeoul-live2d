"""Behaviour of the hidden hair continuation, including mirrored inputs."""
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

import portrait_bridge as bridge


class HiddenHair(unittest.TestCase):
    def setUp(self):
        self.frame=SimpleNamespace(cx=76.,cy=43.,unit=40.)
        self.hair=np.zeros((152,153,4),np.uint8)
        self.hand=np.zeros_like(self.hair)
        self.art={"handwear-r":self.hand,"back hair":self.hair}
        self.hair[:,76:108]=[156,127,164,255]
        self.hair[60:90,108:134]=[151,135,165,255]
        self.hair[90:,108:126]=[172,145,184,255]
        self.hand[60:89,104:143]=[220,168,150,255]

    def test_repair_stays_under_arm_and_follows_tangents(self):
        before=self.hair.copy()
        hand=self.hand.copy()
        report=bridge.restore(self.art,self.frame)
        self.assertEqual([r['side'] for r in report],["R"])
        self.assertGreater(report[0]['pixels'],100)
        edges=bridge._edge(self.hair[:,:,3]>109)[59:91]
        self.assertTrue(np.all((np.diff(edges)>=0)&(np.diff(edges)<=2)),edges)
        self.assertTrue(145<self.hair[72,110,0]<175)
        guarded=cv2.dilate(hand[:,:,3],np.ones((3,3),np.uint8))==0
        np.testing.assert_array_equal(self.hair[guarded],before[guarded])
        np.testing.assert_array_equal(self.hand,hand)

    def test_mirror_uses_anatomical_attachment_on_either_side(self):
        mirrored={k:v[:,::-1].copy() for k,v in self.art.items()}
        a=bridge.restore(self.art,self.frame)
        b=bridge.restore(mirrored,self.frame)
        self.assertEqual("L",b[0]["side"])
        self.assertEqual(a[0]["pixels"],b[0]["pixels"])
        np.testing.assert_array_equal(self.hair,mirrored['back hair'][:,::-1])

    def test_natural_edge_on_uncovered_lock_is_preserved(self):
        self.hand.fill(0)
        self.assertFalse(bridge.restore(self.art,self.frame))
        self.hand[:50]=255
        self.assertFalse(bridge.restore(self.art,self.frame))

    def test_separate_curl_is_not_erased(self):
        self.hair[60:90,107:110]=0
        self.assertFalse(bridge.restore(self.art,self.frame))

    def test_do_not_borrow_colour_from_different_material(self):
        self.hair[90:,88:126,:3]=[18,88,248]
        self.assertFalse(bridge.restore(self.art,self.frame))

    def test_no_fabrication_after_last_visible_strand(self):
        self.hair[90:]=0
        self.assertFalse(bridge.restore(self.art,self.frame))
