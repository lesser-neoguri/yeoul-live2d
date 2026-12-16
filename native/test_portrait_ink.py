"""Per-cut regressions for high-resolution strokes."""
import unittest

import cv2
import numpy as np

from portrait_ink import bridge_strand, lash_crease, mend_locks, support_fine_ink


class FineHairTest(unittest.TestCase):
    def test_wisp_can_recover_pigment_only_from_its_own_translucent_stroke(self):
        tex=np.zeros((90,130,4),np.uint8)
        tex[18:45,78:110]=(90,72,93,255)
        tex[31:33,18:70]=(181,161,174,145)
        tex[31:33,70:78]=(170,141,165,92)
        source=tex.copy()
        source[31:33,18:38]=(111,91,104,136)
        source[31:33,38:48]=(10,141,162,130)
        source[31:33,48:60]=(100,81,94,255)
        self.assertGreater(support_fine_ink(tex,100,source),0)
        np.testing.assert_array_equal(tex[31,29,:3],[111,91,104])
        for x in (40,51):
            np.testing.assert_array_equal(tex[31,x,:3],[181,161,174])

    def test_attached_wisp_only_preserves_rgba_boundaries(self):
        tex=np.zeros((90,130,4),np.uint8)
        tex[18:45,78:110]=(90,72,93,255)
        tex[31:33,18:70]=(130,81,94,145)
        tex[60:62,18:70]=(130,81,94,145)
        self.assertEqual(support_fine_ink(tex,100),0)
        tex[31:33,70:78]=(130,81,94,92)
        old=tex.copy()
        self.assertGreater(support_fine_ink(tex,100),0)
        self.assertGreater(tex[31,73,3],135)
        np.testing.assert_array_equal(tex[:,:,:3],old[:,:,:3])
        np.testing.assert_array_equal(tex[:,:,3]>0,old[:,:,3]>0)
        np.testing.assert_array_equal(tex[60:],old[60:])


def tuft(a=232):
    art=np.zeros((84,118,4),np.uint8)
    pen=(21,34,55,a)
    for x,y in [(4,44),(72,111)]:
        cv2.line(art,(x,41),(y,41),pen,3)
    cv2.circle(art,(57,41),2,pen,-1)
    return art


def eye():
    art=np.zeros((75,164,4),np.uint8)
    x=np.arange(6,158)
    y=29+np.rint(.0029*(x-81)**2).astype(int)
    for dy in range(9):
        art[y+dy,x]=[46,12,32,255]
    for left in (32,48,65,82,99,114):
        xx=x[left:left+7]
        art[y[left:left+7]-8,xx]=[56,32,40,158]
        art[y[left:left+7]-9,xx]=[56,32,40,104]
    return art


class EyeInk(unittest.TestCase):
    def test_bridge_follows_the_lash_without_replacing_the_lash_itself(self):
        a=eye()
        painted=a[:,:,3]==255
        original=a.copy()
        self.assertGreater(lash_crease(a),2)
        self.assertGreater(a[19:23,81,3].max(),60)
        np.testing.assert_array_equal(a[painted],original[painted])
        self.assertFalse(np.any(a[60:]))
        self.assertFalse(np.any(a[:10]))
        self.assertEqual(lash_crease(a),0)

    def test_continuous_crease_or_single_spark_is_untouched(self):
        for alpha in (0,170):
            a=eye()
            a[a[:,:,3]!=255]=0
            cv2.line(a,(28,19),(106,19),(56,22,35,alpha),1)
            a[13,57]=[230,240,249,162]
            original=a.copy()
            self.assertEqual(lash_crease(a),0)
            np.testing.assert_array_equal(a,original)


class HairInk(unittest.TestCase):
    def test_interrupted_hair_in_either_direction(self):
        for a in (tuft(),tuft().transpose(1,0,2).copy()):
            cropped=np.flatnonzero(a[:,:,3].any(0))
            upright=len(cropped)<6
            self.assertGreaterEqual(bridge_strand(a,205),1)
            cut=a[:,41] if upright else a[41]
            self.assertGreater(cut[35:78,3].min(),180)
            self.assertLess(cut[35:78,:3].max(),65)
            self.assertEqual(bridge_strand(a,205),0)

    def test_avoid_thick_walls_and_disagreeing_colours(self):
        for case in range(4):
            a=tuft()
            if case==0:
                a[27:55,:45]=[51,18,47,255]
                a[27:55,72:]=[51,18,47,255]
            if case==1:a[:,70:,:3]=235
            if case==2:a[:,70:,3]=0
            if case==3:a[35:45,51:64,3]=0
            original=a.copy()
            self.assertEqual(bridge_strand(a,205),0)
            np.testing.assert_array_equal(a,original)

    def test_only_change_the_independent_strand_texture(self):
        low=cv2.resize(tuft(),(59,42))
        original=low.copy()
        pieces=[dict(name=name,density=2,rgba=low,texels=tuft())
                for name in ("FrontHair09","BackHair02","FrontHairBase","jaw","AutoHead02")]
        changes=mend_locks(pieces,102.5)
        self.assertEqual(set(changes),{"FrontHair09","BackHair02"})
        np.testing.assert_array_equal(low,original)
        for part in pieces[2:]:
            np.testing.assert_array_equal(part["texels"],tuft())
