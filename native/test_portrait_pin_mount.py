"""Regression tests for local rigid mounts on deforming hair."""
import unittest
import numpy as np

from portrait_pin_mount import mounts, counterpose
from validate_hair import pin_aspect


class PinShape(unittest.TestCase):
    def test_rejects_a_diagonal_hair_reflection(self):
        pin=np.full((20,20,4),255,np.uint8)
        streak=pin.copy()
        yy,xx=np.indices(streak.shape[:2])
        streak[abs(xx-yy)>2]=0
        def part(name,rgba):
            return dict(name=name,anchor=[74,80],parent=12,x=64,y=70,
                        support="FrontHair08",rgba=rgba)
        fitted=mounts([part("AutoHead01",pin),part("AutoHead02",streak)],(256,256),64,25)
        self.assertEqual(list(fitted),["AutoHead01"])
        self.assertEqual(fitted["AutoHead01"]["index"],25)

    def test_projection_keeps_pivot_and_axes(self):
        y,x=np.mgrid[-3:4,-3:4]
        center=np.array([32.,46.])
        pts=center+np.column_stack((x.ravel(),y.ravel()))
        def transform(q):
            return q@np.array([[.6,.08],[.03,1.14]])+[17.,1.]
        corrected=counterpose(pts,center,transform)
        np.testing.assert_allclose(corrected[24],center,atol=.0001)
        ratio=pin_aspect({"p":pts},{"p":transform(corrected)},["p"])
        self.assertLess(ratio["p"],1.14)
        np.testing.assert_array_equal(counterpose(pts,center,lambda q:q*[1,0]),pts)
        np.testing.assert_array_equal(counterpose(pts,center,lambda q:q*[1,-1]),pts)
