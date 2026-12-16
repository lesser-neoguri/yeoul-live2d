"""The upper throat may slide behind a cheek but must not pull the collar."""
from itertools import product
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

import portrait_nape as nape


def fixture():
    frame=SimpleNamespace(cx=80.,cy=60.,px=80.,py=104.,chin=113.,unit=50.)
    face=np.zeros((160,160,4),np.uint8)
    cv2.ellipse(face,(80,66),(43,47),0,0,360,(222,189,171,255),-1)
    def surface(kind,x,y,a,b):
        return np.column_stack(((x-80.+a*16)/160.,(104.-y+b*5)/160.))
    pose=SimpleNamespace(w=160,registration=None,body_frame=frame,
                         jaw=lambda xy,v:(xy,1.),project=surface)
    throat=dict(name="neck",body_grid="BodySpine",params=[],x=64,y=91,
                rgba=np.full((40,32,4),214,np.uint8),deform=lambda a,b:(a,1.),cell=8)
    return pose,throat,dict(name="jaw",rgba=face,x=0,y=0)


class NeckTest(unittest.TestCase):
    def test_27_rotations_cover_the_cut_without_moving_clothing(self):
        pose,neck,jaw=fixture()
        details=nape.attach(pose,[neck,jaw])
        self.assertGreater(details["samples"],20)
        loop=nape.jaw_outline(pose,jaw)
        cap=nape.anchors(neck,details,loop)
        anchor=np.array([[72.,123.],[88.,123.]])
        y=np.arange(88.,129.)
        center=np.column_stack((y*0+80.,y))
        for angles in product((-30,0,30),repeat=3):
            v=dict(zip(neck["params"],angles))
            move=lambda pts:neck["deform"](pts,v)[0]
            contour=nape.face_points(pose,loop,*angles)
            current=move(cap)
            self.assertGreaterEqual(nape.under_jaw(contour,current[None]).min(),0.,angles)
            np.testing.assert_array_equal(move(anchor),anchor)
            self.assertAlmostEqual(np.ptp(current[:,0]),np.ptp(cap[:,0]))
            self.assertGreater(np.diff(move(center)[:,1]).min(),.90)
            if not any(angles):
                np.testing.assert_array_equal(current,cap)

    def test_rest_projection_handles_a_rotated_registration(self):
        pose,neck,jaw=fixture()
        pose.registration=cv2.getRotationMatrix2D((80.,65.),-27,1.)
        pose.to_canvas=cv2.invertAffineTransform(pose.registration)
        def registered(_,x,y,a,b):
            xy=np.column_stack((x,y))@pose.to_canvas[:,:2].T+pose.to_canvas[:,2]
            return (xy-[80,104])/[160,-160]
        pose.project=registered
        pts=np.array([[72.,91.],[87.,99.],[80.,102.]])
        np.testing.assert_allclose(nape.face_points(pose,pts,0,0,0),pts,atol=1.e-6)

    def test_incomplete_or_unreliable_plates_are_ignored(self):
        pose,neck,jaw=fixture()
        self.assertIsNone(nape.attach(pose,[neck]))
        neck["rgba"][:,:,3]=0
        self.assertIsNone(nape.attach(pose,[neck,jaw]))
        self.assertEqual(neck["params"],[])
        pose,neck,jaw=fixture()
        jaw["rgba"][:,:,3]=0
        self.assertIsNone(nape.attach(pose,[neck,jaw]))
        neck["params"]=["AlreadyBound"]
        self.assertIsNone(nape.attach(pose,[neck,jaw]))
