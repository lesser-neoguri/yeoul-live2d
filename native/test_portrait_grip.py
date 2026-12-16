"""Arm projection and hand-carried rigid props."""
from types import SimpleNamespace
import unittest
import cv2
import numpy as np

from portrait_grip import transport,influence
from portrait_pose import attach_grip,arm_motion
from portrait_skeleton import arm_skin


class GrippingArm(unittest.TestCase):
    def setUp(self):
        self.s=np.array([115.,45.])
        self.e=np.array([72.,196.])
        self.w=np.array([130.,218.])
        self.grip=np.array([185.,190.])
        self.target=dict(shoulder=self.s,elbow=self.e,wrist=self.w,grip=self.grip)
        hand=np.zeros((300,300,4),np.uint8)
        cv2.ellipse(hand,(154,214),(51,32),0,0,360,(245,220,211,255),-1)
        self.layer={"handwear-r":hand}
        self.item=dict(grip=dict(side="L",contact=self.grip,**self.target))
        self.structure=SimpleNamespace(linked=None,joined_hands=False,
            arms={"L":dict(measured=True,**self.target)})

    def test_observed_contact_required(self):
        joints={}
        def check():
            return attach_grip(self.item,self.structure,self.layer,joints,65.,1.,np.zeros(2))
        self.assertEqual(check(),("handL","Prop"))
        self.structure.joined_hands=True
        self.assertIsNone(check())
        self.structure.joined_hands=False
        self.item["grip"]["wrist"]=self.w+[50.,0.]
        self.assertIsNone(check())
        self.item["grip"]["wrist"]=self.w
        self.layer["handwear-r"][:]=0
        self.assertIsNone(check())

    def test_finger_contact_stays_rigid_for_both_directions(self):
        for mirror in (1,-1):
            arm={k:v*[mirror,1] for k,v in self.target.items()}
            points=np.array([arm["shoulder"],arm["grip"],arm["grip"]+[50.,-150.]])
            for t in (-1.,.2,1.):
                def move(held):
                    return np.column_stack(arm_skin(*points.T,arm,-1,65.,t,-t,-t,carried=held))
                limb,prop=move(False),move(True)
                np.testing.assert_allclose(limb[0],points[0])
                np.testing.assert_allclose(limb[1],prop[1])
                self.assertGreater(np.linalg.norm(prop[1]-points[1]),.5)
                self.assertAlmostEqual(np.linalg.norm(prop[1]-prop[2]),np.linalg.norm(points[1]-points[2]))

    def test_gesture_and_secondary_motion_share_grip(self):
        joints={}
        attach_grip(self.item,self.structure,self.layer,joints,65.,1.,np.zeros(2))
        p=SimpleNamespace(joints=joints,unit=65.)
        xy=np.array([self.s,self.w,self.grip])
        def pose(carried):
            return arm_motion(p,"L",lambda x,v:x,carried)(xy,{"ParamGestureL":1.})
        np.testing.assert_allclose(pose(False)[0],self.s)
        np.testing.assert_allclose(pose(False)[1:],pose(True)[1:])
        self.assertGreater(np.linalg.norm(pose(False)[2]-self.grip),5.)

    def test_no_field_fold_and_reject_collinear_overlap(self):
        y,x=np.meshgrid(np.linspace(0,300,60),np.linspace(0,300,60),indexing="ij")
        for t in (-1,1):
            u,v=transport(x,y,self.target,.18*t,-.09*t,-3.*t)
            uy,ux=np.gradient(u)
            vy,vx=np.gradient(v)
            self.assertGreater(np.min(ux*vy-uy*vx),12.)
        self.assertEqual(influence(*self.grip,self.w,self.e,self.w),0.)


if __name__=="__main__":
    unittest.main()
