"""Cross-character geometry checks. These tests need no weights or graphics device."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import tempfile
import unittest

import numpy as np

from portrait_body import Stance
from portrait_structure_fit import Structure, Relief, pose_fit
from portrait_surface import _orientation
from portrait_skeleton import arm_skin


class StructureTests(unittest.TestCase):
    def test_reject_stale_registration(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/"portrait").mkdir()
            (root/"portrait/src_img.png").write_bytes(b"different source")
            (root/"landmarks.json").write_text(json.dumps(dict(source_sha256=hashlib.sha256(b"old").hexdigest())))
            with self.assertRaisesRegex(ValueError,"Stale"):
                Structure(root,root/"portrait.psd")

    def test_recover_symmetric_turn_and_pitch_at_two_scales(self):
        prior=np.array([[-1,0,0],[-.76,.54,.31],[0,1,.46],[.76,.54,.31],[1,0,0],
                        [-.51,0,.62],[.51,0,.62],[0,.28,.89],[0,.615,.71]])
        for sign,d in ((-1,58),(1,215)):
            angles=np.array([.32,-.19])*sign
            observed=(prior@_orientation(*angles).T)[:,:2]*[d,d*1.07]+[400.,510.]
            m=np.zeros((28,2))
            m[:5]=observed[:5]
            m[23]=observed[7]
            m[24]=m[26]=observed[8]
            yaw,pitch,error=pose_fit(m,observed[5:7],d)
            np.testing.assert_allclose([yaw,pitch],angles,atol=.03)
            self.assertLess(error,.01)

    def test_depth_registration_and_mask(self):
        p=SimpleNamespace(w=192,h=192,unit=60,registration=None)
        images={"face":np.full((192,192,4),255,np.uint8),"front hair":np.zeros((192,192,4),np.uint8)}
        z=np.tile(np.linspace(0,1,192),(192,1))
        f=Relief(p,images,Path("missing.psd"),z,np.ones_like(z),"face")
        self.assertLess(f(40,90),0.)
        self.assertGreater(f(150,90),0.)
        g=Relief(p,images,Path("missing.psd"),z,np.zeros_like(z),"face")
        self.assertEqual(g(150,90),0.)
        p.registration=np.array([[-1.,0.,191.],[0.,1.,0.]])
        rev=Relief(p,images,Path("missing.psd"),z,np.ones_like(z),"face")
        self.assertLess(rev(150,90),0.)

    def test_cuffs_of_high_boots_are_not_ankle_joints(self):
        data=Structure.__new__(Structure)
        data.lengths=dict(shoulder_width=60,hip_width=42)
        data.points={sgn:dict(shoulder=[120+sgn*30,90],hip=[120+sgn*21,196],
                              knee=[120+sgn*20,290],ankle=[120+sgn*20,384])
                     for sgn in (-1,1)}
        stance=Stance(72,196,352,120,20,True,None,foot_layer="footwear",waist=160,rib_center=120)
        data.shoe_support=np.zeros((420,240),np.uint8)
        data.shoe_support[364:415,92:108]=255
        self.assertEqual(data.stance(stance).ankle,352)
        data.shoe_support[364:415,132:148]=255
        fitted=data.stance(stance)
        self.assertEqual(fitted.ankle,384)
        self.assertEqual(len(fitted.leg_axes),2)

    def test_open_fingers_do_not_pin_the_hem(self):
        data=Structure.__new__(Structure)
        data.k=np.zeros((133,4))
        start,elbow,wrist=np.array([[50.,40.],[46.,76.],[42.,114.]])
        alpha=np.zeros((170,104),np.uint8)
        alpha[110:154,30:56]=255
        data.k[112]=[42,118,.8,0]
        for i in range(4):
            for j in range(4):
                data.k[117+4*i+j]=[39+i*3,136+j*4,.9,0]
        def check(a=alpha,e=elbow):
            return data.open_hand(start,e,wrist,a,24)
        self.assertTrue(check())
        self.assertFalse(check(alpha*0))
        self.assertFalse(check(e=np.array([13.,88.])))
        data.k[[120,124],1]=134
        self.assertFalse(check())

    def test_screen_sides_and_clipped_legs(self):
        data=Structure.__new__(Structure)
        data.k=np.zeros((133,4))
        data.points,data.lengths,data.arms={},{},{}
        # Model labels are reversed in the screen coordinate system.
        data.k[5:13,:3]=[[315,130,.83],[115,130,.85],[336,245,.79],[42,290,.90],
                         [340,390,.7],[101,165,.7],[270,405,.74],[165,400,.73]]
        frame=SimpleNamespace(unit=75,w=420,h=486)
        layers={"handwear-r":np.full((486,420,4),255,np.uint8)}
        gestures={"L":{}}
        data.skeleton(layers,frame,{"handwear-r":True},gestures,True)
        self.assertTrue(data.arms["L"]["touch"])
        self.assertNotIn("L",gestures)
        self.assertEqual(data.arms["L"]["wrist"],[101,165])
        self.assertNotIn("knee",data.points["R"])
        s=data.stance(Stance(120,330,486,210,75,False,None,waist=320,rib_center=200))
        self.assertEqual(s.hip,402.5)
        self.assertFalse(s.planted)

    def test_upper_arm_does_not_fold_on_wide_bend(self):
        arm=dict(shoulder=[1087,845],elbow=[1369,1013],wrist=[1057,1325],
                 tip=1374,raised=False,contact=None)
        y,x=np.mgrid[750.:1401.:16,900.:1501.:16]
        for a in (-1,1):
            for b in (-1,1):
                for r in (-1,1):
                    u,v=arm_skin(x,y,arm,1,226,r,a,b)
                    dy,dx=np.gradient(u)
                    ey,ex=np.gradient(v)
                    self.assertGreater((dx*ey-dy*ex).min(),0.)


if __name__=="__main__":
    unittest.main()
