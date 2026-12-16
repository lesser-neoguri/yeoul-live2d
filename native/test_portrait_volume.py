"""Regression tests for tilt, underlap, rest coverage and side exposure."""
from types import SimpleNamespace
import unittest
import numpy as np

from portrait_body import Stance
from portrait_volume import align_seam, split, rest_xyz, project


class Volume(unittest.TestCase):
    def setUp(self):
        self.fit=dict(x=100.,top=20.,bottom=140.,radius=42.,offset=0.,shape=.6,
                      sides={k:dict(relief=.15) for k in "LR"})
        self.rig=SimpleNamespace(chest=self.fit,s=SimpleNamespace(unit=40.),start=5,
                                 grids=[("BodyStance",),("BodySpine",)])
        self.raw=np.zeros((200,200,4),np.uint8)
        self.raw[:,50:151]=[45,65,115,255]
        plate=dict(name="topwear",x=0,y=0,rgba=self.raw.copy(),body_grid="Chest",
                   parent=9,params=[],cell=8)
        self.pieces=[dict(name="handwear-r",limb="L"),plate]

    def test_front_keeps_its_neutral_texture_and_spine_carries_lining(self):
        self.pieces[-1]["rgba"][47:62,143:]=0
        split(self.rig,self.pieces,{},self.raw)
        pad,arm,base,left,right,front=self.pieces
        self.assertEqual((base["parent"],pad["parent"]),(6,6))
        self.assertEqual(front["parent"],9)
        self.assertEqual(pad["rgba"][55,147,3],255)
        self.assertEqual(front["rgba"][55,147,3],0)
        self.assertEqual(base["rgba"][80,100,3],0)
        self.assertTrue(np.array_equal(front["rgba"][80],self.raw[80]))
        xy=np.array([[55.,80.],[100.,80.],[145.,80.]])
        for part in [left,right,front]:
            _,alpha=part["deform"](xy,{"ParamBodyAngleX":0})
            self.assertEqual(alpha,1. if part is front else 0.)
        for yaw,side in [(10.,left),(-10.,right)]:
            a,opa=side["deform"](xy,{"ParamBodyAngleX":yaw})
            b,_=front["deform"](xy,{"ParamBodyAngleX":yaw})
            self.assertEqual(opa,1.)
            self.assertGreater((b[0 if yaw>0 else -1,0]-a[0 if yaw>0 else -1,0])*np.sign(yaw),4.)

    def test_registered_panel_follows_tilt_and_locks_only_the_join(self):
        self.fit["region"]=dict(y=80.,slope=.18,half_height=34.,drift=.06,confidence=.9)
        split(self.rig,self.pieces,{})
        front=self.pieces[-1]
        base=next(p for p in self.pieces if p["name"]=="topwear")
        self.assertEqual(self.fit["surface"]["contour"],"fitted")
        # A tilted, rounded panel leaves the outer lower torso on the spine.
        self.assertEqual(base["rgba"][80,100,3],0)
        self.assertEqual(base["rgba"][111,58,3],255)
        self.assertLess(np.where(base["rgba"][:,78,3]==0)[0][-1],
                        np.where(base["rgba"][:,122,3]==0)[0][-1])
        for p,bias in ((front,18),(base,-10)):
            p["texels"]=np.repeat(np.repeat(p["rgba"],2,0),2,1)
            p["texels"][:,:,:3]=np.clip(p["texels"][:,:,:3].astype(int)+bias,0,255)
        link=(front["texels"][:,:,3]==255)&(base["texels"][:,:,3]==255)
        masks=[p["texels"][:,:,3].copy() for p in (base,front)]
        self.assertGreater(align_seam(self.pieces),0)
        np.testing.assert_array_equal(front["texels"][link],base["texels"][link])
        self.assertEqual(front["texels"][160,200,0],63)
        self.assertEqual(base["texels"][320,200,0],35)
        for p,alpha in zip((base,front),masks):
            np.testing.assert_array_equal(alpha,p["texels"][:,:,3])

    def test_curved_depth_and_fixed_seams(self):
        split(self.rig,self.pieces,{})
        xy=np.array([[52.,80.],[100.,80.],[100.,25.],[100.,136.]])
        xyz=rest_xyz(xy,self.fit)
        self.assertGreater(xyz[1,2],xyz[0,2])
        np.testing.assert_allclose(project(xyz,self.fit,0.),xy)
        for turn in (-1.,1.):
            posed=project(xyz,self.fit,turn)
            np.testing.assert_allclose(posed[2:],xy[2:])
            np.testing.assert_allclose(posed[:,1],xy[:,1])

    def test_uncertain_fit_leaves_garment_alone(self):
        self.pieces[-1]["rgba"][:,80:121]=0
        split(self.rig,self.pieces,{})
        self.assertEqual(len(self.pieces),2)
        self.assertNotIn("surface",self.fit)

    def test_transfer_moves_knees_without_pumping_spine(self):
        s=Stance(140.,340.,660.,360.,38.,True,None,waist=260.,rib_center=382.,
                 knee_center=370.,knee_y=500.,leg_axes=(
                     ((323,340),(293,500),(257,660)),((399,340),(444,500),(502,660))))
        xy=np.array([[382.,170.],[360.,340.],[293.,500.],[257.,660.]])
        rest=np.linalg.norm(xy[0]-xy[1])
        for sign in (1.,-1.):
            dx,dy=s.offset(*xy.T,.28*sign,.46*sign,.64*sign,.5,sway=.72*sign,shift=.76*sign)
            live=xy+np.column_stack((dx,dy))
            self.assertLess(abs(np.linalg.norm(live[0]-live[1])/rest-1),.02)
            self.assertGreater(abs(dx[1]),12.)
            self.assertGreater(abs(dx[2]),7.)
            np.testing.assert_allclose(live[3],xy[3])
