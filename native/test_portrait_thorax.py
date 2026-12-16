"""Clothed torso registration and off-target motion regression tests."""
from types import SimpleNamespace
import unittest

import numpy as np

from auto_export import reconcile_overlap
from portrait_chest import transfer
from portrait_garment import calibrate, side_skin
from portrait_skeleton import chest_fit
from portrait_thorax import field
from portrait_volume import split, rest_xyz, project


class Torso(unittest.TestCase):
    def setUp(self):
        self.plate=np.zeros((300,280,4),np.uint8)
        self.plate[28:228,71:210]=[110,100,90,255]
        self.s=SimpleNamespace(unit=36.,shoulder_span=120.,neck=28.,waist=129.,
                               center=140.,hip=252.,collar=None)
        self.y,self.x=np.indices(self.plate.shape[:2])
        self.st=SimpleNamespace(points={"L":{"shoulder":[80.,52.]},
                                        "R":{"shoulder":[200.,52.]}},pelvis_used=True,
                                conf=np.ones_like(self.y,float),depth=self.depth(120.))

    def depth(self,y):
        return .25+.51*np.exp(-((self.y-y)/22.)**2)

    def fitted(self,**parts):
        fit=chest_fit(self.plate,self.s)
        ok=calibrate(fit,dict(topwear=self.plate,**parts),self.s,self.st)
        return fit if ok else None

    def test_moves_with_depth_peak_even_with_stale_waist(self):
        lower=self.fitted()
        self.st.depth=self.depth(93.)
        upper=self.fitted()
        self.assertAlmostEqual(lower["region"]["y"],120.,delta=3.)
        self.assertAlmostEqual(upper["region"]["y"],93.,delta=3.)
        self.assertGreater(lower["region"]["confidence"],.9)
        self.assertGreater(lower["bottom"],self.s.waist)
        self.assertLess(field(140,120,upper)[1],.4)

    def test_tilt_and_off_axis_coat(self):
        self.st.points["L"]["shoulder"][1]-=12.
        self.st.points["R"]["shoulder"][1]+=12.
        self.st.depth=self.depth(112.+.2*(self.x-140))
        self.plate[:,71:111,:3]=235
        fit=self.fitted()
        self.assertGreater(fit["x"],151)
        self.assertGreater(fit["region"]["slope"],.14)
        self.assertEqual(field(97.,112.,fit)[1],0.)

    def test_foreground_arm_does_not_supply_a_crest(self):
        arm=np.zeros_like(self.plate)
        arm[78:105,:,3]=255
        self.st.depth[78:105]=.99
        fit=self.fitted(handwear=arm)
        self.assertGreater(fit["region"]["y"],111.)
        arm[:,:,3]=255
        self.assertIsNone(self.fitted(handwear=arm))

    def test_missing_depth_damps_instead_of_chasing_hoodie_ramp(self):
        self.st.depth=self.y/300.
        fit=self.fitted()
        self.assertEqual(fit["region"]["confidence"],0.)
        self.st.depth=self.depth(92.)
        self.st.conf[:]=0
        self.assertEqual(self.fitted()["region"]["confidence"],0.)
        self.st.points={}
        self.assertEqual(self.fitted()["region"]["confidence"],0.)

    def test_flat_cloth_under_a_crossing_arm_keeps_two_independent_sides(self):
        self.st.depth=.30+self.y*.0007
        fit=self.fitted()
        fit["sides"]["L"]["compliance"]=.13
        fit["sides"]["R"]["compliance"]=.43
        x=fit["x"]+fit["radius"]*np.array([-.45,.45,-1.2,1.2])
        y=fit["region"]["y"]+fit["region"]["slope"]*(x-fit["x"])
        for i, side in enumerate("LR"):
            moved=np.column_stack(side_skin(x,y,fit,side,1.,0.))
            distance=np.linalg.norm(moved-np.column_stack((x,y)),axis=1)/fit["scale"]
            self.assertGreater(distance[i],.011)
            self.assertLess(distance[i],.016)
            np.testing.assert_allclose(np.delete(distance,i),0.,atol=1.e-6)

    def test_flat_fitted_shirt_preserves_button_seam_without_locking_coat(self):
        convex=self.fitted()
        self.assertGreater(convex["relief_gain"],.95)
        self.st.depth=.30+self.y*.0007
        self.plate[36:177,136:143]=[226,220,202,255]
        flat=self.fitted()
        self.assertEqual(flat["measured_sides"],["L","R"])
        self.assertLessEqual(flat["relief_gain"],.25)
        y=flat["region"]["y"]
        moved,_=side_skin(np.array([115.]),np.array([y]),flat,"L",1.,0.)
        self.assertGreater(moved[0]-115.,0.)
        self.assertLess(moved[0]-115.,1.)
        self.st.conf[:]=0.
        missing=self.fitted()
        self.assertFalse(missing["measured_sides"])
        self.assertEqual(missing["relief_gain"],1.)

    def test_volume_and_springs_share_support_and_reconstruct_at_rest(self):
        self.plate[28:228,55:225]=[110,100,90,255]
        fit=self.fitted()
        rig=SimpleNamespace(chest=fit,s=self.s,start=1,grids=[("BodySpine",)])
        parts=[dict(name="topwear",rgba=self.plate.copy(),x=0,y=0,cell=5,
                    body_grid="Chest",params=[],parent=4)]
        split(rig,parts,{})
        base=next(p["rgba"] for p in parts if p["name"]=="topwear")
        front=parts[-1]["rgba"]
        np.testing.assert_array_equal(np.maximum(base[:,:,3],front[:,:,3]),self.plate[:,:,3])
        self.assertTrue(base[120,60,3])
        self.assertFalse(base[120,140,3])
        xy=np.array([[60.,120.],[140.,63.],[140.,185.],[112.,120.]])
        moved=project(rest_xyz(xy,fit),fit,1.)
        np.testing.assert_allclose(moved[:3],xy[:3])
        self.assertGreater(moved[-1,0],xy[-1,0]+1.)
        live=np.column_stack(side_skin(*xy.T,fit,"L",0.,1.))
        np.testing.assert_allclose(live[:3],xy[:3])
        travel=np.linalg.norm(live-xy,axis=1)
        self.assertTrue(transfer(xy,travel,fit)["contained"])
        travel[1]=travel[-1]
        self.assertFalse(transfer(xy,travel,fit)["contained"])

    def test_spring_interpolation_reserves_a_cell_inside_the_fitted_patch(self):
        from portrait_thorax import field
        fit=self.fitted()
        region=fit["region"]
        height=region["half_height"]
        x=np.full(3,fit["x"]-.31*fit["radius"])
        y=region["y"]+region["slope"]*(x-fit["x"])+np.array([0.,-.89,1.09])*height
        old=field(x,y,fit)[1]
        fit["spring_step"]=[.2*fit["radius"],.24*height]
        new=field(x,y,fit,spring=True)[1]
        self.assertGreater(old[1],0.)
        self.assertEqual(new[1],0.)
        self.assertEqual(new[2],0.)
        self.assertEqual(new[0],old[0])
        # Static curvature and yaw still wrap around the original profile.
        np.testing.assert_array_equal(field(x,y,fit)[1],old)

    def test_source_visible_waistband_with_long_overlapping_coat(self):
        coat=self.plate.copy()
        pants=np.zeros_like(coat)
        pants[117:,85:199]=[80,100,155,255]
        pants[117:130,85:199,:3]=15
        source=coat.copy()
        source[117:130,85:199]=pants[117:130,85:199]
        reconcile_overlap({"topwear":coat,"bottomwear":pants},source)
        self.assertFalse(coat[122,126,3])
        self.assertTrue(coat[142,126,3])
        self.assertTrue(coat[122,78,3])
