"""Automatic standing and cropped rigs should keep the body connected."""
from types import SimpleNamespace
import unittest

import numpy as np

from portrait_body import NeckFit, Stance, bind, head_support
from portrait_skeleton import Skeleton, arm_fit, arm_skin, chest_fit, chest_skin
import portrait_pose
import sidecars


class BodyMotion(unittest.TestCase):
    def setUp(self):
        self.frame = SimpleNamespace(unit=50.,py=160.,h=1000,px=380.)
        self.layers = {}
        for name, top, end in (("legwear",355,921),("footwear",891,990),("bottomwear",310,525)):
            image = np.zeros((1000,640,4),np.uint8)
            image[top:end,301:460,3] = 255
            self.layers[name] = image
        self.s = Stance.fit(self.frame,self.layers)

    def test_draped_train_reaches_the_boot_but_never_pins_to_it(self):
        from portrait_body import panel_drop
        from dataclasses import replace
        train=self.layers["bottomwear"]
        train[464:929,149:310,3]=255
        train[520:759,522:526,3]=255
        s=panel_drop(Stance.fit(self.frame,self.layers),self.layers)
        self.assertTrue(s.free_panel)
        self.assertTrue(s.planted)
        self.assertGreater(s.hem,880)
        self.assertEqual(s.ankle,self.s.ankle)
        self.assertFalse(panel_drop(replace(self.s,trouser_legs=True),self.layers).free_panel)
        train[464:929,149:310,3]=0
        train[465:924,330:412,3]=255
        self.assertFalse(panel_drop(Stance.fit(self.frame,self.layers),self.layers).free_panel)

    def test_hem_ornament_uses_the_painted_support_without_stealing_a_grip(self):
        item={"anchor":"carried"}
        patch=np.zeros_like(self.layers["bottomwear"])
        patch[509:539,347:361,3]=235
        fabric=dict(name="bottomwear",rgba=self.layers["bottomwear"],x=0,y=0)
        self.assertEqual(portrait_pose.panel_support(item,patch,self.s,[fabric]),"bottomwear")
        self.assertIsNone(portrait_pose.panel_support(dict(item,anchor="handL"),patch,self.s,[fabric]))
        self.assertIsNone(portrait_pose.panel_support(dict(item,grip=True),patch,self.s,[fabric]))
        self.assertIsNone(portrait_pose.panel_support(item,patch,self.s,
                          [fabric,dict(name="handwear-l",rgba=patch,x=0,y=0)]))
        self.assertIsNone(portrait_pose.panel_support(item,np.roll(patch,170,axis=1),self.s,[fabric]))

    def test_collar_fits_the_throat_and_both_shoulders(self):
        frame=SimpleNamespace(unit=100.,cx=192.,cy=160.)
        masks={k:np.zeros((600,400,4),np.uint8) for k in ("neck","face","topwear")}
        masks["face"][50:246,82:304,3]=255
        masks["neck"][155:315,166:218,3]=255
        masks["topwear"][295:,45:340,3]=255
        fit=NeckFit.fit(frame,masks)
        self.assertIsNotNone(fit)
        self.assertGreater(fit.lift,15)
        ys=np.arange(200.,500.)
        for x in [192.,264.]:
            self.assertGreater(np.min(np.diff(ys-fit.raise_collar(x,ys,420.))),.34)
        self.assertEqual(fit.raise_collar(192.,490.,420.),0.)
        masks["topwear"][251:295,45:340,3]=255
        self.assertIsNone(NeckFit.fit(frame,masks))
        masks["topwear"][:400]=0
        self.assertIsNone(NeckFit.fit(frame,masks))

    def test_pitch_cannot_pull_chin_away_from_the_neck(self):
        fit=NeckFit(245,192,((126,298),(260,298)),52,85,22)
        for roll in (0.,.36,-.36):
            c,s=np.cos(roll),np.sin(roll)
            rot=np.array([[c,s,6],[-s,c,9]])
            inverse=np.linalg.inv(np.vstack([rot,[0,0,1]]))[:2]
            surface=SimpleNamespace(contour=lambda x,y,a,b:(x+33*a,y-27*b))
            p=SimpleNamespace(registration=rot,to_canvas=inverse,surface=surface)
            np.testing.assert_allclose(fit.head_correction(p,0,0),[0,0])
            for pitch in [-1,1]:
                motion=np.array([33,-27*pitch])+fit.head_correction(p,1,pitch)
                self.assertLess(abs((inverse[:,:2]@motion)[1]),.075*fit.lower_face)

    def test_supported_yaw_limits_neck_normal_on_both_slopes(self):
        p=SimpleNamespace(registration=None,surface=SimpleNamespace(
            contour=lambda x,y,a,b:(x+38*a,y-16*b)))
        for slope in (-.30,.30):
            fit=NeckFit(245,192,((142,270),(242,270+slope*100)),48,57,0)
            for yaw in (-1.,1.):
                for pitch in (-1.,0.,1.):
                    motion=[38*yaw,-16*pitch]+fit.head_correction(p,yaw,pitch)
                    normal=np.dot(motion,[-slope,1.])/np.hypot(1.,slope)
                    self.assertLess(abs(normal),.075*fit.lower_face)

    def test_sloped_collar_retains_neck_contact_in_canvas_space(self):
        for roll in (-.4,.4):
            c,s=np.cos(roll),np.sin(roll)
            rot=np.array([[c,s,6],[-s,c,9]])
            inv=np.linalg.inv(np.vstack([rot,[0,0,1]]))[:2]
            p=SimpleNamespace(registration=rot,to_canvas=inv,
                body_frame=SimpleNamespace(collar=None,chin=102.,cy=47.,unit=55.),
                surface=SimpleNamespace(contour=lambda x,y,a,b:(x+45*a,y-20*b)))
            np.testing.assert_allclose(head_support(p,1.,1.),[0,0])
            p.skeleton=SimpleNamespace(neck_socket=dict(x=86.,width=35.))
            np.testing.assert_allclose(head_support(p,0.,0.),[0,0])
            for yaw in (-1.,1.):
                motion=inv[:,:2]@([45*yaw,-20]+head_support(p,yaw,1.))
                self.assertLess(abs(motion[1]),.117*55)
                self.assertLess(abs(motion[0]),.86*35)

    def test_restore_crown_only_inside_original_silhouette(self):
        a=np.zeros((180,230),np.uint8)
        a[10:70,48:182]=255
        src=np.zeros((*a.shape,4),np.uint8)
        src[:,:,3]=a
        bare=a.copy()
        bare[10:55,77:103]=0
        src[23:30,81:94,3]=0
        hat=np.zeros_like(a)
        hat[32:42,80:94]=255
        hair=np.zeros_like(src)
        hair[:,:,3]=bare
        frame=SimpleNamespace(unit=100.,cx=115,cy=150,w=230)
        n=portrait_pose.recover_crown({"back hair":hair},src,bare,hat,frame)
        self.assertGreater(n,0)
        self.assertEqual(hair[16,87,3],255)
        self.assertEqual(hair[25,87,3],0)
        self.assertEqual(hair[37,87,3],0)
        self.assertFalse(hair[:8,:,3].any())

    def test_planted_with_knee_follow(self):
        s = self.s
        self.assertTrue(s.planted)
        y = np.array([s.neck,s.hip,(s.hip+s.ankle)/2,s.ankle,900.])
        dx,dy = s.offset(s.center,y,.7,.6,-.4,.8,sway=.4)
        self.assertGreater(dx[0],dx[1])
        self.assertGreater(dx[1],dx[2])
        self.assertGreater(dx[2],0.)
        np.testing.assert_allclose([dx[3:],dy[3:]],0.)
        self.assertGreater(dy[2],0.)

    def test_bow_needs_head_and_body_pitch(self):
        s=self.s
        y=np.array([s.hip,(s.hip+s.ankle)/2,s.ankle])
        def displacement(pitch,rise):
            return s.offset(s.center,y,0.,0.,rise,0.,pitch=pitch,shift=.72)[1]
        np.testing.assert_allclose(displacement(-1,0),displacement(0,0))
        flex=displacement(-1,-.8)-displacement(0,-.8)
        self.assertGreater(flex[1],0.)
        np.testing.assert_allclose(flex[[0,2]],0.)

    def test_shoulder_and_hip_counterrotate(self):
        s = self.s
        x = s.center+np.array([-s.unit,s.unit])
        _, chest = s.offset(x,s.neck,0.,1.,0.,0.)
        _, hip = s.offset(x,s.hip,0.,1.,0.,0.)
        self.assertGreater(chest[1],chest[0])
        self.assertLess(hip[1],hip[0])

    def test_cloth_lag_only_below_waist(self):
        s = self.s
        self.assertIsNotNone(s.hem)
        y = np.array([s.neck,s.hip,s.hem,s.ankle])
        dx,_ = s.offset(s.center,y,0,0,0,0,cloth=1)
        np.testing.assert_allclose(dx[[0,1,3]],0)
        self.assertTrue(0 < dx[2] < s.unit/2)
        shared = list(portrait_pose.BODY)
        pieces = [dict(name=k,params=shared) for k in ("topwear","bottomwear","footwear")]
        chains = []
        bind(s,pieces,{},chains,lambda *args: {})
        self.assertEqual(len(chains),1)
        self.assertEqual([p["name"] for p in pieces if "ParamClothHem" in p["params"]],["bottomwear"])
        for piece in pieces:
            self.assertEqual(piece["params"].count("ParamBodySway"),1)
            self.assertEqual(piece["params"].count("ParamBodyAngleY"),1)
        self.assertEqual(shared,portrait_pose.BODY)

    def test_cropped_body_has_no_planted_ankles_or_hem(self):
        del self.layers["footwear"]
        s = Stance.fit(self.frame,self.layers)
        self.assertFalse(s.planted)
        self.assertIsNone(s.hem)
        self.assertGreater(s.offset(s.center,s.neck,1,0,0,0)[0],0)
        self.assertGreater(s.offset(s.center,self.frame.h,1,0,0,0,shift=.6,sway=.6)[0],.2*s.unit)

    def test_clipped_shirt_moves_with_a_virtual_pelvis(self):
        self.frame.h=340
        shirt=np.zeros((self.frame.h,640,4),np.uint8)
        shirt[186:,299:457,3]=255
        s=Stance.fit(self.frame,{"topwear":shirt})
        self.assertTrue(s.cropped)
        self.assertGreater(s.hip,self.frame.h)
        y=np.array([s.waist,self.frame.h-1])
        dx,dy=s.offset(s.center,y,0,0,.5,0,shift=.6,sway=.6)
        self.assertTrue(np.all(dx>.2*s.unit))
        self.assertTrue(np.all(dy<0))
        shirt[-30:]=0
        self.assertFalse(Stance.fit(self.frame,{"topwear":shirt}).cropped)

    def test_chest_inertia_and_breath_taper_before_the_seams(self):
        shirt=np.zeros_like(self.layers["legwear"])
        self.assertIsNone(chest_fit(None,self.s))
        self.assertIsNone(chest_fit(shirt,self.s))
        shirt[186:204,299:457,3]=255
        self.assertIsNone(chest_fit(shirt,self.s))
        shirt[186:315,299:457,3]=255
        fit=chest_fit(shirt,self.s)
        y=np.linspace(fit["top"],fit["bottom"],3)
        x=np.full(3,fit["x"])
        bx,by=chest_skin(x,y,fit,0,1,0,0)
        np.testing.assert_allclose(bx,x)
        self.assertLess(by[1],y[1])
        np.testing.assert_allclose(by[[0,2]],y[[0,2]])
        lx,ly=chest_skin(x,y,fit,0,0,1,0)
        self.assertGreater(lx[1],x[1])
        np.testing.assert_allclose(lx[[0,2]],x[[0,2]])
        np.testing.assert_allclose(ly,y)
        vx,vy=chest_skin(x,y,fit,0,0,0,1)
        np.testing.assert_allclose(vx,x)
        self.assertLess(vy[1],y[1])
        np.testing.assert_allclose(vy[[0,2]],y[[0,2]])
        sleeve=x+1.25*fit["radius"]
        np.testing.assert_allclose(chest_skin(sleeve,y,fit,1,1,1,1),[sleeve,y])

    def test_ankles_in_a_combined_layer_need_two_complete_silhouettes(self):
        del self.layers["footwear"]
        legs=self.layers["legwear"]
        legs.fill(0)
        for x in (343,425):
            legs[355:856,x-28:x+28,3]=255
            legs[856:904,x-14:x+14,3]=255
            legs[904:954,x-24:x+24,3]=255
        stance=Stance.fit(self.frame,self.layers)
        self.assertEqual(stance.foot_layer,"legwear")
        self.assertTrue(856<=stance.ankle<904)
        legs[904:,400:,3]=0
        self.assertFalse(Stance.fit(self.frame,self.layers).planted)

    def test_hand_and_hem_hold_the_same_point_while_elbow_bends(self):
        plate=np.zeros_like(self.layers["bottomwear"])
        plate[180:447,435:465,3]=255
        arm=arm_fit(plate,self.layers["bottomwear"],self.s,None)
        gx,gy=arm["contact"]
        x=np.array([arm["shoulder"][0],arm["elbow"][0],gx])
        y=np.array([arm["shoulder"][1],arm["elbow"][1],gy])
        px,py=arm_skin(x,y,arm,1,self.s.unit,.8,-.6,.7)
        self.assertGreater(abs(px[1]-x[1]),2)
        np.testing.assert_allclose([px[[0,2]],py[[0,2]]],[x[[0,2]],y[[0,2]]])
        rig=SimpleNamespace(s=self.s,contacts=[arm["contact"]])
        xx,yy=Skeleton.skirt(rig,np.array([gx,gx-100]),np.array([gy,gy]),1.,.5)
        np.testing.assert_allclose([xx[0],yy[0]],[gx,gy])
        self.assertGreater(xx[1],gx-100)

    def test_hanging_arm_remains_attached_and_keeps_its_length(self):
        plate=np.zeros_like(self.layers["bottomwear"])
        plate[176:550,264:295,3]=255
        arm=arm_fit(plate,self.layers["bottomwear"],self.s,None)
        self.assertIsNone(arm["contact"])
        rig=SimpleNamespace(s=self.s,w=640,h=1000)
        pose=(7.,-6.,.7,5.,-.6,.6)
        x,y=np.array([arm["shoulder"],arm["elbow"],arm["wrist"]]).T
        px,py=arm_skin(x,y,arm,-1,self.s.unit,-.6,.72,-.5)
        ax,ay=Skeleton.socket(rig,px,py,arm,-1,*pose)
        center=Skeleton.world(rig,x[0],y[0],*pose)
        np.testing.assert_allclose([ax[0],ay[0]],center,atol=1e-7)
        lengths=rig.w*np.hypot(np.diff(ax),np.diff(ay))
        np.testing.assert_allclose(lengths,np.hypot(np.diff(x),np.diff(y)),rtol=.01)

    def test_unloaded_knee_flexes_on_the_opposite_side(self):
        rig=SimpleNamespace(s=self.s)
        x=self.s.knee_center+np.array([-60.,60.,0.])
        mid=(self.s.hip+self.s.ankle)/2
        y=np.array([mid,mid,self.s.ankle])
        for sign in [-1,1]:
            px,py=Skeleton.knees(rig,x,y,0,0,sign)
            self.assertGreater((py[0]-py[1])*sign,0)
            np.testing.assert_allclose([px[2],py[2]],[x[2],y[2]])

    def test_idle_and_action_clips(self):
        axes = {"ParamBodyAngle"+a for a in "XYZ"}
        params = axes | {"ParamBodySway","ParamBreath","ParamGestureL"}
        idle = sidecars.idle()
        portrait_pose.idle_sway(idle,params)
        self.assertEqual({c["Id"] for c in idle["Curves"]},{"ParamBreath","ParamBodySway"})
        turn = portrait_pose.turn_motion(sidecars.turn(),params)
        gesture = portrait_pose.gesture_motion(params)
        for clip in (idle,turn,gesture):
            if clip is not idle:
                self.assertTrue(axes <= {c["Id"] for c in clip["Curves"]})
            meta = clip["Meta"]
            self.assertEqual(meta["CurveCount"],len(clip["Curves"]))
            points = len(clip["Curves"])
            segments = 0
            for c in clip["Curves"]:
                data = c["Segments"]
                self.assertEqual(data[0],0)
                self.assertEqual(data[-2],meta["Duration"])
                self.assertEqual(data[1],data[-1])
                i = 2
                while i < len(data):
                    count = {0:1,1:3}[data[i]]
                    points += count
                    segments += 1
                    i += 2*count+1
                self.assertEqual(i,len(data))
            self.assertEqual(meta["TotalSegmentCount"],segments)
            self.assertEqual(meta["TotalPointCount"],points)
