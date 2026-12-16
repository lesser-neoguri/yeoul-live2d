"""Projection and matte regressions independent of the source character."""
from pathlib import Path
import unittest

import cv2
import numpy as np

from auto_export import Portrait, portrait_pose, recover_fringe
from portrait_surface import stabilize_contour


def portrait(offset=0, tilt=0):
    def oval(x,y,rx,ry):
        image=np.zeros((320,320,4),np.uint8)
        cv2.ellipse(image,(x,y),(rx,ry),0,0,360,(125,117,141,255),-1)
        return image
    images={"face":oval(160,151,69,77),"eyewhite-r":oval(128+offset,147-tilt,11,6),
            "eyewhite-l":oval(192+offset,147+tilt,11,6),"mouth":oval(160+offset,192,11,3),
            "nose":oval(160+offset,165,2,2),"neck":oval(160,222,19,36),
            "front hair":oval(165,105,72,42),"back hair":oval(157,143,88,101)}
    frame=Portrait(images)
    return portrait_pose.setup(Path("unused.psd"),images,frame,Portrait)


class HeadSurface(unittest.TestCase):
    def test_contour_relaxes_a_fold_without_shifting_the_rest_of_the_face(self):
        x,y=np.meshgrid(np.arange(10.),-np.arange(7.))
        rest=np.dstack((x,y))
        angle=np.radians(21.)
        rotate=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        for axis,sign in ((0,1.),(0,-1.),(1,1.),(1,-1.)):
            folded=rest.copy()
            folded[3,4,axis]+=sign*1.04
            posed=folded@rotate
            fixed=stabilize_contour(posed)
            np.testing.assert_array_equal(fixed[:,7:],posed[:,7:])
            np.testing.assert_array_equal(fixed[:2],posed[:2])
            for t in (0.,.25,.5,.75,1.):
                q=(1.-t)*(rest@rotate)+t*fixed
                dx,dy=np.diff(q,axis=1),np.diff(q,axis=0)
                for u in (dx[:-1],dx[1:]):
                    for v in (dy[:,:-1],dy[:,1:]):
                        self.assertGreater((u[...,1]*v[...,0]-u[...,0]*v[...,1]).min(),.04)

    def test_contour_preserves_unfolded_perspective_exactly(self):
        x,y=np.meshgrid(np.arange(11.),-np.arange(8.))
        grid=np.dstack((x+.03*y*y, y+.05*x))
        np.testing.assert_array_equal(stabilize_contour(grid),grid)

    def test_local_face_domain_keeps_ornaments_and_ignores_unrelated_meshes(self):
        p=portrait()
        from auto_export import face_domain,PARENT
        samples=[dict(parent=PARENT["Face"],x=24,y=83,rgba=np.zeros((79,115,4))),
                 dict(parent=PARENT["Crown"],x=-223,y=908,rgba=np.zeros((1,1,4)))]
        corner,span=face_domain(p,samples)
        self.assertLess(corner[0],24)
        self.assertGreater(corner[0],-40)
        self.assertLess(span[1],p.h)
        for pt in ([24.,83.],[138.,161.], [p.cx+p.unit,p.cy+p.unit]):
            local=(pt-corner)/span
            self.assertTrue(np.all((0<local)&(local<1)))
            np.testing.assert_allclose(corner+span*local,pt)

    def test_depth_between_the_eyes_moves_the_lips_less_than_the_nose(self):
        s=portrait().surface
        x=np.array([s.axis_x]*3+list(s.eyes))
        y=np.array([s.nose_y,s.lip_y,s.chin_y,s.eye_y,s.eye_y])
        np.testing.assert_allclose(s.project(x,y,0.,0.),[x,y],atol=1.e-6)
        for a in (-1,1):
            u,v=s.project(x,y,a,0.)
            base=s._base_projection(x,y,a,0.)
            extra=(u-base[0])*a/s.unit
            self.assertGreater(extra[0],.085)
            self.assertGreater(extra[1],.055)
            self.assertGreater(extra[0],extra[1])
            np.testing.assert_allclose(extra[2],extra[1],atol=1.e-6)
            np.testing.assert_allclose(extra[3:],0.,atol=1.e-6)
            np.testing.assert_allclose(v,base[1],atol=1.e-6)
        s.chin_y=s.eye_y+.33*s.unit
        self.assertEqual(s.relief_gain(),0.)
        np.testing.assert_allclose(s.project(x,y,1.,-1.),s._base_projection(x,y,1.,-1.))

    def test_turn_keeps_the_chin_level_and_iris_round(self):
        for s in (portrait(-9).surface,portrait(10,tilt=7).surface):
            theta=np.linspace(0.,2*np.pi,40,endpoint=False)
            x=s.axis_x+s.unit*np.linspace(-.42,.42,29)
            y=np.full_like(x,s.chin_y)
            for ax in (-1.,1.):
                for ay in (-1.,0.,1.):
                    uu,vv=s.project(x,y,ax,ay)
                    # A tilted plane can rotate but must not form a point
                    # directly below the mouth.
                    q=np.array([uu,vv])
                    self.assertLess(np.max(abs(np.diff(q,n=2,axis=1)))/s.unit,.0003)
                    for center in s.eyes:
                        ix=center+s.unit*.19*np.cos(theta)
                        iy=s.eye_y+s.unit*.19*np.sin(theta)
                        iris=np.array(s.project(ix,iy,ax,ay))
                        ratio=np.linalg.cond(iris-iris.mean(axis=1,keepdims=True))
                        self.assertLess(ratio,1.045)

    def test_relief_stays_invertible_for_steep_turns_and_short_mandibles(self):
        p=portrait(-12,tilt=9)
        s=p.surface
        d=p.unit
        x,y=np.meshgrid(p.cx+d*np.linspace(-1.,1.,75),p.cy+d*np.linspace(-.28,1.33,70))
        for pitch,lip,gap in ((.37,.71,.26),(-.31,.81,.17),(.04,.4,.21)):
            s.pitch=pitch
            s.nose_y=p.cy+.18*d
            s.lip_y=p.cy+lip*d
            s.chin_y=s.lip_y+d*gap
            s.field=lambda x,y:.11
            self.assertGreater(s.relief_gain(),.5)
            for a in (-1.,1.):
                for b in (-1.,0.,1.):
                    u,v=s.project(x,y,a,b)
                    uy,ux=np.gradient(u,y[1,0]-y[0,0],x[0,1]-x[0,0])
                    vy,vx=np.gradient(v,y[1,0]-y[0,0],x[0,1]-x[0,0])
                    self.assertGreater((ux*vy-uy*vx).min(),.255)

    def test_rotation_uses_painted_orientation(self):
        left,right=portrait(-12).surface,portrait(12).surface
        self.assertLess(left.yaw,0)
        self.assertGreater(right.yaw,0)
        for s in (left,right):
            np.testing.assert_allclose(s.rotation(0,0),np.eye(3),atol=1e-10)
            np.testing.assert_allclose(s.rotation(.65,-.48).T@s.rotation(.65,-.48),
                                       np.eye(3),atol=1e-10)
        # Turning back toward the camera reveals more travel than continuing
        # a turn by the same amount on an already foreshortened side.
        self.assertGreater(left.carry(1,0)[0],right.carry(1,0)[0])
        # The rasterised ellipse has subpixel asymmetry. Bound the error
        # in canvas pixels, independently of the fitted eye separation.
        np.testing.assert_allclose(left.carry(1,0)*left.unit,
                                   -right.carry(-1,0)*right.unit,atol=.05)

    def test_level_small_and_large_roll_without_a_dead_zone(self):
        for tilt in (-25,-5,-4,-1,0,1,4,5,25):
            p=portrait(tilt=tilt)
            self.assertAlmostEqual(p.rest_roll,np.degrees(np.arctan2(2*tilt,64)))
            self.assertLess(abs(p.slope),.04)
            xy=np.array([[143.,141.],[160.,188.],[178.,145.]])
            aligned=xy if not tilt else cv2.transform(xy[None],p.registration)[0]
            rel=p.project("Face",*aligned.T,0.,0.)*p.w*[1,-1]
            np.testing.assert_allclose(rel+[p.body_frame.px,p.body_frame.py],xy,atol=1e-6)

    def test_wide_eyes_alone_do_not_trigger_profile_warp(self):
        s=portrait().surface
        s.eyes=[s.x-s.rx+.18*s.unit,s.x+s.rx-.18*s.unit]
        s.yaw=0.
        self.assertEqual([s.profile_blend(i) for i in (-1,1)],[0.,0.])
        s.yaw=np.radians(24.)
        self.assertEqual([s.profile_blend(i) for i in (-1,1)],[0.,1.])

    def test_foreshortened_cheek_rolls_smoothly_below_each_socket(self):
        for side in (-1,1):
            p=portrait(side*22)
            s=p.surface
            self.assertGreater(s.profile_blend(side),.88)
            d=s.unit
            y=p.cy+np.array([0.,.14,.28])*d
            x=s.eyes[int(side>0)]+side*d*np.array([.23,.19,.15])
            for a in (-1.,1.):
                # The contour used to recede by a quarter eye spacing directly
                # below a turned eye and spring back at the corner of the jaw.
                projected=s.contour(x,y,a,0.)[0]
                self.assertLess(np.ptp(projected-x)/d,.092)
                row=np.linspace(s.x-1.2*s.rx,s.x+1.2*s.rx,220)
                for level in (p.cy,p.cy+.16*d,p.cy+.31*d):
                    mapped=s.contour(row,np.full_like(row,level),a,0.)[0]
                    self.assertTrue(np.all(np.diff(mapped)>0))
            np.testing.assert_allclose(s.contour(x,y,0.,0.),[x,y])

    def test_projected_tangent_reveals_the_near_cheek(self):
        p=portrait(-8)
        s=p.surface
        x=s.x+s.rx*np.array([-1.,0.,1.])
        y=np.full_like(x,s.y)
        for a in np.linspace(-1.,1.,17):
            visible=s.contour(x,y,a,0.)[0]
            center=s.project(x[1:2],y[1:2],a,0.)[0]
            # The rim lags the features in both directions, widening the
            # visible cheek. Its width must not pulse as the head turns.
            self.assertLess(abs(np.ptp(visible)-np.ptp(x)),.04*s.unit)
            if a:
                self.assertTrue(np.all((center-x[1]-(visible-x)[[0,2]])*a>0))
            jaw,_=p.jaw(np.column_stack((x,y)),{"ParamAngleX":30*a,"ParamMouthOpenY":0})
            np.testing.assert_allclose(jaw[:,0],x,atol=1e-6)
            actual=p.project("FaceContour",*jaw.T,a,0.)
            np.testing.assert_allclose(actual,p.local(*s.contour(x,y,a,0.)))

    def test_skin_under_features_stays_bound_through_the_turn(self):
        for p in [portrait(10),portrait(-9),portrait(tilt=6)]:
            s=p.surface
            x=np.array([*s.eyes,p.cx,p.mx])
            y=np.array([p.cy,p.cy,p.cy,p.my])
            for a in np.linspace(-1.,1.,9):
                skin=np.asarray(s.contour(x,y,a,0.))
                detail=np.asarray(s.project(x,y,a,0.))
                self.assertLess(np.linalg.norm(detail-skin,axis=0).max(),.035*2*s.rx)
                row=np.linspace(s.x-1.3*s.rx,s.x+1.3*s.rx,200)
                self.assertTrue((np.diff(s.contour(row,p.cy,a,0.)[0])>0).all())

    def test_ear_stays_on_moving_cheek_without_stretching_the_lobe(self):
        for offset in (-8,0,7):
            s = portrait(offset).surface
            rows,left,right = s.cheeks
            y = np.linspace(s.eye_y-6.,s.eye_y+30.,12)
            for side,rim in [(-1,left),(1,right)]:
                edge = np.interp(y,rows,rim)
                ear = np.full_like(y,edge[0]+side*4.)
                for a in (-1.,-.5,0.,.5,1.):
                    cheek=s.contour(edge,y,a,0.)[0]
                    moved=s.contour(ear+s.ear_slide(side,.4*s.unit,a),y,a,0.)[0]
                    # The painted margin at the attachment may close on
                    # yaw but cannot grow into an additional crack.
                    gap=side*((moved-ear)-(cheek-edge))
                    self.assertLess(gap[-3],.2)
                    self.assertLess(np.ptp(moved),.075*s.unit)
                    if a==0:
                        np.testing.assert_allclose(moved,ear,atol=1.e-6)

    def test_temple_recut_refreshes_inset_without_moving_eyes(self):
        s=portrait().surface
        center=(s.x,s.y,*s.eyes)
        skin=np.zeros((320,320),np.uint8)
        cv2.ellipse(skin,(160,151),(69,77),0,0,360,1,-1)
        skin[:,:114]=0
        s.bind_contour(skin)
        self.assertEqual(center,(s.x,s.y,*s.eyes))
        self.assertEqual(s.cheeks[1][s.cheeks[0]==147].item(),114)
        x,y=(np.array([114,147])-s._skin_origin).astype(int)
        self.assertAlmostEqual(float(s._inset[y,x]),1.,places=3)

    def test_straight_cheek_cannot_buckle_on_diagonal_keys(self):
        for offset in (-16,0,16):
            p=portrait(offset)
            s=p.surface
            skin=np.zeros((320,320),np.uint8)
            skin[76:229,91:230]=1
            s.bind_contour(skin)
            ys=p.cy+p.unit*np.linspace(-.2,.7,25)
            for edge in (91.,229.):
                xs=np.full_like(ys,edge)
                for x in np.linspace(-1.,1.,7):
                    for y in (-1.,0.,1.):
                        line=np.array(s.contour(xs,ys,x,y)).T
                        segments=line[6:]-line[:-6]
                        theta=np.unwrap(np.arctan2(segments[:,1],segments[:,0]))
                        self.assertLess(np.max(abs(theta[6:]-theta[:-6])),np.radians(12.))

    def test_oblique_crown_follows_skull_as_covered_side_opens(self):
        for side in (-1,1):
            p=portrait(side*32)
            s=p.surface
            d=s.unit
            x=s.x+side*.6*d
            y=s.eye_y-1.1*d
            for turn in (-1.,1.):
                tx,ty=s.carry(turn,.5)*d
                projected=s.contour(x,y,turn,.5)
                self.assertLess(abs(projected[0]-x-tx),.07*d)
                self.assertLess(abs(projected[1]-y-ty),.04*d)
            # Compare the visible eye-side margin as the face returns.
            edge=s.x+side*s.rx
            eye=s.eyes[int(side>0)]
            x1,_=s.contour(edge,s.eye_y,-side,0.)
            x2,_=s.project(eye,s.eye_y,-side,0.)
            self.assertGreater(side*(x1-x2),side*(edge-eye)+.1*d)

    def test_pastel_matte_is_not_repainted_as_dots(self):
        face=np.full((80,80,4),[245,222,217,255],np.uint8)
        hair=np.zeros_like(face)
        hair[:35]=[238,213,217,255]
        hair[35:39,::2]=[88,79,79,3]
        hair[35:39,1::2]=[88,79,79,125]
        ref=face.copy()
        ref[:37]=hair[0,0]
        untouched=hair.copy()
        recover_fringe({"face":face,"front hair":hair},ref)
        np.testing.assert_array_equal(hair,untouched)

    def test_high_contrast_does_not_promote_alpha_dust(self):
        face=np.full((80,80,4),[252,218,216,255],np.uint8)
        hair=np.zeros_like(face)
        hair[:35]=[30,40,45,255]
        hair[35:40,::2]=[210,190,170,1]
        ref=face.copy()
        ref[:38]=hair[0,0]
        recover_fringe({"face":face,"front hair":hair},ref)
        self.assertEqual(int(hair[35:,:,3].max()),1)

    def test_recover_fringe_respects_an_overlaid_brow(self):
        face=np.full((80,80,4),[255,227,210,255],np.uint8)
        hair=np.zeros_like(face)
        hair[:38]=[240,130,150,255]
        hair[38:41]=[95,70,84,124]
        brow=np.zeros_like(face)
        brow[39,25:38]=[52,23,51,255]
        ref=face.copy()
        ref[:41]=hair[0,0]
        ref[39,25:38]=brow[39,25:38]
        recover_fringe({"face":face,"front hair":hair,"eyebrow-r":brow},ref)
        self.assertGreater(hair[39,16,0],210)
        np.testing.assert_array_equal(hair[39,27],[95,70,84,124])
        self.assertFalse(hair[41:,:,3].any())


class EarRootTests(unittest.TestCase):
    def test_only_enclosed_inner_lobe_with_empty_core_is_repaired(self):
        from portrait_surface import close_ear_root
        source=np.zeros((60,40,4),np.uint8)
        source[1:-1,1:-1]=[226,174,157,255]
        source[39:45,26:34]=[10,65,90,0]
        source[39:45,7:11]=0  # Outer rim
        source[49:52,34:]=0  # Open notch
        source[12:17,24:30]=0
        source[34:37,24:30]=[200,100,85,67]
        for side in (-1,1):
            rgba=source[:,::-side].copy()
            self.assertEqual(close_ear_root(rgba,side),48)
            expected=source.copy()
            expected[39:45,26:34]=[226,174,157,255]
            np.testing.assert_array_equal(rgba,expected[:,::-side])
            self.assertEqual(close_ear_root(rgba,side),0)

    def test_keeps_large_openings_and_diagonal_channels(self):
        from portrait_surface import close_ear_root
        image=np.full((64,40,4),255,np.uint8)
        image[39:57,20:37]=0
        image[60:63,31:35]=0
        image[63,35]=0
        self.assertEqual(close_ear_root(image,-1),0)


if __name__ == "__main__":
    unittest.main()
