"""3D portrait projection and runtime diagnostics, without production assets."""
import unittest

import numpy as np

from test_portrait_surface import portrait
from validate_auto import face_parallax


def turned(sign):
    s = portrait(sign*24).surface
    s.yaw = np.radians(28*sign)
    s.pitch = np.radians(-4)
    s.nose_x += sign*.21*s.unit
    s.lip_x += sign*.17*s.unit
    s.eye_half = {sign:.19*s.unit, -sign:.28*s.unit}
    s.fit_mesh()
    return s


class HeadProjection(unittest.TestCase):
    def test_brow_leads_chin_even_on_a_raised_or_turned_source(self):
        for offset in (-26,0,26):
            for pitch in (-12,0,9):
                s=portrait(offset).surface
                s.yaw=np.radians(offset)
                s.pitch=np.radians(pitch)
                s.fit_mesh()
                d=s.unit
                self.assertLess(s.mesh.jaw,s.mesh.forehead)
                self.assertLess(s.mesh.forehead,s.mesh.nose)
                x=np.full(2,s.mesh.cx)
                y=np.array([s.eye_y-.43*d,s.chin_y])
                def relative(a):
                    eye=s.project(np.array(s.eyes),np.full(2,s.eye_y),a,0.)[0].mean()
                    return (s.contour(x,y,a,0.)[0]-eye)/d
                brow,jaw=relative(1.)-relative(-1.)
                self.assertGreater(brow,0.)
                self.assertGreater(brow,jaw)

    def test_finished_jaw_uses_ink_after_upscale_without_moving_lips(self):
        import cv2
        s=turned(1)
        d=s.unit
        # Cropped piece with a deliberately different high-resolution outline.
        rgba=np.zeros((64,100,4),np.uint8)
        origin=np.array([s.mesh.cx-50,s.chin_y-55])
        high=np.zeros((256,400,4),np.uint8)
        cv2.ellipse(high,(220,64),(175,156),0,0,360,(1,2,3,255),-1)
        high[-1,-1]=255
        s.mesh.fit_chin(s,dict(x=origin[0],y=origin[1],rgba=rgba,texels=high,density=4))
        x,y,dx,dy=s.mesh.chin_fit
        self.assertLess(dx,0.)
        self.assertLess(dy,0.)
        self.assertLess(abs(dx),.09*d)
        self.assertLessEqual(abs(dy),.055*d)
        np.testing.assert_allclose(s.contour(x,y,0.,0.),[x+dx,y+dy])
        for a in (-1.,0.,1.):
            self.assertEqual(s.mesh.seat_chin(s,s.lip_x,s.lip_y),(0.,0.))
            self.assertEqual(s.mesh.seat_chin(s,s.mesh.cx,s.eye_y),(0.,0.))
            np.testing.assert_allclose(np.subtract(s.contour(x,y,a,0.),s._rim(x,y,a,0.,
                .48*s.mesh.return_fraction(s,a)*s.mesh.cheek_shift)),[dx,dy],atol=.001)
        # A crop with no chin clears any prior calibration.
        rgba[:]=255
        s.mesh.fit_chin(s,dict(x=origin[0],y=origin[1],rgba=rgba))
        self.assertIsNone(s.mesh.chin_fit)

    def test_bridge_turns_as_a_single_patch_even_near_a_socket(self):
        for sign in (-1,1):
            s=turned(sign)
            xs=s.nose_x+s.unit*np.linspace(-.18,.18,11)
            ys=np.full_like(xs,s.nose_y)
            np.testing.assert_allclose(s.bridge(xs,ys,0.,0.),[xs,ys])
            for a in np.linspace(-1.,1.,9):
                for b in (-1.,0.,1.):
                    x,y=s.bridge(xs,ys,a,b)
                    np.testing.assert_allclose(np.diff(x,2),0.,atol=1.e-8)
                    np.testing.assert_allclose(y,y[0],atol=1.e-8)
                    self.assertTrue(.89-1.e-8<=np.ptp(x)/np.ptp(xs)<=1.10+1.e-8)
                    skin=s.contour(xs[5],ys[5],a,b)
                    self.assertLess(np.linalg.norm([x[5]-skin[0],y[5]-skin[1]]),.06*s.unit)

    def test_return_opens_the_foreshortened_socket_without_reversing_the_other_eye(self):
        for sign in (-1,1):
            s=turned(sign)
            self.assertAlmostEqual(s.mesh.return_fraction(s,sign),0.)
            self.assertAlmostEqual(s.mesh.return_fraction(s,0.),0.)
            self.assertGreater(s.mesh.return_fraction(s,-sign),.98)
            scales=[]
            for cx in s.eyes:
                edge=cx+s.unit*np.array([-.16,.16])
                xx,_=s.project(edge,np.full(2,s.eye_y),-sign,0.)
                scales.append(np.ptp(xx)/np.ptp(edge))
            self.assertGreater(scales[int(sign>0)],1.)
            self.assertGreater(min(scales),.83)
            self.assertLess(max(scales),1.22)

    def test_unreliable_fit_does_not_reuse_last_pose(self):
        s=turned(1)
        s.eye_half[-1]=0.
        s.fit_mesh()
        self.assertIsNone(s.mesh)
        args=(np.array([s.nose_x]),np.array([s.nose_y]),-.8,.5)
        np.testing.assert_allclose(s.bridge(*args),s.project(*args))

    def test_rest_reprojection_preserves_source(self):
        for s in (turned(-1),turned(1)):
            mesh = s.mesh
            np.testing.assert_allclose(mesh.xyz@mesh.rest[:2].T,mesh.uv,atol=1e-10)
            x,y = mesh.uv.transpose(2,0,1)*s.unit
            np.testing.assert_allclose(s.project(x,y,0,0),[x,y])
            self.assertGreater(mesh.nose,mesh.lip)
            self.assertGreater(mesh.lip,mesh.jaw)

    def test_lips_and_nose_return_with_the_eye_chord(self):
        for sign in (-1,1):
            s = turned(sign)
            x = np.array([*s.eyes,s.nose_x,s.lip_x])
            y = np.array([s.eye_y,s.eye_y,s.nose_y,s.lip_y])
            xx,_ = s.project(x,y,-sign,0.)
            residual = (xx[2:]-np.mean(xx[:2]))/s.unit
            self.assertLess(max(abs(residual)),.085)
            self.assertGreater(xx[1]-xx[0],x[1]-x[0])
            limits = s.report()["mesh"]["yaw_limits_deg"]
            self.assertTrue(limits[0]<0<limits[1])
            self.assertLess(max(abs(t) for t in limits),46.)

    def test_all_keys_keep_positive_triangle_areas(self):
        for s in [turned(1),turned(-1)]:
            mesh = s.mesh
            for a in np.linspace(-1.,1.,7):
                for b in np.linspace(-1.,1.,5):
                    offset,delta,_ = mesh.view(s,a,b)
                    self.assertTrue(np.isfinite(offset).all())
                    q = mesh.uv+delta
                    u,v = np.diff(q,axis=1),np.diff(q,axis=0)
                    for x,y in ((u[:-1],v[:,:-1]),(u[1:],v[:,1:])):
                        area = (x[:,:,0]*y[:,:,1]-x[:,:,1]*y[:,:,0])*(mesh.steps/3)**2
                        self.assertGreaterEqual(area.min(),.29999)

    def test_signed_offsets_are_invariant_to_roll_and_size(self):
        p = {"whiteR":[-1,0],"whiteL":[1,0],"nose":[.3,.55],"mouthOpen":[-.2,1.]}
        for scale in (1.,32.):
            def screen(part):
                return np.array([p[part]])@np.array([[.8,.6],[-.6,.8]])*scale+[3,4]
            self.assertEqual(face_parallax(screen,p),dict(nose=.15,mouthOpen=-.1))
        self.assertEqual(face_parallax(screen,{}),{})

    def test_detached_lobe_only_seats_a_small_distance_inwards(self):
        s = portrait().surface
        ear = np.full((20,17,4),255,np.uint8)
        for side in (-1,1):
            def part(distance):
                x = int(s.x+side*distance)-(17 if side<0 else 0)
                return dict(x=x,y=int(s.eye_y),rgba=ear)
            self.assertEqual(s.ear_contact(side,part(49)),0.)
            correction = s.ear_contact(side,part(72))
            self.assertGreater(correction,0.)
            self.assertLessEqual(correction,.12*s.unit)


if __name__=="__main__":
    unittest.main()
