"""Regression checks for the shared hair deformer and recovered shirt plates."""
from types import SimpleNamespace
import unittest

import numpy as np

import hair_dynamics as hd
from portrait_clothing import complete_collar


class HairMotion(unittest.TestCase):
    def test_turns_in_long_free_locks_are_measured_in_head_space(self):
        # The same bend and bob drawn at different scales.
        for unit in (26., 101.):
            curve = unit*np.array([[0.,-.5], [0.,0.], [.32,.23], [.22,.41],
                                   [-.14,.49], [0.,.71], [.25,.67]])+10.
            curl = dict(guide=curve.tolist())
            plain = dict(guide=[[float(v), float(2*v)] for v in np.linspace(0,2*unit,7)])
            self.assertEqual(hd.curl_weight([plain,plain],unit,10.,3.),0.)
            self.assertEqual(hd.curl_weight([curl,curl],unit,10.,1.36),0.)
            self.assertEqual(hd.curl_weight([curl,curl],unit,10.+2*unit,3.),0.)
            self.assertEqual(hd.curl_weight([dict(curl,fixed=True)],unit,10.,3.),0.)
            self.assertLess(hd.curl_weight([curl,plain],unit,10.,3.),.7)
            self.assertGreater(hd.curl_weight([curl,curl],unit,10.,3.),.95)

    def test_curl_guard_distributes_bend_but_preserves_travel_and_root(self):
        p = SimpleNamespace(unit=1., cx=0., cy=0., w=1., h=1., slope=0.,
                            hair_spans={False:2.55},fall_centers={False:[.6,.7]})
        x = np.array([.75,.76,.77,.77])
        y = np.array([-.45,.0,2.04,2.14])
        raw = hd.grid(p,x,y,False,.16,.10,.36,76)
        p.curl_weight = 1.
        revised = hd.grid(p,x,y,False,.16,.10,.36,76)
        locked = hd.grid(p,x,y,False,.16,.10,.36,0)
        np.testing.assert_allclose(locked, np.column_stack([x,y]))
        np.testing.assert_allclose(revised[0],raw[0])
        np.testing.assert_allclose(hd.lock_bearing(p,x[:2],y[:2]),x[:2])
        self.assertGreater(abs(revised[-1,0]-x[-1]),.80*abs(raw[-1,0]-x[-1]))
        self.assertLess(abs(np.diff(revised[-2:,0])[0]),.40*abs(np.diff(raw[-2:,0])[0]))
        self.assertLess(abs(hd.lock_bearing(p,.76,1.72)-hd.lock_bearing(p,.58,1.72)),.03)
        p.curl_weight = 0.
        np.testing.assert_allclose(hd.grid(p,x,y,False,.16,.10,.36,76),raw)

    def test_curved_locks_preserve_winding_during_reversals(self):
        from itertools import product
        for length in (2.45,3.2,5.4,7.5):
            x,y=np.meshgrid(np.linspace(-2.2,2.2,61),np.linspace(-.42,length*1.15,79))
            for slope in (-.25,.25):
                p=SimpleNamespace(unit=1.,cx=0.,cy=0.,w=1.,h=1.,slope=slope,curl_weight=1.,
                                  hair_spans={False:length},fall_centers={False:[.31,1.52]})
                for pose in product((-1.,0.,1.),repeat=3):
                    q=hd.grid(p,x.ravel(),y.ravel(),False,*pose,100.).reshape(*x.shape,2)
                    u,v=np.diff(q,axis=1),np.diff(q,axis=0)
                    for a,c in ((u[:-1],v[:,:-1]),(u[1:],v[:,1:])):
                        det=a[:,:,0]*c[:,:,1]-a[:,:,1]*c[:,:,0]
                        self.assertGreater(det.min(),0.,(length,slope,pose))

    def test_power_changes_length_response_without_unpinning_tilted_roots(self):
        p = SimpleNamespace(unit=50., cx=120., cy=110., w=300., h=300., slope=.35,
                            hair_spans={False: 2., True: 3.25},
                            fall_centers={False: [1.,1.], True: [1.,1.]})
        x = np.array([110., 160., 115., 130., 130.])
        y = np.array([40., 95., 125., 190., 250.]) + p.slope*(x-p.cx)
        rest = np.column_stack((x/p.w, y/p.h))
        for rear in (True, False):
            def displacement(power, direction=1):
                return hd.grid(p, x, y, rear, .25*direction, .12*direction, .08*direction, power)-rest
            np.testing.assert_allclose(displacement(0), 0., atol=1.e-10)
            np.testing.assert_allclose(hd.grid(p, x, y, rear, 0, 0, 0, 100), rest)
            strong = displacement(hd.DEFAULT)
            extreme = displacement(100)
            np.testing.assert_allclose(extreme[:2], 0., atol=1.e-10)
            self.assertTrue(np.all(np.diff(strong[1:, 0]) > 0))
            self.assertTrue(np.all(extreme[2:, 0] > strong[2:, 0]))
            np.testing.assert_allclose(extreme[:, 0], -displacement(100, -1)[:, 0])

    def test_distal_keyframes_preserve_midrange_motion_at_runtime(self):
        # Reproduce the runtime's linear interpolation. A grid can move
        # enough in Python but lose that movement if only +/-1 are sampled.
        self.assertEqual(len(hd.tip_keys(.88)),3)
        keys=hd.tip_keys(6.)
        np.testing.assert_allclose(keys,-np.array(keys[::-1]))
        self.assertTrue(np.all(np.diff(keys)>0))
        p=SimpleNamespace(unit=1.,cx=0.,cy=0.,w=1.,h=1.,slope=0.,
                          hair_spans={True:6.},fall_centers={True:[1.,1.]})
        def projected(v,power):
            points=hd.grid(p,np.zeros(2),np.array([-.3,5.2]),True,0.,0.,v,power)
            self.assertLess(abs(points[0,0]),1e-6)
            return points[1,0]
        old=.35*projected(1.,60.)
        travel=[np.interp(.35,keys,[projected(v,t) for v in keys]) for t in [0.,60.,100.]]
        self.assertEqual(travel[0],0.)
        self.assertGreater(travel[1],1.32*old)
        self.assertGreater(travel[2],1.16*travel[1])

    def test_release_depends_on_depth_and_uncovered_length(self):
        def response(band,offset,span=6.,child=None):
            chain=hd.chain(True,span)
            lock=dict(band=band,offset=offset,branch_of=child,root=[0,0],
                      tip=[0,80*span],exposure=.03)
            gain=hd.free_end(chain,lock,span)
            links=chain["Vertices"][1:]
            np.testing.assert_allclose([v["Position"]["Y"] for v in links],
                                       np.cumsum([v["Radius"] for v in links]))
            return gain,links[-1]["Delay"],links[-1]["Radius"]
        inner=response("Nape",-.11)
        outer=response("RearOuter",.09)
        self.assertGreater(inner[0],0.)
        self.assertGreater(outer[0],inner[0])
        self.assertLess(outer[1],inner[1])
        self.assertGreater(outer[2],inner[2])
        self.assertEqual(response("RearOuter",.09,child="parent")[0],0.)
        self.assertEqual(response("RearOuter",.09,span=1.3)[0],0.)

    def test_rear_layers_share_socket_and_fan_below_shoulder(self):
        p=SimpleNamespace(unit=1.,cx=0.,cy=0.,w=1.,h=1.,slope=0.,
                          hair_spans={True:6.},fall_centers={True:[1.,1.]})
        def bend(kind,power):
            return hd.grid(p,np.full(4,-.86),np.array([-.4,.1,1.,5.6]),
                           True,.33,.36,-.76,power,kind=kind)
        np.testing.assert_allclose(bend("Nape",0),bend("RearSide",0))
        delta=bend("Nape",100)-bend("RearSide",100)
        np.testing.assert_allclose(delta[:3],0.)
        self.assertGreater(abs(delta[-1,0]),.12)
        self.assertLess(abs(delta[-1,0]),.71)

    def test_power_presets_and_delay_chain(self):
        self.assertEqual(list(hd.PRESETS.values()), [0, hd.DEFAULT, 100])
        for rear in (False, True):
            chain = hd.chain(rear, 3.)
            self.assertEqual(sum(i['Weight'] for i in chain['Input']), 100)
            self.assertEqual([(o['VertexIndex'], o['Destination']['Id']) for o in chain['Output']],
                             list(enumerate(hd.CHANNELS[rear], 1)))
        self.assertFalse(set(hd.CHANNELS[True]) & set(hd.CHANNELS[False]))

    def test_length_tracks_painted_ends_and_ignores_stray_pixels(self):
        p = SimpleNamespace(unit=30., cx=40., cy=50., slope=0.)
        img = {k: np.zeros((240, 80, 4), np.uint8) for k in ("front hair", "back hair")}
        img["front hair"][10:90, 15:65, 3] = 255
        img["front hair"][228, 21, 3] = 255
        img["back hair"][10:197, 10:70, 3] = 255
        spans = hd.lengths(p, img)
        self.assertLess(spans[False], 1.7)
        self.assertGreater(spans[True], 5.)
        self.assertGreater(hd.chain(True, spans[True])["Vertices"][2]["Radius"],
                           hd.chain(False, spans[False])["Vertices"][2]["Radius"])

    def test_extreme_reversal_preserves_long_hair_parting(self):
        p = SimpleNamespace(unit=1., cx=0., cy=0., w=1., h=1., slope=0.,
                            hair_spans={True:7.5}, fall_centers={True:[1.,1.]})
        x, y = np.meshgrid(np.linspace(-.7, .7, 11), np.linspace(5., 7., 13))
        for sign in (-1., 1.):
            q = hd.grid(p, x.ravel(), y.ravel(), True, sign, -sign, sign, 100)
            grid = q.reshape(*x.shape, 2)
            right = np.diff(grid, axis=1)[:-1]
            down = np.diff(grid, axis=0)[:,:-1]
            area = right[:,:,0]*down[:,:,1]-right[:,:,1]*down[:,:,0]
            self.assertGreater(area.min(), 0.)

    def test_short_and_long_bends_preserve_both_triangle_orientations(self):
        from itertools import product
        for span in (.88,1.95,3.1,5.5,7.5):
            p=SimpleNamespace(unit=1.,cx=0.,cy=0.,w=1.,h=1.,slope=0.,
                              hair_spans={True:span},fall_centers={True:[1.,1.]})
            x,y=np.meshgrid(np.linspace(-2.,2.,51),np.linspace(-.35,span+.18,71))
            for pose in product((-1.,0.,1.),(-1.,0.,1.),hd.tip_keys(span)):
                q=hd.grid(p,x.ravel(),y.ravel(),True,*pose,100).reshape(*x.shape,2)
                u,v=np.diff(q,axis=1),np.diff(q,axis=0)
                for a,b in ((u[:-1],v[:,:-1]),(u[1:],v[:,1:])):
                    area=a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0]
                    self.assertGreater(area.min(),0.,(span,pose))

    def test_free_length_changes_travel_and_reversal_time(self):
        from validate_hair import Pendulum,envelope
        for rear in (False,True):
            results=[]
            keys=hd.CHANNELS[rear]
            limits={"Param"+k:(-v,0.,v) for k,v in
                    dict(AngleX=30,AngleZ=30,BodyShift=1,BodyAngleX=10,BodySway=1).items()}
            limits.update({k:(-1.,0.,1.) for k in keys})
            for span in (.88,2.5,6.5):
                p=SimpleNamespace(unit=100.,cx=0.,cy=0.,slope=0.,w=100.,h=100.,
                                  hair_spans={rear:span},fall_centers={rear:[1.,1.]})
                x=np.full(3,80.)
                y=p.unit*(span*np.array([.26,.53,.94])-.29)
                chain=Pendulum(hd.chain(rear,span),limits)
                curves=[]
                for tick in range(80):
                    frame={"ParamAngleX":envelope(tick,[(0,0),(18,24),(79,24)])}
                    chain.step(frame)
                    angles=[frame[k] for k in keys]
                    curves.append(hd.grid(p,x,y,rear,*angles,60)[:,0]*p.w-x)
                curve=np.array(curves)
                travel=-curve.min(axis=0)
                timing=curve.argmin(axis=0)
                self.assertTrue(np.all(np.diff(travel)>0))
                self.assertTrue(np.all(np.diff(timing)>0))
                results.append((travel[-1],timing[-1]))
            self.assertTrue(np.all(np.diff(results,axis=0)>0))

    def test_deep_branches_with_equal_binding_counts_keep_parent_motion(self):
        from calibrate_motion import geometry
        # The parent and child both reached the same binding limit.
        locks = [dict(name="a", params=["a1","a2"]),
                 dict(name="b", branch_of="a", params=["b1","b2","a1","a2"]),
                 dict(name="c", branch_of="b", params=["c1","c2","b1","b2"])]
        def sample(frame):
            xy = np.zeros((3, 3, 2))
            xy[:,:,1] = np.arange(3)*50.
            for i,key in enumerate("abc"):
                xy[i,:,0] = frame.get(key+"1",0.)*np.linspace(0,1,3)
                if i:
                    xy[i,:,0] += frame.get("abc"[i-1]+"1",0.)
            return xy
        check = geometry(sample, [dict(a1=1., b1=1., c1=1.)]*10, locks)
        self.assertEqual(check["root_max_px"], 0.)
        self.assertFalse(check["outliers"])

    def test_reversal_propagates_down_the_lock(self):
        from validate_hair import Pendulum, envelope
        for rear, span in [(True, 5.5), (False, 2.4)]:
            p = SimpleNamespace(unit=100., cx=100., cy=100., slope=0.,
                                w=240., h=700., hair_spans={rear: span}, fall_centers={rear: [1.,1.]})
            y = p.cy + p.unit*(span*np.array([.36, .62, .9])-.29)
            x = np.full_like(y, 180.)
            limits = {"Param"+k: (-a, 0., a) for k,a in
                      [("AngleX",30), ("AngleZ",30), ("BodyShift",1), ("BodyAngleX",10), ("BodySway",1)]}
            limits.update({k:(-1., 0., 1.) for k in hd.CHANNELS[rear]})
            chain = Pendulum(hd.chain(rear, span), limits)
            response = []
            for tick in range(100):
                value = envelope(tick, [(0,0), (30,-.6), (42,-.6), (72,.6)])
                frame = {k:hi*value for k,(_,_,hi) in limits.items() if k not in hd.CHANNELS[rear]}
                chain.step(frame)
                angles = [frame[k] for k in hd.CHANNELS[rear]]
                response.append(hd.grid(p, x, y, rear, *angles, 60)[:,0]*p.w-x)
            curve = np.asarray(response)[42:]
            peak = np.argmin(curve, axis=0)
            self.assertGreaterEqual(peak[-1]-peak[0], 3)
            self.assertTrue(np.any((curve[:,0] > .5) & (curve[:,-1] < -.5)))


class RecoveredShirt(unittest.TestCase):
    def setUp(self):
        self.layers = {k: np.zeros((200, 220, 4), np.uint8)
                       for k in ('topwear', 'neck', 'front hair')}
        self.layers['neck'][25:145, 60:160, 3] = 255
        self.cloth = self.layers['topwear']
        self.cloth[130:] = 255
        self.layers['front hair'][80:160, 76:85, 3] = 255

    def test_plain_shirt_unchanged(self):
        ref = self.cloth.copy()
        self.assertIsNone(complete_collar(self.layers, ref))
        np.testing.assert_array_equal(self.cloth, ref)

    def test_gap_under_hair_matches_existing_trim(self):
        navy = (18, 20, 39, 255)
        for x in range(55, 165):
            y = 128-round(.006*(x-110)**2)
            self.cloth[y:y+8, x] = navy
        self.cloth[105:150, 40:72] = navy
        self.cloth[105:150, 148:182] = navy
        self.cloth[110:140, 76:85] = 0
        ref = self.cloth.copy()
        result = complete_collar(self.layers, ref)
        self.assertEqual(result['width'], 8)
        np.testing.assert_array_equal(self.cloth[126, 80], navy)
        self.assertEqual(self.cloth[137, 80, 3], 255)
        np.testing.assert_array_equal(self.cloth[165:], ref[165:])
