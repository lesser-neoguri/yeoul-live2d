"""Motion regression fixtures. No GPU, network or artwork required."""
from types import SimpleNamespace
import unittest

import numpy as np

from calibrate_motion import gain, profile, simulate
from portrait_motion import (blink_chain, curve_guide, eye_response, join_headwear, reclaim_trim,
                             split_headwear, strand_bend)
from portrait_pose import lean_motion
from portrait_studio import _tracking
from validate_hair import canvas_point


class RigMotion(unittest.TestCase):
    def test_curl_root_and_curvature(self):
        t=np.linspace(0,np.pi/2,80)
        trace=np.column_stack((100*(1-np.cos(t)),100*np.sin(t)))
        g=curve_guide(dict(root=trace[5],tip=trace[-1],trace=trace))
        np.testing.assert_allclose(g[[0,-1]],trace[[5,-1]])
        bend=strand_bend(g,7,["a","b"])
        moved,opacity=bend(g,dict(a=1,b=1))
        np.testing.assert_allclose(moved[0],g[0])
        self.assertGreater(abs((moved-g)[-1,1]),abs((moved-g)[-1,0]))
        self.assertEqual(opacity,1)
        def length(x):
            return np.linalg.norm(np.diff(x,axis=0),axis=1).sum()
        self.assertLess(abs(length(moved)/length(g)-1),.025)
        np.testing.assert_allclose(bend(g,dict(a=0,b=0))[0],g)

    def test_strand_length_selects_independent_curl_controls(self):
        from auto_export import attach_hair, connect_branches
        from hair_dynamics import own_channels
        portrait=SimpleNamespace(unit=40.,cx=0.,cy=0.,slope=0.)
        for length,count in [(9,2),(30,3),(60,4),(130,5)]:
            lock=dict(name="test",zone="bangs",fixed=False,root=[0,0],tip=[0,length],
                      sway=1.,interior=False)
            chains=[]
            attach_hair(lock,False,1,portrait,{},chains)
            connect_branches([lock])
            keys=own_channels(lock)
            chain=chains[0][1]
            self.assertEqual(len(keys),count)
            self.assertEqual(keys,[out["Destination"]["Id"] for out in chain["Output"]])
            self.assertEqual([out["VertexIndex"] for out in chain["Output"]],list(range(1,count+1)))
            links=chain["Vertices"][1:]
            np.testing.assert_allclose([v["Position"]["Y"] for v in links],
                                       np.cumsum([v["Radius"] for v in links]))
            self.assertGreater(links[0]["Delay"],links[-1]["Delay"])
            xy=np.array(lock["guide"])
            basis=[]
            for key in keys:
                pos,_=lock["deform"](xy,{k:float(k==key) for k in keys})
                np.testing.assert_allclose(pos[0],xy[0])
                basis.append((pos-xy)[:,0])
            # No two channels should just scale the same displacement field.
            self.assertEqual(np.linalg.matrix_rank(basis),count)
            self.assertGreater(abs(basis[-1][-1]),10*abs(basis[-1][3]))
        self.assertEqual(own_channels({"params":["A","B","parent"]}),["A","B"])

    def test_branch_inherits_distal_motion_without_double_counting(self):
        from auto_export import attach_hair,connect_branches
        from hair_dynamics import own_channels,POWER
        portrait=SimpleNamespace(unit=40.,cx=0.,cy=0.,slope=0.)
        parent=dict(name="lock",zone="outer",fixed=False,root=[0,0],tip=[0,120],
                    sway=1.,interior=False)
        child=dict(parent,name="wisp",branch_of="lock",root=[0,116],tip=[10,142])
        for i,lock in enumerate([parent,child],1):
            attach_hair(lock,False,i,portrait,{},[])
        connect_branches([parent,child])
        inherited=set(child["params"])-set(own_channels(child))-{POWER}
        self.assertGreaterEqual(len(inherited),3)
        self.assertTrue(inherited.issubset(own_channels(parent)))
        self.assertFalse(set(own_channels(child))&set(own_channels(parent)))
        k=next(key for key in inherited if key.endswith(("C","D","E")))
        pose={key:0. for key in parent["params"]+child["params"]}
        pose.update({POWER:60.,k:.6})
        xy=np.array([child["root"]],float)
        moved=parent["deform"](xy,pose)[0]
        self.assertGreater(np.linalg.norm(moved-xy),.1)
        np.testing.assert_allclose(child["deform"](xy,pose)[0],moved)

    def test_leveled_point_restores_original_tilt(self):
        np.testing.assert_allclose(canvas_point({"head_to_canvas":[[0,-1,32],[1,0,30]]},[2,3]),[29,32])
        np.testing.assert_allclose(canvas_point({},[2,3]),[2,3])

    def test_blink_impulse_is_transient_and_preserves_iris_center(self):
        limits={"ParamEye"+s+"Open":(0.,1.,1.2) for s in "LR"}
        limits["ParamEyeBounce"]=(-1,0,1)
        frames,raw=simulate([blink_chain()],limits)
        k="ParamEyeBounce"
        self.assertGreater(abs(raw[k]).max(),.15)
        self.assertAlmostEqual(frames[-1][k],0.,places=5)
        iris=dict(deform=lambda xy,p:(xy.copy(),1.),y=20,rgba=np.zeros((10,10,4)),params=[])
        eye_response(iris)
        xy=np.array([[4.,20.],[4.,25.],[4.,30.]])
        result,_=iris["deform"](xy,{k:1})
        np.testing.assert_allclose(result.mean(axis=0),xy[1])
        self.assertGreater(result[-1,1],30.)

    def test_headband_cut_preserves_coverage_and_weld(self):
        arr=np.zeros((90,100,4),np.uint8)
        arr[:,:,:3]=128
        arr[:,:,3]=np.arange(100)[None,:]*2+50
        item=dict(name="AutoHead01",rgba=arr,x=2,y=5,parent=3,params=["ParamShowHeadwear"])
        shirt=dict(item,name="AutoHead02",parent=-1)
        pin=dict(item,name="AutoHead03",support="FrontHair01")
        pieces=[item,shirt,pin]
        split_headwear(pieces,SimpleNamespace(cx=52,unit=76,chin=120))
        self.assertEqual([p["name"] for p in pieces],["AutoHead01","AutoHead01Rim","AutoHead02","AutoHead03"])
        composite=np.zeros(arr.shape[:2])
        for layer in pieces[:2]:
            a=layer["rgba"][:,:,3]/255.
            y=layer["y"]-5
            dst=composite[y:y+len(a)]
            dst[:]=a+dst*(1.-a)
        np.testing.assert_allclose(255*composite,arr[:,:,3],atol=.51)
        seam=(pieces[0]["y"]+len(pieces[0]["rgba"])+pieces[1]["y"])/2
        pts=np.array([[20.,seam],[30.,seam]])
        for p in pieces[:2]:
            out,_=p["deform"](pts,dict(ParamAngleX=30,ParamAngleY=-30))
            np.testing.assert_allclose(out,pts)

    def test_missing_link_requires_visible_source_and_two_ends(self):
        src=np.zeros((125,110,4),np.uint8)
        src[10:94,30:35]=[108,111,116,255]
        src[40:65,85:90]=[63,81,93,255]  # Independent flyaway.
        a,b=src.copy(),src.copy()
        a[40:]=0
        b[:65]=0
        parts=[(dict(name=name,anchor="crown"),x) for name,x in (("cap",a),("pad",b))]
        self.assertEqual(join_headwear(parts,np.maximum(a,b),80.),[])
        links=join_headwear(parts,src,80.)
        self.assertEqual(links[0]["names"],["cap","pad"])
        self.assertEqual(parts[1][0]["linked_crown"],"cap")
        np.testing.assert_array_equal(a[40:65,30:35],src[40:65,30:35])
        self.assertFalse(a[40:65,85:90].any())

    def test_only_detached_trim_in_cloth_moves(self):
        layers={k:np.zeros((240,200,4),np.uint8) for k in ("face","topwear","back hair")}
        layers["face"][8:90,40:160]=255
        layers["topwear"][95:,12:190]=255
        hair=layers["back hair"]
        hair[120:133,57:71]=[20,30,60,255]
        hair[72:210,103:124]=[10,30,70,255]
        ref=hair.copy()
        self.assertEqual(reclaim_trim(layers,ref),1)
        np.testing.assert_array_equal(layers["topwear"][125,65],ref[125,65])
        self.assertEqual(hair[125,65,3],0)
        self.assertEqual(hair[125,110,3],255)

    def test_only_motion_outside_limit_needs_hard_reduction(self):
        raw=np.array([0.,1.9,1.2,0.]+[0.]*355)
        adjusted=raw*gain(raw,.4)
        self.assertLessEqual(abs(adjusted).max(),.881)
        self.assertEqual(profile({"x":adjusted},["x"])["clipped_samples"],0)
        self.assertEqual(profile({"x":raw},["x"])["clipped_samples"],2)
        self.assertEqual(gain(np.zeros(2),.5),1.)
        self.assertLessEqual(gain(np.array([.01]),.5),1.55)

    def test_independent_garment_and_longer_settling(self):
        from auto_export import parameter_table,pendulum
        from portrait_garment import calibrate,side_skin,chest_physics,CHANNELS
        from portrait_chest import KEYS
        rgba=np.full((160,160,4),255,np.uint8)
        sleeve=np.zeros_like(rgba)
        sleeve[:,:66,3]=255
        fit=dict(x=80,radius=54,top=20,bottom=130,scale=35)
        calibrate(fit,dict(topwear=rgba,handwear=sleeve),
                  SimpleNamespace(unit=35,shoulder_span=105),None)
        self.assertLess(fit["sides"]["L"]["compliance"],fit["sides"]["R"]["compliance"])
        x=np.array([50.,110.,50.,110.])
        y=np.array([75.,75.,20.,130.])
        for i,side in enumerate("LR"):
            px,py=side_skin(x,y,fit,side,.8,-.5)
            self.assertGreater(abs(py[i]-y[i]),1.)
            np.testing.assert_allclose(np.delete(py,i),np.delete(y,i))
            np.testing.assert_allclose(np.delete(px,i),np.delete(x,i))
        params=parameter_table()
        chains=[]
        chest_physics(params,chains,pendulum,fit)
        limits={k:(v[0],base,v[-1]) for k,(v,base) in params.items()}
        frames,raw=simulate([g for _,g in chains],limits)
        self.assertEqual(set(raw),set(CHANNELS))
        self.assertFalse(set(raw).intersection(KEYS))
        for a,b in zip(CHANNELS[:2],CHANNELS[2:]):
            self.assertGreater(abs(raw[a]-raw[b]).max(),.04)
        result=profile(raw,CHANNELS)
        self.assertEqual(result["clipped_samples"],0)
        self.assertLess(result["residual"],.002)
        self.assertGreater(result["settle_ms"],150)

    def test_overhead_translucent_art_ignores_image_border(self):
        from auto_export import recover_overhead
        source=np.zeros((160,150,4),np.uint8)
        face=source.copy()
        face[78:135,51:101]=255
        source[0,:,3]=255
        source[24:43,30:123,3]=130
        images={"face":face}
        self.assertEqual(recover_overhead(images,source),19*93)
        self.assertFalse(images["headwear"][0].any())
        self.assertEqual(images["headwear"][29,85,3],130)
        self.assertEqual(recover_overhead(images,source),0)

    def test_chest_follows_then_settles_without_clipping(self):
        from auto_export import parameter_table, pendulum
        from portrait_skeleton import CHEST, chest_physics
        params=parameter_table(60)
        chains=[]
        chest_physics(params,chains,pendulum)
        limits={k:(keys[0],base,keys[-1]) for k,(keys,base) in params.items()}
        _,raw=simulate([g for _,g in chains],limits)
        self.assertEqual(set(raw),set(CHEST))
        for axis in CHEST:
            self.assertLess(raw[axis].min(),-.1)
            self.assertGreater(raw[axis].max(),.1)
            self.assertLess(np.abs(raw[axis]).max(),1.)
            self.assertAlmostEqual(raw[axis][-1],0.,places=5)
        clip=lean_motion(params)
        curves={c["Id"]:c for c in clip["Curves"]}
        self.assertFalse(set(CHEST).intersection(curves))
        breath=curves["ParamBreath"]["Segments"][1::3]
        self.assertGreater(max(breath),.5)
        np.testing.assert_allclose([breath[0],breath[-1]],0.,atol=1e-8)

    def test_tracking_leads_hips_and_motion_returns_to_neutral(self):
        params={k:([-1,0,1],0) for k in ("ParamBodyShift","ParamBodySway")}
        settings=list(_tracking(params,set()))
        self.assertEqual([s["Input"] for s in settings],["FacePositionX"]*2)
        self.assertLess(settings[0]["Smoothing"],settings[1]["Smoothing"])
        clip=lean_motion(params)
        self.assertEqual(clip["Meta"]["TotalSegmentCount"],720)
        x,y=[np.asarray(c["Segments"][1::3]) for c in clip["Curves"]]
        self.assertGreater(x[35],y[35])
        np.testing.assert_allclose([x[0],y[0],x[-1],y[-1]],0.)


if __name__=="__main__":
    unittest.main()
