"""Control and runtime-export tests without CUDA or a browser."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from portrait_stage import Player, apply_expression, camera, expressions, response
from portrait_tune import KNOBS, Moc3, adjusted


class LivePlayer(unittest.TestCase):
    def test_inspection_is_by_drawable_id_and_group(self):
        from portrait_stage import inspection_layers
        layers=[dict(name=n, group=[g]) for n,g in [
            ("FrontHair08","Hair"),("jaw","Face"),("lashL","Face"),
            ("BackHair08","Hair"),("hairShadow02","Hair"),("topwear","Clothing")]]
        names=["Mesh_"+item["name"] for item in reversed(layers)]
        masks,menu=inspection_layers({"layers":layers},names)
        np.testing.assert_array_equal(masks["face"],[0,0,0,1,1,0])
        np.testing.assert_array_equal(masks["hair"],[0,0,1,0,0,1])
        np.testing.assert_array_equal(masks["under"],[1,0,1,1,1,0])
        self.assertEqual(menu["part5"]["parent"],"front")
        self.assertEqual(menu["part2"]["parent"],"rear")
        self.assertNotIn("accessories",masks)
        self.assertEqual(inspection_layers({},names),({},{}))

    def test_removed_fringe_does_not_leave_the_underpainted_scalp(self):
        from portrait_stage import inspection_layers
        face = ["jaw", "cheekR", "irisR", "browL", "mouthOpen", "teeth"]
        hair = ["BackHair01", "ScalpCap", "FrontHair01", "hairShadow01"]
        rig = {"layers":[dict(name=n, group=["Face" if n in face else "Hair"])
                         for n in face + hair]}
        names = ["Mesh_"+n for n in face + hair]
        masks, menu = inspection_layers(rig, names)
        self.assertEqual(set(np.flatnonzero(masks["under"])), set(range(7)))
        self.assertEqual(set(np.flatnonzero(masks["lining"])), {7})
        self.assertEqual(set(np.flatnonzero(masks["base"])), {0,1})
        self.assertEqual(set(np.flatnonzero(masks["eyes"])), {2,3})
        self.assertEqual(set(np.flatnonzero(masks["mouth"])), {4,5})
        self.assertEqual(menu["part8"]["number"], 1)

    def test_holding_pose_freezes_physics_while_changing_layer_and_camera(self):
        p=Player.__new__(Player)
        ticks=[]
        p.tick=lambda data:ticks.append(1)
        p.posed=False
        p.views={"head":[1.,20.,10.]}
        p.model=SimpleNamespace(order=[],pose=lambda f:f)
        renders=[]
        vertices=[]
        def draw(*args,**kwargs):
            renders.append((args,kwargs))
            return np.zeros((16,16,3),np.uint8)
        p.renderer=SimpleNamespace(width=16,height=16,draw=draw,
            update_pose=lambda *v:vertices.append(1))
        p.masks={"face":np.array([True,False])}
        data=dict(ticks=2,layer="",hold=False,zoom=1,panX=0,panY=0,view="head",bg="mist")
        p.render(data)
        p.render(dict(data,hold=True,layer="face",zoom=3,wire=True))
        self.assertEqual((len(ticks),len(vertices)),(2,1))
        self.assertEqual(renders[-1][0][1],3.)
        self.assertTrue(renders[-1][1]["wire"])
        self.assertIs(renders[-1][1]["include"],p.masks["face"])
        p.render(data)
        self.assertEqual((len(ticks),len(vertices)),(4,2))
        self.assertIsNone(renders[-1][1]["include"])

    def test_relative_and_overwrite_expressions_respect_ranges(self):
        frame={"X":.4,"L":.6}
        limits={"X":(-1,0,1),"Y":(-1,.25,1),"L":(0,1,1)}
        apply_expression(frame,[
            {"Id":"X","Blend":"Add","Value":2},
            {"Id":"L","Blend":"Multiply","Value":0.},
            {"Id":"Y","Blend":"Overwrite","Value":-.75},
            {"Id":"Unknown","Blend":"Overwrite","Value":1.}], limits,.5)
        self.assertEqual(frame,{"X":1.,"Y":-.25,"L":.3})

    def test_physics_advances_without_accumulation_and_restores_expression(self):
        p=Player.__new__(Player)
        p.limits={"ParamEyeLOpen":(0.,1.,1.),"ParamEyeROpen":(0.,1.,1.),
                  "ParamAngleX":(-30.,0.,30.),"ParamBodyAngleX":(-10.,0.,10.)}
        p.state={}
        p.chains=[]
        p.expressions={"Wink":[dict(Id="ParamEyeLOpen",Value=0.,Blend="Overwrite")]}
        p.selected=""
        p.weight=p.t=0.
        p.flags=dict.fromkeys(KNOBS)
        data=dict(x=.9,y=-.2,talk=False,blink=False,expression="Wink",hair=90,cloth=63)
        steps=[]
        def chain(frame):
            self.assertNotIn("sample",frame)
            frame["sample"]=1.
            steps.append(frame["ParamBodyAngleX"])
        p.chains=[SimpleNamespace(step=chain)]
        first=p.tick(data)
        self.assertGreater(first["ParamAngleX"]/30,first["ParamBodyAngleX"]/9)
        for _ in range(25):
            frame=p.tick(data)
        self.assertEqual([frame[name] for name in KNOBS],[90,63])
        self.assertEqual([frame["ParamEyeLOpen"],frame["ParamEyeROpen"]],[0.,1.])
        data["expression"]=""
        for _ in range(10):
            frame=p.tick(data)
        self.assertEqual(frame["ParamEyeLOpen"],1.)
        self.assertEqual(len(steps),36)
        self.assertAlmostEqual(p.t,.6)

    def test_pose_preview_uses_only_the_available_attachments(self):
        from portrait_stage import pose_controls
        p=Player.__new__(Player)
        p.limits={"ParamGestureR":(-1.,0.,1.),"ParamShowProp":(0.,1.,1.),
                  "ParamEyeLOpen":(0.,1.,1.)}
        self.assertEqual(pose_controls(p.limits)["ParamGestureR"]["kind"],"axis")
        self.assertEqual(pose_controls(p.limits)["ParamShowProp"]["kind"],"switch")
        self.assertNotIn("ParamEyeLOpen",pose_controls(p.limits))
        p.selected="Wink"
        p.weight=1.
        p.t=0.
        p.state={}
        p.chains=p.flags=[]
        p.expressions={"Wink":[dict(Id="ParamEyeLOpen",Value=0.,Blend="Overwrite")]}
        data=dict(expression="Wink",intensity=.73,x=.2,y=-.3,blink=False,talk=False,
                  pose=dict(ParamShowProp=0,ParamGestureR=-1.,ParamGestureL=1.,ParamEyeLOpen=.1))
        for i in range(50):
            frame=p.tick(data)
        self.assertAlmostEqual(frame["ParamEyeLOpen"],.27)
        self.assertEqual(frame["ParamShowProp"],0.)
        self.assertAlmostEqual(frame["ParamGestureR"],-1.,places=3)
        self.assertNotIn("ParamGestureL",frame)
        data.update(intensity=0.,pose=dict(ParamShowProp=1,ParamGestureR=0))
        frame=p.tick(data)
        self.assertEqual(frame["ParamShowProp"],1.)
        self.assertEqual(frame["ParamEyeLOpen"],1.)
        self.assertGreater(frame["ParamGestureR"],-.9)
        self.assertLess(frame["ParamGestureR"],-.7)

    def test_talk_and_blink_do_not_change_head_tracking(self):
        a=response(.8,-.9,2.44,True,True)
        b=response(.8,-.9,2.44,False,False)
        self.assertLess(a["EyeLOpen"],1.e-5)
        self.assertGreater(a["MouthOpenY"],0.)
        self.assertEqual((b["EyeLOpen"],b["MouthOpenY"]),(1.,0.))
        self.assertEqual((a["AngleX"],a["AngleY"]),(b["AngleX"],b["AngleY"]))

    def test_exported_expressions_are_scoped_to_the_avatar(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"expressions.json").write_text(json.dumps(dict(items=[dict(name="Bow",label="인사")])))
            (folder/"face.json").write_text(json.dumps(dict(Parameters=[dict(Id="eye",Value=.1)])))
            data,labels=expressions(folder,dict(Expressions=[dict(Name="Bow",File="face.json")]))
            self.assertEqual(labels,{"Bow":"인사"})
            self.assertEqual(data["Bow"][0]["Id"],"eye")
            with self.assertRaises(ValueError):
                expressions(folder,dict(Expressions=[dict(Name="Bow",File="../face.json")]))

    def test_all_visible_vertices_fit_in_full_body_view(self):
        xy=np.array([[-4.,-6.],[3.,7.]])
        model=SimpleNamespace(xy=[xy],origin=np.array([90.,101.]),ppu=SimpleNamespace(value=12.))
        views=camera({"face":[65,52,95,86]},model,600,800)
        scale,x,y=views["full"]
        points=(xy*[12.,-12.]+model.origin-[x,y])*scale
        self.assertTrue((np.abs(points)<[300,400]).all())
        self.assertLess(views["full"][0],views["head"][0])


class MotionPackage(unittest.TestCase):
    def moc(self,names=(*KNOBS,"ParamAngleX"),high=100.):
        m=Moc3()
        m.set_count("parameters",len(names))
        m["param_src.id"]=list(names)
        m["param_src.maximum_value"]=[high]*len(names)
        m["param_src.default_value"]=[57.,63.,1.][:len(names)]
        return m.to_bytes()

    def test_tuning_preserves_all_other_sections_and_round_trips(self):
        source=self.moc()
        values=dict(zip(KNOBS,[97,0]))
        out,changed=adjusted(source,values)
        self.assertEqual(changed,values)
        self.assertEqual(Moc3.from_bytes(bytes(out))["param_src.default_value"],[97.,0.,1.])
        self.assertEqual(adjusted(bytes(out),dict(zip(KNOBS,[57,63])))[0],source)
        old,applied=adjusted(self.moc([KNOBS[0]]),values)
        self.assertEqual(applied,{KNOBS[0]:97})
        self.assertEqual(Moc3.from_bytes(bytes(old))["param_src.default_value"],[97.])

    def test_only_real_power_controls_with_expected_layout_can_change(self):
        source=self.moc()
        for val in [-1,101,True,"12",22.1]:
            with self.assertRaises(ValueError):
                adjusted(source,{KNOBS[0]:val})
        for bad in [{},{"ParamAngleX":10}]:
            with self.assertRaises(ValueError):
                adjusted(source,bad)
        for bad in [b"other",source[:11],self.moc(["Other"]),self.moc(high=60),self.moc([KNOBS[0]]*2)]:
            with self.assertRaises(ValueError):
                adjusted(bad,{KNOBS[0]:32})


if __name__=="__main__":
    unittest.main()
