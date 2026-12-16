"""Offline checks for local image retries, candidate isolation and rollback."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import portrait_refine as pipeline


class Refine(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run=Path(tmp.name)
        self.info={"seed":42}
        self.base={"verified":True,"issues":[],"hole_poses":0}
        self.model(self.run,"source")

    def model(self,path,label):
        for name in ("portrait-artwork","portrait-rig","structure"):
            folder=path/name
            folder.mkdir()
            (folder/"name").write_text(label)

    def picked(self,run,work,trace):
        (work/"approved").mkdir()
        (work/"approved"/"jaw.png").write_bytes(b"sample")
        return {"groups":{"FrontHair":{}},"parts":{"jaw":{}},"source_sha256":"fake"}

    def test_rebuild_retries_original_hair_without_repainting_good_parts(self):
        def build(stage,plates,info):
            self.model(stage,"new")
            info["head_detail"]={"part_redraw":{"applied":{"jaw":{}}}}
            if stage.name=="candidate-2":
                self.assertEqual(pipeline.read(plates/"redraw.json")["groups"],{})
                self.assertTrue((plates/"jaw.png").exists())
        with patch.object(pipeline,"generate",side_effect=self.picked) as render, \
             patch.object(pipeline,"metrics",side_effect=[self.base,dict(self.base,hole_poses=2),self.base]):
            pipeline.refine(self.run,self.info,build)
        self.assertEqual(render.call_count,1)
        self.assertEqual(self.info["redraw"]["parts"],1)
        self.assertEqual(self.info["redraw"]["rejected"],1)
        self.assertEqual((self.run/"portrait-rig/name").read_text(),"new")
        self.assertEqual((self.run/"redraw/baseline/portrait-rig/name").read_text(),"source")

    def test_opaque_skin_exposure_rejects_otherwise_clean_plate(self):
        before=dict(self.base,scalp_skin_poses=0,scalp_skin_peak_fraction=0.)
        for change in (dict(scalp_skin_poses=1),dict(scalp_skin_peak_fraction=.000603)):
            with patch.object(pipeline,"metrics",return_value={**before,**change}):
                with self.assertRaisesRegex(ValueError,"scalp skin"):
                    pipeline.validate(self.run,self.run,before)
        with patch.object(pipeline,"metrics",return_value=before):
            self.assertEqual(pipeline.validate(self.run,self.run,before),before)

    def test_invalid_fringe_preserves_a_valid_rear_plate_and_jaw(self):
        def prepare(run,work,trace):
            result=self.picked(run,work,trace)
            result["groups"]["BackHair"]={}
            for name in result["groups"]:
                (work/"approved"/(name+".png")).write_bytes(name.encode())
            return result
        def build(stage,plates,info):
            self.model(stage,stage.name)
            if stage.name=="candidate-1":
                raise ValueError("temple exposure")
            self.assertEqual(set(pipeline.read(plates/"redraw.json")["groups"]),{"BackHair"})
            self.assertFalse((plates/"FrontHair.png").exists())
            self.assertEqual((plates/"BackHair.png").read_bytes(),b"BackHair")
            self.assertTrue((plates/"jaw.png").exists())
            info["head_detail"]={"redraw":{"BackHair":{}},
                                 "part_redraw":{"applied":{"jaw":{}}}}
        with patch.object(pipeline,"generate",side_effect=prepare) as editor, \
             patch.object(pipeline,"metrics",return_value=self.base):
            pipeline.refine(self.run,self.info,build)
        editor.assert_called_once()
        self.assertEqual(self.info["redraw"]["groups"],["BackHair"])
        self.assertEqual(self.info["redraw"]["parts"],1)
        self.assertEqual((self.run/"portrait-rig/name").read_text(),"candidate-2")

    def test_failed_candidates_never_publish(self):
        def failed(stage,plates,info):
            self.model(stage,"bad")
            raise RuntimeError("bad geometry")
        with patch.object(pipeline,"generate",side_effect=self.picked), \
             patch.object(pipeline,"metrics",return_value=self.base):
            pipeline.refine(self.run,self.info,failed)
        self.assertEqual(self.info["redraw"]["status"],"fallback")
        self.assertEqual((self.run/"portrait-rig/name").read_text(),"source")
        self.assertNotIn("head_detail",self.info)

    def test_unverified_baseline_does_not_launch_editors(self):
        with patch.object(pipeline,"metrics",return_value={"verified":False}), \
             patch.object(pipeline,"generate") as render:
            pipeline.refine(self.run,self.info,None)
            render.assert_not_called()
        self.assertEqual(self.info["redraw"]["status"],"skipped")

    def test_no_models_is_a_skip_not_a_quality_failure(self):
        with patch.object(pipeline,"metrics",return_value=self.base), \
             patch.object(pipeline.h3,"available",return_value=False), \
             patch.object(pipeline.portrait_repair,"available",return_value=False), \
             patch.object(pipeline.hair,"plates") as render:
            pipeline.refine(self.run,self.info,None)
            render.assert_not_called()
        self.assertEqual(self.info["redraw"]["status"],"skipped")
        self.assertEqual(self.info["redraw"]["attempts"],0)
        self.assertEqual(len(self.info["redraw"]["warnings"]),1)

    def test_failed_h3_contour_queues_the_front_again_with_qwen(self):
        work=self.run/"redraw"
        inputs=work/"input"
        inputs.mkdir(parents=True)
        trace=dict(seed=42,warnings=[],passes=[])
        groups={"FrontHair":{},"BackHair":{}}
        for name in groups:
            for suffix in (".png","-plate.png"):
                (inputs/(name+suffix)).write_bytes(b"fixture")
        def prepare(art,rig,folder,seed,retry):
            (folder/pipeline.parts.LAYOUT).write_text(json.dumps(dict(excluded={})))
            return []
        def evaluate(folder,approved,name,desc,task,engine):
            if engine=="H3":
                raise ValueError("Hair contour moved")
            return dict(engine=engine)
        with patch.object(pipeline.h3,"available",return_value=True), \
             patch.object(pipeline.h3,"edit") as h3, \
             patch.object(pipeline.portrait_repair,"available",return_value=True), \
             patch.object(pipeline,"LocalEditor") as local, \
             patch.object(pipeline.hair,"plates",return_value=dict(source_sha256="a",groups=groups)), \
             patch.object(pipeline,"_hair",side_effect=evaluate), \
             patch.object(pipeline.parts,"prepare",side_effect=prepare), \
             patch.object(pipeline.parts,"accept",return_value=({},{})):
            result=pipeline.generate(self.run,work,trace)
        h3.assert_called_once()
        self.assertEqual(h3.call_args.args[-1],0)
        local.assert_called_once_with(0)
        tasks=local.return_value.__enter__.return_value.call_args.args[1]
        self.assertEqual([item["source"] for item in tasks],["FrontHair.png","BackHair.png"])
        self.assertFalse(trace["h3"]["accepted"])
        self.assertEqual(trace["rejected"],{})
        self.assertEqual(set(result["groups"]),set(groups))

    def test_only_failed_parts_are_queued_twice(self):
        work=self.run/"redraw"
        work.mkdir()
        trace=dict(seed=42,warnings=[],passes=[])
        def prepare(art,rig,folder,seed,retry):
            (folder/pipeline.parts.LAYOUT).write_text(json.dumps(dict(excluded={})))
            return [dict(prompt="edit",seed=seed)]
        hair=dict(source_sha256="fixture",groups={})
        with patch.object(pipeline.h3,"available",return_value=False), \
             patch.object(pipeline.portrait_repair,"available",return_value=True), \
             patch.object(pipeline,"LocalEditor"),patch.object(pipeline.hair,"plates",return_value=hair), \
             patch.object(pipeline.parts,"prepare",side_effect=prepare) as calls, \
             patch.object(pipeline.parts,"accept",side_effect=[
                 ({"jaw":{}},{"eye":"lost contour"}),({"eye":{}},{})]):
            candidate=pipeline.generate(self.run,work,trace)
        self.assertEqual([x.args[-1] for x in calls.call_args_list],[None,["eye"]])
        self.assertEqual(set(candidate["parts"]),{"eye","jaw"})
        self.assertEqual(trace["rejected"],{})
        self.assertNotEqual(calls.call_args_list[0].args[3],calls.call_args_list[1].args[3])
