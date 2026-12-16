"""Offline checks for completion, safe extraction and single-retry selection."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import portrait_edges
import portrait_proportions as body
import portrait_repair as repair
import portrait_review as review


class RepairTest(unittest.TestCase):
    def test_false_segmentation_needs_two_rejections_and_two_negative_views(self):
        from portrait_traits import ACCESSORIES
        view=dict.fromkeys(ACCESSORIES,.003)
        failed=dict(fitted=0,nonblack_background=.94)
        report=dict(traits=dict(views=[view,view.copy()]),unmatched_masks=[failed])
        self.assertFalse(repair.unconfirmed_only(report))
        report["unmatched_masks"].append(failed.copy())
        self.assertTrue(repair.unconfirmed_only(report))
        report["unmatched_masks"][1]["fitted"]=1
        self.assertFalse(repair.unconfirmed_only(report))
        report["unmatched_masks"][1]["fitted"]=0
        view["earrings"]=.74
        self.assertFalse(repair.unconfirmed_only(report))
        del view["earrings"]
        self.assertFalse(repair.unconfirmed_only(report))
        self.assertFalse(repair.unconfirmed_only(dict(report,traits={})))

    def test_worker_cannot_select_another_card(self):
        with patch.object(subprocess,"run") as execute:
            with self.assertRaises(ValueError):
                repair.edit(Path("."),[],1)
            execute.assert_not_called()

    def test_matte_and_refinement(self):
        src=np.zeros((200,240,4),np.uint8)
        src[72:138,84:]=[112,40,129,255]
        self.assertEqual(repair.cut_edges(Image.fromarray(src)),["right"])
        self.assertFalse(repair.cut_edges(Image.new("RGBA",(230,100),"white")))
        merged=np.full((240,360,3),255,np.uint8)
        merged[92:158,104:271]=100
        box=[20,20,240,200]
        # A flat edge near the original boundary triggers a second local edit.
        merged[:,262:]=255
        im=Image.fromarray(merged)
        hits=portrait_edges.find_cuts(im,box,["right"])
        self.assertEqual(len(hits),1)
        matte=portrait_edges.correction_mask(im,box,hits)
        self.assertEqual(matte.getpixel((262,120)),255)
        self.assertEqual(matte.getpixel((134,120)),0)

    @patch.object(repair,"PREPARE",side_effect=lambda a,mode:(a,"test"))
    def test_outpaint_keeps_interior_and_rejects_blank_padding(self,prepare):
        src=np.zeros((200,240,4),np.uint8)
        src[72:138,84:]=[112,40,129,255]
        merged=np.zeros((240,360,4),np.uint8)
        merged[92:158,104:293]=[129,42,118,255]
        args=(20,20,240,200),["right"]
        im=Image.fromarray(src)
        out,measurement=repair.join_extension(im,Image.fromarray(merged),*args)
        self.assertEqual(out.getpixel((141,110)),(112,40,129,255))
        self.assertEqual(out.getpixel((273,110)),(129,42,118,255))
        self.assertEqual(measurement["overlap"],1.)
        merged[:,260:]=0
        with self.assertRaisesRegex(ValueError,"No continuation"):
            repair.join_extension(im,Image.fromarray(merged),*args)

    def test_refuse_uncorrelated_clean_paint(self):
        rng=np.random.default_rng(50)
        a,b=rng.integers(0,256,(2,256,256,3),dtype=np.uint8)
        with self.assertRaises(ValueError):
            repair.align_clean(a,b,np.ones((256,256),np.uint8))

    def test_unadorned_and_bad_label_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            im=Image.new("RGBA",(250,250),"white")
            self.assertEqual(repair.isolate(im,Image.new("RGB",im.size),im,Path(tmp))[0],[])
            with self.assertRaisesRegex(ValueError,"area"):
                repair.isolate(im,Image.new("RGB",im.size,"red"),im,Path(tmp))

    def test_adaptive_canvas_for_a_torso(self):
        profile=np.zeros((400,300,4),np.uint8)
        profile[15:180,50:250,3]=255
        profile[180:210,112:188,3]=255
        profile[210:,:,3]=255
        head=repair.portrait_scale(Image.fromarray(profile))
        self.assertTrue(160<head<200)
        profile[120:220,50:250,3]=255
        self.assertIsNone(repair.portrait_scale(Image.fromarray(profile)))

    def test_source_scale_excludes_plate_and_can_abstain(self):
        pixels=np.zeros((300,250,4),np.uint8)
        pixels[10:115,30:149,3]=255
        pixels[100:,20:233,3]=255
        original=Image.fromarray(pixels)
        labels=np.zeros(pixels.shape[:2],np.uint8)
        labels[50:110,50:108]=1
        labels[110:240,50:135]=2
        labels[120:231,16:36]=3
        labels[32:99,160:245]=1  # A red prop with no torso below it.
        estimate=body.estimate(original,labels)
        self.assertEqual(estimate["head_px"],100)
        self.assertEqual(estimate["arm_px"],20)
        self.assertTrue(estimate["wide_hem"])
        labels[110:240,50:135]=0
        self.assertIsNone(body.estimate(original,labels))
        with tempfile.TemporaryDirectory() as tmp:
            box=repair.canvas(original,["bottom"],Path(tmp),estimate)
            with Image.open(Path(tmp)/"padded.png") as pad:
                self.assertGreater(pad.height,2*box[3])

    def test_proportions_are_checked_independently_of_seam_and_scale(self):
        hint=dict(head_px=100,arm_px=22,wide_hem=True)
        def silhouette(height,width,hem):
            fg=np.zeros((height+10,200),bool)
            fg[5:hem+5,16:184]=True
            fg[hem+5:height+5,58:58+width]=True
            fg[hem+5:height+5,120:120+width]=True
            return fg
        for height,width,hem,issue in [(410,21,290,"height"),(600,14,300,"thin legs"),
                                        (600,25,467,"short lower body"),(600,25,300,None)]:
            with self.subTest(height=height,width=width,hem=hem):
                fg=silhouette(height,width,hem)
                result=body.measure(fg,hint,1)
                self.assertEqual(result,body.measure(fg.repeat(2,0).repeat(2,1),hint,2))
                if issue:
                    self.assertIn(issue,result["issues"])
                    self.assertEqual(result["status"],"rejected")
                else:
                    self.assertEqual(result["status"],"measured")
                    self.assertEqual(result["heights"],6.)

    def test_overextended_hem_only_checked_for_taper_at_original_cut(self):
        fg=np.zeros((630,200),bool)
        fg[:380,10:190]=True
        fg[380:600,50:77]=True
        fg[380:600,115:142]=True
        hint=dict(head_px=100,visible_heights=2.8,wide_hem=True)
        self.assertEqual(body.measure(fg,hint,1)["status"],"measured")
        hint["tapering"]=True
        self.assertIn("unexpected hem extension",body.measure(fg,hint,1)["issues"])

    def test_uncertain_body_scale_preserves_the_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            src=np.zeros((350,250,4),np.uint8)
            src[25:,20:210]=[175,135,155,255]
            Image.fromarray(src).save(root/"input.png")
            def accessories(folder,tasks,gpu):
                self.assertTrue(all(not t.get("mask") for t in tasks))
                for task in tasks:
                    with Image.open(folder/task["source"]) as im:
                        Image.new("RGB",im.size).save(folder/task["output"])
            with patch.object(repair,"body_scale",return_value=None), \
                 patch.object(repair,"edit",side_effect=accessories):
                path,report=repair.prepare_local(root/"input.png",root,0,42)
            self.assertNotIn("extension",report)
            self.assertTrue(report["warnings"])
            with Image.open(path) as retained:
                np.testing.assert_array_equal(np.array(retained),src)

    def test_small_ornament_maps_back_onto_extended_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            original=Image.new("RGBA",(120,90),"white")
            whole=Image.new("RGBA",(160,300),"yellow")
            def separate(source,mask,clean,folder,*,peaks,traits):
                self.assertTrue(peaks)
                self.assertTrue(traits["retain_ears"])
                piece=Image.new("RGBA",source.size)
                piece.putpixel((30,35),(70,90,111,255))
                piece.save(folder/"AutoHead01.png")
                base=source.copy()
                base.putpixel((30,35),(7,9,11,255))
                base.save(folder/"underpaint.png")
                return [dict(name="AutoHead01")],{}
            with patch.object(repair,"isolate",side_effect=separate):
                repair.isolate_closeup(original,whole,dict(extension=dict(original_box=[15,25,120,90]),
                                                          traits=dict(retain_ears=True)),
                                       None,None,run)
            with Image.open(run/"underpaint.png") as base, Image.open(run/"AutoHead01.png") as pin:
                self.assertEqual(pin.size,whole.size)
                self.assertEqual(pin.getpixel((45,60)),(70,90,111,255))
                self.assertEqual(base.getpixel((45,60)),(7,9,11,255))
                self.assertEqual(base.getpixel((70,200)),whole.getpixel((70,200)))

    def test_bad_perimeter_does_not_block_accessory_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            src=np.zeros((360,300,4),np.uint8)
            src[72:,40:210]=[85,142,193,255]
            Image.fromarray(src).save(d/"input.png")
            def generate(folder,tasks,gpu):
                with Image.open(folder/"padded.png") as im:
                    for task in tasks:
                        im.save(folder/task["output"])
            def collect(original,mask,clean,folder,*,peaks,traits):
                self.assertFalse(peaks)
                self.assertFalse(traits)
                self.assertEqual(original.size,(300,360))
                self.assertEqual(mask.size,clean.size)
                self.assertLess(mask.height,1792)
                original.save(folder/"underpaint.png")
                Image.new("RGBA",original.size).save(folder/"AutoHead01.png")
                return [dict(name="AutoHead01",role="head")],{}
            with patch.object(repair,"body_scale",return_value=dict(head_px=110,wide_hem=False)), \
                 patch.object(repair,"edit",side_effect=generate) as edits, \
                 patch.object(repair,"join_extension",side_effect=ValueError("crop")), \
                 patch.object(repair,"isolate",side_effect=collect):
                plate,report=repair.prepare_local(d/"input.png",d,0,23)
            self.assertEqual(edits.call_count,2)
            self.assertEqual(plate.name,"underpaint.png")
            self.assertNotIn("extension",report)
            self.assertEqual(report["extension_error"],"crop")
            self.assertEqual(len(report["parts"]),1)

    def test_retry_preserves_old_outputs_and_uses_same_source(self):
        for after in (1,20):
            with self.subTest(holes=after),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                (root/"portrait.png").write_bytes(b"input")
                (root/"portrait.psd").write_bytes(b"first")
                (root/"pose").mkdir()
                (root/"pose/manifest.json").write_text("{}")
                def split(cmd,**kw):
                    self.assertIn("--layers-only",cmd)
                    self.assertIn("--no-repair",cmd)
                    self.assertEqual(cmd[3],root/"portrait.png")
                    out=root/"retry"
                    out.mkdir()
                    for name,value in [("portrait.png",b"input"),("portrait.psd",b"second")]:
                        (out/name).write_bytes(value)
                    (out/"run.json").write_text(json.dumps(
                        dict(layers=[],seed=43,sha256="test",inference_seconds=1)))
                def build(py,env,psd,run,report):
                    self.assertTrue((run/"pose/manifest.json").is_file())
                    rig=run/"portrait-rig"
                    rig.mkdir()
                    (rig/"rig.json").write_text('{"face":[0,0,150,160]}')
                    (rig/"geometry-checks.json").write_text('{"face_anchor_peak_px":{"whiteL":0.55}}')
                    (rig/"hair-checks.json").write_text(json.dumps(
                        dict(summary=dict(head_hole_poses=14 if run==root else after))))
                report=dict(seed=42,resolution=1280,repair=dict(warnings=[]))
                with patch.object(subprocess,"run",side_effect=split) as worker:
                    review.build_checked(build,"python",{},root/"portrait.psd",root,report,42)
                self.assertEqual(worker.call_count,1)
                selected=after==1
                self.assertEqual(report["seed"],43 if selected else 42)
                self.assertEqual((root/"portrait.psd").read_bytes(),b"second" if selected else b"first")
                self.assertTrue((root/("rejected" if selected else "retry")/"portrait.psd").exists())
                self.assertEqual(bool(report["repair"]["warnings"]),not selected)


if __name__=="__main__":
    unittest.main()
