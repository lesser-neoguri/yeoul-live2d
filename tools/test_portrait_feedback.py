"""Offline regression tests for automatic outpainting and joint review."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import portrait_feedback as fb
import portrait_repair as repair


class FeedbackTest(unittest.TestCase):
    def test_two_sloped_sleeve_tips_are_not_a_table(self):
        for scale in (1,3):
            y,x=np.indices((320*scale,210*scale))
            figure=(y>90*scale)&(abs(x-105*scale)<50*scale)
            corner=(y>=266*scale-.93*np.minimum(x,210*scale-1-x))
            for mask,expected in ((figure|corner,False),
                                  (figure|(y>=266*scale+.024*x),True),
                                  (figure|(corner&(x<105*scale))|(y>=266*scale),False)):
                pixels=np.zeros((*mask.shape,4),np.uint8)
                pixels[mask]=[202,190,187,255]
                self.assertEqual(fb.rail(Image.fromarray(pixels)),expected)

    def setUp(self):
        a=np.zeros((220,160,4),np.uint8)
        a[10:,35:113]=255
        self.image=Image.fromarray(a)
        self.k=np.zeros((133,3))
        for i,y in [(5,79),(11,178),(13,274),(15,365)]:
            self.k[i:i+2]=[(50,y,.9),(110,y,.9)]
        self.body=dict(head_px=64,top_px=10,wide_hem=False,method="test")

    def test_multi_view_shoulders_recover_only_visible_support(self):
        original=self.k.copy()
        original[5:7,2]=[.13,.18]
        alpha=np.asarray(self.image.getchannel("A"))
        original[11:,2]=0.
        alternative=self.k.copy()
        alternative[5:7,0]+=2.
        result=fb.shoulder_consensus(original,[self.k,alternative],alpha)
        self.assertIsNotNone(fb.prior(self.image,result,self.body))
        self.assertTrue((result[5:7,2]>.30).all())
        np.testing.assert_array_equal(result[11:],original[11:])
        self.assertIsNone(fb.prior(self.image,original,self.body))
        for option in ("one","swapped","transparent","unsteady"):
            second=alternative.copy()
            if option=="swapped":second[5:7]=second[5:7][::-1]
            if option=="transparent":second[6,0]=113.
            if option=="unsteady":second[6,2]=.21
            views=[self.k] if option=="one" else [self.k,second]
            self.assertIs(fb.shoulder_consensus(original,views,alpha),original)

    def test_reliable_shoulder_is_never_overwritten_by_weak_measurement(self):
        alpha=np.asarray(self.image.getchannel("A"))
        first=self.k.copy()
        first[5,2]=.12
        first[6,0]+=3.
        kept=fb.shoulder_consensus(first,[self.k,self.k.copy()],alpha)
        np.testing.assert_array_equal(kept[6],first[6])
        self.assertGreater(kept[5,2],.3)
        first[6,0]-=44.
        self.assertIs(fb.shoulder_consensus(first,[self.k,self.k.copy()],alpha),first)

    def test_shin_width_requires_a_visible_division(self):
        pose=np.ones((17,3))
        pose[13:17,:2]=[[50,20],[70,20],[50,120],[70,120]]
        image=np.zeros((145,130,4),np.uint8)
        image[18:125,40:80]=255
        metrics=dict(status="height_only",issues=[],calf_ratio=None)
        body=dict(head_px=100)
        fb.check_merged_calves(metrics,image,pose,body,100)
        self.assertIsNone(metrics["calf_ratio"])
        image[18:125,60,:3]=15
        fb.check_merged_calves(metrics,image,pose,body,100)
        self.assertEqual(metrics["status"],"estimated")
        self.assertAlmostEqual(metrics["calf_ratio"],.20)
        self.assertGreater(metrics["calf_estimate"]["rows"],20)
        metrics=dict(status="height_only",issues=[],calf_ratio=None)
        fb.check_merged_calves(metrics,image,pose,dict(body,arm_px=29),100)
        self.assertIn("thin legs",metrics["issues"])

    def test_detached_border_marks(self):
        a=np.array(self.image)
        a[0,:]=255
        self.assertEqual(fb.subject_edges(Image.fromarray(a)),["bottom"])

    def test_prior_and_joint_validation(self):
        info=fb.prior(self.image,self.k,self.body)
        metrics=fb.joint_metrics(self.k,info,[0,0,160,220],220)
        self.assertEqual(metrics["status"],"measured")
        pose=self.k.copy()
        pose[13:15,1]=362
        self.assertIn("leg segments",fb.joint_metrics(pose,info,[0,0,160,220],220)["issues"])
        pose[15,2]=0
        self.assertEqual(fb.joint_metrics(pose,info,[0,0,160,220],220)["status"],"uncertain")
        self.k[15:17,1]=182
        self.assertFalse(fb.prior(self.image,self.k,self.body)["pose"]["known_ankles"])

    def test_retry_changes_geometry_and_prompt(self):
        self.k[13:17,2]=0
        report={}
        def render(folder,tasks):
            Image.open(folder/"padded.png").save(folder/"extended.png")
        def review(original,candidate,box,edges,info,reviews,**kwargs):
            if not reviews:
                reviews.append(dict(joints=dict(ankle_y=280)))
                raise ValueError("thin legs")
            return original,dict(overlap=1.)
        with tempfile.TemporaryDirectory() as f,patch.object(repair,"join_extension",review):
            fb.outpaint(self.image,Path(f),self.body,self.k,None,render,2,report,limit=3,side=448)
            a,b=report["corrections"]
            self.assertTrue(b["accepted"])
            self.assertGreater(b["target_px"],a["target_px"])
            self.assertIn("fuller calves",b["prompt"])
            self.assertTrue((Path(f)/a["file"]).is_file())

    def test_stops_without_publishing_a_rejection(self):
        report={}
        def render(folder,tasks):
            self.image.save(folder/"extended.png")
        with tempfile.TemporaryDirectory() as f,patch.object(repair,"join_extension",side_effect=ValueError("height")):
            output=fb.outpaint(self.image,Path(f),self.body,self.k,None,render,42,report,limit=2,side=512)
            self.assertIs(output,self.image)
            self.assertEqual(len(report["corrections"]),2)
            self.assertFalse(report["extended"])
            self.assertNotIn("extension",report)
            self.assertEqual(report["extension_error"],"height")

    def test_bad_hem_reframes_without_retargeting_the_bones(self):
        self.k[13:17,2]=0
        report={}
        anchors=[]
        def render(folder,tasks):
            with Image.open(folder/"padded.png") as im:
                im.save(folder/"extended.png")
        def review(original,candidate,box,edges,info,reviews,**kwargs):
            anchors.append(dict(info["pose"]))
            if not reviews:
                reviews.append(dict(seams=[dict(broken=True,error_px=45.)],
                                    joints=dict(ankle_y=100.)))
                raise ValueError("Contour mismatch at bottom edge")
            return original,dict(overlap=1.)
        with tempfile.TemporaryDirectory() as tmp,patch.object(repair,"join_extension",review):
            fb.outpaint(self.image,Path(tmp),self.body,self.k,None,render,17,report,limit=2,side=896)
        first,second=report["corrections"]
        self.assertTrue(report["extended"])
        self.assertTrue(second["reframed"])
        self.assertEqual(first["bad_seams"][0]["error_px"],45.)
        self.assertNotEqual(first["box"],second["box"])
        self.assertEqual(first["seed"],second["seed"])
        self.assertEqual(anchors[0],anchors[1])

    def test_guard_wrong_device(self):
        with self.assertRaises(ValueError):
            fb.LocalEditor(2)


if __name__=="__main__":
    unittest.main()
