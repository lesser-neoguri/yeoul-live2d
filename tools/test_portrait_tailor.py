"""CPU regression tests for stature, pose acceptance and wardrobe reuse."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import portrait_tailor as tailor
import portrait_garment_review as review
from portrait_design import Design


def person():
    pixels=np.zeros((240,160,4),np.uint8)
    pixels[20:220,69:91]=[90,78,70,255]
    joints=np.zeros((133,4))
    for i,y,w in zip(tailor.INDICES,(36,60,85,108,112,160,206),(9,31,43,49,22,20,20)):
        joints[i:i+2,:3]=[[80-w/2,y,.91],[80+w/2,y,.90]]
    joints[31,:3]=[80,49,.9]
    return Image.fromarray(pixels),joints


class BodyShape(unittest.TestCase):
    def setUp(self):
        self.art,self.points=person()
        prep=patch.object(tailor,"PREPARE",side_effect=lambda im,mode:(self.art,None))
        prep.start()
        self.addCleanup(prep.stop)
        self.pose=tailor.measure(self.art,lambda im:self.points)[2]

    def test_requested_height_changes_ratio_and_fit_without_losing_feet(self):
        self.assertEqual([],self.pose["issues"])
        self.assertEqual(.11,self.pose["waist"])
        short=Design(145,"soft","coat")
        tall=Design(205,"slim","shirt")
        a,b=[tailor.reshape(self.art,self.pose,q,(160,240)) for q in (short,tall)]
        self.assertLess(b[1]["hip_target"],a[1]["hip_target"])
        self.assertLess(b[1]["width_targets"][0],a[1]["width_targets"][0])
        for sample in [a,b]:
            column=np.asarray(sample[0])[:,80,0]
            self.assertGreater(column[0],249)
            self.assertGreater(column[-1],249)
            self.assertEqual(np.count_nonzero(np.diff((column<180).astype(int))),2)
        for args in [(144,"slim","coat"),(182,"armour","coat"),(174,"balanced","   ")]:
            with self.assertRaises(ValueError): Design(*args)

    def test_collar_opens_after_chin_and_latent_mask_starts_earlier(self):
        hard=np.array(tailor.cloth_mask(self.art,self.pose))
        latent=np.array(tailor.cloth_mask(self.art,self.pose,latent=True))
        self.assertEqual(int(hard[:50].max()),0)
        self.assertGreater(int(latent[48,80]),0)
        self.assertEqual(int(hard[55,80]),255)
        self.assertFalse(hard[:,0].any())

    def test_opposite_wrist_slips_do_not_cancel(self):
        altered=self.points.copy()
        altered[9,0]-=15
        altered[10,0]+=15
        other=tailor.measure(self.art,lambda im:altered)[2]
        np.testing.assert_equal(self.pose["centers"],other["centers"])
        shifts=tailor.joint_offsets(self.points,altered,200)
        issues,dist=tailor.compare(self.pose,other,shifts)
        self.assertIn("keep the same wrists position",issues)
        self.assertAlmostEqual(dist["wrists"],.075)
        self.assertEqual(dist["hips"],0.)

    def test_invalid_pose_is_not_used(self):
        missing=self.points.copy()
        missing[10,2]=0.
        pose=tailor.measure(self.art,lambda im:missing)[2]
        self.assertTrue(pose["issues"])
        with self.assertRaises(ValueError):
            tailor.reshape(self.art,pose,Design(165,"balanced","jacket"))
        missing[6,0]=float("nan")
        for bad in [missing,np.zeros((2,3)),None]:
            with self.assertRaises(ValueError):
                tailor.measure(self.art,lambda im:bad)

    def test_repeat_dress_uses_accepted_body_exactly_and_retries_worst_joint(self):
        calls=[]
        class Editor:
            def __init__(self,gpu):
                self.gpu=gpu
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def __call__(self,folder,tasks):
                task=tasks[0]
                calls.append((self.gpu,task))
                with Image.open(folder/task["source"]) as base:
                    im=base.convert("RGB")
                    im.paste((150,12,171),(65,50,95,221))
                    im.save(folder/task["output"])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            img=root/"original.png"
            self.art.save(img)
            design=Design(165,"balanced","purple coat")
            prior=dict(accepted=True,design=design.report(),
                       body=dict(pose=self.pose,landmarks=self.points[:17].tolist(),transform={},
                                 sha256=tailor._fingerprint(img)))
            rec=root/"record.json"
            rec.write_text(json.dumps(prior),encoding="utf8")
            bad=self.points.copy()
            bad[9:11,0]+=[-22,22]
            new_points=iter([bad,self.points])
            stage=root/"trial"
            info=tailor.fit(img,stage,design,31,fitted_record=rec,detect=lambda im:next(new_points),editor=Editor)
            self.assertEqual(info["chosen_attempt"],2)
            self.assertEqual([x for x,_ in calls],[0,0])
            self.assertIn("wrists",calls[1][1]["prompt"])
            self.assertEqual(img.read_bytes(),(stage/"body-base.png").read_bytes())
            self.assertFalse(np.array_equal(np.array(Image.open(stage/"outfit.png")),
                                            np.array(Image.open(stage/"fitted.png"))))
            tailor.stage(stage,root)
            self.assertEqual(img.read_bytes(),(root/"fitting/body-base.png").read_bytes())
            with self.assertRaises(ValueError):
                tailor.reuse_body(img,rec,Design(164,"balanced","jacket"))
            (stage/"outfit.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                tailor.stage(stage,root)


class Review(unittest.TestCase):
    def test_use_exact_requested_details_and_require_complete_votes(self):
        items=["금색 단추","파란 코트"]
        self.assertEqual(items,review.phrases("금색 단추가 달린 파란 코트",items+["없던 무늬","금색 단추",None]))
        with patch.object(review,"_ask",return_value=[[1,"missing",0],[2,"blue",1]]):
            self.assertEqual(review.review(None,None,items),dict(zip(items,(0,1))))
        for bad in [[[1,"",1]],[[1,"",True],[2,"",1]],[[1,"",0],[1,"",1]],None]:
            with patch.object(review,"_ask",return_value=bad):
                self.assertEqual(review.review(None,None,items),{})

    def test_prefer_matching_review_over_missing_or_unavailable(self):
        previous=tailor.costume_rank({"button":0},{"hip":.001})
        verified=tailor.costume_rank({"button":1},{"hip":.009})
        self.assertLess(verified,previous)
        self.assertLess(previous,tailor.costume_rank({},{}))
