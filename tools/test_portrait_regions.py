"""Cross-check decorative detail locations independently from the global vote."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import portrait_garment_review as review
from portrait_outfit_regions import edit_area, regions


class Regions(unittest.TestCase):
    def setUp(self):
        self.photo=Image.new("RGB",(260,430),"white")
        self.pose=dict(centers=[[131,y] for y in (60,100,148,185,194,284,380)])
        self.item="소맷단과 옷자락의 금색 별 자수"
        self.detail=[[1,"소맷단","cuffs","gold star thread on cuffs"],
                     [1,"옷자락","hem","gold stars embroidered at the lower hem"]]

    def coat(self,y):
        layer=np.zeros((430,260,4),np.uint8)
        layer[80:y,75:182,3]=255
        layer[194:385,101:119,3]=255
        layer[194:385,139:157,3]=255
        layer[183:350,43:46,3]=255
        return regions(Image.fromarray(layer),self.pose)

    def test_joint_length_not_affected_by_an_unrelated_wisp(self):
        thigh=self.coat(240)
        self.assertAlmostEqual(240,thigh["hem"],delta=2)
        self.assertFalse(thigh["lengths"]["kneeLength"])
        self.assertTrue(thigh["lengths"]["thighLength"])
        self.assertTrue(self.coat(287)["lengths"]["kneeLength"])
        self.assertTrue(self.coat(335)["lengths"]["calfLength"])
        self.assertIsNone(self.coat(180)["hem"])

    def test_correct_cuff_does_not_excuse_missing_hem_or_get_repainted(self):
        areas=self.coat(284)
        with patch.object(review,"_ask",side_effect=[[[1,"both",1]],self.detail,[2,"stars"],[1,"plain"]]):
            votes,checks=review.inspect(None,self.photo,[self.item],areas)
        self.assertEqual(votes,{self.item:0})
        self.assertEqual([i["vote"] for i in checks],[1,0])
        record=dict(regions=areas,locations=checks)
        mask=edit_area(self.photo.size,self.pose,record,[self.item])
        self.assertEqual(mask.getpixel((130,284)),255)
        self.assertEqual(mask.getpixel((130,185)),0)
        self.assertIsNone(edit_area(self.photo.size,self.pose,record,["other"]))

    def test_length_correction_reaches_target_but_preserves_head_and_shoes(self):
        areas=self.coat(230)
        item="무릎까지 내려오는 코트"
        with patch.object(review,"_ask",side_effect=[[[1,"long",1]],[[1,"무릎","kneeLength","coat at knees"]]]):
            votes,checks=review.inspect(None,self.photo,[item],areas)
        self.assertEqual(votes[item],0)
        mask=edit_area(self.photo.size,self.pose,dict(regions=areas,locations=checks),[item])
        self.assertEqual([mask.getpixel((130,y)) for y in [60,230,284,382]],[0,255,255,0])

    def test_grounding_excludes_hallucinated_lengths_and_mislabeled_shoes(self):
        cues=["long jacket","brown ankle boots","calf length skirt","넓은 소매"]
        values=[[1,"long","kneeLength","knee coat"],[2,"ankle","cuffs","ankle boots"],
                [2,"ankle","ankleLength","ankle boots"],[3,"calf","calfLength","calf length skirt"],
                [4,"star","hem","stars on hem"],[True,"long","waist","belt"],[["broken"]]]
        with patch.object(review,"_ask",return_value=values):
            self.assertEqual([c["item"] for c in review.locations(None,cues)],[cues[2]])
        with patch.object(review,"_ask",side_effect=[[[1,"body",1]],self.detail,[2,"stars"],["incomplete"]]):
            votes,_=review.inspect(None,self.photo,[self.item],self.coat(284))
        self.assertEqual(votes[self.item],-1)


if __name__=="__main__":
    unittest.main()
