"""Registration and occlusion checks for independently generated clothes."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from portrait_body import Stance
from portrait_foundation import anchors, attach, project, registration, torso


class Foundation(unittest.TestCase):
    def setUp(self):
        self.k=np.zeros((17,4))
        self.k[0]=[100,28,.9,1]
        for i,y,w in zip((1,3,5,7,9,11,13,15),(22,25,52,91,121,130,182,230),
                         (13,22,42,59,71,30,32,34)):
            self.k[i:i+2,:3]=[[100-w/2,y,.91],[100+w/2,y,.95]]
        self.body=np.full((260,200,4),[70,80,96,255],np.uint8)
        self.coat=np.zeros_like(self.body)
        self.coat[48:149,79:121]=[200,140,10,255]
        self.parts={"topwear":self.coat}

    def test_similarity_resists_wrong_wrist(self):
        transform=np.array([[1.1,-.04,10],[.04,1.1,23.]])
        dst=self.k.copy()
        dst[:,:2]=project(self.k,transform)
        dst[9,:2]+=[36,54]
        recovered,rms=registration(self.k,dst)
        self.assertLess(rms,.01)
        np.testing.assert_allclose(project(self.k,recovered),project(self.k,transform),atol=.22)

    def test_small_eyes_use_consistent_observed_legs_never_a_cropped_guess(self):
        stance=Stance(52,127,230,100,8,True,148,waist=108,rib_center=100)
        points=self.k[:,:2]
        result=anchors(stance,points,self.k,self.k)
        self.assertEqual(result.hip,130.)
        self.assertEqual(result.shoulder_span,42.)
        self.assertEqual(result.unit,8.)
        for i,axis,value in [(15,2,.10),(16,1,195),(6,1,24),(12,0,45)]:
            altered=self.k.copy()
            altered[i,axis]=value
            with self.assertRaises(ValueError):
                anchors(stance,points,self.k,altered)
        cropped=Stance(52,127,230,100,8,False,None,waist=108,rib_center=100,cropped=True)
        with self.assertRaises(ValueError):
            anchors(cropped,points,self.k,self.k)
        legs=self.k.copy()
        legs[13,1]=136
        with self.assertRaises(ValueError):
            anchors(stance,legs[:,:2],legs,legs)

    def test_missing_torso_or_rotated_body_falls_back(self):
        for bad in [np.zeros_like(self.k),self.k[:12],self.k.copy()]:
            if len(bad)==17 and bad.any():
                bad[:,0]=self.k[:,1]
                bad[:,1]=self.k[:,0]
            with self.assertRaises(ValueError):
                registration(self.k,bad)

    def test_only_the_opaque_interior_can_occlude_a_dress_opening(self):
        self.coat[68:90,90:97,3]=90
        core=torso(self.body,self.parts,self.k[:,:2],np.eye(2,3),13)
        self.assertGreater(core[104,99,3],200)
        self.assertFalse(core[68:90,90:97,3].any())
        self.assertFalse(core[:50,:,3].any())
        self.assertFalse(core[:,79,3].any())
        self.coat[:]=0
        with self.assertRaises(ValueError):
            torso(self.body,self.parts,self.k[:,:2],np.eye(2,3),13)

    def test_fitting_attaches_to_same_record_and_fails_closed_on_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            body=folder/"body-base.png"
            outfit=folder/"outfit.png"
            for ary,path in [(self.body,body),(self.coat,outfit)]:
                Image.fromarray(ary).save(path)
            digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
            record=dict(accepted=True,body=dict(sha256=digest(body),landmarks=self.k.tolist()),
                        design=dict(height=165,build="balanced"),outfit_sha256=digest(outfit),
                        landmarks=self.k.tolist())
            (folder/"design.json").write_text(json.dumps(record),encoding="utf8")
            stance=Stance(52,127,230,100,13,True,148,waist=108,rib_center=100)
            p=SimpleNamespace(structure=SimpleNamespace(k=self.k),body_frame=SimpleNamespace(stance=stance))
            layer,info=attach(folder,p,self.parts)
            self.assertTrue(info["bound"])
            self.assertAlmostEqual(p.body_frame.stance.hip,130.)
            self.assertAlmostEqual(p.body_frame.stance.knee_y,182.)
            self.assertEqual(info["core_px"],np.count_nonzero(layer[:,:,3]))
            outfit.write_bytes(b"replaced")
            with self.assertRaises(ValueError):
                attach(folder,p,self.parts)
