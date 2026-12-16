"""Projected accessory crossings and neck continuity on unrelated canvases."""
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

import portrait_curl as curl
from portrait_finish import finish


class Curls(unittest.TestCase):
    def example(self,scale=1):
        shape=(180,195,4)
        front=np.zeros(shape,np.uint8)
        hat=np.zeros_like(front)
        cv2.rectangle(hat,(32,6),(172,56),(217,235,245,255),-1)
        cv2.rectangle(front,(46,53),(153,120),(77,38,102,255),-1)
        cv2.ellipse(front,(85,56),(19,27),0.,180.,352.,(77,38,102,255),6)
        def up(im):
            return cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
        front,hat=map(up,(front,hat))
        ref=np.where(front[:,:,3:]>60,front,hat)
        return dict(headwear=hat,**{"front hair":front}),SimpleNamespace(
            unit=54*scale,cx=98*scale,cy=113*scale,registered_front=front.copy()),ref

    def test_moving_arch_above_hat_is_one_lock_at_two_resolutions(self):
        for scale in (1,2):
            images,p,ref=self.example(scale)
            hat_alpha=images["headwear"][:,:,3].copy()
            pieces=curl.separate(images,p,ref,7)
            self.assertEqual(len(pieces),1)
            part=pieces[0]
            self.assertEqual(part["parent"],7)
            self.assertEqual(part["group"],("Hair","Crown"))
            self.assertGreater(part["rgba"][29*scale-part["y"],85*scale-part["x"],3],242)
            self.assertEqual(images["front hair"][29*scale,85*scale,3],0)
            np.testing.assert_array_equal(images["headwear"][:,:,3],hat_alpha)
            pts=np.array([[85.,29.],[70.,52.]])*scale
            neutral,_=part["deform"](pts,dict.fromkeys(part["params"],0))
            np.testing.assert_array_equal(neutral,pts)
            bent,_=part["deform"](pts,dict(zip(part["params"],[.65,100.])))
            self.assertGreater(float(np.linalg.norm(bent[0]-pts[0])),.2)

    def test_hat_in_front_is_not_repainted(self):
        images,p,ref=self.example()
        hat=images["headwear"].copy()
        ref=np.where(hat[:,:,3:]>0,hat,ref)
        self.assertFalse(curl.separate(images,p,ref,4))
        np.testing.assert_array_equal(images["headwear"],hat)
        np.testing.assert_array_equal(images["front hair"],p.registered_front)
        self.assertFalse(curl.separate(images,p,None,4))


class NeckSeam(unittest.TestCase):
    def test_outline_is_not_printed_between_matching_patches(self):
        def make(name,width,height,x,y,rgb,scale):
            a=np.full((height,width,4),(*rgb,255),np.uint8)
            return dict(name=name,x=x,y=y,rgba=a,texels=cv2.resize(a,(width*scale,height*scale)))
        neck=make("neck",34,28,18,4,(221,174,153),3)
        cloth=make("topwear",64,27,0,20,(215,168,150),2)
        cloth["texels"][:5,79:85,:3]=[49,25,99]
        original=cloth["texels"].copy()
        report=finish([neck,cloth],(50,68),55,100,[])
        self.assertGreater(report["fabric"]["neck_tone_texels"],1)
        self.assertGreater(int(cloth["texels"][0,54,0]),218)
        np.testing.assert_array_equal(cloth["texels"][2,81,:3],original[2,81,:3])
        np.testing.assert_array_equal(cloth["texels"][16,55],original[16,55])
