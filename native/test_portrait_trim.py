import unittest

import cv2
import numpy as np

from portrait_trim import follow_edge, ribbon_paint
from portrait_straps import fill_straps, sleeve_ties


class TrimTest(unittest.TestCase):
    def test_strap_return_stays_under_the_owning_arm(self):
        for flip in (False,True):
            cloth=np.zeros((120,120,4),np.uint8)
            face=cloth.copy()
            face[:35,10:110,3]=255
            cloth[52:93,22:31]=(60,42,96,255)
            sleeve=np.zeros_like(cloth)
            sleeve[80:,29:43]=(128,134,182,255)
            original=cloth.copy()
            original[sleeve[:,:,3]>0]=sleeve[sleeve[:,:,3]>0]
            cloth[55:90,24:29]=0
            if flip:
                cloth,original,sleeve=[a[:,::-1].copy() for a in (cloth,original,sleeve)]
            parts={"topwear":cloth,"face":face,"handwear":sleeve}
            depth={}
            self.assertGreater(fill_straps(parts,original,depth),0)
            return_mask=depth["strap_underlap"][:,:,3]>0
            self.assertGreater(return_mask.sum(),10)
            self.assertFalse(np.any(return_mask&(sleeve[:,:,3]==0)))
            self.assertFalse(np.any(return_mask&(cloth[:,:,3]>100)))

    def test_hollow_strap_only_takes_unclaimed_source_paint(self):
        cloth=np.zeros((120,120,4),np.uint8)
        face=cloth.copy()
        face[:35,10:110,3]=255
        cloth[52:93,22:31]=(60,42,96,255)
        original=cloth.copy()
        cloth[55:90,24:29]=0
        parts={"topwear":cloth,"face":face}
        self.assertEqual(fill_straps(parts,cloth.copy()),0)
        self.assertEqual(fill_straps(dict(parts,legwear=original),original),0)
        self.assertEqual(fill_straps(parts,original),175)
        np.testing.assert_array_equal(cloth,original)

    def test_sleeve_tail_needs_both_attachment_and_return(self):
        arm=np.zeros((160,160,4),np.uint8)
        arm[10:140,67:80,3]=255
        tie=np.zeros_like(arm)
        cv2.line(tie,(64,40),(52,71),(44,37,51,220),2)
        cv2.line(tie,(52,71),(67,101),(44,37,51,220),2)
        rear=tie.copy()
        cuff=np.zeros_like(arm)
        pieces={"handwear-r":arm,"back hair":rear}
        extra=[(dict(anchor="cuffL",name="bow",group="Dress"),cuff)]
        self.assertFalse(sleeve_ties(pieces,rear,tie,extra,45))
        cuff[30:40,62:72,3]=255
        short=tie.copy()
        short[78:]=0
        self.assertFalse(sleeve_ties(pieces,rear,short,extra,45))
        self.assertIn("bow",sleeve_ties(pieces,rear,tie,extra,45))
        self.assertEqual(rear[71,52,3],0)
        np.testing.assert_array_equal(cuff[71,52],tie[71,52])

    def test_recover_clipped_ribbon_keeps_the_line_without_the_hair(self):
        old=np.full((34,42,4),[220,142,173,255],np.uint8)
        new=old.copy()
        mask=np.zeros(old.shape[:2],np.uint8)
        for y in range(len(new)):
            x=7+y//3
            new[y,x:x+11]=[190,227,248,255]
            new[y,[x,x+10]]=[95,74,81,255]
            mask[y,x-1:x+12]=1
        diff=cv2.absdiff(new,old)[:,:,:3].max(axis=2)
        loss=np.where(diff<25,50.,0.)
        result=ribbon_paint(mask,old,new,diff,loss)
        u=np.arange(len(new))
        x=7+u//3
        self.assertLess(result[u,x-1,3].mean(),60)
        self.assertGreater(result[u,x,3].mean(),170)
        self.assertLess(result[u,x,:3].mean(),110)
        np.testing.assert_array_equal(result[u,x+4],new[u,x+4])

    def test_do_not_guess_at_transparent_edges_or_tone_on_tone_trim(self):
        rng=np.random.default_rng(117)
        old=rng.integers(60,226,(29,31,4),dtype=np.uint8)
        old[:,:,3]=255
        new=old.copy()
        new[:,:,:3]+=13
        new[:8,:,:3]=0
        old[:8,:,3]=0
        area=np.zeros(old.shape[:2],np.uint8)
        area[2:25,5:25]=1
        error=cv2.absdiff(old[:,:,:3],new[:,:,:3]).max(axis=2)
        actual=ribbon_paint(area,old,new,error,error)
        np.testing.assert_array_equal(actual[:8],new[:8])
        np.testing.assert_array_equal(actual[12:],new[12:])

    def test_reduces_tooth_pattern_but_keeps_the_inside_and_seam(self):
        original=np.zeros((120,54,4),np.uint8)
        for y in range(120):
            edge=12+int(y%4==1)
            original[y,edge:42]=[180,222,233,255]
            original[y,edge:edge+2]=[68,58,86,255]
        original[40,24]=[251,13,188,255]
        support=np.ones(original.shape[:2],np.float32)
        support[:,31:]=0
        tex=original.copy()
        changed=follow_edge(tex,support,2)
        self.assertGreater(changed,10)
        np.testing.assert_array_equal(tex[:,23:],original[:,23:])
        self.assertLess(np.std(tex[8:-8,:20,3].sum(1)),.65*np.std(original[8:-8,:20,3].sum(1)))
        # Recessed pixels belong to the same stroke above and below the
        # notch. No coverage may be invented beyond that continuous line.
        self.assertTrue(np.all(tex[:, :12,3]==0))
        self.assertTrue(np.all(tex[9:-8:4,12,3]>128))
        self.assertTrue(np.all(tex[9:-8:4,12,:3]==[68,58,86]))

    def test_single_pixel_strokes_and_isolated_glints_remain_intact(self):
        tex=np.zeros((80,60,4),np.uint8)
        tex[12:65,23]=[55,67,46,255]
        tex[18,45]=[210,210,212,222]
        orig=tex.copy()
        follow_edge(tex,np.ones((80,60),np.float32),2)
        np.testing.assert_array_equal(tex,orig)
