"""Accessory contours must move with their original part."""
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from PIL import Image

from portrait_cutline import recover_rim, saved_parts


class Cutline(unittest.TestCase):
    def test_pinholes_use_reconstructed_pigment_not_the_original_badge(self):
        from portrait_cutline import seal_dropped_paint
        source=np.full((384,410,4),255,np.uint8)
        source[92:152,82:160,:3]=[5,12,20]
        bare=np.full_like(source,[246,242,235,255])
        bare[112:116,93:99]=[1,9,30,41]
        self.assertEqual(seal_dropped_paint(source,bare),24)
        self.assertTrue((bare[112:116,93:99,:3]>230).all())
        self.assertEqual(seal_dropped_paint(source,bare),0)

    def test_actual_air_gaps_exterior_and_non_uniform_edges_survive(self):
        from portrait_cutline import seal_dropped_paint
        source=np.full((384,410,4),255,np.uint8)
        bare=source.copy()
        bare[10:15,:5]=0
        bare[40:90,110:180]=0
        source[112:116,93:99]=0
        bare[112:116,93:99]=0
        bare[200:202,203:210]=0
        bare[194:200,198:214,:3]=0
        before=bare.copy()
        self.assertEqual(seal_dropped_paint(source,bare),0)
        self.assertTrue(np.array_equal(bare,before))

    def test_removed_art_is_invisible_to_rgb_encoder_and_keeps_subpixel_hair(self):
        from portrait_cutline import condition_image
        with tempfile.TemporaryDirectory() as tmp:
            prepared=[]
            for i,color in enumerate(([235,0,60],[0,60,255])):
                path=Path(tmp)/f"plate{i}.png"
                rgb=np.zeros((525,72,4),np.uint8)
                rgb[:,:,:3]=color
                rgb[49:497,9:39]=[87,136,199,255]
                rgb[253:260,39:41]=[180,45,32,1]
                Image.fromarray(rgb).save(path)
                self.assertGreater(condition_image(path),0)
                with Image.open(path) as im:
                    prepared.append(np.array(im))
                active=rgb[:,:,3]>0
                np.testing.assert_array_equal(prepared[-1][active],rgb[active])
                np.testing.assert_array_equal(prepared[-1][:,:,3],rgb[:,:,3])
                self.assertEqual(condition_image(path),0)
            np.testing.assert_array_equal(*prepared)

    def setUp(self):
        self.under=np.empty((448,460,4),np.uint8)
        self.under[:]=[170,181,216,255]
        self.insignia=np.zeros_like(self.under)
        cv2.circle(self.insignia,(212,214),19,(247,229,148,255),7)
        self.art=self.under.copy()
        cv2.circle(self.art,(212,214),19,(35,27,46,255),10)
        covered=self.insignia[:,:,3]>0
        self.art[covered]=self.insignia[covered]

    def test_claim_ring_ink_but_not_hair(self):
        self.under[:,213]=self.art[:,213]=[99,97,128,255]
        immutable=self.under.copy()
        count=recover_rim(self.insignia,self.art,self.under)
        self.assertGreater(count,100)
        self.assertEqual(self.insignia[214,212,3],0)
        self.assertEqual(self.insignia[214,213,3],0)
        self.assertTrue(np.all(self.insignia[205:221,213,3]==0))
        np.testing.assert_array_equal(self.under,immutable)
        self.assertLess(np.mean(self.insignia[self.insignia[:,:,3]>0,0]),240.)

    def test_hold_neighbour_already_assigned_to_another_part(self):
        before=self.insignia.copy()
        occupied=np.zeros(before.shape[:2],bool)
        occupied[:214]=True
        self.assertGreater(recover_rim(self.insignia,self.art,self.under,occupied),0)
        np.testing.assert_array_equal(before[:214],self.insignia[:214])

    def test_no_change_for_near_identical_underpaint_or_bad_registration(self):
        expected=self.insignia.copy()
        self.assertFalse(recover_rim(self.insignia,self.art,self.art))
        self.assertFalse(recover_rim(self.insignia,self.art[6:],self.under))
        np.testing.assert_array_equal(expected,self.insignia)

    def test_migrate_without_editing_old_source_or_expanding_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)
            for k,val in (("dressed",self.art),("underpaint",self.under),("AutoHead01",self.insignia)):
                Image.fromarray(val).save(f/(k+".png"))
            manifest=dict(automatic=True,parts=[dict(name="AutoHead01",anchor="autohead")])
            original=(f/"AutoHead01.png").read_bytes()
            self.assertIn("AutoHead01",saved_parts(f,manifest))
            self.assertEqual(original,(f/"AutoHead01.png").read_bytes())
            self.assertFalse(saved_parts(f,manifest))
