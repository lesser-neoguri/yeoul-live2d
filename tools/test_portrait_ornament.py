"""Small parts, line ownership and the profile revealed when hidden."""
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

import portrait_cutline as cutline
import portrait_ornament as ornament
import portrait_pins as pins
from portrait_repair import head_components


class OrnamentInk(unittest.TestCase):
    def setUp(self):
        self.raw=np.full((330,330,4),[85,78,122,255],np.uint8)
        self.under=self.raw.copy()
        self.raw[90:139,122:161]=[228,157,43,255]
        self.cut=self.raw.copy()
        self.cut[:,:,3]=0
        self.cut[90:139,122:161,3]=255
        self.cut[139:153,135:155,3]=255

    def test_exterior_tip_needs_connection_and_preserves_other_owners(self):
        src=np.zeros_like(self.raw)
        base=src.copy()
        base[126:240,99:222]=[220,141,189,255]
        cut=src.copy()
        cut[40:126,85:245]=[161,86,103,255]
        src[:]=cut
        cv2.fillConvexPoly(src,np.int32([[105,40],[124,40],[112,29]]),(130,67,75,255))
        src[28:33,164:181]=[123,50,196,255]
        src[38:40,124:130]=[201,210,230,255]
        ownership=cut[:,:,3].copy()
        ownership[38:40,124:130]=255
        result=ornament.finish_contact(cut,src,base,ownership)
        self.assertGreater(result["exterior_px"],70)
        self.assertEqual(result["crossing_px"],0)
        np.testing.assert_array_equal(cut[33,112],src[33,112])
        self.assertFalse(cut[28:33,164:181,3].any())
        self.assertFalse(cut[38:40,124:130,3].any())

    def test_contact_inside_needs_enclosure_and_different_colour(self):
        src=self.raw.copy()
        src[70:190,85:245]=[228,157,43,255]
        cut=src.copy()
        cut[:,:,3]=0
        cut[70:190,85:245,3]=255
        cut[110:119,113:123,3]=0
        cut[110:119,155:165,3]=0
        cut[70:84,211:222,3]=0
        base=self.under.copy()
        base[110:119,155:165]=src[110:119,155:165]
        occupied=cut[:,:,3].copy()
        result=ornament.finish_contact(cut,src,base,occupied)
        self.assertEqual(result["exterior_px"],0)
        self.assertGreaterEqual(result["crossing_px"],90)
        self.assertEqual(cut[114,117,3],255)
        self.assertFalse(cut[110:119,155:165,3].any())
        self.assertFalse(cut[70:84,211:222,3].any())

    def test_contrasting_pin_does_not_borrow_a_stripe_of_hair(self):
        art=self.raw.copy()
        bare=self.under.copy()
        self.assertGreater(ornament.trim_spill(self.cut,self.raw,self.under),210)
        self.assertTrue(np.all(self.cut[92:136,123:160,3]==255))
        self.assertTrue(np.all(self.cut[141:153,135:155,3]==0))
        np.testing.assert_array_equal(art,self.raw)
        np.testing.assert_array_equal(bare,self.under)

    def test_monochrome_and_displaced_underpaint_are_unchanged(self):
        before=self.cut.copy()
        self.assertEqual(ornament.trim_spill(self.cut,self.raw,self.raw),0)
        self.assertEqual(ornament.trim_spill(self.cut,self.raw,self.under[:-1]),0)
        np.testing.assert_array_equal(self.cut,before)

    def test_inset_gem_is_not_an_exterior_spill(self):
        self.raw[100:112,129:138]=self.under[100:112,129:138]
        self.cut[100:112,129:138]=self.under[100:112,129:138]
        ornament.trim_spill(self.cut,self.raw,self.under)
        self.assertTrue(np.all(self.cut[102:110,131:136,3]==255))

    def test_migration_retrims_old_studio_packages_without_changing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for name,array in [('dressed',self.raw),('underpaint',self.under),('Clip',self.cut)]:
                Image.fromarray(array).save(p/(name+'.png'))
            spec=dict(automatic=True,parts=[dict(anchor="autohead",name="Clip",rim_pixels=1)])
            data=(p/'Clip.png').read_bytes()
            change=cutline.saved_parts(p,spec)
            self.assertEqual(change["Clip"][150,140,3],0)
            self.assertEqual((p/'Clip.png').read_bytes(),data)
            self.assertFalse(cutline.saved_parts(p,spec))

    def test_do_not_chop_long_ribbon_at_its_thinnest_section(self):
        label=np.zeros((800,600),np.uint8)
        label[80:104,300:328]=1
        label[306:331,133:156]=1
        cv2.line(label,(312,92),(143,318),1,2)
        masks=list(head_components(label,600))
        self.assertEqual(len(masks),1)
        np.testing.assert_array_equal(masks[0],label)


class Profile(unittest.TestCase):
    def setUp(self):
        self.art=np.zeros((400,400,4),np.uint8)
        self.art[48:360,103:300]=[185,129,137,255]
        self.cut=np.zeros_like(self.art[:,:,3])
        self.cut[66:99,140:172]=255
        self.bare=self.art.copy()
        self.bare[36:66,150:174]=[104,123,165,255]
        self.bare[209:230,108:117]=0

    def test_keep_original_jaw_and_no_invented_ears_for_a_hairpin(self):
        result=cutline.preserve_silhouette(self.art,self.bare,self.cut)
        self.assertGreater(result["removed_overflow_px"],0)
        self.assertGreater(result["restored_edge_px"],0)
        self.assertFalse(self.bare[40,152,3])
        np.testing.assert_array_equal(self.bare[222,109],self.art[222,109])

    def test_real_headdress_is_allowed_to_reveal_a_new_outline(self):
        cutline.preserve_silhouette(self.art,self.bare,self.cut,self.cut)
        self.assertEqual(self.bare[42,154,3],255)
        np.testing.assert_array_equal(self.bare[224,109],self.art[224,109])

    def test_lost_hair_next_to_moving_pin_does_not_bring_pin_colour_back(self):
        self.art[self.cut>0]=[42,78,234,255]
        self.bare[71:91,133:150]=0
        original=self.bare.copy()
        n=cutline.seal_interior(self.art,self.bare,self.cut,self.cut)
        self.assertGreater(n,82)
        self.assertGreater(self.bare[81,137,3],240)
        self.assertLess(self.bare[81,137,2],152)
        np.testing.assert_array_equal(self.bare[205:],original[205:])

    def test_true_background_and_hands_are_not_repainted(self):
        before=self.bare.copy()
        self.assertFalse(cutline.seal_interior(self.art,self.bare,self.cut,None))
        np.testing.assert_array_equal(before,self.bare)
        self.assertFalse(cutline.seal_interior(self.art,self.bare,self.cut,self.cut))


class HeadProfile(unittest.TestCase):
    def test_backing_across_two_removable_masks_preserves_external_edges(self):
        src=np.zeros((512,600,4),np.uint8)
        src[54:361,130:442]=[166,72,104,255]
        base=src.copy()
        crown=np.zeros(src.shape[:2],"uint8")
        crown[69:184,112:412]=255
        held=np.zeros_like(crown)
        held[249:334,328:462]=255
        src[184:249,343:379]=0
        src[184:239,162:191]=0
        base[164:224,107:159]=[233,101,167,255]
        cutline.constrain_head(src,base,cv2.max(crown,held),crown,held)
        self.assertTrue((base[184:249,343:379,3]==255).all())
        self.assertEqual(base[190,175,3],0)
        self.assertEqual(base[178,122,3],0)

    def test_large_headpiece_will_not_shift_a_visible_tip_or_clip_a_hand(self):
        raw=np.zeros((600,640,4),np.uint8)
        crown=np.zeros((600,640),np.uint8)
        held=crown.copy()
        cv2.rectangle(raw,(130,90),(410,380),(197,88,133,255),-1)
        cv2.fillPoly(raw,[np.int32([[263,92],[330,41],[347,92]])],(203,83,151,255))
        cv2.rectangle(crown,(155,90),(410,139),255,-1)
        cv2.rectangle(held,(414,190),(539,276),255,-1)
        plate=raw.copy()
        plate[:90]=0
        cv2.fillPoly(plate,[np.int32([[234,94],[303,23],[335,94]])],(193,82,147,255))
        plate[199:228,410:452]=[250,200,140,255]
        hold=plate[199:228,410:452].copy()
        info=cutline.constrain_head(raw,plate,cv2.max(crown,held),crown,held,peaks=True)
        self.assertEqual(info["matched_peaks"],1)
        self.assertEqual(int(plate[:40,:,3].max()),0)
        self.assertGreater(plate[46,328,3],191)
        np.testing.assert_array_equal(plate[199:228,410:452],hold)

    def test_no_change_without_a_detachable_head_piece(self):
        src=np.zeros((300,300,4),np.uint8)
        plate=np.full_like(src,255)
        before=plate.copy()
        self.assertFalse(cutline.constrain_head(src,plate,src[:,:,3],None))
        np.testing.assert_array_equal(plate,before)


class SmallPartRecovery(unittest.TestCase):
    def setUp(self):
        self.raw=np.full((640,640,4),[218,119,155,255],np.uint8)
        self.raw[220:244,198:226]=[44,28,41,255]
        self.labels=np.zeros((320,320),np.uint8)
        self.labels[110:122,103:111]=1
        self.diff=np.zeros_like(self.labels)
        self.diff[110:122,99:113]=150
        self.inputs=[("head",self.labels.copy())]

    def seg(self,arr,queries,marks,score=.951):
        self.assertEqual(arr.shape,(512,512,4))
        self.assertEqual(len(queries),len(marks))
        selected=arr[:,:,0]<91
        return (np.broadcast_to(np.where(selected,1.,-1.).astype("f"),(len(marks),1,512,512)),
                np.full((len(marks),1),score))

    def test_subcrop_recovers_only_a_verified_object(self):
        parts,patches,review=pins.restore(self.inputs,self.raw,self.labels,self.diff,self.seg)
        self.assertEqual(len(parts),1)
        self.assertEqual(len(review["accepted"]),1)
        self.assertIn(0,patches)
        self.assertGreater(parts[0][1].sum(),self.labels.sum())
        np.testing.assert_array_equal(self.inputs[0][1],self.labels)
        area,alpha=patches[0]
        self.assertEqual(self.raw[area].shape[:2],alpha.shape)
        self.assertTrue(((alpha>0)&(alpha<1)).any())

    def test_oversized_band_recovers_a_changed_pin_only(self):
        labels=np.zeros_like(self.labels)
        labels[88:140,74:160]=1
        before=labels.copy()
        confidence={"views":[{"hair_ornament":.92}]}
        parts,details,review=pins.restore([],self.raw,labels,self.diff,self.seg,traits=confidence)
        self.assertEqual(review["local_queries"],1)
        self.assertEqual(len(details),1)
        self.assertEqual(parts[0][0],"head")
        self.assertLess(parts[0][1].sum(),.10*labels.sum())
        self.assertTrue(np.all(parts[0][1][labels==0]==0))
        np.testing.assert_array_equal(labels,before)

    def test_broad_unconfirmed_or_unstable_edits_do_not_detach(self):
        labels=np.zeros_like(self.labels)
        labels[88:140,74:160]=1
        for confidence,change,quality in ((.21,self.diff,.96),(.90,labels*129,.94),
                                          (.88,self.diff,.77),(.99,self.diff*0,.95)):
            with self.subTest(confidence=confidence):
                def predict(im,p,mark):
                    return self.seg(im,p,mark,quality)
                parts,details,review=pins.restore([],self.raw,labels,change,predict,
                    traits={"views":[{"hair_ornament":confidence}]})
                self.assertFalse(parts or details or review["accepted"])

    def test_unmarked_expression_does_not_turn_into_a_new_accessory(self):
        blank=self.labels*0
        for mask,diff in ((blank,self.diff),(self.labels,blank)):
            parts,extra,review=pins.restore([],self.raw,mask,diff,self.seg)
            self.assertFalse(parts or extra or review['accepted'])

    def test_disconnected_plate_fragment_becomes_its_own_object(self):
        old=self.labels.copy()
        old[40:66,97:200]=1
        parts,_,review=pins.restore([("head",old)],self.raw,self.labels,self.diff,self.seg)
        self.assertEqual(len(parts),2)
        self.assertEqual(review["accepted"][0]["index"],1)
        self.assertTrue(np.all(parts[0][1][40:66,97:200]))
        self.assertFalse((parts[0][1]&parts[1][1]).any())
        self.assertTrue(np.all(old[110:122,103:111]))

    def test_untrusted_predictions_and_missing_gpu_keep_the_global_cuts(self):
        def unavailable(*_):
            raise RuntimeError("GPU unavailable")
        for predictor in (unavailable,lambda *a:self.seg(*a,score=.56)):
            parts,patches,info=pins.restore(self.inputs,self.raw,self.labels,self.diff,predictor)
            self.assertFalse(patches)
            self.assertFalse(info["accepted"])
            np.testing.assert_array_equal(parts[0][1],self.labels)
