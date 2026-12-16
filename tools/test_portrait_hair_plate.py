"""Rear-hair registration, occlusion and contour regressions."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_hair_plate import covering_layers, fidelity, guided, occluded, register_edge, underpaint
from portrait_hair_edge import fair_edge, resolve_rim, restore_wisp_pigment


class FrontHairPlate(unittest.TestCase):
    def test_tinted_gap_can_cross_what_was_an_opaque_lock(self):
        for pigment, paper in (((127,64,55),(202,230,253)),((32,48,35),(252,236,215))):
            source=np.full((96,110,4),(*pigment,255),np.uint8)
            edit=source[:,:,:3].copy()
            # A freshly drawn gap has a short opaque-looking paper shadow
            # on one side. Its print is more than 24 RGB units from paper.
            edit[31:65,47:54]=paper
            edit[31:64,54:56]=np.array(paper)-26
            new=np.dstack((edit,source[:,:,3]))
            new[31:65,47:54,3]=0
            self.assertGreater(resolve_rim(source,new,paper,edit),0)
            self.assertLess(new[40,54,3],30)
            self.assertLess(np.linalg.norm(new[40,54,:3].astype(float)-pigment),22)
            np.testing.assert_array_equal(new[35:57,62:100],source[35:57,62:100])
            self.assertFalse(new[31:65,47:54,3].any())

    def test_retain_matching_hair_highlights_and_internal_strokes(self):
        image=np.zeros((96,128,4),np.uint8)
        image[:,18:80]=[63,37,28,255]
        image[:,78:80]=[202,226,244,255]
        image[:,16:17]=[33,28,27,71]
        paper=(199,229,255)
        for bg in [paper,(238,238,238)]:
            result=image.copy()
            result[39:44,45:55]=[195,222,247,255]
            before=result.copy()
            self.assertEqual(resolve_rim(image,result,bg,result[:,:,:3]),0)
            np.testing.assert_array_equal(before,result)

    def test_coverage_smoothing_preserves_ink_and_one_pixel_strand(self):
        y,x=np.indices((156,154))
        filled=(x<37+y*.35)
        art=np.zeros((*x.shape,4),np.uint8)
        art[filled]=[145,75,60,255]
        art[:,:9]=[210,110,70,255]
        art[:,104]=[75,50,39,218]
        old=art.copy()
        self.assertGreater(fair_edge(art),60)
        before,after=[a[:,:100,3].sum(axis=1)/255. for a in (old,art)]
        self.assertLess(np.std(np.diff(after)),np.std(np.diff(before))*.6)
        self.assertLess(abs(np.mean(after-before)),.1)
        np.testing.assert_array_equal(art[:,101:],old[:,101:])
        np.testing.assert_array_equal(art[:,:25],old[:,:25])

    def test_one_pixel_dark_wisp_recovers_colour_without_changing_opacity(self):
        art=np.zeros((90,124,4),np.uint8)
        art[:,10:34]=[35,44,40,255]
        art[42,34:102]=[26,37,32,149]
        paper=np.array([251,235,214],np.float32)
        a=art[:,:,3:]/255.
        edit=np.rint(art[:,:,:3]*a+paper*(1.-a)).astype(np.uint8)
        mixed=np.dstack((edit,art[:,:,3]))
        before=mixed.copy()
        self.assertGreater(restore_wisp_pigment(art,mixed,paper,edit),50)
        self.assertLess(np.linalg.norm(mixed[42,70,:3].astype(float)-art[42,70,:3]),3.)
        np.testing.assert_array_equal(mixed[:,:,3],before[:,:,3])
        np.testing.assert_array_equal(mixed[:,:34],before[:,:34])
        # An opaque coloured accent occupying a different alpha profile
        # must not inherit the pigment of the old wisp.
        new=art.copy()
        new[42,34:102]=[218,140,188,255]
        hold=new.copy()
        restore_wisp_pigment(art,new,paper,new[:,:,:3])
        np.testing.assert_array_equal(new,hold)

    def test_wisp_root_can_have_new_opacity_but_not_new_paper_colour(self):
        art=np.zeros((64,80,4),np.uint8)
        art[:,1:25]=[28,40,33,255]
        art[30:32,25:55]=[30,38,34,149]
        paper=np.array([252,235,213],np.float32)
        mixed=art.copy()
        mixed[31,24,3]=203
        a=mixed[:,:,3:]/255.
        edit=np.rint(mixed[:,:,:3]*a+paper*(1.-a)).astype(np.uint8)
        mixed[:,:,:3]=edit
        # A new opaque specular next to the wisp is paint, not spill.
        mixed[29,24,:3]=edit[29,24]=[225,235,254]
        before=mixed.copy()
        restore_wisp_pigment(art,mixed,paper,edit)
        self.assertLess(np.linalg.norm(mixed[31,24,:3].astype(float)-art[31,24,:3]),14.)
        np.testing.assert_array_equal(mixed[29,24],before[29,24])
        np.testing.assert_array_equal(mixed[:,:,3],before[:,:,3])

    def test_shortcut_for_blank_and_opaque_layers(self):
        for a in (0,255):
            img=np.full((43,63,4),a,np.uint8)
            self.assertEqual(fair_edge(img),0)


class RearHairPlate(unittest.TestCase):
    def test_body_coordinates_are_mapped_back_to_level_hair_space(self):
        # One point (x,y) in level head space maps to (80-y,x+3) on the body.
        # The single body mark at (56,19) must meet the hair at (16,24).
        with tempfile.TemporaryDirectory() as tmp:
            art=Path(tmp)
            Image.new("RGBA",(8,8),(20,31,90,255)).save(art/"topwear.hd.png")
            Image.new("RGBA",(4,4),(210,70,22,255)).save(art/"jaw.png")
            Image.new("RGBA",(12,12),(170,140,10,255)).save(art/"topwearReturnL.png")
            layers=[dict(name="topwear",density=2,origin=[54,17],body_grid="BodySpine"),
                    dict(name="jaw",density=1,origin=[11,16]),
                    dict(name="topwearReturnL",density=1,origin=[8,9],hidden=True)]
            meta=dict(layers=layers,head_to_canvas=[[0,-1,80],[1,0,3]])
            result=covering_layers(art,meta,[8,9],2,(48,48,4))
            self.assertEqual(result[30,16].tolist(),[20,31,90,255])
            self.assertEqual(result[17,9].tolist(),[210,70,22,255])
            self.assertEqual(result[1,1,3],0)

    def test_arm_in_rear_cel_excluded_without_removing_twin_colour(self):
        src=np.zeros((240,200,4),np.uint8)
        src[16:220,22:172]=[85,38,30,255]
        src[16:220,129:164]=[202,107,189,255]
        src[96:148,77:118]=[30,66,124,255]
        body=np.zeros_like(src)
        body[70:160,62:169]=[30,66,124,255]
        mask=occluded(src,body)
        self.assertTrue(mask[98:142,82:113].all())
        self.assertFalse(mask[80:150,137:161].any())
        fix=underpaint(src,mask)
        np.testing.assert_array_equal(fix[~mask],src[~mask])
        np.testing.assert_array_equal(fix[:,:,3],src[:,:,3])
        self.assertLess(fix[120,98,2],60)
        self.assertFalse(occluded(src,np.zeros_like(body)).any())
        self.assertFalse(occluded(src,np.full_like(body,255)).any())

    def test_front_shading_check_ignores_ink_but_rejects_a_repaint(self):
        src=np.full((240,224,4),(156,111,164,255),np.uint8)
        src[:,:30,3]=0
        fine=src.copy()
        fine[:,:30,:3]=0
        fine[:,130:131,:3]=33
        self.assertLess(fidelity(src,fine)["median_rgb"],2)
        fine[:,118:192,:3]=244
        with self.assertRaisesRegex(ValueError,"shading drift"):
            fidelity(src,fine)

    def test_shadowed_collar_has_registered_ink_despite_colour_change(self):
        hair=np.zeros((355,371,4),np.uint8)
        hair[28:335,10:348]=[113,58,43,255]
        hair[128:226,88:134]=[139,89,72,255]
        hair[131:218,90:93]=[66,40,28,255]
        # Similar muted pigment in the same spatial zone, no matching edge.
        hair[156:224,214:255]=[139,89,72,255]
        coat=np.zeros_like(hair)
        coat[128:270,88:319]=[241,226,203,255]
        coat[131:218,90:93]=[103,80,64,255]
        cut=occluded(hair,coat)
        self.assertTrue(cut[142:212,96:128].all())
        self.assertFalse(cut[163:208,218:241].any())

    def test_fill_respects_transparent_valleys_and_long_edge_ink(self):
        plate=np.full((151,237,4),(171,95,75,255),np.uint8)
        plate[:,:21]=[90,224,120,0]
        plate[:,21]=[41,19,19,235]
        plate[21:139,22:129]=[202,219,122,255]
        mask=np.zeros(plate.shape[:2],bool)
        mask[21:139,22:129]=True
        corrected=underpaint(plate,mask)
        np.testing.assert_array_equal(corrected[~mask],plate[~mask])
        np.testing.assert_array_equal(corrected[:,:,3],plate[:,:,3])
        self.assertGreater(int(corrected[83,51,0]),140)
        self.assertLess(int(corrected[83,51,1]),110)

    def test_tiny_colour_match_requires_foreground_evidence(self):
        src=np.zeros((520,500,4),np.uint8)
        src[10:485,12:462]=[86,54,118,255]
        src[240:246,310:316]=[239,141,4,255]
        body=np.zeros_like(src)
        body[205:320,285:361]=[239,141,4,255]
        self.assertTrue(occluded(src,body)[242,312])
        body[205:320,285:361]=[64,64,130,255]
        self.assertFalse(occluded(src,body)[242,312])

    def test_qwen_edit_permission_is_strongest_behind_arms(self):
        alpha=np.zeros((256,256),np.uint8)
        alpha[65:190,40:220]=255
        mask=np.zeros_like(alpha,bool)
        mask[95:123,40:65]=True
        strength=np.array(guided(alpha,mask))
        self.assertEqual(strength[115,41],255)
        self.assertEqual(strength[115,148],255)
        self.assertLess(strength[115,219],150)
        self.assertLess(strength[115,254],60)

    def test_translucent_tip_does_not_inherit_paper_or_restore_skin(self):
        src=np.zeros((160,160,4),np.uint8)
        src[7:154,11:135]=[181,133,169,255]
        src[18:140,10]=[116,62,97,121]
        src[79:97,67:86]=[202,131,120,255]
        edit=src.copy()
        edit[18:140,10]=[252,211,151,0]
        edit[79:97,67:86]=[216,182,196,255]
        edit[60:84,12]=[55,21,33,0]
        rear=np.zeros((160,160),bool)
        rear[60:84,12]=True
        register_edge(src,edit,rear,(201,232,255))
        np.testing.assert_array_equal(edit[23,10],src[23,10])
        np.testing.assert_array_equal(edit[83,75],[216,182,196,255])
        self.assertEqual(int(edit[71,12,3]),0)
        self.assertEqual(int(edit[25,0,3]),0)

    def test_opaque_paper_spot_restores_only_proven_pigment(self):
        src=np.full((192,212,4),(137,71,46,255),np.uint8)
        src[20:33,27:32]=[201,205,204,255]   # real pale highlight
        edit=src.copy()
        edit[61:86,46:66]=[175,164,166,255]    # paint shifted towards the matte
        edit[128:140,80:94]=[168,147,146,255]  # legitimately underpainted
        edit[144:160,30:50]=[200,95,28,255]   # warm non-matte streak
        mask=np.zeros(src.shape[:2],bool)
        mask[128:140,80:94]=True
        register_edge(src,edit,mask,(201,232,255))
        np.testing.assert_array_equal(edit[71,51],src[71,51])
        np.testing.assert_array_equal(edit[29,29],src[29,29])
        np.testing.assert_array_equal(edit[134,86],[168,147,146,255])
        np.testing.assert_array_equal(edit[147,37],[200,95,28,255])

    def test_new_valley_clears_backdrop_and_preserves_narrow_tip(self):
        src=np.full((200,212,4),(210,140,162,255),np.uint8)
        src[:,140:]=0
        src[96:105,140:190]=[210,140,162,255]
        edit=src.copy()
        edit[92:135,88:103]=[203,224,249,255]
        edit[105:126,93:101,3]=0   # deep new opening
        edit[96:105,152:174,3]=0  # model also erased an outer strand
        edit[80:84,88:98]=[51,28,37,255]
        before=edit.copy()
        register_edge(src,edit,None,(201,232,255))
        self.assertLess(edit[96,95,3],27)
        np.testing.assert_array_equal(edit[113,99,3],0)
        self.assertGreater(int(edit[97,162,3]),193)
        np.testing.assert_array_equal(edit[82,96],before[82,96])

    def test_paper_not_used_as_highlight_between_two_locks(self):
        src=np.full((160,160,4),(110,56,42,255),np.uint8)
        src[56:74,80:84]=[127,89,81,216]
        edit=src.copy()
        edit[56:74,80:84]=[185,190,204,255]
        register_edge(src,edit,None,(201,232,255))
        self.assertLess(int(edit[67,82,2]),94)
