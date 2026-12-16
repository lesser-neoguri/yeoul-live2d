"""Small deterministic head-space fixtures for overlaps and hair ink."""
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

import portrait_fringe as fringe
import portrait_detail
import portrait_stack


class Occlusion(unittest.TestCase):
    def test_brow_fill_samples_real_strands_not_the_dark_brow(self):
        shape=(95,84)
        yy,xx=np.mgrid[:95,:84]
        evidence=np.ones(shape,np.float32)
        evidence[47:52]=0.
        full=np.ones_like(evidence)
        original=np.zeros(shape+(3,),np.float32)
        original[:]=[185.,170.,203.]
        original[:,35:39]-=30.
        original[47:52]=[0.,0.,0.]
        base=np.zeros_like(original)
        base[:]=[182.,175.,204.]
        repaired=fringe._continue_paint(original,base.copy(),full,full,evidence,full,80.)
        self.assertLess(repaired[49,36,1],153.)
        self.assertGreater(repaired[49,36,1],128.)
        self.assertGreater(repaired[49,30,1],165.)
        np.testing.assert_array_equal(repaired[evidence==1],base[evidence==1])
        # No hair below the brow. Preserve the paint instead of copying
        # colours from the skin into new moving strands.
        partial=(yy<52).astype(np.float32)
        stopped=fringe._continue_paint(original,base.copy(),partial,partial,evidence,full,80.)
        np.testing.assert_array_equal(stopped,base)

    def test_restore_tips_only_bridges_a_supported_brow(self):
        skin=np.full((96,80,4),[250,217,193,255],np.uint8)
        hair=np.zeros_like(skin)
        colour=[174,78,123,255]
        hair[:60,:52]=colour
        src=skin.copy()
        src[:60,:52]=colour
        hair[27:60,26:33]=0
        src[27:60,44:49]=skin[0,0]  # An actual opening next door.
        hair[27:60,44:49]=0
        brow=np.zeros(skin.shape[:2],bool)
        brow[39:43]=True
        src[brow]=[25,30,40,255]
        clear=~brow
        clear[50:67,18:34]=False
        src[50:67,18:34]=[58,65,186,255]
        fringe.restore_tips(hair,skin,src,clear,brow,55.)
        self.assertGreater(hair[40,29,3],230)
        self.assertGreater(hair[40,29,0],140)
        self.assertGreater(hair[45,29,3],230)
        self.assertEqual(int(hair[54,29,3]),0)
        self.assertFalse(hair[30:60,44:49,3].any())
        self.assertFalse(hair[39:43,53:,3].any())

    def test_ambiguous_registration_does_not_create_forehead_holes(self):
        skin=np.full((92,90,4),[249,226,220,255],np.uint8)
        hair=np.zeros_like(skin)
        hair[:72,15:75]=[233,212,215,255]
        src=skin[:,:,:3].copy()
        src[:72,15:75]=[230,212,213]
        src[50:74:2,15:76:2]=[251,236,226]
        vis=np.ones(src.shape[:2],np.float32)
        guide=fringe.StrandGuide(src,(0,0,90,92),vis,hair,skin,65.)
        mask=guide.shape[:,:,0]
        self.assertLess(float(mask[35:71,:11].max()),.25)
        self.assertGreater(float(mask[35:68,19:70].min()),.75)
        self.assertLess(float(mask[77:].max()),.25)

    def test_drop_detached_haze_but_keep_wisps_and_source_ink(self):
        alpha=np.zeros((36,55),np.uint8)
        alpha[:30,3:10]=255
        alpha[29,10:19]=8  # Fine connected tip
        alpha[3:25,24:26]=12
        alpha[10,24]=110  # Broken residue
        alpha[6:28,32]=86  # Consistent translucent stroke
        alpha[7:28,41]=16
        source=np.zeros_like(alpha)
        source[8,41]=200  # Ink in the original
        expected=alpha.copy()
        expected[:,24:26]=0
        self.assertEqual(fringe.remove_detached_haze(alpha,source),1)
        np.testing.assert_array_equal(alpha,expected)
        self.assertEqual(fringe.remove_detached_haze(alpha,source),0)

    def test_recover_original_separations_and_preserve_highlights(self):
        # Source has two narrow fringe tips; the matte merged their ends.
        hair=np.zeros((34,36,4),np.uint8)
        hair[:26,3:33]=[212,199,230,255]
        face=np.full_like(hair,[243,221,208,255])
        src=np.where(hair[:,:,3:]!=0,hair[:,:,:3],face[:,:,:3])
        src[21:26,16:19]=face[21:26,16:19,:3]
        src[7:10,6:14]=[248,245,254]
        visible=np.ones(src.shape[:2],np.float32)
        guide=fringe.StrandGuide(src,(0,0,36,34),visible,hair,face,30.)
        edge=fringe.Contour(hair,30.,skin=face)
        edge.guide=guide
        part=dict(x=3,y=0,rgba=hair[:,:33][:,3:].copy())
        edge.register(part)
        sample=edge.texture(part,part["rgba"])
        self.assertGreater(sample[8,6,1],234)
        high=cv2.resize(sample,(120,136)).astype(np.float32)
        edge.finish(part,high)
        self.assertLess(high[97,57,3],30.)
        self.assertGreater(high[97,38,3],240.)
        self.assertGreater(high[97,76,3],240.)

    def test_source_never_stamps_an_occluded_eye_on_a_lock(self):
        hair=np.full((30,30,4),[110,80,77,255],np.uint8)
        src=hair[:,:,:3].copy()
        src[10:14,6:22]=[70,44,53]
        clear=np.ones((30,30),np.float32)
        clear[9:15,5:23]=0
        c=fringe.Contour(hair,18.)
        c.guide=fringe.StrandGuide(src,(0,0,30,30),clear,hair,None,18.)
        part=dict(x=0,y=0,rgba=hair.copy())
        c.register(part)
        sample=c.texture(part,part["rgba"])
        np.testing.assert_array_equal(sample,hair)
        high=cv2.resize(sample,(90,90)).astype(np.float32)
        c.finish(part,high)
        np.testing.assert_allclose(high[30:42,18:66],np.broadcast_to(hair[0,0],(12,48,4)),atol=1)

    def test_rim_does_not_darken_solid_silver_hair(self):
        hair=np.full((44,44,4),[216,205,228,255],np.uint8)
        hair[28:]=0
        face=np.full_like(hair,[248,223,204,255])
        src=np.where(hair[:,:,3:]!=0,hair[:,:,:3],face[:,:,:3])
        clear=np.ones(hair.shape[:2],np.float32)
        contour=fringe.Contour(hair,32.,skin=face)
        contour.guide=fringe.StrandGuide(src,(0,0,44,44),clear,hair,face,32.,clear)
        part=dict(x=0,y=0,rgba=hair.copy(),sr=True)
        contour.register(part)
        high=cv2.resize(hair,(176,176)).astype(np.float32)
        contour.finish(part,high)
        # Inside the correction band, several pixels before the outer stroke.
        self.assertGreater(contour.guide.shape[25,22,1],.8)
        np.testing.assert_allclose(high[101,88,:3],src[25,22],atol=2.)
        edge=high[108:114,88]
        self.assertLess(edge[edge[:,3]>160,:3].mean(1).min(),src[25,22].mean()-12.)
        self.assertLess(high[120,88,3],5.)

    def test_only_a_connected_stroke_crosses_the_eye_mask(self):
        a=np.ones((40,48),np.float32)
        clear=a.copy()
        clear[12:31]=0.
        rgb=np.full((40,48,3),218.,np.float32)
        rgb[:27,8]=159.
        rgb[16:23,31]=59.
        rgb[20,16:29]=16.
        line=fringe._crossing_ink(rgb,clear,a,38.)
        self.assertGreater(line[22,8],12.)
        self.assertEqual(line[12:31,14:].max(),0.)

    def test_hidden_streaks_borrow_hair_colour_without_copying_the_collar(self):
        coat=np.full((64,64,4),[160,160,160,255],np.float32)
        clear=np.ones(coat.shape[:2],np.float32)
        clear[30:]=0.
        src=np.full_like(coat[:,:,:3],[176,160,193])
        src[:,24:30]=[139,126,158]
        src[30:]=[228,58,44]
        paint,trust=fringe._rear_paint(src,coat,clear,np.ones_like(clear),42.)
        self.assertGreater(trust[39,26],.7)
        self.assertGreater(paint[39,26,2]-paint[39,26,1],19.)
        self.assertGreater(paint[39,19].mean()-paint[39,26].mean(),18.)
        self.assertLess(np.ptp(paint[31:43,26,0]),3.)

    def test_pale_collar_does_not_redirect_silver_locks(self):
        # The collar and the hair have essentially the same hue. A colour
        # threshold alone would carry the lapel seam into the rear cel.
        y,x=np.indices((140,160))
        hair=np.full((140,160,4),[207,204,225,255],np.float32)
        clear=(y<64).astype(np.float32)
        for slope in (-.36,.32,.58):
            original=np.full((140,160,3),[209,207,224],np.float32)
            original[abs(x-80-(y-64)*slope)<3.5]=[145,140,161]
            original[64:]=[219,218,237]
            plain,_=fringe._rear_paint(original,hair,clear,np.ones_like(clear),58.)
            original[(y>=64)&(abs(y-92-(x-80)*.6)<2)]=[142,139,162]
            paint,t=fringe._rear_paint(original,hair,clear,np.ones_like(clear),58.)
            # Changing only hidden ink must not change a single hair texel.
            np.testing.assert_allclose(paint,plain,atol=.01)
            self.assertLess(abs(np.argmin(paint[88,:,0])-80-slope*24),2.5)
            self.assertGreater(t[88,80],.87)
            self.assertLess(paint[88,round(80+slope*24),0],176.)
            self.assertTrue(np.isfinite(paint).all())
            self.assertLess(t[-1].max(),.001)

    def test_hair_transport_cannot_jump_a_gap(self):
        src=np.full((130,90,3),[142,82,75],np.float32)
        alpha=np.ones(src.shape[:2],np.float32)
        alpha[58:62]=0.
        clear=np.zeros_like(alpha)
        clear[:56]=1.
        _,confidence=fringe._hair_extension(src,alpha,clear,50.)
        self.assertGreater(confidence[57,42],.90)
        self.assertLess(confidence[63:].max(),.001)

    def test_drop_only_new_detached_paint(self):
        orig=np.zeros((28,30),np.uint8)
        orig[:10,5:20]=255
        orig[14:19,10:13]=33
        orig[13:26,23:25]=160  # an isolated wisp already in the original
        alpha=orig.astype(np.float32)
        alpha[14:19,10:13]=242
        alpha[9:25,5:7]=242   # a fine but connected tip
        fringe.keep_rooted(alpha,orig,np.ones_like(alpha))
        self.assertFalse(alpha[14:19,10:13].any())
        self.assertTrue((alpha[13:26,23:25]==160).all())
        self.assertTrue((alpha[9:25,5:7]==242).all())

    def test_both_screen_sides_and_unobstructed_eye(self):
        p=SimpleNamespace(unit=24.,slope=0.)
        left=np.zeros((52,71,4),np.uint8)
        left[23:32,13:25,3]=255
        right=np.roll(left,24,axis=1)
        for key,art,cx in (("L",left,19),("R",right,43)):
            images={"eyewhite-r":left,"eyewhite-l":right,"front hair":art}
            p.curtains=fringe.eye_regions(images,p)
            self.assertEqual([q["side"] for q in p.curtains],[key])
            x=np.array([cx,cx])
            y=np.array([27.,-20.])
            self.assertEqual(fringe.sweep(p,x,y)[1][0],0.)
            dx,dy=fringe.sweep(p,x,y,turn=.8)
            self.assertLess(dy[0],-.12)
            self.assertEqual(dy[1],0.)
            self.assertGreater(dx[0],0.)
            self.assertLess(fringe.sweep(p,x,y,swing=-.4)[0][0],0.)
        images["front hair"]=np.zeros_like(left)
        self.assertFalse(fringe.eye_regions(images,p))

    def test_new_eye_cover_is_pose_dependent_and_neutral_is_unchanged(self):
        p=SimpleNamespace(w=90,unit=25,registration=None,slope=0.)
        def project(kind,x,y,a,b):
            return np.column_stack((x+(6*a if kind=="Fringe" else 0.),-y))/p.w
        p.project=project
        eye=np.zeros((90,90,4),np.uint8)
        eye[40:48,37:48]=255
        hair=np.zeros_like(eye)
        hair[:43,28:37]=255
        hair[43:47,28:37]=255
        p.curtains=fringe.eye_regions({"front hair":hair,"eyewhite-r":eye},p)
        x=np.array([42.])
        y=np.array([44.])
        self.assertEqual(len(p.curtains),1)
        np.testing.assert_allclose(fringe.sweep(p,x,y),0.)
        np.testing.assert_allclose(fringe.sweep(p,x,y,turn=-1.),0.)
        self.assertLess(fringe.sweep(p,x,y,turn=1.)[0][0],-.08)

    def test_opaque_dark_fringe_over_an_eye_survives_cleanup(self):
        p=SimpleNamespace(unit=32.,face_box=(0,0,80,48))
        skin=np.full((48,80,4),[239,194,163,255],np.uint8)
        hair=np.zeros_like(skin)
        hair[:29,14:34]=[26,20,51,255]
        eye=np.zeros_like(skin)
        eye[22:31,15:33,3]=255
        visible=skin.copy()
        visible[:29,14:34]=hair[:29,14:34]
        images={"face":skin,"front hair":hair,"eyewhite-r":eye,"eyewhite-l":np.roll(eye,32,axis=1)}
        portrait_stack.clean_fringe(images,p,visible)
        self.assertTrue((hair[22:29,15:33,3]==255).all())
        self.assertEqual(fringe.eye_regions(images,p)[0]["side"],"L")

    def test_highlight_stays_attached_through_both_matte_passes(self):
        skin=np.full((150,160,4),[253,249,246,255],np.uint8)
        hair=np.zeros_like(skin)
        hair[:,30:112]=[192,70,127,255]
        # The light stripe touches the silhouette and has a peach tint.
        # Its colour is closer to skin than to the global hair colour.
        hair[55:85,81:112]=[255,234,248,255]
        hair[100:120,106:112]=[224,98,144,255]
        original=skin.copy()
        original[:,30:112]=hair[:,30:112]
        original[55:85,81:112]=[253,229,235,255]
        original[100:120,106:112]=skin[100:120,106:112]
        zero=np.zeros_like(skin)
        p=SimpleNamespace(unit=105.,face_box=(0,0,160,150))
        images={"face":skin,"front hair":hair,"eyewhite-r":zero,"eyewhite-l":zero}
        portrait_stack.clean_fringe(images,p,original)
        self.assertGreater(hair[66,105,3],249)
        self.assertLess(hair[110,110,3],20)
        self.assertEqual(int(hair[66,112,3]),0)
        clean=fringe.Contour(hair,p.unit,skin=skin,protected=p.front_support)
        self.assertGreater(clean.hair[66,105,1],225)
        clear=np.ones(hair.shape[:2],np.float32)
        g=fringe.StrandGuide(original[:,:,:3],(0,0,160,150),clear,hair,skin,p.unit,
                             clear,p.front_support)
        self.assertGreater(g.shape[66,105,0],.97)
        self.assertLess(g.shape[110,110,0],.1)
        self.assertEqual(float(p.front_support[66,115]),0.)

    def test_two_covered_eyes_do_not_double_lift_on_tilted_heads(self):
        e=dict(width=18,height=9,x=20.,y=23.,gain=1.)
        p=SimpleNamespace(unit=35.,slope=-.16,curtains=[e])
        x=np.linspace(12,62,26)
        y=23.+p.slope*(x-20.)
        def lift():
            return fringe.sweep(p,x,y,turn=.72,pitch=-.36,swing=.2)[1]
        left=lift()
        p.curtains=[dict(e,x=55.,y=23.+35*p.slope)]
        right=lift()
        p.curtains.append(e)
        np.testing.assert_allclose(lift(),np.minimum(left,right))

    @patch.dict(os.environ,{"YEOUL_FACE_SR_OFF":"1"})
    def test_contour_without_gpu_or_registered_original(self):
        p=SimpleNamespace(face_box=(0,0,40,40),unit=25.)
        a=np.zeros((30,30,4),np.uint8)
        a[7:23,8:22]=[177,160,218,255]
        a[13,15]=0
        c=fringe.Contour(a,p.unit)
        piece=dict(x=0,y=0,name="FrontHair01",rgba=a.copy())
        detail=portrait_detail.enhance(p,None,[piece],None,contours={"FrontHair":c})
        self.assertEqual(detail["isolated_features"],0)
        self.assertEqual(c.filled,1)
        self.assertEqual(piece["density"],2)
        self.assertGreater(piece["texels"][26,30,3],250)
        self.assertLess(piece["texels"][0,0,3],1)

    def test_pinholes_preserve_parting_and_long_opening(self):
        a=np.full((24,26),255,np.uint8)
        a[4,4]=0
        a[8:19,14]=0
        a[:2,20]=0
        fill=fringe.fill_pinholes(a,48)
        self.assertTrue(fill[4,4])
        self.assertEqual(int(fill.sum()),1)
        opaque=np.full_like(a,255)
        self.assertTrue(fringe.fill_pinholes(a,48,opaque)[12,14])
        opaque[8:19,14]=0
        self.assertFalse(fringe.fill_pinholes(a,48,opaque)[12,14])

    def test_coincident_cut_has_no_black_seam(self):
        rgba=np.zeros((21,32,4),np.uint8)
        rgba[3:18,3:29]=[173,174,182,255]
        contour=fringe.Contour(rgba,28)
        locks=[dict(x=x,y=0,rgba=rgba[:,x:x+18].copy()) for x in (0,14)]
        for piece in locks:
            contour.register(piece)
        for i,part in enumerate(locks):
            high=cv2.resize(part["rgba"],(90,105)).astype(np.float32)
            contour.finish(part,high)
            x=80 if i==0 else 10
            np.testing.assert_allclose(high[52,x],[173,174,182,255],atol=1.)
            self.assertLess(high[16,x,0],high[52,x,0])
            self.assertLess(high[3,x,3],1)

    def test_recover_only_matching_unsplit_iris_without_flipping_gaze(self):
        raw=np.full((10,10,4),255,np.uint8)
        raw[:,:,:3]=[182,138,92]
        a,b=[dict(name="iris"+s,rgba=raw.copy(),
                  texels=cv2.resize(raw,(60,60))) for s in ("L","R")]
        b["texels"][23:38,22:30,:3]=30
        overlap=[dict(side="L",coverage=.81)]
        self.assertIsNone(fringe.recover_iris([a,b,dict(name="pupilL")],overlap))
        a["rgba"][:,:,:3]=[92,138,182]
        self.assertIsNone(fringe.recover_iris([a,b],overlap))
        a["rgba"]=raw.copy()
        self.assertIsNone(fringe.recover_iris([a,b],overlap+[dict(side="R",coverage=.7)]))
        self.assertEqual(fringe.recover_iris([a,b],overlap),"L")
        self.assertLess(a["texels"][30,25,0],50)
        self.assertGreater(a["texels"][30,35,0],150)
        self.assertTrue((a["texels"][:,:,3]==255).all())
