"""Layer, texture and safety tests on small synthetic drawings, without a GPU."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import portrait_detail as hd
import portrait_stack as stack
from auto_export import bending_limit,mesh_for,visible_pigment
from validate_hair import texels


class HairStack(unittest.TestCase):
    def test_seam_paint_survives_wisp_padding_in_canvas_space(self):
        # A new strand can extend the atlas bounds by several texels but the
        # old underlap must stay at the original absolute coordinates.
        rgba=np.full((6,10,4),255,np.uint8)
        old=np.zeros((4,7),np.uint8)
        old[2:4,1:3]=255
        fill=np.array([41,27,60],np.uint8)
        part=dict(x=7,y=9,_seam_origin=(10,11),rgba=rgba,_seam=old,
                  _extension=np.tile(fill,(4,1)),texels=np.full((12,20,4),255,np.uint8))
        self.assertEqual(stack.restore_underlaps([part]),4)
        self.assertTrue(np.all(rgba[4:6,4:6,:3]==fill))
        self.assertEqual(np.sum(rgba[:,:,0]!=255),4)
        np.testing.assert_array_equal(part["texels"][9,9,:3],fill)
        self.assertTrue((part["texels"][:5]==255).all())
        self.assertFalse(any(k.startswith("_") for k in part))

    def test_opaque_overlap_does_not_replicate_a_free_tip(self):
        source=np.full((25,23,4),255,np.uint8)
        source[22:,:,:3]=80
        source[-1,:,3]=0
        left=np.indices(source.shape[:2])[1]<12
        parts=[dict(x=0,y=0,rgba=source.copy(),_owner=mask) for mask in (left,~left)]
        stack.underpaint(parts,30,source)
        self.assertGreater(parts[0]["rgba"][10,14,3],220)
        self.assertLess(parts[0]["rgba"][23,14,3],12)
        self.assertEqual(parts[1]["rgba"][23,14,3],255)
        self.assertGreater(stack.restore_underlaps(parts),0)

    def test_no_duplicate_locks_and_branch_inherits_depth(self):
        p=SimpleNamespace(cx=40,unit=20)
        def strand(name,zone,branch=None):
            return dict(name=name,root=[40,12],tip=[55,37],zone=zone,fixed=False,
                        branch_of=branch,interior=False,exposure=.55)
        locks=[strand("main","bangs"),strand("branch","temple","main"),strand("side","temple")]
        stack.band_locks(locks,p,False)
        self.assertEqual([k["name"] for k in locks],["side","main","branch"])
        self.assertEqual(locks[1]["band"],locks[2]["band"])
        self.assertGreater(locks[1]["offset"],locks[0]["offset"])

    def test_temple_and_rear_lining_without_face_bound_fringe(self):
        for skin,hair in [(222,36),(66,219)]:
            p=SimpleNamespace(w=100,h=100,unit=30,cx=50,cy=50,tails=None,jaw=None)
            face=np.zeros((100,100,4),np.uint8)
            back=np.zeros_like(face)
            bangs=np.zeros_like(face)
            face[20:81,20:81]=[skin]*3+[255]
            back[5:87,10:91]=[hair]*3+[255]
            bangs[12:41,18:45]=[hair]*3+[255]
            bangs[12:41,55:78]=[hair]*3+[255]
            ref=face.copy()
            ref[30:46,76:81]=back[30:46,76:81]
            # A lower cheek patch is not evidence for a second sideburn.
            ref[54:61,20:24]=back[54:61,20:24]
            images={"face":face,"front hair":bangs,"back hair":back}
            rear,front=stack.layers(images,p,ref,2,3)
            self.assertIn("HairLining",[k["name"] for k in rear])
            parts={k["name"]:k for k in front}
            self.assertIn("TempleCoverR",parts)
            self.assertNotIn("TempleCoverL",parts)
            self.assertNotIn("FringeLining",parts)
            self.assertEqual(parts["TempleCoverR"]["mask"],"jaw")
            _,no_reference=stack.layers(images,p,None,2,3)
            self.assertEqual(no_reference,[])
            self.assertEqual(parts["TempleCoverR"]["parent"],2)

    def test_releases_only_backed_ear_step_with_hair_in_source(self):
        p=SimpleNamespace(unit=40,cx=80,cy=70)
        base=np.zeros((140,160,4),np.uint8)
        face=base.copy()
        face[15:117,38:128]=[245,210,180,255]
        face[27:78,17:38]=[186,184,180,255]
        backing=base.copy()
        backing[:,:38]=[133,154,210,255]
        ear=base.copy()
        ear[70:89,32:40]=[228,155,125,255]
        ref=backing.copy()
        ref[ear[:,:,3]>0]=ear[ear[:,:,3]>0]
        def cut(b,r):
            images={"face":face.copy(),"ears-r":ear,"back hair":b,"front hair":base}
            return stack.release_temple(images,p,r),images["face"]
        self.assertEqual(cut(base,ref)[0],0)
        self.assertEqual(cut(backing,face)[0],0)
        n,trimmed=cut(backing,ref)
        self.assertGreater(n,20)
        self.assertEqual(trimmed[73,24,3],0)
        np.testing.assert_array_equal(trimmed[:,38:],face[:,38:])

    def test_inferred_far_ear_behind_hair_requires_source_evidence(self):
        p=SimpleNamespace(unit=24,cy=40,surface=SimpleNamespace(profile_blend=lambda s: 1. if s>0 else 0.))
        jaw=np.zeros((80,80,4),np.uint8)
        ear=jaw.copy()
        ear[34:45,60:71]=[240,128,110,255]
        hair=np.full_like(ear,[50,50,80,255])
        self.assertTrue(stack.behind_hair(ear,jaw,hair,hair,p,1))
        self.assertFalse(stack.behind_hair(ear,jaw,hair,ear,p,1))
        self.assertFalse(stack.behind_hair(ear,jaw,hair,hair,p,-1))

    def test_support_at_a_hidden_root_leaves_the_sky_clear(self):
        p=SimpleNamespace(w=240,h=200,cx=120,cy=100,unit=50,tails=True)
        images={key:np.zeros((p.h,p.w,4),np.uint8)
                for key in ("front hair","back hair","face","headwear")}
        back=images["back hair"]
        back[47:141,165:181]=[125,80,55,255]
        back[47:141,193:207]=[120,70,60,255]
        self.assertIsNone(stack.supported_roots(images,p))
        images["headwear"][68:94,170:202]=[101,150,203,255]
        colour,alpha=stack.supported_roots(images,p)
        self.assertGreater(alpha[80,186],.9)
        self.assertLess(int(colour[80,186,2]),90)
        self.assertEqual(alpha[118,186],0)
        layers,_=stack.layers(images,p,None,"parent","parent")
        self.assertEqual([x["name"] for x in layers],["SideRootR"])

    def test_pale_rear_root_meets_the_side_lock_but_not_the_forehead(self):
        p=SimpleNamespace(face_box=(20,12,132,154),unit=46.,cx=76,cy=98,jaw=None)
        skin=np.full((164,146,4),[226,205,204,255],np.uint8)
        back=np.full_like(skin,[184,188,213,255])
        front=np.zeros_like(skin)
        front[79:101,17:36]=back[79:101,17:36]
        layers={"face":skin,"back hair":back,"front hair":front}
        for hair in (True,False):
            ref=skin.copy()
            ref[:39]=back[:39]
            if hair:
                ref[20:99,16:38]=back[20:99,16:38]
            ref[front[:,:,3]>0]=back[front[:,:,3]>0]
            cap=stack.scalp_cap(layers,p,ref,2)
            atlas=np.zeros_like(skin)
            y,x=cap["y"],cap["x"]
            h,w=cap["rgba"].shape[:2]
            atlas[y:y+h,x:x+w]=cap["rgba"]
            self.assertEqual(atlas[82,22,3]>190,hair)
            self.assertFalse(atlas[63:,50:110,3].any())
            self.assertFalse(atlas[80:,118:,3].any())

    def test_cap_follows_a_side_root_copied_into_the_skin_plate(self):
        p=SimpleNamespace(face_box=(12,8,112,128),unit=40.,cx=62,cy=80,jaw=None)
        skin=np.full((144,124,4),[235,211,212,255],np.uint8)
        rear=np.full_like(skin,[183,191,209,255])
        front=np.zeros_like(skin)
        ref=skin.copy()
        ref[:26]=rear[:26]
        ref[20:55,12:31]=rear[20:55,12:31]
        # Both layers carry the same hair here. The open parting in
        # the middle and bare temple on the right must remain skin.
        skin[28:48,13:26]=rear[28:48,13:26]
        layers={"face":skin,"back hair":rear,"front hair":front}
        cap=stack.scalp_cap(layers,p,ref,2)
        x,y=cap["x"],cap["y"]
        h,w=cap["rgba"].shape[:2]
        cover=np.zeros(skin.shape[:2],np.uint8)
        cover[y:y+h,x:x+w]=cap["rgba"][:,:,3]
        self.assertGreater(cover[37,18],230)
        self.assertFalse(cover[31:,45:75].any())
        self.assertFalse(cover[31:,97:].any())

    def test_cap_uses_source_hair_and_covers_a_retracted_crown(self):
        p=SimpleNamespace(face_box=(16,10,84,90),unit=32.,cx=50,cy=58,jaw=lambda *args:None)
        skin=np.full((100,100,4),[238,220,218,255],np.uint8)
        back=np.full_like(skin,[197,181,206,255])
        bangs=np.zeros_like(skin)
        bangs[6:26,14:85]=back[6:26,14:85]
        bangs[12:47,16:24]=back[12:47,16:24]
        source=skin.copy()
        source[bangs[:,:,3]>0]=back[bangs[:,:,3]>0]
        layers={"face":skin,"front hair":np.zeros_like(bangs),"back hair":back}
        cap=stack.scalp_cap(layers,p,source,2,bangs)
        self.assertEqual((cap["mask"],cap["parent"]),("jaw",2))
        self.assertIs(cap["deform"],p.jaw)
        coverage=np.zeros_like(skin)
        y,x=cap["y"],cap["x"]
        h,w=cap["rgba"].shape[:2]
        coverage[y:y+h,x:x+w]=cap["rgba"]
        np.testing.assert_array_equal(coverage[14,50],back[14,50])
        self.assertEqual(coverage[34,18,3],255)
        self.assertEqual(coverage[34,50,3],0)
        self.assertFalse(coverage[50:,:,3].any())
        self.assertIsNone(stack.scalp_cap(layers,p,skin,2))

    def test_under_ornament_keeps_pigment_and_never_blocks_parting(self):
        rgb=np.broadcast_to([130.,88.,65.],(90,90,3)).copy()
        alpha=np.ones((90,90),np.float32)
        skin=np.full((90,90,4),[242,185,172,255],np.uint8)
        pin=np.zeros_like(skin)
        pin[2:70,6:74]=[27,64,135,255]
        alpha[10:17,9:15]=0.  # enclosed root under the pin
        rgb[alpha==0]=0.
        alpha[12:20,75:80]=0.  # exposed parting
        alpha[50:90,47:54]=0.  # open path to face
        alpha[19:40,23:46]=0.  # too large to infer
        stack.under_ornament(rgb,alpha,skin,pin,50.)
        self.assertEqual(alpha[12,12],1.)
        np.testing.assert_allclose(rgb[12,12],[130,88,65],atol=1.)
        self.assertEqual(alpha[14,78]+alpha[51,51]+alpha[29,39],0.)

    def test_packing_density_changes_uv_only(self):
        rgba=np.full((12,16,4),255,np.uint8)
        piece=dict(x=20,y=50,u=12,v=12,rgba=rgba)
        a,b=(mesh_for(dict(piece,density=n),256,3) for n in [1,4])
        np.testing.assert_array_equal(a.indices,b.indices)
        np.testing.assert_array_equal(a.verts,b.verts)
        for n,mesh in [(1,a),(4,b)]:
            alpha=np.zeros((256,256),np.uint8)
            alpha[12:12+12*n,12:12+16*n]=255
            ids,weights=texels(mesh.uvs,alpha,n)
            points=np.einsum("ij,ijk->ik",weights,mesh.verts[ids])
            np.testing.assert_allclose(points.mean(axis=0),[28,56],atol=.01)

    def test_fold_limit_uses_mesh_strain_not_global_translation(self):
        piece=dict(x=10,y=20,cell=3,rgba=np.full((16,16,4),255,np.uint8))
        def shift(x,v):
            return x+v["a"]*12,1
        def fold(x,v):
            return x-x*[2*v["a"],0],1
        self.assertEqual(bending_limit(piece,shift,["a"],1.),1.)
        self.assertAlmostEqual(bending_limit(piece,fold,["a"],0.),.34,places=5)

    def test_rolled_head_uses_registered_collars_and_held_objects(self):
        from auto_export import body_coverage,hair_visibility
        layer=np.zeros((100,100,4),np.uint8)
        cloth=layer.copy()
        cloth[58:66,41:55,3]=255
        hand=layer.copy()
        hand[9:17,33:44,3]=255
        head=layer.copy()
        head[10:20,10:20,3]=255
        images={"face":layer,"front hair":layer,"headwear":head,
                "handwear-r":hand,"topwear":cloth}
        # A quarter turn maps the pixel at (x,y) to (99-y,x).
        coverage=body_coverage(images,np.array([[0.,-1.,100.],[1.,0.,0.]]))
        self.assertEqual(set(coverage),{"handwear-r","topwear"})
        self.assertEqual(np.nonzero(coverage['topwear'])[1].min(),34)
        self.assertEqual(hair_visibility(images,True,coverage)[45,38],0.)
        masks=visible_pigment(images,coverage)
        self.assertEqual(masks['BackHair'][45,38],0.)
        self.assertEqual(masks['BackHair'][62,51],1.)
        self.assertEqual(masks['FrontHair'][37,88],0.)
        self.assertEqual(masks['FrontHair'][14,15],0.)
        self.assertEqual(masks['FrontHair'][45,38],1.)
        self.assertEqual(cloth[62,51,3],255)
        self.assertFalse(body_coverage(images,None))

    def test_occluded_pixels_do_not_repaint_isolated_features(self):
        layer=np.full((14,18,4),255,np.uint8)
        layer[:,:,:3]=120
        eye=np.zeros_like(layer)
        eye[2:12,4:10]=255
        masks=visible_pigment({"face":layer,"eyewhite-l":eye,"irides-r":eye,
                                "eyelash-r":eye,"mouth":eye,"nose":eye,"front hair":eye})
        reference=np.full((28,36,3),130,np.uint8)
        def paint(name):
            return hd.sample_paint(dict(name=name,rgba=layer,x=0,y=0,original_stroke=True),
                                   reference,(0,0,18,14),2,masks)
        for name in ("earL","irisL","browL","nose","mouth","mouthClosed","BackHair01"):
            self.assertIs(paint(name),layer)
        front=paint("FrontHair01")
        self.assertEqual(front[15,14,0],120)
        self.assertEqual(front[15,28,0],130)

    def test_separate_paint_and_matte_across_tile_boundary(self):
        cut=np.zeros((10,376,4),np.uint8)
        cut[2:8,4:372]=[48,61,180,220]
        def upscale(x):
            self.assertEqual(x.shape[0],2)
            return x.repeat(4,1).repeat(4,2),"test"
        with patch.object(hd,"super_resolve",upscale):
            hdpart=hd.resolve_part(cut)
        np.testing.assert_array_equal(hdpart[::4,::4,3],cut[:,:,3])
        np.testing.assert_array_equal(hdpart[12,4*352],[48,61,180,220])
        np.testing.assert_array_equal(hdpart[10,0],[48,61,180,0])

    def test_rounding_preserves_upper_face_and_softens_tip(self):
        y,x=np.mgrid[:120,:100]
        cut=np.zeros((120,100,4),np.float32)
        cut[y<=110-np.abs(50-x)]=[120,105,90,255]
        fixed=hd.round_chin(cut,2,25)
        np.testing.assert_array_equal(fixed[:40],cut[:40])
        self.assertLess(fixed[110,50,3],128)
        self.assertGreater(fixed[105,50,3],128)

    def test_rounding_is_independent_of_neural_upscaling(self):
        y,x=np.mgrid[:120,:100]
        cut=np.zeros((120,100,4),np.uint8)
        cut[y<=110-np.abs(50-x)]=[120,105,90,255]
        jaw=dict(name="jaw",rgba=cut)
        p=SimpleNamespace(unit=50,face_box=(0,0,100,120))
        with patch.object(hd,"WEIGHTS",Path("absent-test-weight.bin")):
            report=hd.enhance(p,None,[jaw],None)
        self.assertEqual(report["isolated_features"],0)
        self.assertLess(jaw["rgba"][110,50,3],128)
        self.assertGreater(jaw["rgba"][105,50,3],128)

    def test_closed_lip_ringing_is_removed_without_dulling_teeth(self):
        skin=np.full((8,26,4),[230,200,189,255],np.uint8)
        mouth=np.zeros((16,52,4),np.float32)
        mouth[5:11,4:48]=[250,226,214,152]
        mouth[6:10,4:48]=[80,48,55,255]
        mouth[7:9,22:31]=[249,238,221,255]
        before=mouth.copy()
        self.assertGreater(hd.clean_lip_rim(mouth,skin),60)
        self.assertLess(mouth[5,10,3],22)
        np.testing.assert_array_equal(mouth[6:10],before[6:10])
        mouth[1:15,6:44]=[186,90,101,255]
        self.assertEqual(hd.clean_lip_rim(mouth,skin),0)

    def test_missing_weights_and_art_skip_sr(self):
        rgb=np.zeros((8,8,3),np.uint8)
        with patch.object(hd,"WEIGHTS",Path("absent-test-weight.bin")):
            self.assertIs(hd.super_resolve(rgb)[0],rgb)
        self.assertEqual(hd.enhance(None,None,[],None)["model"],"none")
