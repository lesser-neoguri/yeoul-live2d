"""Guards for registration-based colour and seam repair."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from psd_tools import PSDImage

import portrait_integrity as skin


def sample(tone=(226,201,194),scale=1):
    h,w=204,176
    parts={k:np.zeros((h,w,4),np.uint8) for k in ("face","neck","topwear","front hair","eyelash-l")}
    ref=np.zeros_like(parts["face"])
    parts["face"][8:103,32:144]=(*tone,255)
    parts["face"][102,32:144]=[9,3,12,255]
    parts["eyelash-l"][46:50,50:76]=[24,18,7,255]
    parts["front hair"][8:36,40:144]=[32,18,7,255]
    parts["neck"][100:122,65:111]=(*tone,255)
    parts["topwear"][138:,8:168]=[43,6,101,255]
    ref[100:138,65:111]=(*tone,255)
    for k in ("neck","face","eyelash-l","front hair","topwear"):
        opaque=parts[k][:,:,3]>0
        ref[opaque]=parts[k][opaque]
    if scale!=1:
        magnify=lambda a: a.repeat(scale,0).repeat(scale,1)
        parts={k:magnify(a) for k,a in parts.items()}
        ref=magnify(ref)
    return parts,ref


class CollarTip(unittest.TestCase):
    def neck_and_lock(self):
        layers,ref=sample()
        layers["neck"][100:145,65:111]=[211,158,126,255]
        # Hair passes through two open banks just above the shoulder.
        layers["topwear"][126:138,116:121]=[140,143,117,255]
        layers["front hair"][119:141,116:121]=[58,57,73,255]
        ref[119:141,116:121]=[58,57,73,255]
        ref[140,114:116]=[55,62,67,255]
        return layers,ref

    def test_displaced_ink_is_not_stamped_on_exposed_knit(self):
        layers,ref=self.neck_and_lock()
        protected=np.zeros(ref.shape[:2],bool)
        before=layers["topwear"].copy()
        n=skin.release_collar_tip(layers,ref,protected=protected)
        self.assertEqual(n,60)
        self.assertFalse(layers["topwear"][125:138,115:122,3].any())
        self.assertTrue(protected[140,114:116].all())
        self.assertFalse(protected[:,0:108].any())
        np.testing.assert_array_equal(layers["topwear"][138:],before[138:])

    def test_cloth_on_one_side_or_original_lapel_is_preserved(self):
        for solid in (True,False):
            layers,ref=self.neck_and_lock()
            if solid:
                ref[126:138,120:138]=[58,57,73,255]
            else:
                ref[126:138,116:121]=layers["topwear"][126:138,116:121]
            before=layers["topwear"].copy()
            self.assertEqual(skin.release_collar_tip(layers,ref),0)
            np.testing.assert_array_equal(layers["topwear"],before)


class CollarOwnership(unittest.TestCase):
    def outfit(self):
        parts,ref=sample()
        y,x=np.mgrid[:204,:176]
        band=(x>=54)&(x<122)&(y>=105)&(y<123)
        q=170+55*np.cos(.52*x)+8*np.sin(.4*y)
        image=np.zeros_like(ref)
        image[band]=np.stack([q,q-10.,q+15.,np.full_like(q,255.)],-1)[band].astype(np.uint8)
        parts["headwear"]=image
        parts["topwear"][band]=image[band]
        ref[band]=image[band]
        return parts,ref

    def test_reject_an_identical_ruffle_only_and_keep_a_crown_pin(self):
        p,ref=self.outfit()
        p["headwear"][32:47,70:81]=[37,66,120,255]
        shirt=p["topwear"].copy()
        result=skin.collar_copies(p,ref)
        self.assertEqual(result["collar_copies"],1)
        self.assertEqual(np.count_nonzero(p["headwear"][:,:,3]),15*11)
        np.testing.assert_array_equal(p["topwear"],shirt)

    def test_separate_jewellery_or_connected_bows_do_not_merge(self):
        for mode in ("unique","hanging","unpainted","no_folds"):
            p,ref=self.outfit()
            if mode=="unique":
                p["headwear"][106:121,78:106]=[203,87,25,255]
                ref[106:121,78:106]=[203,87,25,255]
            if mode=="hanging":
                p["headwear"][24:107,64:80]=[45,127,153,255]
            if mode=="unpainted":
                p["topwear"][105:117]=0
            if mode=="no_folds":
                for item in (p["headwear"],p["topwear"],ref):
                    item[105:123,54:122]=[185,181,183,255]
            before=p["headwear"].copy()
            self.assertFalse(skin.collar_copies(p,ref),mode)
            np.testing.assert_array_equal(p["headwear"],before)


class Integrity(unittest.TestCase):
    def test_cast_is_global_and_does_not_print_eyes_on_the_skin(self):
        for tone,change in (((226,201,194),-39),((90,53,45),48)):
            parts,ref=sample(tone)
            before=parts["face"].copy()
            parts["face"][8:102,32:144,:3]=np.add(tone,change)
            result=skin.face_tone(parts,ref)
            self.assertTrue(result["corrected"])
            self.assertLess(result["after"],1.)
            self.assertTrue(np.array_equal(parts["face"],before))
            self.assertTrue(np.array_equal(ref[48,60],[24,18,7,255]))

    def test_local_lighting_minor_colour_and_unregistered_pixels_are_preserved(self):
        for i in range(3):
            parts,ref=sample()
            before=parts["face"].copy()
            if i==0:
                ref[40:100,32:80,:3]=100
            elif i==1:
                ref[36:103,32:144,:3]-=8
            else:
                ref[36:103,32:144]=[43,21,42,0]
            self.assertFalse(skin.face_tone(parts,ref).get("corrected"))
            self.assertTrue(np.array_equal(before,parts["face"]))

    def test_credible_neck_interruption_scales_with_the_input(self):
        for zoom in (1,3):
            parts,ref=sample((72,42,32),zoom)
            before=ref.copy()
            result=skin.collar(parts,ref)
            self.assertTrue(result["corrected"])
            self.assertEqual(result["observed"],46*16*zoom*zoom)
            self.assertTrue((parts["neck"][100*zoom:138*zoom,65*zoom:111*zoom]==
                             (72,42,32,255)).all())
            self.assertTrue(np.array_equal(ref,before))
            self.assertFalse(skin.collar(parts,ref).get("corrected"))

    def test_under_hair_requires_both_banks_and_uses_neck_not_hair_colour(self):
        for seam in ("supported","open","clear"):
            parts,ref=sample()
            parts["neck"][122:138,73:111]=[226,201,194,255]
            parts["front hair"][122:138,65:73]=[63,26,91,255]
            ref[122:138,65:73]=[63,26,91,255 if seam!="clear" else 0]
            if seam!="open":
                parts["topwear"][122:138,10:65]=[35,72,88,255]
            result=skin.collar(parts,ref)
            if seam=="supported":
                self.assertEqual(result["under_hair"],8*16)
                self.assertTrue((parts["neck"][122:138,65:73]==[226,201,194,255]).all())
            else:
                self.assertFalse(result.get("corrected"))

    def test_collar_removes_an_isolated_fleck_but_never_part_of_a_line(self):
        for extended in (False, True):
            z,v=sample()
            cloth=z["topwear"]
            cloth[122:126,70:80]=[226,201,194,255]
            cloth[122:123,72:76]=[12,18,24,255]
            if extended:
                cloth[123:148,72]=[12,18,24,255]
            n=skin.trim_neck_residue(z,v)
            self.assertEqual(n,0 if extended else 4)
            self.assertEqual(cloth[122,72,0],12 if extended else 226)

    def test_facing_hole_is_distinct_from_a_real_source_opening(self):
        from portrait_coverage import openings
        neck=np.zeros((400,552),np.uint8)
        neck[86:210,196:354]=255
        mask=neck.copy()
        mask[150:,:]=255
        ref=np.full_like(neck,255)
        mask[210:242,238:298]=0
        self.assertEqual(openings(neck,mask,ref)[0]["area"],32*60)
        ref[210:242,238:298]=0
        self.assertFalse(openings(neck,mask,ref))
        mask[210:242,:238]=0
        self.assertFalse(openings(neck,mask))

    def test_underlap_is_limited_to_visible_garment_return(self):
        parts,ref=sample()
        skin.collar(parts,ref)
        ref[138:,65:80,3]=0
        count=skin.seal_return(parts,ref)
        self.assertGreater(count,0)
        self.assertLessEqual(count,92)
        self.assertTrue((parts["neck"][138:,65:80,3]==0).all())
        self.assertTrue((parts["neck"][140:,:,3]==0).all())

    def test_missing_coverage_is_not_itself_permission_to_paint(self):
        for i in range(6):
            parts,ref=sample()
            before=parts["neck"].copy()
            if i==0:
                ref[122:138,:,3]=0
            elif i==1:
                ref[122:138,:]=[247,82,43,255]
            elif i==2:
                parts["topwear"][138:150]=0
            elif i==3:
                parts["front hair"][122:138,65:111,3]=255
            elif i==4:
                parts["neckwear"]=ref.copy()
            else:
                ref[122:138,:,3]=112
            self.assertFalse(skin.collar(parts,ref).get("corrected"))
            self.assertTrue(np.array_equal(before,parts["neck"]))

    def test_psd_and_png_pair_advance_together_and_an_old_job_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            q=run/"portrait"
            q.mkdir()
            z,ref=sample()
            z["face"][8:102,32:144,:3]=[180,152,154]
            changed=Image.fromarray(ref)
            changed.save(q/"src_img.png")
            a=PSDImage.new("RGBA",changed.size)
            d=PSDImage.new("RGBA",changed.size)
            for key,layer in z.items():
                data=Image.fromarray(layer)
                data.save(q/(key+".png"))
                a.create_pixel_layer(data,name=key)
                depth=Image.fromarray(np.where(layer[:,:,3]>0,108,0).astype("uint8"))
                depth.save(q/(key+"_depth.png"))
                depth.putalpha(data.getchannel("A"))
                d.create_pixel_layer(depth,name=key)
            psd=run/"portrait.psd"
            a.save(psd)
            d.save(run/"portrait_depth.psd")
            meta=run/"portrait.psd.json"
            meta.write_text(json.dumps({"parts":{key:{} for key in z}}),encoding="utf8")
            old=psd.read_bytes()
            first=skin.for_export(psd,z)
            self.assertTrue(first["neck"]["corrected"])
            self.assertEqual(psd.read_bytes(),old)
            report=skin.check(run)
            self.assertEqual(first,report)
            self.assertTrue(meta.is_file())
            self.assertEqual(old,(run/"paint-check"/"baseline"/psd.name).read_bytes())
            new=psd.read_bytes()
            self.assertEqual(skin.check(run),report)
            self.assertEqual(psd.read_bytes(),new)
            self.assertEqual(skin.for_export(psd,z),report)
            with Image.open(q/"neck_depth.png") as depth:
                self.assertEqual(depth.getpixel((68,134)),108)
            for name in ("neck","face"):
                with Image.open(q/(name+".png")) as im:
                    self.assertTrue(np.array_equal(np.asarray(im),z[name]))
                layer=next(u for u in PSDImage.open(psd) if u.name==name)
                self.assertEqual(layer.bbox,tuple(json.loads(meta.read_text())["parts"][name]["xyxy"]))
                self.assertEqual(layer.topil().getpixel((3,3)),tuple(z[name][layer.top+3,layer.left+3]))


if __name__=="__main__":
    unittest.main()
