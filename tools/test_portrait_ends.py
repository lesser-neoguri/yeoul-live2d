"""Semantic checks before a collar and a side lock may be replaced together."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from psd_tools import PSDImage

import portrait_ends as ends


class ShoulderLocks(unittest.TestCase):
    def setUp(self):
        self.place=dict(unit=50.,mid=128,jaw=82,box=(0,0,256,256))
        self.hair=np.zeros((256,256,4),np.uint8)
        self.ink=[184,109,165,255]
        self.hair[:103,78:102]=self.ink
        self.clean=np.zeros_like(self.hair)
        self.clean[94:,30:225]=[42,55,61,255]
        self.shirt=self.clean.copy()
        self.shirt[110:167,80:104]=self.ink
        self.source=self.shirt.copy()
        self.source[self.hair[:,:,3]>0]=self.ink
        self.mark=self.source.copy()
        self.mark[:167,80:104]=[0,254,0,255]
        self.iso=np.full_like(self.hair,[168,51,200,255])
        self.iso[:167,80:104]=self.ink

    def proposals(self):
        return ends.proposals(self.source,self.hair,self.shirt,self.mark,self.place)

    def recover(self):
        return ends.complete(self.source,self.hair,self.shirt,self.mark,self.clean,
                             self.iso,self.place,self.proposals())

    def test_join_across_hidden_collar_and_restore_fabric(self):
        self.assertEqual(len(self.proposals()),1)
        hair,shirt,checks=self.recover()
        self.assertEqual(len(checks),1)
        self.assertGreater(checks[0]["recovered"],25)
        self.assertTrue((hair[:166,90,3]>=245).all())
        np.testing.assert_array_equal(hair[143,94],self.ink)
        np.testing.assert_array_equal(shirt[143,94],self.clean[143,94])
        np.testing.assert_array_equal(hair[:75],self.hair[:75])
        np.testing.assert_array_equal(shirt[198:],self.shirt[198:])

    def test_already_green_fabric_and_fine_cords_are_rejected(self):
        self.source[106:]=self.mark[106:]
        self.assertFalse(self.proposals())
        self.setUp()
        self.mark[106:167,83:105]=self.source[106:167,83:105]
        self.assertFalse(self.proposals())

    def test_reject_unreliable_marker_or_distant_hair(self):
        self.mark[:95]=self.source[:95]
        self.assertFalse(self.proposals())
        self.setUp()
        self.mark[101:141]=self.source[101:141]
        self.assertFalse(self.proposals())

    def test_fabric_must_independently_erase_the_lock(self):
        self.clean=self.shirt.copy()
        hair,shirt,checks=self.recover()
        self.assertFalse(checks)
        np.testing.assert_array_equal(hair,self.hair)
        np.testing.assert_array_equal(shirt,self.shirt)

    def test_reject_unsupported_independent_hair_render(self):
        self.iso[:]=[255]*4
        hair,shirt,checks=self.recover()
        self.assertFalse(checks)
        np.testing.assert_array_equal(hair,self.hair)
        np.testing.assert_array_equal(shirt,self.shirt)

    def test_key_colour_never_becomes_the_join(self):
        self.iso[106,88:93]=[175,82,182,255]
        hair,_,checks=self.recover()
        self.assertEqual(len(checks),1)
        np.testing.assert_array_equal(hair[106,90],self.ink)

    def test_key_matte_keeps_negative_space_and_dark_boundary(self):
        # The high-resolution plate is antialiased against magenta.
        mask=np.zeros((60,74),bool)
        mask[12:51,19:50]=True
        mask[27:37,27:37]=False
        key=np.array([173.,41.,211.])
        color=np.array([230.,209.,236.])
        raw=np.full((120,148,3),key,np.uint8)
        raw[24:102,38:100]=color
        raw[54:74,54:74]=key
        raw[24:102,38]=(key+color)*.5
        raw[36:40,45:55]=[60,49,72]
        detail={}
        rgb,alpha=ends._lock_matte(raw,mask,22.,detail)
        self.assertEqual(detail["paint"].shape,(120,148,4))
        self.assertLess(alpha[30,30],.01)
        self.assertLess(alpha[4,29],.01)
        self.assertGreater(alpha[28,19],.57)
        self.assertLess(alpha[28,19],.92)
        np.testing.assert_allclose(rgb[28,19],color,atol=2)
        np.testing.assert_allclose(rgb[18,24],[60,49,72],atol=1)
        # If the far field itself contains detailed paint, don't key it.
        raw[:,::2,1]=240
        self.assertIsNone(ends._lock_matte(raw,mask,22.))

    def test_continuation_follows_only_component_touching_both_ends(self):
        mask=np.zeros((80,80),bool)
        mask[4:63,21:35]=True
        mask[54:62,36:41]=True
        mask[50:55,26:31]=False
        src=np.full((80,80,4),self.ink,np.uint8)
        src[34:42,21:35]=[32,34,39,255]
        rgb=np.full((80,80,3),self.ink[:3],np.float32)
        known=mask&(np.arange(80)[:,None]<34)
        visible=mask&(np.arange(80)[:,None]>=42)&(np.arange(80)[None,:]<35)
        def test(m):
            return ends._continuation((rgb,m.astype("float32")),visible,known,visible,src,42.)
        paint,alpha,fade=test(mask)
        np.testing.assert_array_equal(paint[36,22],self.ink[:3])
        self.assertGreater(fade[36,22]*alpha[36,22],.9)
        self.assertEqual(alpha[51,29],0)
        self.assertEqual(alpha[57,39],0)
        mask[37:40]=False
        self.assertIsNone(test(mask))
        mask[37:40,21:35]=True
        rgb[known]=[140,10,85]
        self.assertIsNone(test(mask))

    def test_retouch_is_limited_to_changed_opaque_pixels_and_accumulates(self):
        with tempfile.TemporaryDirectory() as tmp:
            q=Path(tmp)
            part={}
            box=[15,24,30,34]
            region=np.s_[24:34,15:30]
            full=np.zeros((35,42,4),np.uint8)
            new=full[region].copy()
            new[1,1,:3]=255  # An RGB change under alpha zero has no owner.
            new[3:5,6]=self.ink
            detail={"paint":np.full((20,30,4),self.ink,np.uint8),"weight":np.ones((10,15),np.float32)}
            detail["weight"][:,:4]=0.
            ends._save_retouch(q,part,"front hair",full,region,new,box,detail)
            self.assertEqual(part,dict(isolated_pixels=2,isolated_crop=box))
            new[3:5,6]=0
            new[5,6]=self.ink
            ends._save_retouch(q,part,"front hair",full,region,new,box,None)
            self.assertEqual(part["isolated_pixels"],3)
            with Image.open(q/"retouch/FrontHair.png") as mask:
                self.assertEqual(mask.getbbox(),(21,27,22,30))
            with Image.open(q/"retouch/FrontHair-detail.png") as crop:
                self.assertEqual(crop.size,(30,20))
                self.assertEqual(crop.getpixel((4,7))[3],0)
                self.assertEqual(crop.getpixel((17,5))[3],255)

    def test_publish_preserves_layer_order_depth_and_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            q=run/"portrait"
            q.mkdir()
            work=run/"shoulder-locks"
            work.mkdir()
            layers={"front hair":self.hair,"topwear":self.shirt}
            info={"parts":{name:dict(xyxy=[0,0,256,256]) for name in layers}}
            info["parts"]["topwear"]["recovered_from"]="src_img.png"
            for name,img in layers.items():
                Image.fromarray(img).save(q/(name+".png"))
                Image.fromarray((img[:,:,3]>30).astype("uint8")*117).save(q/(name+"_depth.png"))
            for file in ("portrait.psd","portrait_depth.psd"):
                doc=PSDImage.new("RGBA",(256,256))
                for name,img in layers.items():
                    doc.create_pixel_layer(Image.fromarray(img),name=name)
                doc.save(run/file)
            (run/"portrait.psd.json").write_text(json.dumps(info))
            hair,shirt,checks=self.recover()
            self.assertTrue(checks)
            ends.save_pair(run,work,self.place,info,hair,shirt)
            doc=PSDImage.open(run/"portrait.psd")
            self.assertEqual([item.name for item in doc],list(layers))
            self.assertEqual(info["parts"]["topwear"]["recovered_from"],"src_img.png")
            self.assertTrue(info["parts"]["front hair"]["shoulder_lock"])
            self.assertGreater(info["parts"]["front hair"]["isolated_pixels"],0)
            self.assertTrue((q/"retouch/FrontHair.png").exists())
            self.assertTrue((work/"baseline/portrait.psd").is_file())
            with Image.open(q/"front hair_depth.png") as depth:
                self.assertEqual(depth.getpixel((90,106)),117)
            lock=doc[0]
            self.assertEqual(lock.topil().getpixel((90-lock.left,106-lock.top))[3],255)


if __name__=="__main__":
    unittest.main()
