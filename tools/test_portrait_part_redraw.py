"""Small deterministic Qwen substitutes, no models or changes to actual exports."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image

import portrait_part_redraw as redraw


class PartRedraw(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.art, self.rig = root/"art", root/"rig.json"
        self.folder, self.out = root/"in", root/"out"
        self.art.mkdir()
        image = np.zeros((132,180,4),np.uint8)
        image[:,:,:3] = (34,29,26)  # transparent texel extrusion must survive
        cv2.ellipse(image,(90,65),(78,52),0,0,360,(150,112,105,255),-1)
        for x in range(48,145,19):
            cv2.line(image,(x,34),(x-10,91),(54,38,34,255),4)
        self.base = cv2.GaussianBlur(image,(0,0),1.)
        self.layers = [
            dict(name=name, origin=[i*7,17], density=2 if i%2==0 else 1)
            for i,name in enumerate(("irisL","topwear","earwear","handwear-l",
                                     "jaw","objects","BackHair02","crownLightL",
                                     "../escape","aux","hiddenObject"))
        ]
        self.layers[-1]["hidden"] = True
        for item in self.layers[:6]:
            suffix = ".hd.png" if item["density"]>1 else ".png"
            Image.fromarray(self.base).save(self.art/(item["name"]+suffix))
        self.write_rig()

    def write_rig(self):
        self.rig.write_text(json.dumps(dict(layers=self.layers,source_sha256="same")),encoding="utf8")

    def prepare(self,names=None):
        self.tasks = redraw.prepare(self.art,self.rig,self.folder,17,names)
        return json.loads((self.folder/redraw.LAYOUT).read_text(encoding="utf8"))

    def accept(self):
        return redraw.accept(self.art,self.rig,self.folder,self.out)

    def edit(self,fn):
        for task in self.tasks:
            with Image.open(self.folder/task["source"]) as im:
                result = fn(np.asarray(im,dtype=np.float32))
            Image.fromarray(result.clip(0,255).astype(np.uint8)).save(self.folder/task["output"])

    @staticmethod
    def sharpen(rgb):
        return rgb+.8*(rgb-cv2.GaussianBlur(rgb,(0,0),1.2))

    def test_registered_edit_protects_empty_space_around_every_tile(self):
        layout=self.prepare()
        for page,task in zip(layout["pages"],self.tasks):
            with Image.open(self.folder/task["mask"]) as mask:
                self.assertEqual(mask.mode,"L")
                self.assertEqual(list(mask.size),page["size"])
                opacity=np.asarray(mask)
            empty=np.ones_like(opacity,bool)
            for tile in page["tiles"]:
                x,y,w,h=(tile[k] for k in ("x","y","w","h"))
                region=np.s_[y:y+h,x:x+w]
                empty[region]=False
                self.assertGreater(opacity[region].max(),0)
            self.assertTrue((opacity[empty]==0).all())
            self.assertLess(int(opacity.max()),180)

    def test_independent_tiles_and_exact_uvs(self):
        layout = self.prepare()
        self.assertEqual(len(self.tasks),1)
        self.assertIn("hiddenObject",layout["excluded"])
        self.assertIn("BackHair02",layout["excluded"])
        page = layout["pages"][0]
        width,height = page["size"]
        self.assertTrue(width%32==0 and height%32==0)
        overlaps = np.zeros((height,width),np.uint8)
        for t in page["tiles"]:
            x,y = t["x"],t["y"]
            margin = redraw.PAD
            overlaps[y-margin:y+t["h"]+margin, x-margin:x+t["w"]+margin] += 1
        self.assertEqual(int(overlaps.max()),1)
        self.edit(self.sharpen)
        approved, refused = self.accept()
        self.assertFalse(refused)
        self.assertEqual(set(approved),{layer["name"] for layer in self.layers[:6]})
        for layer in self.layers[:6]:
            name = layer["name"]
            with Image.open(self.out/(name+".png")) as im:
                result = np.asarray(im)
            self.assertEqual(approved[name]["origin"],layer["origin"])
            self.assertEqual(approved[name]["density"],layer["density"])
            self.assertEqual(result.shape,self.base.shape)
            np.testing.assert_array_equal(result[:,:,3],self.base[:,:,3])
            weak = self.base[:,:,3]<192
            np.testing.assert_array_equal(result[weak],self.base[weak])
            delta = result.astype(float)-self.base
            self.assertGreater(np.abs(delta).max(),0.)
            self.assertLessEqual(np.abs(delta).max(),9.)

    def test_failed_tile_does_not_replace_its_neighbour(self):
        names = ["earwear","irisL"]
        page = self.prepare(names)["pages"][0]
        self.assertEqual(len(page["tiles"]),2)
        def rearrange(rgb):
            result = self.sharpen(rgb)
            t = next(t for t in page["tiles"] if t["name"]=="irisL")
            x,y,w,h = (t[k] for k in ("x","y","w","h"))
            result[y:y+h,x:x+w] = redraw.MATTE
            return result
        self.edit(rearrange)
        approved, refused = self.accept()
        self.assertEqual(list(approved),["earwear"])
        self.assertIn("shape drift",refused["irisL"])
        self.assertFalse((self.out/"irisL.png").exists())
        ear = (self.out/"earwear.png").read_bytes()
        self.prepare(names=refused)
        self.edit(self.sharpen)
        approved,refused = self.accept()
        self.assertEqual(list(approved),["irisL"])
        self.assertFalse(refused)
        self.assertEqual(ear,(self.out/"earwear.png").read_bytes())

    def test_reject_no_op_hue_drift_displacement_and_line_loss(self):
        self.prepare(["jaw"])
        for fn,reason in ((lambda rgb:rgb,"no new"),
                          (lambda rgb:rgb+[32,-29,0],"palette"),
                          (lambda rgb:np.roll(rgb,48,axis=1),"drift"),
                          (lambda rgb:cv2.GaussianBlur(rgb,(0,0),8.),"line loss"),
                          (lambda rgb:rgb+np.random.default_rng(55).normal(0,4,(*rgb.shape[:2],1)),"grain"),
                          (lambda rgb:rgb[:256],"atlas")):
            with self.subTest(reason=reason):
                self.edit(fn)
                accepted,rejected = self.accept()
                self.assertFalse(accepted)
                self.assertIn(reason,rejected["jaw"])

    def test_registration_and_source_integrity(self):
        self.prepare(["irisL","topwear"])
        self.edit(self.sharpen)
        self.layers[0]["origin"][0] += 5
        self.write_rig()
        Image.fromarray(self.base[::-1]).save(self.art/"topwear.png")
        approved,rejected = self.accept()
        self.assertFalse(approved)
        self.assertIn("registration",rejected["irisL"])
        self.assertIn("texture changed",rejected["topwear"])

    def test_empty_retry(self):
        self.assertFalse(self.prepare([])["pages"])
        self.assertFalse(self.tasks)
        self.assertEqual(self.accept(),({},{}))

    def test_scalp_backing_is_not_a_painted_part(self):
        self.layers.append(dict(name="ScalpCap",origin=[1,2],density=1))
        self.write_rig()
        Image.fromarray(self.base).save(self.art/"ScalpCap.png")
        layout = self.prepare(["ScalpCap"])
        self.assertFalse(self.tasks)
        self.assertIn("backing",layout["excluded"]["ScalpCap"])

    def test_shifted_inner_seams_with_an_unchanged_silhouette_are_rejected(self):
        tile=self.prepare(["topwear"])["pages"][0]["tiles"][0]
        x,y,w,h=(tile[k] for k in ("x","y","w","h"))
        def move_inner_strokes(rgb):
            rgb[y+25:y+h-25,x+36:x+w-36]=rgb[y+25:y+h-25,x+34:x+w-38].copy()
            return rgb
        self.edit(move_inner_strokes)
        accepted,rejected=self.accept()
        self.assertFalse(accepted)
        self.assertIn("misaligned interior",rejected["topwear"])

    def test_single_extra_stroke_never_transfers_to_plain_fabric(self):
        tile=self.prepare(["topwear"])["pages"][0]["tiles"][0]
        x,y=tile["x"],tile["y"]
        def add_stroke(rgb):
            edited=self.sharpen(rgb)
            edited[y+39:y+62,x+70]-=36.
            return edited
        self.edit(add_stroke)
        accepted,rejected=self.accept()
        self.assertFalse(rejected)
        self.assertGreater(accepted["topwear"]["changed_pixels"],0)
        with Image.open(self.out/"topwear.png") as im:
            out=np.asarray(im)
        luminance=self.base[:,:,:3].mean(2).astype(np.float32)
        kernel=np.ones((3,3),np.uint8)
        flat=cv2.erode(luminance,kernel)==cv2.dilate(luminance,kernel)
        self.assertGreater(np.count_nonzero(flat & (self.base[:,:,3]==255)),1000)
        np.testing.assert_array_equal(out[flat],self.base[flat])

    def test_no_light_band_on_either_layer_of_a_moving_seam(self):
        # The upper garment has a different resolution to the overlay. Its
        # material must not be brightened even underneath the moving inset.
        self.layers.append(dict(name="topwearVolume",origin=[7,17],density=2))
        self.write_rig()
        # Keep the test strokes sharp enough to actually trigger a transfer.
        volume=cv2.resize(self.base,(360,264),interpolation=cv2.INTER_NEAREST)
        volume[:50,:,3]=0
        volume[198:,:,3]=0
        volume[:,:136,3]=0
        volume[:,260:,3]=0
        Image.fromarray(volume).save(self.art/"topwearVolume.hd.png")
        self.prepare(["topwear","topwearVolume"])
        self.edit(self.sharpen)
        accepted,rejected=self.accept()
        self.assertFalse(rejected)
        for name,original in (("topwear",self.base),("topwearVolume",volume)):
            self.assertGreater(accepted[name]["changed_pixels"],0)
            with Image.open(self.out/(name+".png")) as im:
                out=np.asarray(im)
            if name=="topwear":
                np.testing.assert_array_equal(out[20:103,64:134],original[20:103,64:134])
            else:
                interior=cv2.distanceTransform((volume[:,:,3]>=248).astype(np.uint8),cv2.DIST_L2,5)
                np.testing.assert_array_equal(out[interior<=8],original[interior<=8])

    def test_pack_many_thin_tiles_without_overlap_or_rotation(self):
        tiles=[dict(name=f"clip-{i}", w=40 if i%2 else 180, h=280 if i%2 else 41)
               for i in range(100)]
        pages=redraw._pack(tiles)
        self.assertLessEqual(len(pages),4)
        self.assertEqual(sum(len(page["tiles"]) for page in pages),len(tiles))
        for page in pages:
            used=np.zeros((redraw.HEIGHT,redraw.WIDTH),bool)
            for t in page["tiles"]:
                x,y,w,h=(t[k] for k in ("x","y","w","h"))
                pad=redraw.PAD
                occupied=used[y-pad:y+h+pad,x-pad:x+w+pad]
                self.assertEqual(occupied.shape,(h+2*pad,w+2*pad))
                self.assertFalse(occupied.any())
                occupied[:]=True
