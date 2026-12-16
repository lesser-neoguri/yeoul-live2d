"""Validate group plate registration and opacity partition without a diffusion model."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import portrait_redraw as redraw


class Redraw(unittest.TestCase):
    def test_matte_does_not_enter_part_colour(self):
        rgba=np.array([[[120,95,154,255],[255,245,229,0]]],np.uint8)
        tiny=redraw._raster(rgba,(1,1))
        np.testing.assert_array_equal(tiny[0,0],[120,95,154,128])

    def test_overlap_reconstructs_high_resolution_silhouette(self):
        canvas=np.zeros((4,6,4),np.uint8)
        hi=np.full((4,8,4),180,np.uint8)
        hi[:,:,3]=[0,25,111,225,255,30,22,0]
        plates={"FrontHair":(hi,canvas,dict(scale=2,origin=[1,1]))}
        pieces=[dict(name="FrontHair"+n,x=1,y=1,rgba=np.full((2,4,4),128,np.uint8))
                for n in ("Base","01")]
        other=dict(name="jaw",x=1,y=1,rgba=canvas.copy())
        redraw.apply(plates,pieces+[other])
        self.assertNotIn("texels",other)
        a,b=[p["texels"][:,:,3]/255. for p in pieces]
        np.testing.assert_allclose((1.-(1.-a)*(1.-b))*255,hi[:,:,3],atol=1.)

    def test_rebuild_compares_finished_sleeve_to_finished_sleeve(self):
        from auto_export import finish_materials
        def sleeve():
            raw=np.zeros((32,32,4),np.uint8)
            raw[3:29,3:29]=[235,211,193,255]
            return dict(name="ClothSleeveL",x=5,y=5,rgba=raw,
                        texels=raw.repeat(2,0).repeat(2,1))
        def run(part,folder=None):
            return finish_materials([part],(48,48),35.,85.,{},folder)
        with tempfile.TemporaryDirectory() as tmp:
            baseline,rebuilt=sleeve(),sleeve()
            run(baseline)
            approved=baseline["texels"].copy()
            approved[25:35,25:35,:3]-=3
            # Contour ink on the untouched outer edge exceeds the edit budget.
            self.assertGreater(np.abs(approved.astype(float)-rebuilt["texels"]).max(),12)
            folder=Path(tmp)
            item=dict(origin=[5,5],density=2,size=[64,64])
            (folder/"redraw.json").write_text(json.dumps(dict(parts={"ClothSleeveL":item})))
            Image.fromarray(approved).save(folder/"ClothSleeveL.png")
            report=run(rebuilt,folder)
            self.assertIn("ClothSleeveL",report["part_redraw"]["applied"])
            np.testing.assert_array_equal(approved,rebuilt["texels"])

    def test_material_edits_preserve_geometry_and_reject_independent_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            desc=dict(origin=[1,1],density=2,size=[20,20])
            meta=dict(parts={"jaw":desc,"irisL":desc,"irisR":desc})
            (folder/"redraw.json").write_text(json.dumps(meta))
            pieces=[]
            for name in meta["parts"]:
                raw=np.full((20,20,4),150,np.uint8)
                raw[1:,1:,3]=255
                edit=raw.copy()
                edit[:,:,:3]+=22 if name=="irisL" else 5
                if name=="irisR":
                    edit[:10,:,3]=0
                Image.fromarray(edit).save(folder/(name+".png"))
                pieces.append(dict(name=name,x=1,y=1,rgba=redraw._raster(raw,(10,10)),texels=raw))
            source=pieces[0]["texels"]
            source.setflags(write=False)
            alpha=source[:,:,3].copy()
            result=redraw.apply_parts(folder,pieces)
            np.testing.assert_array_equal(source[:,:,0],150)
            self.assertEqual(set(result["applied"]),{"jaw"})
            self.assertEqual(set(result["rejected"]),{"irisL","irisR"})
            np.testing.assert_array_equal(pieces[0]["texels"][:,:,3],alpha)
            self.assertEqual(pieces[0]["texels"][2,2,0],155)
            self.assertEqual(pieces[0]["texels"][0,0,0],150)
            self.assertEqual(pieces[0]["rgba"][2,2,0],155)
            for p in pieces[1:]:
                np.testing.assert_array_equal(p["texels"][:,:,0],150)

    def test_registration_guard_does_not_mutate_old_art(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            source=path/"portrait.psd"
            source.write_bytes(b"fixture")
            old=np.full((6,6,4),128,np.uint8)
            masks={"front hair":old.copy()}
            desc=dict(scale=2,origin=[0,0],size=[12,12])
            meta=dict(groups={"FrontHair":desc},source_sha256="stale")
            for expected in ["do not match","silhouette drift"]:
                (path/"redraw.json").write_text(json.dumps(meta))
                Image.new("RGBA",(12,12)).save(path/"FrontHair.png")
                with self.assertRaisesRegex(ValueError,expected):
                    redraw.load(path,source,masks)
                np.testing.assert_array_equal(masks["front hair"],old)
                meta["source_sha256"]=hashlib.sha256(source.read_bytes()).hexdigest()
            Image.new("RGBA",(12,12),(201,183,205,255)).save(path/"FrontHair.png")
            data=redraw.load(path,source,masks)
            self.assertEqual(data["FrontHair"][2]["registered_iou"],1.)
