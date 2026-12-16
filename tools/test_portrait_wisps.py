"""Input-resolution stroke evidence and motion layer registration."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from PIL import Image

import portrait_wisps as wisps


class Wisps(unittest.TestCase):
    def test_retain_two_nearby_strokes_not_a_spot_or_floating_line(self):
        background = np.array([250, 246, 240], np.int16)
        a = np.zeros((96, 80), np.float32)
        a[:, 40:] = 1
        m = a.copy()
        for x in (30, 34):
            cv2.line(m, (39, 4), (x, 40), 1)
            cv2.line(m, (x, 40), (39, 80), 1)
        m[40, 26] = 1
        m[22:60, 24] = 1
        rgb = (background-60*m[:, :, None]).astype(np.uint8)
        for horizontal in (False,True):
            view = lambda arr: arr.swapaxes(0,1) if horizontal else arr
            curves = wisps.trace(view(rgb),view(a),view(m),(view(m),background))
            self.assertEqual(len(curves),2)
            for item in curves:
                pts=np.array(item["points"])
                self.assertGreater(np.ptp(pts[:,int(not horizontal)]),40)
                self.assertGreaterEqual(pts[:,int(horizontal)].min(),29)

    def test_support_both_mesh_and_high_resolution_ink(self):
        rgba = np.full((32,9,4),255,np.uint8)
        lock = dict(name="BackHair01",rgba=rgba,x=15,y=7,density=4,
                    texels=np.repeat(np.repeat(rgba,4,0),4,1))
        pts = np.array([[14,8,.6],[11,18,.5],[10,25,.6],[14,36,.7]],np.float32)
        self.assertIsNone(wisps._owner(pts-[7,0,0],[lock],2))
        owner,path,root,tip = wisps._owner(pts,[lock],2)
        wisps._paint(owner,path,root,tip,.8,[65,40,30],(50,50))
        self.assertLess(owner["x"],11)
        for name,k in (("rgba",1),("texels",4)):
            layer=owner[name]
            self.assertEqual(layer.shape[:2],tuple(k*i for i in owner["rgba"].shape[:2]))
            self.assertEqual(cv2.connectedComponents((layer[:,:,3]>4).astype(np.uint8))[0],2)
            self.assertTrue((layer[:,-9*k:]==255).all())

    def test_extension_retry_and_stale_plate(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            src=d/"original.png"
            Image.new("RGBA",(15,22),"blue").save(src)
            evidence=dict(sha256=wisps.digest(src),size=[15,22],curves=[{}])
            src.with_suffix(".wisps.json").write_text(json.dumps(evidence))
            plate=d/"portrait.png"
            Image.new("RGBA",(54,48),"green").save(plate)
            wisps.register(src,d,{"extension":{"original_box":[8,9,15,22]}})
            file=d/"portrait.wisps.json"
            self.assertEqual(json.loads(file.read_text())["offset"],[8,9])
            retry=d/"retry"
            retry.mkdir()
            (retry/plate.name).write_bytes(plate.read_bytes())
            wisps.register(plate,retry,None)
            self.assertEqual(file.read_bytes(),(retry/file.name).read_bytes())
            Image.new("RGBA",(54,48),"red").save(plate)
            self.assertIsNone(wisps.bind(d/"portrait.psd",SimpleNamespace(w=64,h=64),[]))
