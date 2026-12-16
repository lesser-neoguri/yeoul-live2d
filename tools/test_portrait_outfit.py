"""Offline regression cases for a missing costume in a cropped portrait."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from psd_tools import PSDImage

from portrait_outfit import ensure_outfit, recover


class OutfitTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.zeros((220, 240, 4), np.uint8)
        self.cloth = [242, 245, 250, 255]
        self.layers = {key: self.ref.copy() for key in ("face", "neck", "front hair", "back hair")}
        self.layers["face"][10:104, 55:143] = [234, 192, 188, 255]
        self.layers["neck"][92:138, 79:119] = [218, 178, 164, 255]
        self.layers["back hair"][25:204, 43:157] = [164, 96, 171, 255]
        self.layers["front hair"][74:179, 58:66] = [218, 103, 81, 255]
        self.ref[122:220, 25:184] = self.cloth
        for name in ("neck", "face", "front hair"):
            layer = self.layers[name]
            self.ref[layer[:, :, 3] > 0] = layer[layer[:, :, 3] > 0]
        self.ref[158:175, 126:147] = 0  # gap under a removed badge

    def test_shirt_behind_curls_in_front_of_inferred_hair(self):
        shirt = recover(self.ref, self.layers)
        for y, x in ((162, 61), (165, 133), (191, 100), (217, 28)):
            np.testing.assert_array_equal(shirt[y, x], self.cloth)
        self.assertEqual(shirt[101, 98, 3], 0)
        self.assertEqual(shirt[205, 6, 3], 0)
        self.assertEqual(self.ref[165, 133, 3], 0)

    def test_skip_finished_layer_background_and_hair_only(self):
        self.assertIsNone(recover(self.ref, {**self.layers, "topwear": self.ref.copy()}))
        self.assertIsNone(recover(np.full_like(self.ref, 255), self.layers))
        self.assertIsNone(recover(self.ref, {**self.layers, "back hair": self.ref.copy()}))
        self.ref[122:] = 0
        self.assertIsNone(recover(self.ref, self.layers))

    def test_registered_pair_is_aligned_and_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run/"portrait").mkdir()
            Image.fromarray(self.ref).save(run/"portrait/src_img.png")
            for name, mode in (("portrait.psd", "RGB"), ("portrait_depth.psd", "L")):
                doc = PSDImage.new(mode+"A", (240, 220))
                for key, array in self.layers.items():
                    doc.create_pixel_layer(Image.fromarray(array).convert(mode+"A"), name=key)
                doc.save(run/name)
            meta = run/"portrait.psd.json"
            meta.write_text(json.dumps(dict(parts={key:{} for key in self.layers})), encoding="utf8")
            ensure_outfit(run)
            before = (run/"portrait.psd").read_bytes()
            ensure_outfit(run)
            self.assertEqual(before, (run/"portrait.psd").read_bytes())
            box = json.loads(meta.read_text(encoding="utf8"))["parts"]["topwear"]["xyxy"]
            for name in ("portrait.psd", "portrait_depth.psd"):
                doc = PSDImage.open(run/name)
                shirt, = [layer for layer in doc if layer.name == "topwear"]
                self.assertEqual(list(shirt.bbox), box)
                self.assertTrue(shirt.visible)
