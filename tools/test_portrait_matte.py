"""Optional ONNX background modes, without downloading weights during tests."""
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image


prepare = runpy.run_path(str(Path(__file__).with_name("prepare-portrait.py")))["prepare"]


class Background(unittest.TestCase):
    def test_hat_registration_bridge_does_not_keep_a_floating_dot(self):
        from hair_matte import remove_flecks
        image=np.zeros((126,155,4),np.uint8)
        image[8:106,8:130,3]=255
        image[48,130:136,3]=[52,7,8,73,39,10]
        hair=image.copy()
        self.assertEqual(remove_flecks(hair),0)
        self.assertGreater(remove_flecks(image,ornament=True),0)
        np.testing.assert_array_equal(image[48,130:136,3],[52,7,0,0,0,0])

    def test_ornaments_keep_opaque_studs_and_attached_threads(self):
        from hair_matte import remove_flecks
        image=np.zeros((270,380,4),np.uint8)
        image[18:242,16:320]=[83,126,142,255]
        image[98:100,322:324]=[175,194,230,103]
        image[113:115,322:324]=[246,160,64,252]
        image[153,319:340]=[191,62,104,75]
        image[157:159,361:363]=[211,162,255,56]
        expected=image.copy()
        expected[98:100,322:324,3]=0
        self.assertEqual(remove_flecks(image,ornament=True),4)
        np.testing.assert_array_equal(image,expected)

    def test_ben3_ranked_mask_keeps_transparent_input_and_rgb(self):
        rgba = np.full((3, 5, 4), [255, 100, 70, 255], np.uint8)
        rgba[1, 1, 3] = 0
        masks = np.zeros((1, 3, 3, 5), np.float32)
        masks[0, 2, :, :3] = 1
        masks[0, 2, :, 3] = .25
        ort = MagicMock()
        session = ort.InferenceSession.return_value
        session.run.return_value = masks, np.array([[-2., .1, 1.]])
        with patch.dict(sys.modules, onnxruntime=ort), patch.object(Path, "is_file", return_value=True):
            image, method = prepare(Image.fromarray(rgba), "ben3")
        self.assertEqual(method, "ben3")
        inputs = session.run.call_args.args[1]["images"]
        self.assertEqual(inputs.shape, (1, 3, 1024, 1024))
        self.assertEqual(inputs.dtype, np.float32)
        np.testing.assert_array_equal(np.array(image)[:, :, :3], rgba[:, :, :3])
        np.testing.assert_array_equal(np.array(image)[1, :, 3], [255, 0, 255, 64, 0])

    def test_birefnet_logits(self):
        ort = MagicMock()
        session = ort.InferenceSession.return_value
        session.run.return_value = [np.array([[[[-80., 0., 80.]]]], np.float32)]
        with patch.dict(sys.modules, onnxruntime=ort), patch.object(Path, "is_file", return_value=True):
            image, method = prepare(Image.new("RGB", (3, 1)), "birefnet")
        self.assertEqual(method, "birefnet")
        np.testing.assert_array_equal(np.array(image)[0, :, 3], [0, 128, 255])

    def test_auto_preserves_alpha_and_missing_model_is_explicit(self):
        source = Image.new("RGBA", (8, 8), (23, 99, 81, 125))
        with patch.object(Path, "is_file", return_value=False):
            result, method = prepare(source, "auto")
            self.assertEqual(method, "preserved")
            np.testing.assert_array_equal(np.asarray(result), np.asarray(source))
            with self.assertRaisesRegex(ValueError, "ben3.onnx"):
                prepare(source, "ben3")
