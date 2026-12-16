"""Keep a layer-for-layer PSD with an inexpensive, accurate normal preview."""
from io import BytesIO
from unittest import TestCase, mock

import numpy as np
from PIL import Image
from psd_tools import PSDImage

from portrait_psd import Artwork


class ArtworkTests(TestCase):
    def test_white_preview_matches_standard_stack_and_preserves_hidden_cels(self):
        size = (105, 77)
        standard = PSDImage.new("RGB", size, color=(255, 255, 255))
        fast = Artwork.white_canvas(size)
        rng = np.random.default_rng(907)
        for i, (x, y) in enumerate([(-22,-14), (0,0), (48,29), (12,8), (98,-2), (107,33)]):
            rgba = rng.integers(0, 256, (65, 71, 4), dtype=np.uint8)
            name = "cel" + str(i)
            show = i != 3
            layer = standard.create_pixel_layer(Image.fromarray(rgba), name=name, left=x, top=y)
            layer.visible = show
            fast.add_cel(rgba, name, x, y, visible=show)
        def round_trip(psd):
            buf = BytesIO()
            psd.save(buf)
            buf.seek(0)
            return PSDImage.open(buf)
        control = round_trip(standard)
        with mock.patch.object(PSDImage, "composite", side_effect=AssertionError("full canvas")):
            actual = round_trip(fast)
        np.testing.assert_allclose(np.asarray(actual.topil()), np.asarray(control.topil()), atol=1.)
        self.assertEqual(len(actual), 6)
        for a,b in zip(actual,control):
            self.assertEqual((a.name,a.visible,a.bbox), (b.name,b.visible,b.bbox))
            np.testing.assert_array_equal(np.asarray(a.topil()), np.asarray(b.topil()))
