"""Low-memory preview for the editable portrait PSD.

All exported layers use straight RGBA, full opacity and normal blending.
Keep the editable channels encoded by psd-tools. During save, the embedded
preview can be accumulated once with the same source-over operation, touching
only the bounds of the visible cels instead of the entire canvas per cel.
"""
import numpy as np
from PIL import Image
from psd_tools import PSDImage


class Artwork(PSDImage):
    @classmethod
    def white_canvas(cls, size):
        psd = cls.new("RGB", size, color=(255, 255, 255))
        psd._flat = np.zeros((size[1], size[0], 4), np.float32)
        return psd

    def add_cel(self, rgba, name, left, top, visible=True):
        """Preserve pixels outside the canvas in the editable layer."""
        layer = self.create_pixel_layer(Image.fromarray(rgba), name=name, left=left, top=top)
        if not visible:
            layer.visible = False
            return
        h, w = rgba.shape[:2]
        l, t = max(0, left), max(0, top)
        r, b = min(self.width, left+w), min(self.height, top+h)
        if l >= r or t >= b:
            return
        view = self._flat[t:b, l:r]
        src = rgba[t-top:b-top, l-left:r-left]
        alpha = src[:, :, 3:].astype(np.float32) / 255.
        view[:, :, :3] += (src[:, :, :3] - view[:, :, :3]) * alpha
        view[:, :, 3:] += (1. - view[:, :, 3:]) * alpha

    def composite(self, *args, **kwargs):
        # Restrict the shortcut to the ordinary save preview on our canvas.
        if (getattr(self, "_flat", None) is not None and not args
                and set(kwargs) <= {"color", "alpha"}
                and kwargs.get("alpha") == 1.
                and kwargs.get("color") == (1., 1., 1.)):
            # psd-tools stores the straight RGB of partly covered pixels.
            # Only entirely empty pixels use the document's white background.
            alpha = self._flat[:, :, 3:]
            rgb = np.full(self._flat.shape[:2] + (3,), 255., np.float32)
            np.divide(self._flat[:, :, :3], alpha, out=rgb, where=alpha > 0.)
            return Image.fromarray(np.rint(rgb).clip(0, 255).astype(np.uint8))
        return super().composite(*args, **kwargs)
