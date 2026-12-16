"""Optional, procedural expression layers for the copy used by PSD2Live."""
import numpy as np
from PIL import Image, ImageDraw


def add_closed_lashes(psd):
    """Synthesize closed-eye variants from the per-side sclera and lash layers."""
    by = {layer.name: layer for layer in psd}
    added = []
    for side in ("r", "l"):
        key = "eye close-" + side
        white, lash, iris = (by.get(name + "-" + side) for name in ("eyewhite", "eyelash", "irides"))
        if key in by or any(p is None for p in (white, lash, iris)) or white.width < 8:
            continue
        pixels = np.asarray(lash.topil().convert("RGBA"))
        colors = pixels[pixels[:, :, 3] > 150, :3]
        if not len(colors):
            continue
        ink = tuple(np.percentile(colors, 16, axis=0).astype(int).tolist()) + (250,)
        w, h, pad = white.width, white.height, max(4, white.width // 3)
        image = Image.new("RGBA", (4 * (w + 2 * pad), 4 * (h + 2 * pad)))
        draw = ImageDraw.Draw(image)
        # Outer corner to nose. Supersample the arc and three tapered lash tips.
        def point(t, offset=0):
            x = 1.15 * t - .12
            y = h * (.58 + .06 * t + .13 * np.sin(np.pi * t)) + offset * w
            return 4 * (pad + (x if side == "r" else 1 - x) * w), 4 * (pad + y)
        ts = np.linspace(0, 1, 64)
        arc = [point(t, -.045 * np.sin(t * np.pi) - .017 * (1-t)) for t in ts]
        arc += [point(t, .038 * np.sin(t * np.pi) + .015 * (1-t)) for t in ts[::-1]]
        draw.polygon(arc, fill=ink)
        for t in (.065, .14, .215):
            draw.polygon([point(t, .012), point(t - .11, -.075), point(t + .08, -.006)], fill=ink)
        image = image.resize((image.width // 4, image.height // 4), Image.Resampling.LANCZOS)
        x, y, x2, y2 = image.getbbox()
        layer = psd.create_pixel_layer(image.crop((x, y, x2, y2)), name=key,
                                       left=white.left + x - pad, top=white.top + y - pad)
        psd.insert(list(psd).index(iris) + 1, layer)
        # PSD2Live only exports visible layers. The rig switches these off at rest.
        added.append(key)
    return added


def add_open_mouth(psd):
    """PSD2Live expects an open mouth to squash, even for a closed-mouth portrait."""
    layers = {layer.name: layer for layer in psd}
    mouth = layers.get("mouth")
    face = layers.get("face")
    if mouth is None or face is None or not (12 <= mouth.width < face.width * .48):
        return []
    a = np.asarray(mouth.topil().convert("RGBA"))
    dark = (a[:, :, 3] > 120) & (a[:, :, 1] < 150)
    # A large dark interior probably means that the artist already drew one.
    if not dark.any() or dark.sum() > .055 * mouth.width**2:
        return []
    y, x = np.nonzero(dark)
    left, right = np.percentile(x, [1, 99])
    span = right - left
    if span < .45 * mouth.width:
        return []
    w = max(12, round(span * 1.04))
    h = round(.45 * w)
    # Follow the tilt of the original mouth line. All dimensions are relative
    # to that line, independent of canvas resolution and character location.
    tilt = np.clip(np.polyfit(x, y, 1)[0], -.25, .25)
    yy, xx = np.mgrid[0:4*h, 0:4*w]
    u = (xx + .5) / (2*w) - 1
    v = (yy + .5) / (4*h)
    gap = 1 - u**2
    top = .05 + .08 * gap
    bottom = top + .80 * gap
    rgba = np.zeros((*v.shape, 4), dtype=np.uint8)
    inside = (v >= top) & (v <= bottom)
    rgba[inside] = (114, 39, 33, 255)
    rgba[inside & (v > .55 + .40*u**2)] = (248, 138, 124, 255)
    rgba[inside & (v < top + .125*gap)] = (255, 244, 223, 255)
    rgba[inside & (np.minimum(v-top, bottom-v) < .038)] = (128, 52, 40, 255)
    image = Image.fromarray(rgba).rotate(-np.degrees(np.arctan(tilt)), expand=True,
                                         resample=Image.Resampling.BICUBIC)
    image = image.resize((image.width//4, image.height//4), Image.Resampling.LANCZOS)
    cx = mouth.left + (left + right) / 2
    cy = mouth.top + np.median(y) + .32*h
    index = psd.index(mouth)
    psd.remove(mouth)
    layer = psd.create_pixel_layer(image, name="mouth", left=round(cx-image.width/2),
                                   top=round(cy-image.height/2))
    psd.insert(index, layer)
    return ["mouth"]
