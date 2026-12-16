"""Prepare a portrait PNG locally, preserving existing transparency by default."""
import argparse
import json
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo


# Optional Apache-2.0 weights from https://huggingface.co/skytnt/anime-seg
MODEL = Path(__file__).resolve().parents[1] / ".local/anime-seg/isnetis.onnx"
MATTING = MODEL.parents[1] / "matting"
ALTERNATIVES = ("ben3", "birefnet")
MAX_SIDE = 8192
MAX_PIXELS = 24_000_000


def character_mask(rgb):
    """Run SkyTNT's 1024px IS-Net export on CPU, undoing its square padding."""
    if not MODEL.is_file():
        return None
    size = 1024
    h, w = rgb.shape[:2]
    scale = size/max(w, h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    x, y = (size-nw)//2, (size-nh)//2
    padded = np.zeros((size, size, 3), np.uint8)
    padded[y:y+nh, x:x+nw] = cv2.resize(rgb, (nw, nh))
    net = cv2.dnn.readNetFromONNX(str(MODEL))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    net.setInput(cv2.dnn.blobFromImage(padded, 1/255))
    mask = net.forward()[0, 0, y:y+nh, x:x+nw]
    return cv2.resize(mask, (w, h))


def border(values):
    return np.concatenate((values[0], values[-1], values[:, 0], values[:, -1]))


def flat_matte(rgb, prior):
    """Recover thin lines and the spaces between locks on a solid background."""
    edge = border(rgb)
    if prior is not None:
        edge = edge[border(prior) < .1]
    if not len(edge):
        return None
    color = np.median(edge, axis=0).astype(np.int16)
    difference = np.max(np.abs(rgb.astype(np.int16) - color), axis=2).astype(np.uint8)
    samples = difference[prior < .05] if prior is not None else border(difference)
    if not samples.size or np.mean(samples <= 14) < (.85 if prior is not None else .55):
        return None
    noise = float(np.percentile(samples[samples <= 14], 95))
    near = difference <= max(9, noise+4)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(near.astype(np.uint8))
    area = stats[:, cv2.CC_STAT_AREA]
    exterior = np.zeros(len(area), bool)
    exterior[border(labels)] = True
    exterior[0] = False
    if prior is not None:
        # Score entire enclosed islands, preserving white eyes, outfits and pins.
        score = np.bincount(labels.ravel(), weights=prior.ravel(),
                            minlength=len(area)) / np.maximum(1, area)
        # A pale fold near the contour often includes a few low-confidence
        # outline pixels. Do not erase its entire enclosed highlight on the
        # strength of those pixels. Require both semantic support and a real
        # colour difference from the measured background noise. Neutral holes
        # between strands, or areas connected to the frame, keep the old test.
        pigmented = np.bincount(labels.ravel(), weights=(difference > noise+1).ravel(),
                                 minlength=len(area))
        highlight = (~exterior & (score >= .84) & (pigmented >= .45*area))
        background = (score < .95) & ~highlight
    else:
        # With no weights, remove border-connected color and small nearby gaps.
        dist = cv2.distanceTransform((~exterior[labels]).astype(np.uint8), cv2.DIST_L2, 5)
        near_edge = np.zeros(len(area), bool)
        near_edge[labels[dist < .065*min(labels.shape)]] = True
        background = exterior | (near_edge & (area >= 4) & (area < labels.size*.005))
    background[0] = False
    bg = background[labels]
    if not np.any(bg):
        return None

    # Estimate coverage from local foreground contrast in a narrow edge band.
    # Interior details retain their original RGB, including solid white fills.
    radius = max(2, min(6, round(min(labels.shape)/400)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    band = cv2.dilate(bg.astype(np.uint8), kernel).astype(bool)
    peak = cv2.dilate(difference, kernel)
    alpha = np.ones(labels.shape, np.float32)
    alpha[band] = (difference[band].astype(np.float32)-noise) / (.91*np.maximum(peak[band], 35))
    alpha[bg & (peak < 20)] = 0
    if prior is not None:
        # Highlights can touch the outside through a break in the outline.
        # Keep those pixels when the semantic mask places them inside the hair.
        rim = cv2.dilate(exterior[labels].astype(np.uint8), kernel).astype(bool)
        alpha[rim] = np.maximum(alpha[rim], (prior[rim]-.83)/.15)
        # The coverage estimate can drop *inside* a fine ink line on a
        # white sleeve. Bridge only narrow valleys with paint on opposite
        # sides and a foreground prior across the valley. Sample the
        # unmodified matte to avoid growing the stroke by repeated passes.
        coverage = alpha.clip(0, 1)
        valid = (coverage < .94) & (prior > .55) & band
        ys, xs = np.nonzero(valid)
        if len(xs):
            yy, xx = ys + 2, xs + 2
            pad = np.pad(coverage, 2)
            joined = coverage[ys, xs]
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                left = pad[yy-dy, xx-dx]
                right = pad[yy+dy, xx+dx]
                # A half-covered outer ink pixel can itself be
                # antialiased against a much darker interior stroke.
                bridge = np.minimum(np.minimum(left, right)*1.84,
                                    np.maximum(left, right))
                joined = np.maximum(joined, bridge)
            support = ((prior[ys, xs]-.55)/.16).clip(0, 1)
            alpha[ys, xs] = np.maximum(alpha[ys, xs], joined * support)
    return alpha.clip(0, 1), color


def local_matte(rgb, mode):
    """Run only the selected public ONNX export. No network or GPU required."""
    weights = MATTING / (mode + ".onnx")
    if not weights.is_file():
        raise ValueError(f"Missing background model: {weights}")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError("Install onnxruntime in the seethrough environment.") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    session = ort.InferenceSession(str(weights), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    if mode == "ben3":
        # PramaLLC/BEN3 takes RGB in [0,1]. The graph already applies sigmoid.
        img = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
        tensor = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)/255
        masks, scores = session.run(["masks", "scores"], {"images": tensor})
        mask = masks[0, scores[0].argmax()]
    else:
        # onnx-community/BiRefNet-ONNX expects normalized RGB and returns logits.
        img = Image.fromarray(rgb).resize((1024, 1024), Image.Resampling.BILINEAR)
        norm = (np.asarray(img)/255. - [.485, .456, .406]) / [.229, .224, .225]
        tensor = np.ascontiguousarray(norm.transpose(2, 0, 1)[None], dtype=np.float32)
        logits = session.run(None, {session.get_inputs()[0].name: tensor})[-1][0, 0]
        mask = 1. / (1. + np.exp(-logits.clip(-80, 80)))
    return cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def prepare(image, mode):
    image = ImageOps.exif_transpose(image).convert("RGBA")
    lo, hi = image.getchannel("A").getextrema()
    if hi == 0:
        raise ValueError("The input is fully transparent.")
    if mode == "keep" or (mode == "auto" and lo < 255):
        return image, "preserved"

    # For explicit re-matting, never reveal pixels the input made transparent.
    canvas = Image.new("RGB", image.size, "white")
    canvas.paste(image, mask=image.getchannel("A"))
    rgb = np.asarray(canvas)
    out = np.array(image)
    if mode in ALTERNATIVES:
        # A second color-based cut would reintroduce the same faint fragments.
        matte, method = local_matte(rgb, mode), mode
    else:
        prior = character_mask(rgb)
        flat = flat_matte(rgb, prior)
        if flat is None:
            if prior is None:
                raise ValueError(f"Use a solid backdrop or install skytnt/anime-seg at {MODEL}")
            matte = np.clip((prior-.025)/.95, 0, 1)
            method = "anime-seg"
        else:
            matte, color = flat
            method = "anime-seg + flat background" if prior is not None else "flat background"
            # Undo the matte color in partially covered pixels to avoid a white halo.
            boundary = (matte > 0) & (matte < out[:, :, 3]/255)
            pixels = color + (rgb[boundary].astype(np.float32)-color) / matte[boundary, None]
            out[boundary, :3] = np.rint(pixels.clip(0, 255)).astype(np.uint8)
    out[:, :, 3] = np.minimum(out[:, :, 3], np.rint(255*matte).astype(np.uint8))
    if not np.any(out[:, :, 3] > 127) or not np.any(out[:, :, 3] < 128):
        raise ValueError("Could not separate the subject. Try a uniform contrasting background.")
    return Image.fromarray(out), method


def studio_matte(source, mode):
    plate, method, curves = _studio_matte(source, mode)
    if mode != "keep" and source.convert("RGBA").getchannel("A").getextrema()[0] == 255:
        from portrait_checker import remove_grid
        rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
        plate, count = remove_grid(rgb, plate)
        if count:
            method += f" + checkerboard ({count} px)"
    return plate, method, curves


def recover_painted_interiors(rgb, base, prior, flat):
    """Restore pigment in enclosed holes missed by the foreground network.

    Check the *inside* of each uncertain patch. Its rim will often contain
    dark ink even around a real gap. The independent anime mask, measured
    backdrop and local coverage must agree. Leave open space, outer edges
    and the model's treatment of real negative space between locks intact.
    """
    if flat is None or prior is None:
        return base
    coverage, colour = flat
    weak = (base < .93).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(weak)
    h, w = base.shape
    result = base.copy()
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if not x or not y or x+width >= w or y+height >= h:
            continue
        if area < 8 or area > .045*w*h:
            continue
        box = np.s_[y:y+height, x:x+width]
        island = labels[box] == index
        depth = cv2.distanceTransform(np.pad(island.astype(np.uint8), 1),
                                      cv2.DIST_L2, 5)[1:-1, 1:-1]
        if depth.max() < 1.9:
            continue
        middle = depth > .32*depth.max()
        if np.mean(prior[box][middle]) < .92 or np.mean(coverage[box][middle]) < .9:
            continue
        signal = abs(rgb[box][middle].astype(np.int16)-colour).max(axis=1)
        # White slits between two blue locks may also get a high semantic
        # confidence. Do not let their painted edges vote for filling them.
        if np.mean(signal > 9) < .70 or np.mean(signal < 5) > .09:
            continue
        support = np.minimum(prior[box], coverage[box])
        fill = np.clip((support-.80)/.15, 0., 1.)
        target = result[box]
        target[island] = np.maximum(target[island], fill[island])
    return result


def _studio_matte(source, mode):
    """Keep the BEN3 silhouette for decomposition. Carry measured wisps separately."""
    automatic = mode == "auto"
    if mode != "hybrid" and not (automatic and MODEL.is_file() and (MATTING/"ben3.onnx").is_file()
                                  and source.convert("RGBA").getchannel("A").getextrema()[0] == 255):
        return (*prepare(source, mode), [])
    if not MODEL.is_file():
        raise ValueError(f"Missing anime-seg model: {MODEL}")
    import portrait_wisps
    try:
        plate, _ = prepare(source, "ben3")
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        canvas = Image.new("RGB", rgba.size, "white")
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        rgb = np.asarray(canvas)
        prior = character_mask(rgb)
        base = np.asarray(plate.getchannel("A"), dtype=np.float32)/255
        flat = flat_matte(rgb, prior)
        painted = recover_painted_interiors(rgb, base, prior, flat)
        if np.any(painted > base):
            # A user's own transparency is always an upper bound.
            limit = np.asarray(rgba.getchannel("A"))
            alpha = np.minimum(limit, np.rint(255*painted).astype(np.uint8))
            plate.putalpha(Image.fromarray(alpha))
            base = alpha.astype(np.float32)/255
        curves = portrait_wisps.trace(rgb, base, prior, flat)
    except (OSError, ValueError, cv2.error) as exc:
        if not automatic:
            raise
        print(f"BEN3 unavailable ({exc}). Using the original matte.", flush=True)
        return (*prepare(source, "auto"), [])
    return plate, f"BEN3 + anime-seg, {len(curves)} stroke candidates", curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--background", choices=("auto", "keep", "remove", "hybrid", *ALTERNATIVES), default="auto")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.resolve() == args.input.resolve():
        parser.error("Use a distinct .png output path.")
    try:
        # Inspect the actual file format and header before decoding pixel data.
        with Image.open(args.input, formats=("PNG", "JPEG", "WEBP")) as source:
            if max(source.size) > MAX_SIDE or source.width * source.height > MAX_PIXELS:
                raise ValueError("The portrait must be at most 8192 px per side and 24 megapixels.")
            result, method, curves = studio_matte(source, args.background)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # A later BEN3-only run may have identical pixels. Disambiguate the
        # prepared files so its digest can never select stale stroke evidence.
        tag = PngInfo()
        if curves:
            tag.add_text("yeoul.wisps", hashlib.sha256(json.dumps(curves).encode()).hexdigest())
        result.save(args.output, format="PNG", compress_level=3, pnginfo=tag)
        if curves:
            from portrait_wisps import digest
            evidence = dict(sha256=digest(args.output), size=result.size, curves=curves)
            args.output.with_suffix(".wisps.json").write_text(json.dumps(evidence),encoding="utf8")
    except Image.UnidentifiedImageError:
        parser.error("Expected a PNG, JPEG or WebP portrait.")
    except (OSError, ValueError, Image.DecompressionBombError, cv2.error) as exc:
        parser.error(str(exc))
    print(f"Portrait ready ({method}): {args.output}", flush=True)


if __name__ == "__main__":
    main()
