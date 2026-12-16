"""Local colour/detail restoration for isolated, already registered Live2D parts.

The sheets are inference batches only. No model-generated alpha or coordinates
are used by the rig. Every tile is compared with its own original independently.
"""
import hashlib
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image


PROMPT = ("Restore this exact sprite atlas for a Japanese animation. Each isolated "
          "cutout is a separate painted layer, including intentionally incomplete "
          "features and empty surfaces. Keep every cutout at its exact coordinates, "
          "scale, angle, and silhouette. Delicately retrace existing fine ink lines, "
          "remove compression noise and recover the existing soft cel shading. "
          "Keep the original palette, tiny details, highlights and perfectly flat "
          "background. Leave blank surfaces blank. No new features, facial details, "
          "costumes, seams, shadows, letters or frames. Never assemble the pieces.")
MATTE = (185, 223, 216)
PAD = 26
WIDTH, HEIGHT = 1152, 1024
LAYOUT = "parts-layout.json"


def _valid(name):
    # Names are used in both the layer directory and the new output directory.
    return (isinstance(name, str) and re.fullmatch(r"[\w-]{1,150}", name)
            and not re.fullmatch(r"(?i:con|prn|aux|nul|com[0-9]|lpt[0-9])", name))


def _skip(layer):
    name = layer["name"]
    if layer.get("hidden") or layer.get("visible") is False:
        return "hidden control layer"
    if name.startswith(("FrontHair", "BackHair", "HairLining", "FringeLining",
                        "innerCrown", "TempleCover", "ScalpCap")):
        return "hair group or its hidden backing"
    if name.startswith(("PlaneShade", "jawShadow", "fringeShadow", "hairShadow",
                        "capShade", "bowShade", "crownLight", "topwearReturn",
                        "topwearLining")) or name.endswith("Rim"):
        return "lighting or occlusion helper"
    if name.startswith(("cheek", "tear", "starEye", "blink")) or name == "teeth":
        return "procedural expression overlay"
    return None


def _read(art, name, layer):
    suffix = ".hd.png" if layer["density"] > 1 else ".png"
    with Image.open(art/(name + suffix)) as im:
        return im.convert("RGBA")


def _digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def _index(rig):
    info = json.loads(Path(rig).read_text(encoding="utf8"))
    return info.get("source_sha256"), {x["name"]: x for x in info["layers"]}


def _pack(tiles):
    """First-fit shelves, no rotation, including a gutter on all four sides."""
    pages = []
    for tile in sorted(tiles, key=lambda t: (-t["h"], -t["w"], t["name"])):
        w, h = tile["w"] + 2*PAD, tile["h"] + 2*PAD
        for page in pages:
            row = next((r for r in page["rows"] if r["height"] >= h and r["end"] + w <= WIDTH), None)
            if row is None and page["bottom"] + h <= HEIGHT:
                row = dict(top=page["bottom"], height=h, end=0)
                page["rows"].append(row)
                page["bottom"] += h
            if row is not None:
                break
        else:
            row = dict(top=0, height=h, end=0)
            page = dict(bottom=h, rows=[row], tiles=[])
            pages.append(page)
        tile.update(x=row["end"]+PAD, y=row["top"]+PAD)
        page["tiles"].append(tile)
        row["end"] += w
    return pages


def prepare(art, rig, folder, seed, names=None):
    """Write small, nonoverlapping batches for portrait_repair.edit on GPU 0."""
    art, folder = Path(art), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    source, layers = _index(rig)
    chosen = set(names) if names is not None else None
    tiles, excluded, tasks = [], {}, []
    for name, layer in layers.items():
        if chosen is not None and name not in chosen:
            continue
        if not _valid(name):
            continue
        why = _skip(layer)
        if why:
            excluded[name] = why
            continue
        try:
            im = _read(art, name, layer)
        except OSError:
            excluded[name] = "missing isolated texture"
            continue
        alpha = im.getchannel("A")
        box = alpha.point(lambda v: 255 if v > 8 else 0).getbbox()
        if not box or np.count_nonzero(np.asarray(alpha) >= 178) < 24:
            excluded[name] = "insufficient solid paint"
            continue
        w, h = box[2]-box[0], box[3]-box[1]
        # Small eye and accessory drawings need sufficient pixels for the
        # denoiser. Limit large panels, preserving aspect ratio and UVs.
        scale = min(3., 790/max(w, h), 512/math.sqrt(w*h), max(1., 188/max(w, h)))
        tiles.append(dict(name=name, origin=layer["origin"], density=layer["density"],
                          size=list(im.size), box=list(box), sha256=_digest(im),
                          w=max(1, round(w*scale)), h=max(1, round(h*scale))))
    layout = dict(source_sha256=source, excluded=excluded, pages=[])
    for i, page in enumerate(_pack(tiles)):
        size = [max(512, math.ceil(n/32)*32)
                for n in (max(r["end"] for r in page["rows"]), page["bottom"])]
        canvas = Image.new("RGB", size, MATTE)
        # Keep the VAE anchored to the registered drawing at every sigma.
        # The worker reduces this map to latent resolution with box filtering.
        # This protects open space between fingers, the pupil and thin hems
        # even in a batch with a much larger garment.
        freedom = Image.new("L", size, 0)
        for t in page["tiles"]:
            im = _read(art, t["name"], t).crop(t["box"])
            im = im.resize((t["w"], t["h"]), Image.Resampling.LANCZOS)
            alpha = im.getchannel("A")
            canvas.paste(im, (t["x"], t["y"]), alpha)
            core = np.pad((np.asarray(alpha) >= 238).astype(np.uint8), 1)
            distance = cv2.distanceTransform(core, cv2.DIST_L2, 5)[1:-1,1:-1]
            weight = np.clip(distance/8., 0., 1.)
            strength = 124 if t["name"].startswith(("iris","lash","eye","pupil","nose","mouth","jaw")) else 144
            mask = np.rint((.65+.35*weight)*strength*(np.asarray(alpha)/255)).astype(np.uint8)
            freedom.paste(Image.fromarray(mask), (t["x"], t["y"]))
        key = f"parts-{i:03d}"
        task = dict(source=key+".png", output=key+"-edit.png", prompt=PROMPT,
                    seed=(int(seed)+i+71) % (2**63))
        task["mask"] = key+"-anchor.png"
        canvas.save(folder/task["source"])
        freedom.save(folder/task["mask"])
        layout["pages"].append(dict(index=i, size=size, tiles=page["tiles"], seed=task["seed"]))
        tasks.append(task)
    (folder/LAYOUT).write_text(json.dumps(layout, indent=2), encoding="utf8")
    return tasks


def _strength(rgb):
    y = cv2.GaussianBlur(rgb.mean(2), (0, 0), .8)
    return cv2.magnitude(cv2.Sobel(y, -1, 1, 0, scale=.125),
                         cv2.Sobel(y, -1, 0, 1, scale=.125))


def _check(src, edit, mask, face):
    """Reject the model's tile before blending, even if the blend could hide drift."""
    core = mask > 210
    if core.sum() < 20:
        raise ValueError("not enough opaque area at model resolution")
    rim = np.concatenate((edit[:5].reshape(-1,3), edit[-5:].reshape(-1,3),
                          edit[:, :5].reshape(-1,3), edit[:, -5:].reshape(-1,3)))
    bg = np.median(rim, axis=0)
    if np.percentile(np.linalg.norm(rim-bg, axis=1), 96) > 14:
        raise ValueError("shape drift or ink in the gutter; separate this tile")
    # Do not use output alpha as the layer mask. Test the visible silhouette
    # against the same matte, including extra ink placed outside the sprite.
    visible = np.linalg.norm(src-MATTE, axis=2) > 24
    new = np.linalg.norm(edit-bg, axis=2) > 24
    if visible.sum() >= max(32, .45*core.sum()):
        iou = float((visible & new).sum()/max(1, (visible | new).sum()))
        if iou < (.80 if face else .76):
            raise ValueError(f"shape drift, IoU {iou:.3f}; restore original placement")
    else:
        raise ValueError("weak contrast against matte; use a different backdrop")
    delta = edit[core]-src[core]
    shift = np.median(delta, axis=0)
    chroma = np.linalg.norm(shift-shift.mean())
    mae = float(np.abs(delta).mean())
    if chroma > (10 if face else 14) or np.abs(shift).max() > 22:
        raise ValueError(f"palette or shading drift, RGB error {mae:.1f}; preserve original colours")
    if mae < .55 or np.abs(delta-shift).mean() < .5:
        raise ValueError("no new local detail; keep the original")
    # Test both displaced and missing lines. Nearby parallel shadow edges
    # are acceptable within a couple of pixels, a new eye on a jaw is not.
    grad, fresh = _strength(src), _strength(edit)
    old_ink, new_ink = grad > 8., fresh > 8.
    kernel = np.ones((5,5), np.uint8)
    def coverage(ink, other):
        near = cv2.dilate(other, kernel)
        return float((near[ink] > 5.).mean()) if ink.any() else 1.
    retained = coverage(old_ink, fresh)
    explained = coverage(new_ink, grad)
    if retained < (.76 if face else .65):
        raise ValueError(f"line loss, {retained:.0%} retained; preserve existing ink")
    if explained < (.72 if face else .60):
        raise ValueError(f"unregistered strokes, {1-explained:.0%} novel; remove new motifs")
    if mae > (18 if face else 23):
        raise ValueError(f"shading drift, RGB error {mae:.1f}; preserve values and fine strokes")
    interior = cv2.erode(core.astype(np.uint8), kernel).astype(bool)
    if interior.sum() >= 64:
        flat = interior & (grad < 3.)
        if flat.sum() >= 64:
            def grain(rgb):
                y = rgb.mean(2)
                return float(np.median(np.abs(y-cv2.GaussianBlur(y,(0,0),.8))[flat]))
            if grain(edit) > grain(src)+.75:
                raise ValueError("added grain on smooth paint; reduce noise")
        old, generated = src[interior].mean(1), edit[interior].mean(1)
        if old.std() > 8:
            correlation = float(np.mean((old-old.mean())*(generated-generated.mean()))/
                                max(1., float(old.std()*generated.std())))
            if correlation < (.76 if face else .65):
                raise ValueError(f"internal detail drift, correlation {correlation:.2f}; retain landmarks")
        if old.std() < 5 and generated.std() > old.std()+5:
            raise ValueError("hallucinated detail on a blank surface")
    return dict(iou=round(iou, 4), rgb_mae=round(mae, 3), median_rgb_shift=shift.tolist(),
                line_retention=round(retained, 4), line_agreement=round(explained, 4))


def _contrast(src, edit, mask, face):
    """Measure signed, zero-displacement agreement away from the matte.

    An outline displaced a couple of pixels can pass a silhouette test and
    a nearest-edge check. On that outline the two signed residuals have
    opposite phase. Do not realign or paste the generated stroke.
    """
    def band(rgb):
        y = rgb.mean(2)
        return y-cv2.GaussianBlur(y, (0,0), 1.6)
    inside = cv2.erode((mask >= 248).astype(np.uint8), np.ones((13,13),np.uint8))
    original, edited = band(src)*inside, band(edit)*inside
    xx, xy, yy = original**2, original*edited, edited**2
    if np.count_nonzero(xx > 4.) < 24:
        raise ValueError("insufficient interior strokes to confirm alignment")
    score = float(xy.sum()/max(1., np.sqrt(xx.sum()*yy.sum())))
    if score < (.80 if face else .72):
        raise ValueError(f"misaligned interior strokes ({score:.3f}); preserve the original line positions")
    # Fit a positive local contrast multiplier, never a new ink map. Even
    # when most of a tile is sound, a second seam must be ignored locally.
    xx,xy,yy = (cv2.GaussianBlur(x,(0,0),3.) for x in (xx,xy,yy))
    confidence = np.clip((xy/np.sqrt(xx*yy+1.)-.82)/.14, 0., 1.)
    boost = np.clip(xy/(xx+1.)-1., 0., .5)
    return boost*confidence*inside*(original*edited > 0), score


def _volume_mask(art, layers, tile):
    """Keep both sides of the moving inset in their original shared palette."""
    if tile["name"] != "topwear" or "topwearVolume" not in layers:
        return None
    other = layers["topwearVolume"]
    alpha = np.asarray(_read(art, "topwearVolume", other).getchannel("A"))
    scale = other["density"]/tile["density"]
    x,y = [(a-b)*other["density"] + .5*(scale-1.)
           for a,b in zip(tile["origin"],other["origin"])]
    return cv2.warpAffine(alpha, np.float32([[scale,0,x],[0,scale,y]]), tuple(tile["size"]),
                          flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)


def _restore(image, tile, source, candidate, face, volume=None):
    """Modulate existing texture contrast without moving or introducing lines."""
    x, y, w, h = (tile[k] for k in ("x", "y", "w", "h"))
    crop = (x-PAD, y-PAD, x+w+PAD, y+h+PAD)
    src = np.asarray(source.crop(crop), dtype=np.float32)
    edit = np.asarray(candidate.crop(crop), dtype=np.float32)
    l,t,r,b = tile["box"]
    mask = image.getchannel("A").crop(tile["box"]).resize((w,h), Image.Resampling.LANCZOS)
    mask = np.pad(np.asarray(mask), PAD)
    checks = _check(src, edit, mask, face)
    boost, score = _contrast(src, edit, mask, face)
    checks["stroke_alignment"] = round(score, 4)
    boost = cv2.resize(boost[PAD:-PAD,PAD:-PAD], (r-l,b-t), interpolation=cv2.INTER_LINEAR)
    rgba = np.array(image)
    roi = rgba[t:b, l:r]
    covered = roi[:,:,3] >= 248
    if volume is not None:
        covered &= volume[t:b,l:r] < 8
    # A tight crop can be fully opaque all the way to a tile edge. Give
    # distanceTransform an explicit outside and protect moving overlaps
    # in registration units, even when the two textures differ in density.
    dist = cv2.distanceTransform(np.pad(covered.astype(np.uint8),1), cv2.DIST_L2, 5)[1:-1,1:-1]
    guard = max(6., 4.*tile["density"]) if tile["name"].startswith("topwear") else 3.
    amount = np.clip((dist-guard)/3.,0.,1.)
    rgb = roi[:,:,:3].astype(np.float32)
    lum = rgb.mean(2)
    detail = lum-cv2.GaussianBlur(lum,(0,0),1.15)
    gain = amount*boost*detail
    # Within each neighbourhood, avoid both bright and dark ringing.
    # Constant areas cannot acquire a second contour or a glow.
    limit = 4. if face else 5.
    kernel = np.ones((3,3), np.uint8)
    gain = np.clip(gain,cv2.erode(lum,kernel)-lum,cv2.dilate(lum,kernel)-lum)
    gain = np.clip(gain,-limit,limit)
    roi[:,:,:3] = np.rint(rgb + gain[:,:,None]).clip(0,255).astype(np.uint8)
    changed = np.any(roi[:,:,:3] != rgb, axis=2)
    if changed.sum() < max(10, .015*np.count_nonzero(covered)):
        raise ValueError("no usable detail inside protected edges; keep the original")
    checks["changed_pixels"] = int(changed.sum())
    return Image.fromarray(rgba), checks


def accept(art, rig, folder, out):
    """Export approved RGBA cuts; a failed tile has no effect on its neighbours."""
    art, folder, out = Path(art), Path(folder), Path(out)
    layout = json.loads((folder/LAYOUT).read_text(encoding="utf8"))
    source, layers = _index(rig)
    if layout["source_sha256"] != source:
        raise ValueError("Redraw request belongs to a different PSD")
    out.mkdir(exist_ok=True, parents=True)
    accepted, rejected = {}, {}
    for i, page in enumerate(layout["pages"]):
        key = f"parts-{i:03d}"
        try:
            with Image.open(folder/(key+".png")) as inp, Image.open(folder/(key+"-edit.png")) as img:
                if list(img.size) != page["size"] or img.size != inp.size:
                    raise ValueError("changed atlas size; regenerate without resizing")
                ref, edit = inp.convert("RGB"), img.convert("RGB")
        except (OSError, ValueError) as exc:
            for tile in page["tiles"]:
                if _valid(tile["name"]):
                    rejected[tile["name"]] = f"invalid atlas: {exc}"
            continue
        for t in page["tiles"]:
            name = t["name"]
            if not _valid(name):
                continue
            try:
                layer = layers.get(name)
                if not layer or _skip(layer) or any(t[k]!=layer[k] for k in ("origin","density")):
                    raise ValueError("registration changed; rebuild part sheets")
                original = _read(art, name, layer)
                if list(original.size)!=t["size"] or _digest(original)!=t["sha256"]:
                    raise ValueError("texture changed; rebuild part sheets")
                face = "Face" in layer.get("group", []) or name.startswith(
                    ("jaw","white","iris","eyeLight","pupil","lash","lid","brow","mouth","nose"))
                result, stats = _restore(original, t, ref, edit, face, _volume_mask(art, layers, t))
            except (ValueError, OSError, cv2.error) as exc:
                rejected[name] = str(exc)
                continue
            result.save(out/(name+".png"))
            accepted[name] = dict(origin=t["origin"], density=t["density"], size=t["size"],
                                  filename=name+".png", engine="Qwen-Image-2.1-Turbo",
                                  seed=page["seed"], **stats)
    return accepted, rejected
