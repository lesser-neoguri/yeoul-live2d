"""Recover an omitted jacket/shirt from the registered plate of a cropped bust."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage


def recover(ref, layers):
    """Return a body plate only for a broad unexplained foreground below the neck.

    Back hair may extend over the whole chest in the inferred stack. Its alpha
    alone cannot tell us whether the source was actually reconstructed.
    """
    if "topwear" in layers or not {"neck", "face"} <= layers.keys():
        return
    alpha = ref[:, :, 3]
    x, y, w, h = cv2.boundingRect((alpha > 128).astype("uint8"))
    if not w or np.mean(alpha[y:y+h, x:x+w] > 128) > .97:
        return  # Opaque backgrounds including letterboxed photos.
    neck = layers["neck"][:, :, 3]
    nx, ny, nw, nh = cv2.boundingRect((neck > 128).astype("uint8"))
    _, fy, width, fh = cv2.boundingRect((layers["face"][:, :, 3] > 128).astype("uint8"))
    center, chin = nx + nw / 2, fy + fh
    if not nw or not width or ny + nh <= chin or y+h < chin + .35*width:
        return
    cover = np.maximum.reduce([im[:, :, 3] for key, im in layers.items() if key not in ("back hair", "neck")])
    exposed = (alpha > 128) & (cover < 80) & (neck < 80)
    exposed[:max(0, chin-round(.25*width))] = False
    # Screenshots can retain a two-tone transparency grid inside the gaps
    # above the collar. Do not mistake it for the upper edge of the jacket.
    collar = ref[:chin, :, :3]
    neutral = (np.ptp(collar, axis=2) < 3) & (collar[:, :, 0] > 220)
    gray = collar[neutral & exposed[:chin], 0]
    grid = len(gray) > .01*width**2 and np.percentile(gray, 90)-np.percentile(gray, 10) > 10
    if grid:
        exposed[:chin] &= cv2.dilate(neutral.astype("uint8"), np.ones((5,5), np.uint8)) == 0
    if "back hair" in layers:
        back = layers["back hair"]
        matched = cv2.absdiff(back, ref)[:, :, :3].max(axis=2) <= 30
        exposed &= ~((back[:, :, 3] > 100) & matched)

    # Anchor the torso to the neck, not the center of the square texture.
    # Reject flyaways, gaps between locks and disconnected props.
    pad = max(2, round(.02*width))
    near = cv2.dilate(neck, np.ones((2*pad+1,)*2, np.uint8)) > 128
    _, labels, stats, _ = cv2.connectedComponentsWithStats(exposed.astype("uint8"))
    adjacent = np.unique(labels[near & exposed])
    trunk = [i for i in adjacent if stats[i, 4] > .16*width**2
             and stats[i, 2] > .63*width and stats[i, 1]+stats[i, 3] > chin+.32*width
             and stats[i, 0] < center < stats[i, 0]+stats[i, 2]]
    if not trunk:
        return
    # Include separate collar islands on either side of the neck.
    visible = np.isin(labels, [i for i in adjacent if stats[i, 4] > .006*width**2])
    hull = np.zeros_like(alpha)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(visible.astype("uint8"))), 255)
    # A removed accessory can leave a fully transparent hole inside the
    # torso. Preserve exterior transparency and the antialiased sleeve edge.
    exterior = np.pad((alpha < 240).astype("uint8"), 1, constant_values=1)
    cv2.floodFill(exterior, None, (0, 0), 2)
    filled = (exterior[1:-1, 1:-1] == 1) & (hull > 0)
    silhouette = alpha.copy()
    silhouette[filled] = 255
    fringe = max(1, round(.008*width))
    shape = cv2.dilate(hull, np.ones((2*fringe+1,)*2, np.uint8))
    if grid:
        shape[:chin][neutral] = 0
    # The predicted neck may extend well over the actual neckline. Preserve
    # the visible collar where the painted surface departs from the neck.
    same = cv2.absdiff(layers["neck"], ref)[:, :, :3].max(axis=2) < 38
    margin = cv2.distanceTransform((neck > 128).astype("uint8"), cv2.DIST_L2, 5)
    shape[(margin > fringe) & (same | (margin > .12*width) | (cover > 10))] = 0
    shape = cv2.morphologyEx(shape, cv2.MORPH_CLOSE, np.ones((fringe, fringe), np.uint8))
    shirt = ref.copy()
    shirt[:, :, 3] = np.minimum(silhouette, shape)
    # Extend fabric under moving hair, without copying a second stationary
    # curl, face, or background pixels onto the chest.
    hidden = cv2.dilate(cover, np.ones((2*fringe+1,)*2, np.uint8)) > 10
    paint = visible & ~hidden & (alpha > 210)
    if not paint.any():
        return
    _, nearest = cv2.distanceTransformWithLabels(
        (~paint).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    palette = np.zeros((nearest.max()+1, 3), np.uint8)
    palette[nearest[paint]] = ref[paint, :3]
    under = cv2.GaussianBlur(palette[nearest], (0, 0), max(1., width*.009))
    missing = (shirt[:, :, 3] > 0) & (hidden | (alpha < 100))
    shirt[missing, :3] = under[missing]
    shirt[shirt[:, :, 3] == 0] = 0
    return shirt


def find_missing(run, parts):
    """Inspect a registered extraction without changing its files."""
    reference = run/"portrait/src_img.png"
    if not reference.is_file():
        return
    if "topwear" in parts or not {"face", "neck"} <= parts.keys():
        return
    psd = PSDImage.open(run/"portrait.psd")
    with Image.open(reference) as image:
        if image.size != psd.size:
            return
        ref = np.asarray(image.convert("RGBA"))
    layers = {}
    for layer in psd:
        if layer.visible and layer.kind == "pixel":
            canvas = Image.new("RGBA", psd.size)
            canvas.paste(layer.topil().convert("RGBA"), (layer.left, layer.top))
            layers[layer.name] = np.asarray(canvas)
    return recover(ref, layers)


def ensure_outfit(run):
    """Patch only the new job's aligned PSD pair, before either rig is built."""
    sidecar = run/"portrait.psd.json"
    meta = json.loads(sidecar.read_text(encoding="utf8"))
    parts = meta["parts"]
    shirt = find_missing(run, parts)
    if shirt is None:
        return
    psd = PSDImage.open(run/"portrait.psd")
    x, y, w, h = cv2.boundingRect(shirt[:, :, 3])
    rgba = Image.fromarray(shirt[y:y+h, x:x+w])
    # Use the neck's depth at the seam. Do not claim a sensor measurement
    # for a layer that was absent in the predicted depth map.
    depth = float(parts["neck"].get("depth_median", .5))
    matte = Image.new("L", rgba.size, round(depth*255))
    matte.putalpha(rgba.getchannel("A"))
    for name, doc, pixels in (("portrait.psd", psd, rgba),
                              ("portrait_depth.psd", PSDImage.open(run/"portrait_depth.psd"), matte)):
        index = next(i for i, layer in enumerate(doc) if layer.name == "neck")
        layer = doc.create_pixel_layer(pixels, name="topwear", left=x, top=y)
        doc.remove(layer)
        doc.insert(index+1, layer)
        doc.save(run/name)
    Image.fromarray(shirt).save(run/"portrait/topwear.png")
    parts["topwear"] = dict(xyxy=[x, y, x+w, y+h], tag="topwear", depth_median=depth,
                            recovered_from="src_img.png", pixels=int((shirt[:, :, 3] > 128).sum()))
    sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf8")
    print("Recovered missing topwear from the registered portrait:", parts["topwear"], flush=True)


def prepare_plates(run):
    """Apply repairs before the PSD is hashed, registered and rigged."""
    from portrait_integrity import check
    ensure_outfit(run)
    return check(run)


if __name__ == "__main__":
    import sys
    prepare_plates(Path(sys.argv[1]))
