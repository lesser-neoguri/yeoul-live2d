"""Recover a missing upper sleeve from the registered artwork, before meshing.

A separated arm can be complete while its puffed sleeve is absent from every
layer. Comparing the composite alone cannot distinguish this from an occlusion
ordering error. Look for a *region* that no source layer can explain, then use
the measured shoulder, elbow and returning wrist to prompt a local segmenter.
All measurements below are expressed in interocular units, in body space.
"""
import cv2
import numpy as np


ARMS = {"L": "handwear-r", "R": "handwear-l"}


def capture(ref, images):
    """Record the unretouched arm and a per-pixel best match before refinement."""
    if "topwear" not in images:
        return None
    arms = {side: images[key].copy() for side, key in ARMS.items() if key in images}
    if not arms:
        return None
    loss = np.full(ref.shape[:2], 255, np.uint8)
    for key in (*ARMS.values(), "topwear", "bottomwear", "neck", "neckwear", "objects",
                "handwear", "face", "front hair", "back hair", "headwear", "legwear", "wings"):
        if key not in images:
            continue
        a = images[key]
        x, y, w, h = cv2.boundingRect(a[:, :, 3])
        if not w or not h:
            continue
        box = np.s_[y:y+h, x:x+w]
        error = cv2.absdiff(a[box][:, :, :3], ref[box][:, :, :3]).max(axis=2)
        np.minimum(loss[box], error, out=loss[box], where=a[box][:, :, 3] > 64)
    return ref, arms, loss


def _axis(x, y, start, end):
    dx, dy = end - start
    length = max(1., np.hypot(dx, dy))
    t = ((x-start[0])*dx+(y-start[1])*dy)/length**2
    r = np.abs((x-start[0])*dy-(y-start[1])*dx)/length
    return t, r


def _seed(mask):
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    _, radius, _, point = cv2.minMaxLoc(dist)
    return point, radius


def locate(ref, loss, arm, d):
    if not arm.get("measured") or arm.get("touch") or not np.isfinite(d) or d < 12:
        return None
    s, e, w = [np.asarray(arm[k], float) for k in ("shoulder", "elbow", "wrist")]
    length = np.linalg.norm(e-s)
    if length < .7*d or np.linalg.norm(e-w) < .48*d:
        return None
    h, width = loss.shape
    left, top = map(int, np.maximum(0, np.minimum(s, e)-1.75*d))
    right, bottom = map(int, np.minimum([width, h], np.maximum(s, e)+1.75*d))
    box = np.s_[top:bottom, left:right]
    y, x = np.ogrid[top:bottom, left:right]
    along, across = _axis(x, y, s, e)
    zone = ((along > -.25*d/length) & (along < .72) & (across < 1.01*d)
            & (np.hypot(x-w[0], y-w[1]) > .34*d) & (ref[box][:, :, 3] > 195))
    r = max(1, int(d*.044))
    confidence = cv2.boxFilter((zone & (loss[box] > 31)).astype("f"), -1, (2*r+1, 2*r+1))
    n, labels, stats, _ = cv2.connectedComponentsWithStats((confidence > .63).astype("uint8"))
    if n == 1:
        return None
    index = 1 + np.argmax(stats[1:, 4])
    core = labels == index
    if core.sum() < .19*d*d:
        return None
    center, radius = _seed(core)
    if radius < .098*d:
        return None
    roots = core & (along < np.percentile(along[core], 28))
    ends = core & (along > np.percentile(along[core], 82))
    prompts = [center, _seed(roots)[0], _seed(ends)[0]]
    # Sample in the direction of the seam even when an embroidered patch
    # matches part of the raw arm and appears as a hole in the residual.
    pos = [np.add(pt, [left, top]).tolist() for pt in prompts]
    seed = np.asarray(pos[0])
    # A folded forearm can lie a few pixels away from a crest. Sample
    # *between* the two pieces of evidence rather than beyond the seam.
    rise = np.clip(.32*d / max(.01, np.linalg.norm(seed-s)), .19, .46)
    pos.extend([((1-t)*s+t*seed).tolist() for t in (rise, .46, .58)])
    pts = [[p, w.tolist()] for p in pos] + [[w.tolist(), pos[0]],
           [(.62*w+.38*e).tolist(), pos[0]], [(.6*w+.4*e).tolist(), w.tolist()]]
    tags = [[1, 0]]*3 + [[1, -1]]*3 + [[1, 0], [1, 0], [1, 1]]
    return dict(box=box, origin=(left, top), core=core, length=length, d=d,
                s=s, e=e, w=w, along=along, across=across, points=pts, labels=tags)


def merged_cap(ref, raw, arm, d):
    """Find a rolled/bent sleeve that is stuck to the returning forearm."""
    if not arm.get("measured") or arm.get("touch") or not np.isfinite(d) or d < 12:
        return None
    s, e, w = [np.asarray(arm[k], float) for k in ("shoulder", "elbow", "wrist")]
    length = np.linalg.norm(e-s)
    if np.linalg.norm(w-s) >= .79*length or w[1] >= e[1]-.34*d:
        return None
    # SeeThrough can return a single arm containing both cloth and wrist.
    # Limit positive clicks to the visible side of the humerus. The
    # forearm colour is sampled outside the cuff, not from the face.
    box=np.s_[max(0, int(min(s[1],w[1])-d)):min(len(ref), round(e[1]+d)),
              max(0, int(min(s[0],w[0],e[0])-1.3*d)):min(ref.shape[1], round(max(s[0],w[0],e[0])+1.3*d))]
    if any(region.start>=region.stop for region in box):
        return None
    y,x=np.ogrid[box]
    t,humerus=_axis(x,y,s,e)
    v,forearm=_axis(x,y,w,e)
    src,limb=ref[box],raw[box]
    matches=(cv2.absdiff(src[:,:,:3],limb[:,:,:3]).max(2)<42)&(src[:,:,3]>197)&(limb[:,:,3]>190)
    candidate=matches & (t>-.20) & (t<.68) & (humerus<.79*d) & (forearm>humerus+.12*d)
    support=matches & (v>.38) & (v<.9) & (forearm<.27*d) & (forearm+.05*d<humerus)
    if candidate.sum()<.21*d*d or support.sum()<.065*d*d:
        return None
    rgb=src[:,:,:3].astype("f")
    chroma=(rgb[:,:,:2]-rgb[:,:,1:])/np.maximum(48.,rgb.mean(2,keepdims=True))
    difference=np.linalg.norm(chroma-np.median(chroma[support],axis=0),axis=2)
    if (difference[candidate]>.060).mean()<.52:
        return None
    eligible=np.zeros(ref.shape[:2],np.uint8)
    eligible[box]=255*(candidate & (difference>.038))
    q=locate(ref,eligible,arm,d)
    if q:
        q["merged"]=True
    return q


def _fill(a, limit):
    n, ids, stats, _ = cv2.connectedComponentsWithStats((~a).astype("uint8"), connectivity=4)
    inner = stats[:, 4] <= limit
    inner[np.unique(np.r_[ids[0], ids[-1], ids[:, 0], ids[:, -1], 0])] = False
    return a | inner[ids]


def _island(a, reference):
    n, ids = cv2.connectedComponents(a.astype(np.uint8))
    if n < 2:
        return a
    label = 1 + np.argmax(np.bincount(ids[reference], minlength=n)[1:])
    return ids == label


def select(q, logits, scores, shape):
    """Reject whole figures, exposed hands, background and isolated trim."""
    d, length, box, core = q["d"], q["length"], q["box"], q["core"]
    along, across = q["along"], q["across"]
    band = ((along > -.92*d/length) & (along < 1.1) & (across < 1.41*d))
    wrist = np.subtract(q["w"], q["origin"])
    y, x = np.ogrid[:core.shape[0], :core.shape[1]]
    exclusion = np.hypot(x-wrist[0], y-wrist[1]) < .13*d
    elbow = (along > .24) & (along < 1.08)
    pool, trim, hands = [], [], []
    for j, row in enumerate(scores):
        for k, score in enumerate(row):
            if score < .66:
                continue
            raw = cv2.resize(logits[j, k], shape[::-1], interpolation=cv2.INTER_LINEAR) > 0
            total = raw.sum()
            a = raw[box]
            area = int(a.sum())
            if j >= len(scores)-3:
                if total < 6*d*d and (a & core).sum() < .03*core.sum():
                    hands.append((a, float(score)))
                continue
            if not .04*d*d < total < min(6*d*d, 2.7*d*length) or area < .988*total:
                continue
            if np.any(a & exclusion) or (a & band).sum() < .91*total:
                continue
            a = _island(a, core)
            fraction = (a & core).sum()/core.sum()
            if fraction < .43:
                if fraction > .025 and area < 1.3*d*d and (a & elbow).sum() > .8*area:
                    trim.append(a)
                continue
            if (a & (along < .32)).sum() < .09*d*d or (core & a).sum() < .11*area:
                continue
            pool.append((.54*float(score)+.46*fraction, a, float(score)))
    if not pool:
        return None
    merit, anchor, confidence = max(pool, key=lambda p: p[0])
    agree = [a for m, a, _ in pool if m >= merit-.18 and
             (anchor & a).sum() >= .67*(anchor | a).sum()]
    if len(agree) < 2 and merit < .83:
        return None
    cap = _fill(np.mean(agree, axis=0) >= .46, .21*anchor.sum())
    # Lace and piping may be a second, smaller mask on the same seam.
    for a in trim:
        if (a & cap).sum() > .28*a.sum():
            continue
        near = cv2.dilate(cap.astype("uint8"), np.ones((2*max(1, round(.034*d))+1,)*2, np.uint8))
        if (a & (near > 0)).sum() > .043*a.sum():
            cap |= a
    cap = _fill(cap, .2*anchor.sum())
    ratio = float((cap & core).sum()/core.sum())
    if ratio < .56 or cap.sum() > 1.55*anchor.sum():
        return None
    return cap, hands, dict(confidence=round(confidence, 3), support=len(agree),
                            explained=round(ratio, 4), missing_px=int(core.sum()))

def _kernel(radius):
    n = 2*max(1, round(radius))+1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def _disk(mask, radius):
    if radius > 6:
        return cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5) <= radius
    return cv2.dilate(mask.astype("uint8"), _kernel(radius)) != 0


def _edge(mask, ref, d):
    """Move the contour a few pixels toward the original painted outline."""
    seed = mask.astype("uint8")
    radius = float(np.clip(d*.023, 1.1, 4.5))
    sdf = (cv2.distanceTransform(seed, cv2.DIST_L2, 5)
           - cv2.distanceTransform(1-seed, cv2.DIST_L2, 5))
    sdf = cv2.GaussianBlur(sdf, (0, 0), .92)
    gray = cv2.cvtColor(ref[:, :, :3], cv2.COLOR_RGB2GRAY).astype("f")
    ink = np.maximum(0, cv2.GaussianBlur(gray, (0, 0), radius)-gray)
    y, x = np.nonzero(np.abs(sdf) < radius+1.7)
    grad_y, grad_x = np.gradient(sdf)
    n = np.maximum(.4, np.hypot(grad_y[y, x], grad_x[y, x]))
    dx, dy = grad_x[y, x]/n, grad_y[y, x]/n
    px = x-dx*sdf[y, x]
    py = y-dy*sdf[y, x]
    shift = np.linspace(-radius, radius, 13)[:, None]
    ix = np.rint(px+dx*shift).astype(int).clip(0, mask.shape[1]-1)
    iy = np.rint(py+dy*shift).astype(int).clip(0, mask.shape[0]-1)
    quality = ink[iy, ix] - 13*(shift/radius)**2
    delta = shift[np.argmax(quality, axis=0), 0]
    offsets = np.zeros_like(sdf)
    offsets[y, x] = np.where(quality.max(axis=0) > 7, delta, 0)
    sdf -= cv2.GaussianBlur(offsets, (0, 0), .8)
    return sdf > -.47


def recover(q, result, ref, raw):
    cap, hands, report = result
    d, box, w, e = q["d"], q["box"], q["w"], q["e"]
    src, arm = ref[box], raw[box]
    left, top = q["origin"]
    y, x = np.ogrid[top:top+len(cap), left:left+cap.shape[1]]
    t, across = _axis(x, y, w, e)
    folded = np.linalg.norm(w-q["s"]) < .79*q["length"] and w[1] < e[1]-.34*d
    # The upper arm and returning forearm are often one PSD surface. Use
    # *only* segments on its foreground bone, confirmed by the raw painting.
    distal = np.zeros_like(cap)
    if folded:
        for h, score in hands:
            solid = h & (arm[:, :, 3] > 125)
            if solid.sum() < .79*h.sum() or (solid & (across < .69*d)).sum() < .44*solid.sum():
                continue
            distal |= solid
        if (distal & (t < .48)).sum() < .17*d*d:
            return None
        distal = _fill(cv2.morphologyEx(distal.astype("uint8"), cv2.MORPH_CLOSE,
                                       _kernel(.036*d)).astype(bool), .1*d*d)
        distal = _island(_disk(distal, .019*d), distal & (t < .46)) & (arm[:, :, 3] > 12)
        # The symbol on a sleeve may touch the cuff. Seal its contour
        # against the separated forearm, never across a gap to the torso.
        both = cv2.morphologyEx((cap | distal).astype("uint8"), cv2.MORPH_CLOSE, _kernel(.175*d))
        pockets = _fill(both.astype(bool), .26*cap.sum())
        hull = np.zeros_like(cap, "uint8")
        cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(cap.astype("uint8"))), 1)
        cap |= pockets & _disk(cap, .35*d) & ~distal & (hull != 0)
        cap &= ~distal
    cap = _edge(cap, src, d) & (src[:, :, 3] > 120)
    cap = _island(cap, q["core"])
    if (cap & q["core"]).sum() < .54*q["core"].sum():
        return None
    # Recover an underlap with uncontaminated pigment behind the wrist.
    # Never stretch a dark edge into the otherwise hidden part.
    paint = src.copy()
    cover = cap.copy()
    if folded:
        solid = (arm[:, :, 3] > 16)
        interior = cv2.erode(cap.astype("uint8"), _kernel(.029*d)) != 0
        if not interior.any():
            return None
        gap, ids = cv2.distanceTransformWithLabels((~interior).astype("uint8"), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        tmax = np.percentile(t[cap], 99.9)
        under_wrist = _disk(distal, .12*d) & cap
        start = np.percentile(t[under_wrist], 1) if under_wrist.any() else tmax
        support = (t > start) & (t < tmax)
        taper = np.clip(np.minimum(tmax-t, t-start)*np.linalg.norm(w-e)/(.47*d), 0., 1.)
        hidden = (gap < (.03 + .32*taper)*d) & solid & distal & support
        seam = cv2.morphologyEx((hidden | cap).astype("uint8"), cv2.MORPH_CLOSE,
                                _kernel(.10*d)).astype(bool)
        margin = (seam | _disk(hidden, .020*d)) & ~cap & (gap < .37*d)
        margin |= _disk(hidden, .020*d) & solid & ~interior
        colors = np.zeros((ids.max()+1, 3), np.uint8)
        colors[ids[interior]] = paint[interior, :3]
        paint[margin, :3] = colors[ids[margin]]
        cover |= margin
        distal = _island(distal & solid, distal & (t < .45))
    alpha = cv2.GaussianBlur(cover.astype("f"), (5, 5), .57)
    paint[:, :, 3] = np.rint(255*alpha)
    paint[paint[:, :, 3] == 0] = 0
    report.update(folded=bool(folded), area_px=int(cap.sum()), underlap_px=int((cover & ~cap).sum()))
    return dict(box=box, paint=paint, covered=cap, front=distal, report=report)


def restore(source, portrait, images, backing):
    """Batch both sides, remove transferred paint beneath each accepted patch."""
    if not source or backing is None or not getattr(portrait, "structure", None):
        return {}, {}
    structure = portrait.structure
    if getattr(structure, "linked", None) or getattr(structure, "joined_hands", False):
        return {}, {}
    ref, raw, loss = source
    d = portrait.body_frame.unit
    queries = {}
    for side, arm in structure.arms.items():
        if side in raw and ARMS[side] in images:
            q = locate(ref, loss, arm, d)
            if not q and side in getattr(portrait, "joints", {}):
                q = merged_cap(ref, raw[side], arm, d)
            if q:
                queries[side] = q
    if not queries:
        return {}, {}
    import portrait_segment as sam
    report = {"model": sam.NAME, "sides": {}}
    if not sam.installed():
        if all(q.get("merged") for q in queries.values()):
            return {}, {}
        report["status"] = "missing_checkpoint"
        print("Missing costume fragments detected. Install the local SAM 2.1 checkpoint.", flush=True)
        return {}, report
    points = [p for q in queries.values() for p in q["points"]]
    labels = [a for q in queries.values() for a in q["labels"]]
    pred, scores = sam.segments(ref, points, labels)
    restored = {}
    offset = 0
    for side, q in queries.items():
        end = offset+len(q["points"])
        pick = select(q, pred[offset:end], scores[offset:end], loss.shape)
        offset = end
        record = recover(q, pick, ref, raw[side]) if pick else None
        if q.get("merged"):
            # There is no missing paint. An uncertain split must not cause
            # either a duplicated cuff or a spurious missing-sleeve warning.
            if record is None or not record["report"]["folded"]:
                continue
            stats=record["report"]
            if stats["support"]<2 or stats["confidence"]<.74 or stats["explained"]<.76:
                continue
            stats["merged_px"]=stats.pop("missing_px")
        if record is None:
            report["sides"][side] = dict(status="uncertain", missing_px=int(q["core"].sum()))
            continue
        # Never bake a prop, a strand or a shirt into the sleeve by
        # transferring its colour to several mobile surfaces.
        box = record["box"]
        region = _disk(record["covered"], .025*d)
        for key, original in [(ARMS[side], raw[side]), ("topwear", backing)]:
            under = images[key][box]
            original = original[box]
            mask = region & (under[:, :, 3] > 0) & (original[:, :, 3] > 230)
            under[mask, :3] = original[mask, :3]
        restored[side] = record
        report["sides"][side] = dict(status="segmented", **record["report"])
        print("Recovered sleeve", side, record["report"], flush=True)
    if not report["sides"]:
        return {}, {}
    report["status"] = "segmented" if restored else "uncertain"
    return restored, report


def _split_wrist(alpha, fore, center, allowed, d):
    """Split at the wrist *before* finding the island supporting the sleeve.

    A splayed palm can extend beyond the forearm radius on both sides.
    Removing pixels outside that radius after a flood fill cuts right across
    the fingers, since the wrist has already connected them to the sleeve.
    """
    solid = (alpha > 104) & ~fore
    upper = _island(solid & allowed, center)
    if (upper & center).sum() < .04*d*d:
        return None, None
    select = _disk(upper, .027*d) & ~fore
    # A tiny folded cloth corner stranded on the wrist grid would hover
    # above the shoulder during a wave. Return only fully detached islands
    # to that shoulder, with enough of their original ink to seal the seam.
    loose = (alpha > 12) & ~select
    n, ids, stats, _ = cv2.connectedComponentsWithStats(loose.astype("uint8"))
    near = _disk(center, .145*d)
    candidates = stats[:, 4] < .085*d*d
    candidates[0] = False
    candidates[ids[fore | ~near]] = False
    original = _island((alpha > 12) & ~fore, upper)
    candidates[ids[~original]] = False
    fringe = candidates[ids]
    seam = (_disk(fringe, .074*d) & original) if fringe.any() else fringe
    return select | seam, seam


def insert(pieces, part, rig, arm, side, record):
    """Put a sleeve on the upper arm. A returning wrist passes *over* it."""
    from export import smooth
    d = rig.s.unit
    box, paint = record["box"], record["paint"]
    origin = (box[1].start, box[0].start)
    x, y, w, h = cv2.boundingRect(paint[:, :, 3])
    folded = record["report"]["folded"]
    name = "ClothSleeveCap"+side
    # The arm grid of a folded limb is a forearm rotation about the
    # elbow. The sleeve cap belongs to the stationary humerus in that case.
    if folded:
        parent = rig.start+next(i for i, grid in enumerate(rig.grids) if grid[0] == "BodySpine")
        base = dict(parent=parent, body_grid="BodySpine", params=[])
    else:
        base = {k: part[k] for k in ("parent", "body_grid", "params", "deform") if k in part}
    patch = dict(base, name=name, rgba=paint[y:y+h, x:x+w].copy(),
                 x=x+origin[0], y=y+origin[1], group=("Clothing", "Sleeves"),
                 cell=max(4, min(13, round(.09*d))))
    foreground = {p["name"] for p in pieces if p["name"].startswith("topwear")
                  or p.get("group") == ("Clothing", "Volume")}
    slot = 1+max(i for i, p in enumerate(pieces) if p is part or p["name"] in foreground)
    pieces.insert(slot, patch)
    if folded:
        a = part["rgba"]
        y0, x0 = part["y"], part["x"]
        y1, x1 = max(y0, origin[1]), max(x0, origin[0])
        y2, x2 = min(y0+a.shape[0], box[0].stop), min(x0+a.shape[1], box[1].stop)
        if x2 > x1 and y2 > y1:
            sub = np.s_[y1-origin[1]:y2-origin[1], x1-origin[0]:x2-origin[0]]
            under = a[y1-y0:y2-y0, x1-x0:x2-x0]
            fore = record["front"][sub]
            # Recover a complete hand (including fingers behind any prop)
            # from the original arm, rather than chopping it at a SAM box.
            # A compact upper-arm component must actually intersect the
            # inferred sleeve before it is removed from the moving wrist.
            center = record["covered"][sub]
            grid_y, grid_x = np.ogrid[y1:y2, x1:x2]
            w, e = np.array(arm["wrist"]), np.array(arm["elbow"])
            t, r = _axis(grid_x, grid_y, w, e)
            merged = bool(record["report"].get("merged_px"))
            distal, radius = (.08, .68) if merged else (-.28, .61)
            allowed = (t > distal) | (r > radius*d) | center
            select, seam = _split_wrist(under[:, :, 3], fore, center, allowed, d)
            if select is not None:
                old = under.copy()
                under[select] = 0
                if (a[:, :, 3] > 150).sum() > .17*d*d:
                    # Preserve the hidden support at the hem. It follows
                    # the ribcage instead of rotating around the wrist.
                    behind = select & _disk(center, .08*d)
                    along, _ = _axis(grid_x, grid_y, np.array(arm["shoulder"]), e)
                    behind &= (along > .18) | center
                    if merged:
                        # The original layer already carries the sleeve ink.
                        # Keep a recessed backing rather than another outline
                        # glued in place when the foreground cap swings out.
                        inside = cv2.distanceTransform(center.astype("uint8"), cv2.DIST_L2, 5)
                        behind &= (inside > max(1., .065*d)) | ((along > .58) & ~center)
                    behind |= seam
                    old[~behind] = 0
                    bx, by, bw, bh = cv2.boundingRect(old[:, :, 3])
                    backing = dict(base, name="UpperArm"+side, group=("Body", "Arms"),
                                   rgba=old[by:by+bh, bx:bx+bw].copy(),
                                   x=x1+bx, y=y1+by, cell=part["cell"])
                    pieces[pieces.index(part)] = backing
                    part["group"] = ("Body", "Arms")
                    pieces.insert(slot+1, part)
                else:
                    under[select] = old[select]
    s, e = np.array(arm["shoulder"]), np.array(arm["elbow"])
    length = np.linalg.norm(e-s)
    iy, ix = np.nonzero(record["covered"])
    reach, _ = _axis(ix+origin[0], iy+origin[1], s, e)
    span = max(.42, float(np.percentile(reach, 98)))
    def field(x, y):
        t, r = _axis(x, y, s, e)
        loose = smooth((t/span-.08)/.86)
        gain = d*loose*(.56+.44*smooth(r/d))
        sign = 1 if side == "R" else -1
        return (.136*gain, .049*sign*gain), (.067*gain*loose, -.032*sign*gain)
    return patch, field, span*length/d
