"""Resolve arm depth and repair a clipped, flared hem in body coordinates."""
import cv2
import numpy as np

from portrait_sleeves import ARMS



def continue_short_lining(images):
    """Carry a lifted hem across the gaps in the two leg silhouettes.

    On a short, asymmetric skirt part of the lining sits between the legs
    and the rest peeks out at the sides. Extend the observed ink edge
    using its local tangent, and confirm the rear pigment on both sides.
    """
    if not {"bottomwear", "bottomwearBack", "legwear"} <= images.keys():
        return 0
    front, back = images["bottomwear"], images["bottomwearBack"]
    occupied = (front[:, :, 3] > 100) | (back[:, :, 3] > 100)
    x, y, w, h = cv2.boundingRect(occupied.astype(np.uint8))
    if min(w, h) < 55 or w < .78*h:
        return 0
    votes = (images["legwear"][:, :, 3] > 128) & (back[:, :, 3] > 150) & (front[:, :, 3] < 65)
    columns = np.flatnonzero(votes.sum(0) > .035*h)
    if len(columns) < .32*w:
        return 0
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > .026*w)+1)
    groups = [g for g in groups if len(g) > .12*w]
    if len(groups) != 2:
        return 0
    left, right = groups
    line = votes.argmax(0)
    step = np.median(line[right])-np.median(line[left])
    if not .13*h < abs(step) < .51*h or min(line[columns]) < y+.30*h:
        return 0
    # Skip the few columns where the detected edge runs down the outside
    # of a leg. Only project beyond the leg where the same ink continues.
    margin = max(2, round(.013*w))
    if min(map(len, groups)) < 2*margin+3:
        return 0
    a, b = (g[margin:-margin] for g in groups)
    xs = np.r_[a, b]
    axis = np.arange(front.shape[1])
    seam = np.interp(axis, xs, line[xs])
    m = min(len(a), len(b), max(5, round(.125*w)))
    for support, side in ((a[:m], axis<a[0]), (b[-m:], axis>b[-1])):
        slope, offset = np.polyfit(support, line[support], 1)
        if abs(slope) > 1.42:
            return 0
        seam[side] = slope*axis[side]+offset
    shade = np.median(back[votes, :3], axis=0)
    rows = np.arange(len(front))[:, None]
    distance = rows-seam[None, :]
    test = (distance > 3) & (front[:, :, 3] > 128)
    if test.sum() < .013*w*h:
        return 0
    pigment = np.abs(front[test, :3]-shade).max(1)
    if (pigment < 35).mean() < .76:
        return 0
    # Keep the stitched outline on the front. The short return behind it
    # follows the skirt grid and never becomes a foreground thigh stencil.
    move = (distance > 1.25) & (front[:, :, 3] > 0)
    back[move] = front[move]
    front[move, 3] = np.rint(front[move, 3]*np.clip(2.25-distance[move], 0., 1.)).astype(np.uint8)
    return int(move.sum())


def _continue_ruffle(skirt, back, leg, y, w, h):
    """Continue a short front ruffle across cutouts left by the thighs."""
    rows = np.arange(len(skirt))[:, None]
    votes = ((back[:, :, 3] > 140) & (skirt[:, :, 3] < 80)
             & (leg[:, :, 3] > 160) & (rows > y+.73*h))
    cols = np.flatnonzero(votes.sum(0) > .024*h)
    if len(cols) < .21*w:
        return
    starts = votes[:, cols].argmax(0)
    if np.median(starts) < y+.82*h:
        return
    # Only continue the short edge near supported columns. Fade into
    # the outside pleats so the original curved side silhouette stays put.
    axis = np.arange(skirt.shape[1])
    limit = np.interp(axis, cols, starts).astype(np.float32)
    limit = cv2.medianBlur(limit[:, None], 5)[:, 0]
    gap = np.maximum(0, np.maximum(cols[0]-axis, axis-cols[-1]))
    limit += (.19*h)*np.clip(gap/(.14*w), 0, 1)**2
    coverage = np.clip(limit[None, :]-rows, 0, 1)
    move = (coverage < 1.) & (skirt[:, :, 3] > 0)
    back[move] = skirt[move]
    skirt[move, 3] = np.rint(skirt[move, 3]*coverage[move]).astype(np.uint8)


def reclaim_flare(images, ref):
    """Detect copies of a flared skirt in amodal shirt and hair predictions.

    An occluded sheet can have the *same* silhouette as the skirt even when
    its inferred colour is quite different. Require a substantial bilateral
    match and independent evidence in the original painting before reassigning.
    """
    if not {"bottomwear", "legwear"} <= images.keys():
        return {}
    skirt = images["bottomwear"]
    mask = skirt[:, :, 3] > 146
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if min(w, h) < 64 or y < .45*h or w < .87*h:
        return {}
    sl = slice(y, y+h)
    def edges(region):
        return region.argmax(1), region.shape[1]-1-region[:, ::-1].argmax(1)
    left, right = edges(mask[sl])
    span = right-left+1
    waist = np.median(span[:h//8])
    if (waist > .59*w or np.median(span[h//2:3*h//4]) < 1.48*waist or
            (mask[sl].sum(1) > .90*span).mean() < .66):
        return {}
    def matches(plate, limit):
        other = plate[sl, :, 3] > 146
        l, r = edges(other)
        both = (np.abs(l-left) < .028*w) & (np.abs(r-right) < .028*w)
        return np.count_nonzero(both & (span > 1.26*waist) &
                               (other.sum(1) > .87*span)) > limit*h
    def error(plate):
        return cv2.absdiff(plate[:, :, :3], ref[:, :, :3]).max(2).astype(np.int16)
    outcome = {}
    upper = images.get("topwear")
    if upper is not None and matches(upper, .19):
        # A duplicated apron can hide painted bows. Keep a narrow lap at
        # the waist, and never truncate a longer coat or an attached sleeve.
        start = y+round(.065*h)
        filled = upper[start:, :, 3] > 142
        overlap = mask[start:] & filled & (ref[start:, :, 3] > 205)
        a, b = error(upper)[start:], error(skirt)[start:]
        wins = overlap & (b+12 < a) & (b < 35)
        loss = overlap & (a+12 < b) & (a < 35)
        if (filled.sum() > .2*mask.sum() and (filled & ~mask[start:]).sum() < .015*filled.sum()
                and wins.sum() > max(.115*overlap.sum(), 9*loss.sum())):
            outcome["apron"] = int(filled.sum())
            upper[start:] = 0
    hair = images.get("back hair")
    if hair is None or not matches(hair, .23):
        return outcome
    # Prove there is a shared hem with exposed trim below both outer
    # quadrants. Preserve a distinct, supported lock outside either side.
    a = hair[:, :, 3] > 128
    below = np.arange(len(a))[:, None] >= y+round(.77*h)
    reveal = a & ~mask & (ref[:, :, 3] > 158) & (error(hair) < 40)
    for key in ("legwear", "handwear-r", "handwear-l", "handwear", "footwear"):
        if key in images:
            reveal &= images[key][:, :, 3] < 75
    border = reveal & below
    center = x+w//2
    if (min(border[:, :center].sum(), border[:, center:].sum()) < .004*w*h or
            reveal[y:y+round(.77*h)].sum() > .028*w*h or
            a[y+round(1.48*h):].sum() > .003*w*h):
        return outcome
    # Back panel follows the hem mesh behind the legs. Start its return
    # inside the solid front, leaving a generous margin under the ruffles.
    back = images.setdefault("bottomwearBack", np.zeros_like(skirt))
    _continue_ruffle(skirt, back, images["legwear"], y, w, h)
    inset = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    rim = np.arange(len(a))[:, None] >= y+round(.55*h)
    support = below | (rim & (inset > .08*w))
    transfer = support & (hair[:, :, 3] > back[:, :, 3])
    back[transfer] = hair[transfer]
    outcome["rear_trim"] = int(transfer.sum())
    # End the moving locks inside the waist. Taper the sides to avoid a
    # horizontal cut in the negative space between elbow and waistband.
    rows, cols = np.ogrid[:len(a), :a.shape[1]]
    radius = np.abs(cols-center)/max(waist, 1.)
    alpha = np.clip((.26-(rows-y)/h-.36*radius**2)/.095, 0, 1)
    # Avoid a squared-off duplicate of the sleeve emerging behind an
    # elbow. Only taper the hidden backing where an arm covers this
    # already-confirmed false drape. Preserve exposed ink and loose ties.
    alpha=np.maximum(alpha,np.clip((y-.08*h-rows)/(.13*h),0.,1.))
    for key in ("handwear-r","handwear-l","handwear"):
        if key not in images:
            continue
        arm=images[key][:,:,3]>60
        hidden=arm & a & (radius>.36) & (rows>y-.56*h)
        if hidden.sum()<.018*waist*h:
            continue
        ramp=np.clip((rows-y+.56*h)/(.38*h),0.,1.)
        side=np.clip((radius-.36)/.26,0.,1.)
        alpha[hidden]*=(1.-ramp*side)[hidden]
    hair[:, :, 3] = np.rint(hair[:, :, 3]*alpha).astype(np.uint8)
    return outcome



def waist_hold(images, upper, stance, arms):
    """Resolve bent elbows and hand contacts on the torso panel."""
    if upper is None or not stance.waist or not arms:
        return {}
    holds = {}
    d = stance.unit
    for side, key in ARMS.items():
        if side not in arms:
            # An occluded wrist is common in a straight, lowered arm.
            # Only accept the other side alone if this sleeve demonstrably
            # extends below the hip. Keep ambiguous two-hand poses free.
            if key not in images or not np.any(
                    images[key][int(stance.waist+1.5*d):, :, 3] > 128):
                return {}
            continue
        arm = arms[side]
        if key not in images or arm.get("touch") or arm.get("open_hand"):
            return {}
        wx, wy = arm["wrist"]
        ex, ey = arm["elbow"]
        outward = -1. if side == "L" else 1.
        if (abs(wy-stance.waist) > .86*d or (wx-stance.center)*outward < .70*d or
                (ex-wx)*outward < .34*d or ey > wy+.25*d):
            return {}
        y, x = np.nonzero((images[key][:, :, 3] > 128) & (upper[:, :, 3] > 128))
        reach = np.hypot(x-wx, y-wy)
        touch = (reach < 1.20*d) & ((x-wx)*outward < .04*d)
        if touch.sum() < max(10, (.035 if len(arms)==1 else .009)*d*d):
            return {}
        x, y = x[touch], y[touch]
        i = np.argmin((x-np.median(x))**2+(y-np.median(y))**2)
        holds[side] = [float(x[i]), float(y[i])]
    return holds


def paired_hold(images, stance):
    """Two hands supporting opposite edges of a wide skirt.

    A hand landmark classifier may see extended fingers even if the hem
    runs between the fingers. Look for bilateral contact along a flare,
    not an isolated grazing arm or a hand behind the panel.
    """
    if (not stance.hem or not stance.waist or "bottomwear" not in images or
            not all(n in images for n in ARMS.values())):
        return {}
    skirt = images["bottomwear"][:, :, 3] > 120
    x, y, w, h = cv2.boundingRect(skirt.astype(np.uint8))
    d = stance.unit
    if h < 1.5*d or w < 5*d or np.median(skirt[y:y+h//6].sum(1)) > .58*w:
        return {}
    holds = {}
    for side, name in ARMS.items():
        sy, sx = np.nonzero(images[name][:, :, 3] > 128)
        if len(sy) < .25*d*d:
            return {}
        tip = np.percentile(sy, 99.8)
        end = sy > tip-.78*d
        if not y+.28*h < tip < y+.9*h or not end.any():
            return {}
        px, py = sx[end], sy[end]
        outward = -1 if side == "L" else 1
        if (np.median(px)-x-w/2)*outward < .28*w:
            return {}
        visible = skirt[py, px]
        if visible.sum() < .036*d*d or not .052 < visible.mean() < .78:
            return {}
        px, py = px[visible], py[visible]
        index = np.argmin((px-np.median(px))**2+(py-np.median(py))**2)
        holds[side] = [float(px[index]), float(py[index])]
    return holds if abs(holds["L"][1]-holds["R"][1]) < .62*d else {}


def _behind(arm, cloth, ref, domain=None, *, corroborated=False):
    mask = (arm[:, :, 3] > 120) & (cloth[:, :, 3] > 160) & (ref[:, :, 3] > 190)
    if domain is not None:
        mask &= domain
    rows, cols = np.nonzero(mask)
    if len(rows) < 40:
        return False
    src = ref[rows, cols, :3].astype(np.int16)
    panel = np.abs(cloth[rows, cols, :3] - src).max(axis=1)
    hand = np.abs(arm[rows, cols, :3] - src).max(axis=1)
    behind = (panel + 12 < hand) & (panel < 45)
    visible = (hand + 12 < panel) & (hand < 45)
    # A forearm can pass behind a panel but return in front at the fingers.
    if visible[rows >= np.quantile(rows, .75)].mean() >= .35:
        return False
    if corroborated:
        return behind.sum() >= max(90, .58*len(rows), 5*visible.sum())
    # On pale skin against a pale garment most pixels can be ambiguous.
    # A precise colour match and overwhelming agreement in the remaining
    # ink (including the finger end) still establish the occlusion.
    if (len(rows) >= 160 and np.median(panel) <= 11 and
            behind.mean() > .40 and visible.mean() < .035 and
            behind[rows >= np.median(rows)].mean() > .32):
        return True
    return behind.sum() >= max(40, .8*len(rows))


def arm_depth_votes(images, ref):
    """Sample before restoring reference pigment onto the separated arms."""
    skirt = images.get("bottomwear")
    if skirt is None or ref is None or skirt.shape != ref.shape:
        return {}
    leg = images.get("legwear")
    votes = {}
    for name in ARMS.values():
        if name not in images:
            continue
        arm = images[name]
        if (leg is not None and _behind(arm, skirt, ref, corroborated=True)
                and _behind(arm, leg, ref, skirt[:, :, 3] < 45, corroborated=True)):
            votes[name] = "legwear"
        elif _behind(arm, skirt, ref):
            votes[name] = "bottomwear"
    return votes


def hidden_arms(images, ref, portrait, votes=None):
    """Vote independently on the original overlap, before extending any fabric."""
    skirt = images.get("bottomwear")
    fit = portrait.structure
    if (skirt is None or ref is None or skirt.shape != ref.shape or
            getattr(fit, "linked", None) or getattr(fit, "joined_hands", False)):
        return ()
    hidden = []
    if votes is None:
        votes = arm_depth_votes(images, ref)
    stance = getattr(getattr(portrait, "body_frame", None), "stance", None)
    if stance is not None and paired_hold(images, stance):
        return ()
    legs = []
    for side, name in ARMS.items():
        arm = images.get(name)
        if (arm is None or "grip" in portrait.joints.get(side, {}) or
                name in portrait.cheek_contacts or getattr(fit, "arms", {}).get(side, {}).get("touch")):
            continue
        if name in votes:
            hidden.append(name)
            if votes[name] == "legwear":
                legs.append(name)
    portrait.hands_behind_legs = tuple(legs)
    return tuple(hidden)


def _clipped_side(mask, source, width):
    """Work right-facing. A straight design lacks an interrupted flare."""
    h, w = mask.shape
    outer = w - 1 - mask[:, ::-1].argmax(axis=1)
    inner = mask.argmax(axis=1)
    end = round(.88 * h)
    band = max(2, round(.009 * width))
    edge = round(np.median(outer[round(.76 * h):end]))
    # An exterior truncation has to be present in the registered drawing too.
    # Never stretch the cut line of a sleeve, a split skirt or a partial mask.
    rim = w - 1 - source[:, ::-1].argmax(axis=1)
    flat = (np.abs(outer-edge) <= band) & (np.abs(rim-edge) <= band)
    start = end
    while start and flat[start-1]:
        start -= 1
    if not .26*h < start < .68*h or w - edge < .18 * width or edge < .26 * width:
        return
    bottom = np.flatnonzero(mask[:, edge-band])
    if not bottom.size or bottom[-1] < .89*h:
        return
    stop = int(bottom[-1])
    if flat[start:stop].mean() < .94:
        return
    # Both sides must be opening up, and the other panel must keep opening.
    step = round(.14*h)
    side = np.median(outer[start-step-2:start-step+3])
    flare = (edge-side) / step
    spread = (inner[start] - inner[end]) / (end-start)
    if not (.15 < flare < 1.2 and .08 < spread < 1.2):
        return
    if (mask[start:end].sum(axis=1) < .88*(outer-inner+1)[start:end]).any():
        return
    # Reject a complete narrow hem inside a wider painted silhouette.
    if np.any(source[:, edge+2*band+1:]):
        return
    slope = min(flare, 1.5*spread, .55)
    extra = min(.16*width, .65*slope*(stop-start), w-edge-4)
    if extra < max(4, .04*width):
        return
    return start, stop, edge, extra


def _continue(art, mask, width, start, stop, edge, extra):
    """Bend just the outer pleat. Carry the ink and alpha as one surface."""
    h = len(mask)
    panel = round(.25*width)
    x0, x1 = edge-panel, edge+int(np.ceil(extra))+4
    # Continue a rising hem rather than pulling its last pixels horizontally.
    columns = mask[:, edge-round(.16*width):edge-2]
    line = h-1-columns[::-1].argmax(axis=0)
    tilt = np.clip(np.polyfit(np.arange(len(line)), line, 1)[0], -.28, 0.)
    y, x = np.mgrid[start:h, x0:x1].astype(np.float32)
    t = np.clip((y-start)/(stop-start), 0, 1)
    shift = extra*t*(1.4-.4*t)
    # Remove only sampling jitter from the clipped rim, keeping the pleat's
    # interior and the final few rows of hem stitching intact.
    band = max(3, round(.012*width))
    rim = art[start:, edge-band:edge+band+1, 3].sum(axis=1)/255.
    correction = np.median(rim[:stop-start])-rim
    shift += (np.clip(correction, -1., 1.)[:, None] *
              np.clip(12*t, 0, 1)*np.clip(16*(1-t), 0, 1))
    u = np.clip((x-x0)/(panel+shift-3), 0, 1)
    dx = shift*u*u*(3-2*u)
    sample_x = x-x0-dx
    sample_y = y-start-tilt*dx*t*t
    slab = art[start:, x0:x1]
    tex = slab.astype(np.float32)
    tex[:, :, :3] *= tex[:, :, 3:]
    warped = cv2.remap(tex, sample_x.astype(np.float32), sample_y.astype(np.float32), cv2.INTER_LINEAR)
    warped[:, :, :3] /= np.maximum(warped[:, :, 3:], 1.)
    slab[:] = np.rint(warped).astype(np.uint8)


def restore(images, ref, stance):
    """Only repair a one-sided crop on a supported, free-hanging skirt."""
    skirt = images.get("bottomwear")
    if (skirt is None or ref is None or ref.shape != skirt.shape or
            not stance.hem or stance.trouser_legs or stance.fitted_end is not None or
            "bottomwearBack" in images):
        return
    solid = skirt[:, :, 3] > 128
    _, y, width, h = cv2.boundingRect(solid.astype(np.uint8))
    if min(width, h) < 48 or abs(y+h-stance.hem) > .1*h:
        return
    region = slice(y, y+h+2)
    mask, source = solid[region], ref[region, :, 3] > 128
    for side, direction in (("R", 1), ("L", -1)):
        cut = _clipped_side(mask[:, ::direction], source[:, ::direction], width)
        if cut:
            _continue(skirt[region, ::direction], mask[:, ::direction], width, *cut)
            return dict(side=side, start_y=y+cut[0], end_y=y+cut[1],
                        added_width_px=round(float(cut[3]), 1))
