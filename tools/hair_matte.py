"""Matte operations shared by the illustration and runtime exporters."""
import cv2
import numpy as np


def remove_flecks(rgba, *, ornament=False):
    """Clear only short, isolated scraps close to a larger hair mass.

    A weak segmentation can leave a detached lozenge in a V between two
    fringe tips. It survives super-resolution and becomes particularly
    conspicuous when the eye moves underneath. Test connectedness *before*
    strand splitting, using low coverage so a translucent thread still
    connects its tip. Keep long strokes, even if detached, and never apply
    this to a finished lock (its detached pixels can be underlaps).
    For unsplit ornaments preserve opaque beads, restrict removal to
    near-rim islands with very low integrated opacity.
    """
    alpha = rgba[:, :, 3]
    # Head-pose registration can join a speck to a hat with a 2–4%
    # coverage interpolation bridge. Thin hair still needs that connection.
    threshold = 22 if ornament else 3
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (alpha > threshold).astype(np.uint8), connectivity=8)
    if n <= 2:
        return 0
    area = stats[:, cv2.CC_STAT_AREA]
    main = 1 + np.argmax(area[1:])
    span = min(stats[main, 2:4])
    if span < 48 or area[main] < 1200:
        return 0
    limit = max(3., .00095 * area[main])
    short = max(2., .055 * span)
    candidates = (area <= limit) & (stats[:, 2:4].max(axis=1) <= short)
    candidates[0] = False
    if not candidates.any():
        return 0
    substantial = area > limit
    substantial[0] = False
    # Distance is measured to structural hair, not to a second speck.
    dist = cv2.distanceTransform((~substantial[labels]).astype('uint8'), cv2.DIST_L2, 5)
    clear = np.zeros(n, bool)
    for i in np.flatnonzero(candidates):
        x, y, w, h, count = stats[i]
        region = np.s_[y:y+h, x:x+w]
        component = labels[region] == i
        if dist[region][component].min() > .125 * span:
            continue
        if ornament:
            a = alpha[region][component]
            if (a.max() > 221 or a.sum() > 255 * max(1.6, .000056 * span**2)
                    or max(w, h) > max(3., .032 * span)
                    or dist[region][component].min() > max(3., .035 * span)):
                continue
        if max(w, h) >= .025 * span and count >= 3:
            yy, xx = np.nonzero(component)
            ev = np.linalg.eigvalsh(np.cov([xx, yy]))
            if ev[1] > 30 * max(.15, ev[0]):
                continue
        clear[i] = True
    drop = clear[labels]
    if ornament and drop.any():
        # Take the weak halo of the orphan only. Keep all pixels closer to
        # structural art, including subpixel trims at the silhouette.
        core = (alpha > threshold) & ~drop
        gap = cv2.distanceTransform((~drop).astype(np.uint8), cv2.DIST_L2, 5)
        keep = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
        drop |= (alpha > 0) & (alpha <= threshold) & (gap <= 2.3) & (gap < keep)
    alpha[drop] = 0
    return int(np.count_nonzero(drop))
