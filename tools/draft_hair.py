"""Cut a See-through hair layer into overlapping locks for a portrait rig."""
import cv2
import numpy as np
from scipy import ndimage, signal
from skimage.graph import MCP_Geometric


def _grain(gray, width):
    """Undirected tangent and confidence at the stroke and clump scales."""
    soft = cv2.GaussianBlur(gray, (0, 0), max(.64, width*.0024))
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=.125)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=.125)
    # Complex double angle represents an axis, so opposite directions agree.
    tensor = np.stack([gx*gx-gy*gy, 2*gx*gy, gx*gx+gy*gy], axis=-1)
    def axis(radius):
        moments = cv2.GaussianBlur(tensor, (0, 0), max(1., width*radius))
        return moments[:, :, :2]/(.22+moments[:, :, 2:])
    fine, coarse = axis(.013), axis(.041)
    local = np.clip(np.hypot(*np.moveaxis(fine, -1, 0))-.13, 0., .82)
    field = coarse+(fine-coarse)*local[:, :, None]
    u, v = field[:, :, 0], field[:, :, 1]
    theta = .5*np.arctan2(v, u)
    return np.stack([np.cos(theta), -np.sin(theta)], axis=-1), np.hypot(u, v)


def _routes(domain, start, cost, grain, strength):
    """Simultaneous shortest paths along ink. Each represented pixel is a node.

    A scalar distance transform or watershed also propagates across the grain.
    Evaluate each edge in the local tangent frame, averaging the two endpoints
    without having to orient their eigenvectors. Flat artwork stays isotropic.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    tangent, confidence = grain
    n = int(domain.sum())
    ids = np.full(domain.shape, -1, np.int32)
    ids[domain] = np.arange(n, dtype=np.int32)
    src, dst, weights = [], [], []
    for dy, dx in ((0, 1), (1, 1), (1, 0), (1, -1)):
        length = np.float32(np.hypot(dy, dx))
        cross = (dx*tangent[:, :, 0]-dy*tangent[:, :, 1])/length
        passage = cost*(1.+strength*confidence*cross**2)
        a = np.s_[:(-dy or None), max(0, -dx):(-max(0, dx) or None)]
        z = np.s_[dy:, max(0, dx):(min(0, dx) or None)]
        ok = domain[a] & domain[z]
        src.append(ids[a][ok])
        dst.append(ids[z][ok])
        weights.append((passage[a][ok]+passage[z][ok])*(.5*length))
    graph = csr_matrix((np.concatenate(weights), (np.concatenate(src), np.concatenate(dst))),
                       shape=(n, n))
    del src, dst, weights
    _, prev, roots = dijkstra(graph, directed=False, indices=ids[start & domain],
                              return_predecessors=True, min_only=True)
    return ids, prev, roots


class _GuidePaths:
    def __init__(self, active, start, cost, grain):
        self.ids, self.prev, _ = _routes(active, start, cost, grain, 5.2)
        self.coords = np.argwhere(active).astype(np.int32)

    def traceback(self, point):
        i = self.ids[tuple(point)]
        trace = []
        while i >= 0:
            trace.append(i)
            i = self.prev[i]
        return self.coords[trace[::-1]]


def _spread(dist, cap, seeds, ink, grain):
    """Choose one moving owner for every stroke. No roots outside the dome."""
    active = np.isfinite(dist)
    rim = (seeds == 1) & (dist > cap-8)
    # Only the rim needs to participate. Never use a fixed cap seed as a
    # shortcut down the middle of a long unlabelled wisp.
    domain = active & ((dist >= cap) | rim)
    source = rim | (seeds > 1)
    _, _, roots = _routes(domain, source, 1.+ink*.36, grain, 10.)
    out = np.zeros(seeds.shape, np.int32)
    out[domain] = np.where(roots >= 0, seeds[domain][roots.clip(min=0)], 0)
    # A fixed patch is allowed to feather around the roots but not to run
    # down between two free ends. Reassign any narrow tails to movable paint.
    trail = (out == 1) & (dist > cap*1.28)
    if trail.any() and (out > 1).any():
        nearest = ndimage.distance_transform_edt(out <= 1, return_distances=False,
                                                 return_indices=True)
        out[trail] = out[nearest[0][trail], nearest[1][trail]]
    out[dist < cap] = 1
    return out


def _spines(graph, dist, depth, width, cap):
    """Trace free ends toward the crown, stopping where locks join."""
    # Distance along the painted silhouette also catches tips that curl back
    # toward the head. Wrap the closed profile so the first tip is not lost.
    contours, _ = cv2.findContours(np.isfinite(dist).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=len).reshape(-1, 2)
    profile = dist[contour[:, 1], contour[:, 0]]
    smooth = ndimage.gaussian_filter1d(profile, max(1, width*.006), mode="wrap")
    peaks, _ = signal.find_peaks(np.tile(smooth, 3), distance=max(1, .041*width),
                                 prominence=.016*width)
    candidates = []
    for i in peaks[(peaks >= len(smooth)) & (peaks < 2*len(smooth))] - len(smooth):
        x, y = contour[i]
        path = np.array(graph.traceback((y, x)), np.int32)[::-1]
        if len(path) < .4*width:
            continue
        mass = depth[tuple(path.T)][:max(1, int(width*.24))].mean()
        candidates.append((mass, path))

    # Thick locks first. Thin branches inherit the nearest support's motion.
    seeds = (dist < cap).astype(np.int32)
    blocked = seeds.copy()
    locks = []
    radius = max(1, round(width*.018))
    for _, path in sorted(candidates, key=lambda pair: -pair[0]):
        tip = path[0]
        if any(np.linalg.norm(tip-t) < width*.036 for _, t, _, _ in locks):
            continue
        neighbors = blocked[tuple(path.T)]
        stop = np.flatnonzero(neighbors)
        if not len(stop):
            continue
        path = path[:stop[0]]
        if len(path) < .105*width or np.linalg.norm(path[-1]-tip) < max(3, .052*width):
            continue
        parent = int(neighbors[stop[0]])
        locks.append((path[-1], tip, parent, path[::-1]))
        seeds[tuple(path.T)] = len(locks)+1
        cv2.polylines(blocked, [path[:, ::-1].copy()], False, len(locks)+1, radius*2)
        blocked[seeds == 1] = 1
    return np.ascontiguousarray(seeds), locks


def _crown_spines(ink, depth, dist, cap, seeds, locks, width, cx, back, crown_y, grain):
    """Route full stems from the cap through gaps between existing guides."""
    if len(locks) >= 36 or not locks:
        return
    start = (seeds == 1) & (cv2.dilate((seeds == 0).astype(np.uint8), None) > 0)
    if not start.any():
        return
    # Solve from the entire rim. Tracing to a single centre would collapse
    # neighbouring locks into branches as soon as their shortest paths meet.
    free = np.isfinite(dist) & (seeds == 0) & (depth > 0)
    free[:max(0, round(crown_y-.06*width))] = False
    gap = max(2., (.037 if back else .026)*width)
    room = cv2.distanceTransform((seeds <= 1).astype(np.uint8), cv2.DIST_L2, 5)
    cost = 1. + .045*ink + 3./(1.+depth) + 4.*np.maximum(0., 1.-room/(gap*1.7))**2
    graph = _GuidePaths(free | start, start, cost, grain)
    reach = np.zeros_like(dist)
    reach[free | start] = np.where(graph.prev >= 0, 1., np.inf)
    # Prioritise painted strokes near the ends. A uniformly filled region
    # provides no evidence for an extra line, even when it is very wide.
    brush = cv2.GaussianBlur(ink, (0,0), max(1., width*.02))
    candidates = free & (room >= .75*gap) & np.isfinite(reach) & (dist > cap+.33*width)
    energy = np.where(candidates, np.minimum(brush, 3.)*np.minimum(room, gap*2), 0.)
    if back:
        energy[:, np.abs(np.arange(ink.shape[1])-cx) < .34*width] *= .12
    energy *= np.minimum(2.8, dist/width)**3
    for _ in range(220):
        pt = np.unravel_index(energy.argmax(), energy.shape)
        if energy[pt] < .45*gap or len(locks) >= 36:
            break
        cv2.circle(energy, tuple(pt[::-1]), max(2, round(width*.034)), 0, -1)
        if room[pt] < .75*gap:
            continue
        path = np.asarray(graph.traceback(pt)[1:], np.int32)
        if len(path) < .31*width or np.linalg.norm(path[-1]-path[0]) < .24*width:
            continue
        # A narrow bottleneck at the temple is fine. Reject crossing guides
        # and guides that borrow most of another stem's width.
        lane = room[tuple(path.T)]
        if lane.min() < max(1., .32*gap) or (lane >= gap).mean() < .60:
            continue
        locks.append((path[0], path[-1], 1, path))
        seeds[tuple(path.T)] = len(locks)+1
        room = cv2.distanceTransform((seeds <= 1).astype(np.uint8), cv2.DIST_L2, 5)


def _texture_spines(grain, ink, depth, dist, cap, seeds, locks, width, cx, back, crown_y):
    """Follow the local line direction through broad locks without exposed tips."""
    flow, coherence = grain
    allowed = (dist > cap) & np.isfinite(dist) & (depth > 1)
    allowed[:max(0, round(crown_y - width*.06))] = False
    energy = coherence * allowed / (1 + ink*.04)
    # Prefer the exposed sides of the back hair over the occluded central mass.
    if back:
        energy[:, np.abs(np.arange(ink.shape[1])-cx) < .40*width] *= .18
    step = max(1, width*.006)
    gap = max(2, round(width*.012))
    h, w = ink.shape
    def trace(start, direction):
        y, x = start
        vy, vx = flow[y, x] * direction
        path = []
        for _ in range(round(width*1.4/step)):
            iy, ix = round(y), round(x)
            if not (0 <= iy < h and 0 <= ix < w and allowed[iy, ix]):
                break
            if clear[iy, ix] < gap:
                break
            path.append((iy, ix))
            dy, dx = flow[iy, ix]
            if vy*dy + vx*dx < 0:
                dy, dx = -dy, -dx
            vy, vx = .55*vy+.45*dy, .55*vx+.45*dx
            y, x = y+step*vy, x+step*vx
        return path

    clear = cv2.distanceTransform((seeds == 0).astype(np.uint8), cv2.DIST_L2, 5)
    for _ in range(150):
        # An upper bound on additional guides, never a quota. A flat region
        # with no coherent brushwork is left intact by the score test below.
        if len(locks) >= (54 if back else 48):
            break
        score = energy*clear
        pt = np.unravel_index(score.argmax(), score.shape)
        if score[pt] < .028*width:
            break
        path = trace(pt, -1)[::-1] + trace(pt, 1)[1:]
        cv2.circle(energy, tuple(pt[::-1]), round(width*.032), 0, -1)
        if len(path)*step < width*.17:
            continue
        spine = np.array(path, np.int32)
        if dist[path[0]] > dist[path[-1]]:
            spine = spine[::-1]
        r, t = spine[0], spine[-1]
        if np.linalg.norm(r-t) < width*.135:
            continue
        y, x = r
        parent = 1
        if dist[y, x] > cap+.05*width:
            span = gap*3
            neighbors = seeds[max(0,y-span):y+span+1, max(0,x-span):x+span+1]
            support = neighbors[neighbors > 1]
            if len(support):
                parent = int(np.bincount(support).argmax())
        locks.append((r, t, parent, spine))
        cv2.polylines(seeds, [spine[:, ::-1].copy()], False, len(locks)+1, 1)
        clear = cv2.distanceTransform((seeds == 0).astype(np.uint8), cv2.DIST_L2, 5)


def _merge_slivers(labels, locks, alpha, width):
    """Fold tiny islands into adjacent paint, preserving the attachment tree."""
    mass = np.bincount(labels.ravel(), weights=alpha.ravel(), minlength=len(locks)+2) / 255
    keep = mass >= max(18, .0026*width*width)
    keep[0], keep[1] = False, True
    if keep[1:].all():
        return labels, locks
    # Prefer the longest shared edge. If an isolated wisp has no neighbour,
    # retain its pixels on the closest surviving ancestor.
    remap = np.zeros(len(keep), np.int32)
    ancestor = np.ones(len(keep), np.int32)
    remap[1] = 1
    merged = []
    for i, (root, tip, support, path) in enumerate(locks, 2):
        if keep[i]:
            merged.append((root, tip, int(ancestor[support]), path))
            ancestor[i] = remap[i] = len(merged)+1
        else:
            ancestor[i] = ancestor[support]
    for i in np.flatnonzero(~keep)[1:]:
        border = cv2.dilate((labels == i).astype(np.uint8), None)
        adjacent = labels[border > 0]
        surviving = adjacent[keep[adjacent]]
        remap[i] = remap[np.bincount(surviving).argmax()] if len(surviving) else ancestor[i]
    return remap[labels], merged


def _own_strokes(labels,alpha,ink,grain,width):
    """Keep both edges of an ink stroke on the same moving lock.

    A high path cost along linework attracts watershed boundaries *onto*
    the line. Splitting a dark trough there duplicates the stroke on turns.
    Trace the coherent ridges, then move the boundary onto adjacent paint.
    The cap and transparent cuts must not move. Relax the assignment over
    small sections rather than joining crossing highlights into one decal.
    """
    tangent,coherence=grain
    opaque=(alpha>=152)&(labels>1)
    marks=ink[opaque & (coherence>.55)]
    if len(marks)<16:
        return labels
    floor=float(np.clip(np.percentile(marks,77)*.59,2.5,13.))
    ridges=opaque&(ink>=floor)&(coherence>.46)
    if not ridges.any():
        return labels
    n,ids,stats,_=cv2.connectedComponentsWithStats(ridges.astype(np.uint8),8)
    out=labels.copy()
    pad=int(np.clip(round(.006*width),1,4))
    for i in np.flatnonzero((stats[:,4]>=max(5,.054*width))&
                            (stats[:,4]<.12*width*width)):
        if not i:
            continue
        x,y,w,h,_=stats[i]
        if max(w,h)<max(5,.061*width):
            continue
        box=np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
        core=ids[box]==i
        current=labels[box]
        owners=current[core]
        if np.ptp(owners)==0:
            continue
        # Work in double-angle space. A large change of orientation
        # indicates crossing locks. Keep their original topology.
        t=tangent[box][core]
        axis=np.mean((t[:,0]+1j*t[:,1])**2)
        if abs(axis)<.67:
            continue
        weights=coherence[box][core]*np.sqrt(ink[box][core])
        votes=np.bincount(owners,weights=weights)
        owner=np.argmax(votes)
        if votes[owner]<.40*votes.sum():
            continue
        limit=max(2.4,.038*width)
        distance=cv2.distanceTransform((current!=owner).astype(np.uint8),cv2.DIST_L2,5)
        edge=cv2.dilate(core.astype(np.uint8),np.ones((2*pad+1,)*2,np.uint8))>0
        # Do not pull a short patch of unrelated paint across an adjacent
        # lock, even when its colour happens to be the same.
        valid=opaque[box] & (distance<limit) & ((ids[box]==0)|core)
        take=core|(edge & (ink[box]>.18*floor))
        out[box][take&valid]=owner
    return out


def _attach_fragments(labels, width):
    """Assign a disconnected speck to the lock sharing most of its edge.

    Work on the integer ownership map only. A separate wisp surrounded by
    transparency stays intact, as does a long narrow ink stroke. Targets
    must belong to the stable part of another lock, so assignments cannot
    cycle and cause a flickering patch to trade owners.
    """
    limit = max(6, round(.001*width*width))
    candidates = []
    moving = np.zeros_like(labels, dtype=bool)
    for owner, box in enumerate(ndimage.find_objects(labels), 1):
        if owner == 1 or box is None:
            continue
        n, groups, stats, _ = cv2.connectedComponentsWithStats(
            (labels[box] == owner).astype(np.uint8), connectivity=8)
        if n <= 2:
            continue
        main = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        for i in np.flatnonzero(stats[:, 4] <= limit):
            if i in (0, main):
                continue
            x, y, w, h = stats[i, :4]
            if max(w, h) > max(4, .052*width):
                continue
            u, v = x+box[1].start, y+box[0].start
            a, b = max(0, u-1), max(0, v-1)
            region = np.s_[b:v+h+1, a:u+w+1]
            piece = np.zeros_like(labels[region], dtype=bool)
            piece[v-b:v-b+h, u-a:u-a+w] = groups[y:y+h, x:x+w] == i
            moving[region] |= piece
            candidates.append((region, piece))
    if not candidates:
        return labels
    out = labels.copy()
    for region, piece in candidates:
        edge = cv2.dilate(piece.astype(np.uint8), None).astype(bool) & ~moving[region]
        adjacent = labels[region][edge]
        touching = adjacent[adjacent > 1]
        if len(touching):
            out[region][piece] = np.bincount(touching).argmax()
    return out


def _segments(image, cx, width, back):
    alpha = image[:, :, 3]
    mask = cv2.morphologyEx((alpha > 60).astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8))
    # An opaque rectangular crop has no silhouette for a distance transform.
    if mask.all():
        return (alpha > 0).astype(np.int32), []
    depth = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    # Find substantial hair near the facial midline. Tiny stray marks above
    # the head should not displace the crown.
    yy, xx = np.nonzero(depth > width*.055)
    if not len(yy):
        return (alpha > 0).astype(np.int32), []
    y0 = yy.min() + width*.12
    n = np.argmin((yy-y0)**2 + (xx-cx)**2)
    origin = (yy[n], xx[n])
    gray = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY).astype(np.float32)
    # RGB outside the matte is arbitrary. Extend only the analysis plane
    # so a cutout against transparent black cannot invent painted strands.
    outside = alpha <= 60
    if outside.any():
        nearest = ndimage.distance_transform_edt(outside, return_distances=False,
                                                 return_indices=True)
        gray[outside] = gray[nearest[0][outside], nearest[1][outside]]
        del nearest
    ink = np.maximum(0, cv2.GaussianBlur(gray, (0, 0), width*.018)
                     - cv2.GaussianBlur(gray, (0, 0), width*.003))
    graph = MCP_Geometric(np.where(mask, 1 + 3/(depth+3) + ink*.018, -1))
    dist, _ = graph.find_costs([origin])
    # Let the locks extend onto the dome instead of stopping at the ears.
    # Keep a wider common root on the rear: the central area is usually
    # filled under the face and has no reliable part lines.
    cap = width * (.435 if back else .265)
    del graph
    grain = _grain(gray, width)
    rim = (dist < cap) & (dist >= cap-5)
    tracing = _GuidePaths(np.isfinite(dist) & (dist >= cap-5), rim,
                          1.+3./(depth+3)+ink*.05, grain)
    seeds, locks = _spines(tracing, dist, depth, width, cap)
    del tracing
    _crown_spines(ink, depth, dist, cap, seeds, locks, width, cx, back, origin[0], grain)
    _texture_spines(grain, ink, depth, dist, cap, seeds, locks, width, cx, back, origin[0])
    if not locks:
        return (alpha > 0).astype(np.int32), []
    labels = _spread(dist, cap, seeds, ink, grain)
    labels = _own_strokes(labels,alpha,ink,grain,width)
    # Keep partial-alpha edges and disconnected wisps with the nearest lock.
    outside = (alpha > 0) & (labels == 0)
    if np.any(outside):
        nearest = ndimage.distance_transform_edt(labels == 0, return_distances=False,
                                                  return_indices=True)
        labels[outside] = labels[nearest[0][outside], nearest[1][outside]]
    labels[alpha == 0] = 0
    labels, locks = _merge_slivers(labels, locks, alpha, width)
    return _attach_fragments(labels, width), locks


def _overlaps(labels, alpha, margin):
    """Grow underlaps across seams without crossing transparent cutouts."""
    h, w = labels.shape
    coverage = np.zeros((h, w), np.float32)
    weights = []
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        sy, sx = box
        crop = (slice(max(0, sy.start-margin), min(h, sy.stop+margin)),
                slice(max(0, sx.start-margin), min(w, sx.stop+margin)))
        weight = (labels[crop] == i).astype(np.float32)
        barrier = (alpha[crop] > 135).astype(np.float32)
        # Alternating cardinal and diagonal steps round the end of each cut.
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        for step in range(margin):
            grown = cv2.dilate(weight, cross if step % 2 else None) * barrier
            weight = np.maximum(weight, grown - 1/(margin+1))
        weight = weight**2 * (3 - 2*weight)
        coverage[crop] += weight
        weights.append((i, crop, weight))
    for i, crop, weight in weights:
        yield i, crop, weight / np.maximum(coverage[crop], 1)


def _anchor_roots(parts, width):
    """Place branch pivots where both images have paint, including after merges."""
    radius = max(4, round(width*.075))
    cap = parts[0]
    def anchored(lock):
        if lock["fixed"]:
            return True
        x, y = lock["root"]
        x, y = x-cap["x"], y-cap["y"]
        h, w = cap["rgba"].shape[:2]
        return (lock["branch_of"] is None and 0 <= x < w and 0 <= y < h
                and cap["rgba"][y, x, 3] > 127)

    # Establish all direct crown attachments before fitting dependent locks.
    parts.sort(key=lambda lock: not anchored(lock))
    for i, lock in enumerate(parts):
        if lock["fixed"]:
            continue
        x, y = lock["root"]
        best = None
        for j in range(i):
            parent = parts[j]
            left, top = max(x-radius, lock["x"], parent["x"]), max(y-radius, lock["y"], parent["y"])
            right = min(x+radius, *(p["x"]+p["rgba"].shape[1] for p in (parent, lock)))
            bottom = min(y+radius, *(p["y"]+p["rgba"].shape[0] for p in (parent, lock)))
            if right <= left or bottom <= top:
                continue
            def alpha(p):
                return p["rgba"][top-p["y"]:bottom-p["y"], left-p["x"]:right-p["x"], 3]
            yy, xx = np.nonzero((alpha(parent) > 127) & (alpha(lock) > 127))
            if not len(yy):
                continue
            distance = (yy+top-y)**2 + (xx+left-x)**2
            k = distance.argmin()
            branch = None if parent["fixed"] else parent["name"]
            # Retain the traced parent unless a different lock fits far better.
            cost = distance[k] + (0 if lock["branch_of"] == branch else (.03*width)**2)
            # Prefer a genuine overlapping cap attachment to a nearby branch.
            if branch is None:
                cost -= (.058*width)**2
            if best is None or cost < best[0]:
                best = cost, (int(xx[k]+left), int(yy[k]+top)), branch
        if best and np.linalg.norm(np.subtract(best[1], lock["tip"])) > .05*width:
            _, lock["root"], lock["branch_of"] = best


def _motion_profile(parts, alpha, visibility, face_box, back):
    """Measure the exposed part of each lock in its assembled neutral pose."""
    left, top, right, bottom = face_box
    width, height = max(8, right-left), max(8, bottom-top)
    cx = (left+right)/2
    if visibility is None:
        through = np.ones(alpha.shape, np.float32)
    else:
        through = np.array(visibility, dtype=np.float32, copy=True)
        if through.shape != alpha.shape:
            raise ValueError("visibility must match the hair canvas")
        if through.max() > 1:
            through /= 255
        through.clip(0, 1, out=through)

    def ramp(v):
        v = np.clip(v, 0, 1)
        return v*v*(3-2*v)

    radius = max(4, round(width*.025))
    silhouette = np.pad(alpha > 127, radius)
    for lock in reversed(parts):
        if lock["fixed"]:
            lock.update(zone="crown", interior=False, sway=0.)
            continue
        x, y = lock["x"], lock["y"]
        paint = lock["rgba"][:, :, 3].astype(np.float32)/255
        h, w = paint.shape
        window = through[y:y+h, x:x+w]
        visible = paint*window
        window *= 1-paint
        exposure = visible.sum()/max(1., paint.sum())
        rx, ry = lock["root"]
        tx, ty = lock["tip"]
        length = max(1., np.hypot(tx-rx, ty-ry))
        # Give more weight to exposed ends. Hidden roots and tiny pinholes
        # cannot by themselves move a cheek lock into the nape group.
        yy, xx = np.ogrid[y:y+h, x:x+w]
        along = ((xx-rx)*(tx-rx)+(yy-ry)*(ty-ry))/(length*length)
        weight = (visible+.08*paint)*(.3+.7*ramp(along))
        weight /= max(1e-6, weight.sum())
        lateral = .8*np.sum(weight*np.abs(xx-cx)/width)+.2*abs(tx-cx)/width
        level = (.7*np.sum(weight*yy)+.3*ty-top)/height
        if back:
            # Only the central underside lies behind the neck. Let the
            # visible volume beside the jaw travel with the temples.
            zone = "side" if lateral > .32+.065*ramp((level-.62)/.38) else "nape"
        elif lateral < .34 and level < .58:
            zone = "bangs"
        elif lateral > .49 or level > .64:
            zone = "outer"
        else:
            zone = "temple"

        # A trace ending inside solid paint is a line on a larger lock.
        # It should bend with its support, unlike a free silhouetted tip.
        size = 2*radius+1
        filled = silhouette[ty:ty+size, tx:tx+size].mean()
        free = ramp((.99-filled)/.42)
        slender = 1-ramp((paint.sum()/length/width-.055)/.15)
        sway = .30 + .70*(.10*slender + .90*free)*(.55+.45*ramp(exposure/.5))
        lock.update(zone=zone, sway=float(sway), interior=bool(filled > .98),
                    exposure=float(exposure))


def split_hair(rgba, kind, face_box, *, visibility=None, hair_layers=68, **kwargs):
    """Return cropped, straight-RGBA locks, rear to front, on an xyxy canvas.

    Each dynamic lock has canvas-pixel root and tip coordinates. branch_of
    names an earlier supporting lock, or is None for a direct crown attachment.
    Optional visibility is the full-canvas transmittance of overlying artwork.
    """
    if kind not in ("front hair", "back hair"):
        raise ValueError(f"Unsupported hair layer: {kind}")
    rgba = np.asarray(rgba, dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(rgba[:, :, 3])
    if not w or not h:
        return []
    image = rgba[y:y+h, x:x+w]
    left, _, right, _ = face_box
    width = max(8, right-left)
    cx = (left+right)/2-x
    back = kind == "back hair"
    prefix = "BackHair" if back else "FrontHair"
    labels, locks = _segments(image, cx, width, back)

    def name(i):
        return prefix + ("Base" if i == 1 else f"{i-1:02d}")

    out = []
    margin = max(3, round(width*(.032+.034*hair_layers/100.)))
    for i, crop, fraction in _overlaps(labels, image[:, :, 3], margin):
        # Split optical thickness. The product of the pieces' transmittances
        # matches the input, including antialiased edges and feathered seams.
        piece = image[crop].copy()
        transmittance = 1.0 - piece[:, :, 3].astype(np.float32)/255
        # At exactly 255 alpha, optical thickness is infinite. Only the
        # owner remains opaque and the neighbouring copies still feather.
        opaque = (transmittance == 0) & (labels[crop] == i)
        piece[:, :, 3] = np.rint(255*(1 - np.maximum(transmittance, 1/255)**fraction))
        piece[opaque, 3] = 255
        if i == 1:
            root = tip = (0, round(cx))
            parent = 0
        else:
            root, tip, parent, spine = locks[i-2]
        sy, sx = crop
        px, py, pw, ph = cv2.boundingRect(piece[:, :, 3])
        if not pw or not ph:
            continue
        out.append(dict(rgba=piece[py:py+ph, px:px+pw].copy(),
                        x=x+sx.start+px, y=y+sy.start+py,
                        root=(x+int(root[1]), y+int(root[0])),
                        tip=(x+int(tip[1]), y+int(tip[0])),
                        name=name(i), branch_of=name(parent) if parent > 1 else None,
                        trace=None if i==1 else spine[:,::-1]+[x,y],
                        fixed=i == 1, label=i,
                        _owner=(labels[crop][py:py+ph, px:px+pw]==i)))
    _anchor_roots(out, width)
    names = {lock["name"]: name(i) for i, lock in enumerate(out, 1)}
    for lock in out:
        lock["name"] = names[lock["name"]]
        lock["branch_of"] = names.get(lock["branch_of"])
    _motion_profile(out, rgba[:, :, 3], visibility, face_box, back)
    return out
