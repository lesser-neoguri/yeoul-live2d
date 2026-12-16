"""Resolve the local drawing order of a forearm crossing its own clothing."""

import cv2
import numpy as np
from export import smooth


def hand_points(landmarks, wrist, d):
    """Return observed palm and finger positions, matching by wrist in drawing space."""
    if landmarks is None or len(landmarks) < 133:
        return None
    candidates = []
    for start in (91, 112):
        hand = np.asarray(landmarks[start:start+21], float)
        if hand.ndim != 2 or hand.shape[1] < 3 or not np.isfinite(hand).all():
            continue
        error = np.linalg.norm(hand[0,:2]-wrist)
        if error > .5*d or hand[0,2] < .32:
            continue
        reliable = (hand[:,2] > .35) & (np.linalg.norm(hand[:,:2]-wrist,axis=1) < 2.05*d)
        if np.count_nonzero(reliable[[5,9,13,17]]) < 3 or np.sum(reliable) < 10:
            continue
        candidates.append((error, hand[reliable,:2]))
    return min(candidates, key=lambda item:item[0])[1] if candidates else None


def local_cut(rgba, distance, radius, overlap, hand, cloth, d):
    """Choose one owner per pixel, keeping the cut along visible ink."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow, breadth_first_order

    region = np.minimum(distance-.22*d, radius-.64*d)
    active = (region < .39*d) & (rgba[:,:,3] > 0)
    y, x = np.nonzero(active)
    n = len(x)
    if not n:
        return active
    # The sign is foreground versus coat. At poorly observed edges use
    # distance to the fitted palm, with a preference for the intact shirt.
    evidence = np.clip((cloth-hand).astype("float32"),-32.,32.)
    prior = np.clip(-28.*region/d,-13.,6.)
    score = np.where(overlap, evidence+prior-4., prior)[y,x]
    ids = np.full(active.shape,-1,np.int32)
    ids[y,x] = np.arange(n)
    source, sink = n, n+1
    pixels = np.arange(n)
    links = [(np.where(score > 0, source, pixels), np.where(score > 0, pixels, sink),
              np.rint(abs(score)))]
    rgb = rgba[:,:,:3].astype("float32")
    for u,v,ratio in ((np.s_[:-1,:],np.s_[1:,:],.75),
                      (np.s_[:,:-1],np.s_[:,1:],.75),
                      (np.s_[:-1,:-1],np.s_[1:,1:],.25),
                      (np.s_[:-1,1:],np.s_[1:,:-1],.25)):
        both = active[u] & active[v]
        left,right = ids[u][both],ids[v][both]
        change = np.max(np.abs(rgb[u][both]-rgb[v][both]),axis=1)
        weight = np.rint((3.+max(14.,.34*d)/(1.+(change/25.)**2))*ratio)
        links.extend(((left,right,weight),(right,left,weight)))
    rows,cols,weights=(np.concatenate(lst).astype(np.int32) for lst in zip(*links))
    graph=csr_matrix((weights,(rows,cols)),shape=(n+2,n+2))
    graph.eliminate_zeros()
    residual=graph-maximum_flow(graph,source,sink).flow
    residual.eliminate_zeros()
    foreground=breadth_first_order(residual,source,return_predecessors=False)
    use=foreground[foreground<n]
    mask=np.zeros_like(active)
    mask[y[use],x[use]]=True
    return mask


def select(rgba, shirt, reference, points, wrist, d):
    """Require the registered hand to explain visible ink better than the shirt."""
    shape = rgba.shape[:2]
    if shirt.shape != rgba.shape or reference.shape != rgba.shape:
        return None
    palm = np.zeros(shape, np.uint8)
    hull = cv2.convexHull(np.rint(points).astype('int32'))
    if cv2.contourArea(hull) < .043*d*d:
        return None
    cv2.fillConvexPoly(palm, hull, 1)
    distance = cv2.distanceTransform(1-palm,cv2.DIST_L2,5)
    painted = rgba[:,:,3] > 100
    if np.count_nonzero(painted & (palm > 0)) < max(.04*d*d,.72*int(palm.sum())):
        return None
    # Looking only along the elbow-to-wrist direction also picks up the
    # upper arm on a foreshortened sleeve. Inspect the knuckles instead.
    overlap = (shirt[:,:,3] > 120) & (reference[:,:,3] > 180) & (rgba[:,:,3] > 155)
    near = overlap & (distance < max(2.,.155*d))
    if np.count_nonzero(near) < max(12,.046*d*d):
        return None
    def difference(paint):
        return np.max(np.abs(paint[:,:,:3].astype(np.int16)-reference[:,:,:3]),axis=2)
    hand, cloth = difference(rgba), difference(shirt)
    win = near & (hand < 42) & (hand+10 < cloth)
    lose = near & (cloth+10 < hand)
    if (win.sum() < max(12,.028*d*d,.18*near.sum(),2.4*lose.sum()) or
            np.median(hand[near]) > 23.):
        return None
    # Extend through the cuff. Use the original drawing as the boundary
    # where it clearly shows the overlying garment. This can include the
    # far shoulder, even on the same connected component as the palm.
    y,x = np.ogrid[:shape[0],:shape[1]]
    radius = np.hypot(x-wrist[0],y-wrist[1])
    before = local_cut(rgba,distance,radius,overlap,hand,cloth,d)
    _, labels = cv2.connectedComponents((before & (rgba[:,:,3]>1)).astype("uint8"))
    counts = np.bincount(labels[win])
    counts[0] = 0
    label = counts.argmax()
    if counts[label] < .8*win.sum():
        return None
    front = labels == label
    return front, win & front


def place(portrait, images, pieces, reference):
    """Place the palm above the garment, retaining the original shoulder order."""
    skeleton = portrait.skeleton
    landmarks = getattr(getattr(portrait,"structure",None),"k",None)
    if landmarks is None or reference is None or "topwear" not in images:
        return
    d = skeleton.s.unit
    for side,arm in skeleton.arms.items():
        if any(arm.get(key) for key in ("grip","touch","linked","contact","behind_skirt")):
            continue
        key = "handwear-"+("r" if side == "L" else "l")
        hand = next((p for p in pieces if p["name"] == key),None)
        if (hand is None or hand.get("body_grid") != "Arm"+side or
                hand["params"] not in ([], ["ParamGesture"+side])):
            continue
        last = max((i for i,p in enumerate(pieces) if p["name"].startswith("topwear")
                    or p.get("flex_cord") or p.get("on_shirt")),default=-1)
        if last <= pieces.index(hand):
            continue
        wrist = np.asarray(arm["wrist"])
        points = hand_points(landmarks,wrist,d)
        if points is None:
            continue
        rgba = hand["rgba"]
        x,y = hand["x"],hand["y"]
        height,width = rgba.shape[:2]
        box = np.s_[y:y+height,x:x+width]
        match = select(rgba,images["topwear"][box],reference[box],points-[x,y],wrist-[x,y],d)
        if match is None:
            continue
        front,visible = match
        # A hanging hand is often already separated at the cuff. Its whole
        # grid can stay intact, including the original wrist articulation.
        # A foreshortened elbow can also fall inside the wrist radius.
        # Never promote pixels from the far side of the cut over a shirt.
        painted = rgba[:,:,3] > 20
        yy,xx = np.nonzero(painted)
        isolated = (np.hypot(xx+x-wrist[0], yy+y-wrist[1]).max(initial=0.) < 2.06*d
                    and not np.any(painted & ~front & (images["topwear"][box][:,:,3] > 20)))
        if isolated or not np.any(painted & ~front):
            pieces.remove(hand)
            pieces.insert(last,hand)
            patch = hand
        else:
            # Both halves share one arm warp. A narrow opaque underlap covers
            # independent texture sampling. The outer alpha has one owner.
            distance = cv2.distanceTransform(front.astype("uint8"),cv2.DIST_L2,5)
            thumb = rgba.copy()
            thumb[~front,3] = 0
            rgba[front & ((distance > max(1.5,.036*d)) | (rgba[:,:,3]<255)),3] = 0
            l,t,w,h = cv2.boundingRect(thumb[:,:,3])
            patch = dict(hand, name="ContactHand"+side, group=("Body","Arms"),
                         x=x+l,y=y+t,rgba=thumb[t:t+h,l:l+w].copy())
            pieces.insert(last+1,patch)
        sy,sx = np.nonzero(visible)
        center = [float(np.mean(sx)+x),float(np.mean(sy)+y)]
        # Use measured grip location, not the shirt's bounding box, for the
        # elbow and gesture transports. Keep props on their own grip path.
        folded = wrist[1] < arm["elbow"][1]+.3*d and not arm.get("open_hand")
        if folded:
            arm["palm"] = center
            if side in portrait.joints:
                portrait.joints[side].update(palm=center, shoulder=arm["shoulder"])
        # Bind a real ink sample, including when the palm is concave.
        closest = np.argmin((sx+x-center[0])**2+(sy+y-center[1])**2)
        probe = [int(sx[closest]+x),int(sy[closest]+y)]
        l,t = patch["x"],patch["y"]
        h,w = patch["rgba"].shape[:2]
        skeleton.fabric.setdefault("front_hands",[]).append(side)
        skeleton.fabric.setdefault("palm_support",{})[side] = dict(
            observed=int(len(sx)), box=[l,t,l+w,t+h], center=center, mesh=patch["name"],
            probe=probe, folded=bool(folded))


def bend(x, y, arm, d, drive, delay):
    """Move a folded elbow, fading to a small slide at the registered palm."""
    sx,sy = arm["shoulder"]
    ex,ey = arm["elbow"]
    wx,wy = arm["wrist"]
    reach = max(.72*d,np.hypot(sx-ex,sy-ey))
    fore = max(.75*d,np.hypot(ex-wx,ey-wy))
    socket = smooth((np.hypot(x-sx,y-sy)/reach-.18)/.72)
    free = socket*smooth((np.hypot(x-wx,y-wy)/fore-.36)/.76)
    slide = socket*(1.-free)
    return (x+d*(.103*free-.024*slide)*drive,
            y+d*(.082*free*delay+.05*slide*drive))
