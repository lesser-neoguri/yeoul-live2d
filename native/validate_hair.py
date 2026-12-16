"""CPU diagnostics for hair, ear and accessory attachment on auto_export rigs.

All distances use source canvas pixels. Project the deployed mesh and atlas,
not the exporter's functions. New thin openings are candidates for inspection,
not proof of a rendering defect.
"""
import argparse
import json
from pathlib import Path
import runpy
import sys

import cv2
import numpy as np

from validate import ROOT, Runtime

sys.path.insert(0, str(ROOT / "tools"))
from live2d_video import Pendulum, envelope


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def trace_preview(model, manifest):
    """Use the same 60 Hz warm-up and controls as preview-live2d.py."""
    preview = runpy.run_path(str(ROOT / "tools/preview-live2d.py"))
    limits = {k: tuple(map(float, row)) for k, row in
              zip(model.ids, zip(model.low, model.base, model.high))}
    groups = read(manifest.parent/model.refs["Physics"])["PhysicsSettings"] if model.refs.get("Physics") else []
    chains = [Pendulum(group, limits) for group in groups]
    ticks = {round(t*60): str(t) for t in (0., 1.1, 1.3, 1.4, 2., 2.2, 2.5, 2.7, 2.9)}
    sidecar=manifest.parent/"rig.json"
    info=read(sidecar) if sidecar.is_file() else {}
    start = 60*preview["SECONDS"]
    for tick in range(start+max(ticks)+1):
        pose = {k: max(limits[k][0], min(limits[k][2], v))
                for k, v in preview["motion"](tick/60, info.get("recovered_eye"),info.get("source_mouth",0)).items() if k in limits}
        for chain in chains:
            chain.step(pose)
        if tick-start in ticks:
            yield ticks[tick-start], pose


def texels(uv, alpha, density=1):
    """Locate opaque texel centers on auto_export's pruned triangular lattice."""
    h, w = alpha.shape
    u, v = (uv*[w, -h]+[0, h]).T
    xs, ys = np.unique(u), np.unique(v)
    grid = np.full((len(ys), len(xs)), -1, np.int32)
    grid[np.searchsorted(ys, v), np.searchsorted(xs, u)] = np.arange(len(u))
    x0, y0, x1, y1 = map(round, (xs[0], ys[0], xs[-1], ys[-1]))
    stride=max(1,density//2)
    offset=stride//2
    y,x=np.nonzero(alpha[y0+offset:y1:stride,x0+offset:x1:stride]>127)
    # Center each subsample in its cell, including even density strides.
    x, y = x*stride+x0+.5*stride, y*stride+y0+.5*stride
    i, j = np.searchsorted(xs, x)-1, np.searchsorted(ys, y)-1
    a = (x-xs[i])/(xs[i+1]-xs[i])
    b = (y-ys[j])/(ys[j+1]-ys[j])
    # Diagonal from the lower-left to upper-right vertex in texture space.
    upper = a+b <= 1
    ids = np.stack((np.where(upper, grid[j,i], grid[j+1,i+1]),
                    grid[j,i+1], grid[j+1,i]), axis=1)
    weights = np.stack((abs(1-a-b), np.minimum(a,1-b), np.minimum(b,1-a)), axis=1)
    valid = np.all(ids >= 0, axis=1)
    return ids[valid], weights[valid].astype(np.float32)


def binding(xy, triangles, target):
    """Interpolate the exact same neutral canvas point on two different grids."""
    a, b, c = xy[triangles].transpose(1, 0, 2)
    def cross(p, q):
        return p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0]
    det = cross(b-a, c-a)
    u = cross(target-a, c-a)/det
    v = cross(b-a, target-a)/det
    score = np.minimum.reduce((1-u-v, u, v))
    i = score.argmax()
    if score[i] < -.001:
        return None
    return triangles[i], np.array([1-u[i]-v[i], u[i], v[i]])


def eye_band(model, names):
    """Bind neutral jaw and rear vertices once, including occluded ones."""
    if not {"whiteL", "whiteR", "jaw"} <= names.keys():
        return None
    ppu = model.ppu.value
    eye_y = np.mean([model.xy[names[k]][:,1].mean() for k in ("whiteL","whiteR")])
    radius = .10*np.ptp(model.xy[names["jaw"]][:,0])
    groups = []
    for group in (["jaw"],[k for k in names if k.startswith("BackHair")]):
        indices = [(i,np.flatnonzero(abs(model.xy[i][:,1]-eye_y)<radius))
                   for i in (names[k] for k in group)]
        indices = [(i,rows) for i,rows in indices if rows.size]
        if not indices:
            return None
        groups.append(indices)

    def centers():
        return np.array([np.vstack([model.xy[i][ids] for i,ids in g]).mean(axis=0,dtype=float)
                         for g in groups])*[ppu,-ppu]

    return centers


def head_response(model, manifest, names):
    """Measure signed source pixels, positive to the right or down."""
    model.pose({})
    centers = eye_band(model,names)
    if centers is None:
        return None
    base = centers()
    limits = {k:tuple(map(float,row)) for k,row in zip(model.ids,zip(model.low,model.base,model.high))}
    settings = read(manifest.parent/model.refs["Physics"])["PhysicsSettings"] if model.refs.get("Physics") else []
    result = {}
    for axis,(param,amplitude) in enumerate((("ParamAngleX",27),("ParamAngleY",24))):
        chains = [Pendulum(g,limits) for g in settings]
        for sign in (-1,1):
            model.pose({param:sign*amplitude})
            jaw,back = (centers()-base)[:,axis]
            label = ("left","right","down","up")[axis*2+int(sign>0)]
            result[label] = dict(jaw_px=round(jaw,3),rear_px=round(back,3),
                                 relative_px=round(abs(jaw-back),3))
        # Turn, hold, reverse and settle. Separate the movement of the whole
        # back mass from spring motion by replaying each pose without physics.
        peak = 0.
        for tick in range(151):
            t = tick/60
            value = amplitude*envelope(t,[(0,0),(.42,-1),(.73,-1),(1.46,1),(1.85,1),(2.5,0)])
            pose = {param:value}
            model.pose(pose)
            rest = centers()[1]
            for chain in chains:
                chain.step(pose)
            model.pose(pose)
            peak = max(peak,float(np.linalg.norm(centers()[1]-rest)))
        result[("yaw","pitch")[axis]+"_rear_spring_peak_px"] = round(peak,3)
    model.pose({})
    return result


def canvas_point(metadata, point):
    mat=metadata.get("head_to_canvas")
    if mat is None:
        return np.asarray(point,float)
    return np.asarray(mat) @ [*point,1.]


def nod_response(model, manifest, metadata, names, neutral):
    """Compare matching poses with and without hair dynamics on pure pitch."""
    if not model.refs.get("Physics") or not metadata.get("hair"):
        return None
    limits = {k:tuple(map(float,row)) for k,row in
              zip(model.ids,zip(model.low,model.base,model.high))}
    settings = read(manifest.parent/model.refs["Physics"])["PhysicsSettings"]
    chains = [Pendulum(g,limits) for g in settings]
    rows = []
    for p in metadata["hair"]:
        k = p["name"]
        if p["fixed"] or k not in neutral or p.get("exposure",1.) <= .10:
            continue
        i = names[k]
        hit = binding(neutral[k],model.idx[i],canvas_point(metadata,p["tip"]))
        if hit is None:
            continue
        group = "rear" if k.startswith("BackHair") else "fringe" if p.get("region")=="Fringe" else "side"
        rows.append((group,i,*hit))
    if not rows:
        return None
    def tips(values):
        model.pose(values)
        return np.array([weights @ model.xy[i][ids] for _,i,ids,weights in rows])
    times = np.arange(0,3.5,1/60)
    samples = []
    for t in times:
        values = {"ParamAngleY":envelope(t,[(0,0),(.35,20),(1.1,20),(1.45,0),(3.5,0)])}
        static = tips(values)
        for chain in chains:
            chain.step(values)
        samples.append((tips(values)-static)*model.ppu.value)
    motion = np.stack(samples)
    result = {}
    for group in sorted({row[0] for row in rows}):
        delta = motion[:,[r[0]==group for r in rows]]
        peak = np.linalg.norm(delta,axis=2).max(axis=0)
        # Peak of the first vertical rebound during the held pose.
        held = delta[times<1.1,:,1].mean(axis=1)
        first = np.argmax(np.mean((delta[times<1.1]**2).sum(axis=2),axis=1))
        idx = first+np.argmin(held[first:]*np.sign(held[first]))
        result[group] = dict(tips=len(peak),median_peak_px=round(float(np.median(peak)),3),
                             rebound_ms=round(times[idx]*1000) if held[first]*held[idx]<-1e-5 else None)
    model.pose({})
    return result


def shared_point(model, names, neutral, first, second, common, target):
    """Pick an interior point, then subtract any neutral matching residual."""
    y, x = np.nonzero(common)
    if not len(y):
        return None
    candidates = np.column_stack((x+.5, y+.5))
    nearest = candidates[np.argsort(np.linalg.norm(candidates-target, axis=1))[:24]]
    i, j = map(int, target)
    if 0 <= j < common.shape[0] and 0 <= i < common.shape[1] and common[j,i]:
        nearest = np.vstack((target, nearest))
    for point in nearest:
        pair = [binding(neutral[n], model.idx[names[n]], point) for n in (first, second)]
        if None in pair:
            continue
        def sample(frame):
            return [weights @ frame[n][ids] for n, (ids, weights) in zip((first, second), pair)]
        initial = sample(neutral)
        def measure(frame):
            a, b = np.subtract(sample(frame), initial)
            return dict(dx_px=round(float((a-b)[0]), 3), dy_px=round(float((a-b)[1]), 3),
                        distance_px=round(float(np.linalg.norm(a-b)), 3))
        return dict(meshes=[first, second], xy=point.tolist()), measure
    return None


def contact(ear, jaw):
    overlap = int(np.count_nonzero(ear & jaw))
    if overlap or not ear.any():
        return dict(overlap_px2=overlap, gap_px=0. if overlap else None)
    distance = cv2.distanceTransform(1-jaw, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dict(overlap_px2=0, gap_px=round(float(distance[ear != 0].min()), 2))


class CoveredLoop:
    """Correspondence for a source loop partly hidden by a ribbon or prop.

    Hair checks hide accessories on purpose. A narrow opening in the drawing
    can become a longer opening in that pass. Only track this extension when
    the deployed ornament actually explains the extra transparent pixels.
    """

    def __init__(self, opaque, props, width):
        _, self.ids, self.stats, _ = cv2.connectedComponentsWithStats(1-opaque)
        self.props = props
        self.width = width
        self.used = set()

    def register(self, box, source, alpha, neutral):
        hits = np.bincount(self.ids[box][source], minlength=len(self.stats))
        if len(hits) <= 1:
            return None
        label = 1 + hits[1:].argmax()
        if label in self.used or hits[label] < .86 * source.sum():
            return None
        x, y, w, h, area = self.stats[label]
        rows, cols = self.ids.shape
        if (min(x, y) <= 0 or x+w >= cols or y+h >= rows or
                not .37*area <= hits[label] < .86*area or area >= .08*self.width**2):
            return None
        tile = np.s_[y:y+h, x:x+w]
        hole = self.ids[tile] == label
        extra = hole & (alpha[tile] >= 128)
        if extra.sum() < .8*(area-hits[label]) or self.props[tile][extra].mean() < .80:
            return None

        # Fit the *moving* border, including hair on both sides. Mask
        # positions are stored in a small local tile, never a screen ROI.
        radius = max(2, round(.017*self.width))
        padded = np.pad(hole.astype(np.uint8), radius)
        offset = np.array([x-radius, y-radius])
        distance = cv2.distanceTransform(1-padded, cv2.DIST_L2, 5)
        near = {}
        for name, xy in neutral.items():
            if not name.startswith(("FrontHair", "BackHair", "HairLining", "SideRoot", "innerCrown")):
                continue
            u, v = np.rint(xy-offset).astype(int).T
            ids = np.flatnonzero((u>=0) & (u<distance.shape[1]) & (v>=0) & (v<distance.shape[0]))
            ids = ids[distance[v[ids], u[ids]] <= radius]
            if ids.size:
                near[name] = ids
        if sum(map(len, near.values())) < 8:
            return None
        rest = np.vstack([neutral[n][i] for n, i in near.items()])
        if np.any(np.ptp(rest, axis=0) < .55*np.array([w, h])):
            return None
        self.used.add(label)
        return dict(rest=rest, near=near, area=area, offset=offset, tolerance=radius,
                    distance=distance)


def match_covered(loop, holes, frame, occupancy):
    """Require one component to fit both the rest area and its registered contour."""
    current = np.vstack([frame[n][ids] for n, ids in loop["near"].items()])
    matrix, inliers = cv2.estimateAffinePartial2D(current, loop["rest"], method=cv2.LMEDS)
    if matrix is None or inliers is None or inliers.mean() < .6:
        return None
    det = np.linalg.det(matrix[:,:2])
    if not .75 <= det <= 1.33:
        return None
    distance = loop["distance"]
    for hole in holes:
        if not .82 <= hole["area_px2"] * det / loop["area"] <= 1.18:
            continue
        x, y, w, h = hole["box"]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(1-occupancy[y:y+h, x:x+w])
        candidates = np.flatnonzero((stats == [0, 0, w, h, hole["area_px2"]]).all(axis=1))
        candidates = candidates[candidates > 0]
        if candidates.size != 1:
            continue
        yy, xx = np.nonzero(labels == candidates[0])
        points = np.column_stack((xx+x, yy+y))
        u, v = np.rint(points @ matrix[:,:2].T + matrix[:,2] - loop["offset"]).astype(int).T
        valid = (u>=0) & (u<distance.shape[1]) & (v>=0) & (v<distance.shape[0])
        hits = distance[v[valid], u[valid]]
        if np.count_nonzero(hits <= loop["tolerance"]) >= .985*len(points):
            return hole
    return None


def crown_openings(path, neutral, width, top, size, jaw=None, hair=None, covered=None):
    """Track actual negative space, including loops outside the temples.

    A side loop must already be clear in the source and in the overlapping
    neutral render. Never exempt a hole opening within the face itself.
    """
    if not path.is_file():
        return []
    image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_UNCHANGED)
    if image is None or image.shape!=(*size,4):
        return []
    _,labels,stats,_=cv2.connectedComponentsWithStats((image[:,:,3]<128).astype("uint8"))
    loops=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if (x<=0 or y<=0 or x+w>=size[1] or y+h>=size[0] or
                not .0004*width**2<area<.08*width**2):
            continue
        if y+h>top:
            if jaw is None or hair is None or y>top+.60*width:
                continue
            box=np.s_[y:y+h,x:x+w]
            source=labels[box]==i
            if jaw[box][source].any() or (hair[box][source]==0).mean()<.42:
                continue
            # Demand flanking locks, not a transparent patch between the
            # neck and a falling lock or a cut through the outside edge.
            # Follow the actual run at each row. A diagonal curl can be
            # narrower than its bounding box on both sides.
            lines=hair[y:y+h]
            rows,cols=np.nonzero(source & (hair[box]==0))
            ends=size[1]-1-lines[:,::-1].argmax(axis=1)
            bounded=lines.any(axis=1)[rows]&(lines.argmax(axis=1)[rows]<x+cols)&(x+cols<ends[rows])
            if bounded.mean()<.72:
                continue
        center=np.array([x+.5*w,y+.5*h])
        # Use vertices next to the loop, including the tuft itself when it
        # moves separately. A gap elsewhere on the crown is still a defect.
        near={}
        for name,xy in neutral.items():
            if name.startswith(("FrontHair","BackHair")):
                ids=np.where(np.linalg.norm(xy-center,axis=1)<.86*max(w,h))[0]
                if len(ids):
                    near[name]=ids
        if near:
            footprint=None
            if y+h>top:
                margin=max(1,round(.10*max(w,h)))
                footprint=cv2.dilate(np.pad(source.astype("uint8"),margin),
                                     np.ones((2*margin+1,)*2,np.uint8))
            extension = None
            if covered is not None and footprint is not None:
                extension = covered.register(box, source, image[:,:,3], neutral)
            loops.append((center,area,near,footprint,extension))
    return loops


def match_openings(holes, loops, frame, neutral, occupancy=None):
    """A side curl can close down to a thin slit. Match its actual pixels
    to the projected source opening; do not forgive a crack next to the curl.
    """
    matches=[]
    for loop in loops:
        center,area,near=loop[:3]
        footprint=loop[3] if len(loop)>3 else None
        motion=np.concatenate([frame[n][ids]-neutral[n][ids] for n,ids in near.items()])
        current=center+np.median(motion,axis=0)
        for hole in holes:
            if hole in matches or hole["area_px2"]>=1.55*area:
                continue
            x,y,w,h=hole["box"]
            if np.linalg.norm(current-[x+.5*w,y+.5*h])>=.42*max(w,h):
                continue
            if footprint is not None and occupancy is not None:
                # Do not count a neighbouring hole in the same rectangle.
                yy,xx=np.nonzero(occupancy[y:y+h,x:x+w]==0)
                origin=current-np.array(footprint.shape[::-1])*.5
                u,v=np.rint(np.array([x+xx,y+yy])-origin[:,None]).astype(int)
                inside=(u>=0)&(u<footprint.shape[1])&(v>=0)&(v<footprint.shape[0])
                common=int(footprint[v[inside],u[inside]].sum())
                if len(xx)!=hole["area_px2"] or common<.94*len(xx):
                    continue
            elif hole["area_px2"]<=.46*area:
                continue
            matches.append(hole)
            break
        else:
            if len(loop)>4 and loop[4] and occupancy is not None:
                unmatched = [h for h in holes if h not in matches]
                if unmatched:
                    found = match_covered(loop[4], unmatched, frame, occupancy)
                    if found is not None:
                        matches.append(found)
    return matches


def scalp_skin(jaw, cover, xy, uv, width):
    """Measure exposed upper jaw islands, even at rest or touching the silhouette.

    Work in jaw UV coordinates for the height test so a rolled or tilted
    forehead stays a forehead. Measure area in the actual projected pose.
    """
    left, top, w, h = cv2.boundingRect(jaw)
    if not w or not h:
        return []
    crop = np.s_[top:top+h, left:left+w]
    visible = jaw[crop] & (1-cover[crop])
    # A parting usually connects to the face. Bridge narrow sampling breaks
    # for connectivity only, without adding those pixels to the measured area.
    radius = max(1, round(.007*width))
    joined = cv2.morphologyEx(visible, cv2.MORPH_CLOSE,
                              np.ones((2*radius+1,)*2, np.uint8)) & jaw[crop]
    count, labels = cv2.connectedComponents(joined)
    labels *= visible
    x, y = np.floor(xy).astype(int)
    x, y = x-left, y-top
    keep = (x>=0) & (x<w) & (y>=0) & (y<h)
    ids = labels[y[keep], x[keep]]
    u, v = uv[keep].T
    first, last = np.ones(count), np.zeros(count)
    np.minimum.at(first, ids, v)
    np.maximum.at(last, ids, v)
    areas = np.bincount(labels.ravel(), minlength=count)
    rows = []
    for index in range(1, count):
        if areas[index] < max(4, .0003*width**2) or first[index] > .36 or last[index] > .55:
            continue
        # Keep the temple test wider than the crown. A detached central
        # patch down near the fringe can be an intentionally high hairline.
        if first[index] > .18 and .20 < np.median(u[ids==index]) < .80:
            continue
        x0, y0, dx, dy = cv2.boundingRect((labels==index).astype(np.uint8))
        if min(dx, dy) > 1:
            rows.append(dict(box=[left+x0, top+y0, dx, dy], area_px2=int(areas[index])))
    return rows


def skin_summary(poses, neutral, width):
    """Scale the exposure threshold by the same neutral face width as the slit test."""
    def area(pose):
        return sum(row["area_px2"] for row in pose["scalp_skin"])
    areas = [area(p) for p in poses]
    peak = max(areas, default=0)
    scale = max(1, width**2)
    return dict(scalp_skin_neutral_px2=area(neutral), scalp_skin_peak_px2=peak,
                scalp_skin_peak_fraction=round(peak/scale, 6),
                scalp_skin_poses=sum(a>0 for a in areas),
                scalp_skin_large_poses=sum(a>=.004*scale for a in areas))


def eye_frame(frame):
    """Level the painted eye chord and measure distances in eye spacings."""
    centers=[]
    for name in ("whiteL","whiteR"):
        pts=frame[name]
        centers.append(.5*(pts.min(0)+pts.max(0)))
    left,right=sorted(centers,key=lambda p:p[0])
    u=right-left
    return .5*(left+right),np.array([u,[-u[1],u[0]]]).T/max(1e-8,u@u)


def profile_motion(project,samples):
    """Follow the same opaque chin and forehead texels on the actual MOC3."""
    def pose(x):
        return project(dict(ParamAngleX=x,ParamAngleY=0.,ParamMouthOpenY=0.,
                            ParamEyeLOpen=1.,ParamEyeROpen=1.))
    neutral=pose(0.)
    if not {"whiteL","whiteR","jaw"} <= neutral.keys():
        return None
    center,level=eye_frame(neutral)
    ids,weights=samples
    if not len(ids):
        return None
    skin=np.einsum("ij,ijk->ik",weights,neutral["jaw"][ids])
    x,y=((skin-center)@level).T
    # Average short, central bands so antialiasing or one marked pixel
    # cannot stand in for a complete chin. Skip incomplete silhouettes.
    brow=(x*x+(y+.43)**2)<.055**2
    tip=y>=y.max()-.023
    if (not brow.any() or not .5<y.max()<1.65 or
            abs(x[tip].mean())>.34 or np.ptp(x[tip])>.68):
        return None
    def positions(frame):
        center,level=eye_frame(frame)
        def offset(region):
            q=np.einsum("ij,ijk->ik",weights[region],frame["jaw"][ids[region]])
            return (q.mean(0)-center)@level[:,0]
        return np.array([offset(brow),offset(tip)])
    forehead,chin=positions(pose(30.))-positions(pose(-30.))
    return dict(forehead=round(float(forehead),5),chin=round(float(chin),5))


def cheek_probe(neutral, samples):
    """Bind the two painted cheek rims in eye space on the exported jaw.

    Measure a change in the sag of a chord, so an existing stylized outline,
    translation, scale, or head roll alone cannot trigger the warning.
    """
    if not {"whiteL","whiteR","jaw"} <= neutral.keys():
        return None
    center,rotation=eye_frame(neutral)
    ids,w=samples
    rest=np.einsum("ij,ijk->ik",w,neutral["jaw"][ids])
    if not len(rest):
        return None
    xx,yy=((rest-center)@rotation).T
    # Bind once to the same opaque texels, not to a different raster edge at
    # each yaw key. A narrow vertical band also works for small portrait crops.
    ys=np.linspace(-.20,.70,31)
    which=np.rint((yy-ys[0])/.03).astype(int)
    good=np.flatnonzero((which>=0)&(which<len(ys)))
    if len(np.unique(which[good]))<len(ys):
        return None
    order=good[np.lexsort((xx[good],which[good]))]
    cuts=np.searchsorted(which[order],np.arange(len(ys)+1))
    picks=order[np.stack([cuts[:-1],cuts[1:]-1])]
    ref=xx[picks]

    def bend(points):
        # Compare tangent directions on both sides of the same painted point.
        # Average three adjacent samples to damp one-texel steps in small art.
        p=(points[:,:-2]+2*points[:,1:-1]+points[:,2:])*.25
        chords=p[:,8:]-p[:,:-8]
        u,v=chords[:,:-8],chords[:,8:]
        return np.arctan2(u[...,0]*v[...,1]-u[...,1]*v[...,0],(u*v).sum(-1))

    rest_bend=bend(rest[picks])
    def measure(frame):
        origin,level=eye_frame(frame)
        pos=np.einsum("sij,sijk->sik",w[picks],frame["jaw"][ids[picks]])
        # Compare a half-eye-spacing neighbourhood, excluding the chin tip.
        delta=((pos-origin)@level)[:,:,0]-ref
        sag=.5*(delta[:,:-16]+delta[:,16:])-delta[:,8:-8]
        # Test the drop from the socket down to the cheek separately.
        # Large smooth deflections can clear the curvature test while leaving
        # the side of the eye projecting far outside the lower cheek.
        recess=(delta[:,7]-delta[:,17])*[-1.,1.]
        angle=bend(pos)-rest_bend
        change=np.abs(np.arctan2(np.sin(angle),np.cos(angle)))
        return dict(bend_deg=np.degrees(change.max(axis=1)).round(3).tolist(),
                    sag=np.max(abs(sag),axis=1).round(5).tolist(),
                    recess=recess.round(5).tolist(),
                    margin=(abs(ref[:,7])-.5).round(5).tolist())
    return measure


def pin_aspect(neutral, frame, names):
    ratios={}
    for n in names:
        if n not in neutral:
            continue
        base=neutral[n]-neutral[n].mean(axis=0)
        if np.linalg.matrix_rank(base)<2:
            continue
        current=frame[n]-frame[n].mean(axis=0)
        s=np.linalg.svd(np.linalg.lstsq(base,current,rcond=None)[0],compute_uv=False)
        ratios[n]=round(float(s[0]/max(1e-6,s[-1])),4)
    return ratios


def check(lib, manifest, temple_samples=None):
    model = Runtime(lib, manifest)
    names = {name.removeprefix("Mesh_"): i for i, name in enumerate(model.names)}
    front = [n for n in names if n.startswith(("FrontHair","CrownCurl"))]
    back = [n for n in names if n.startswith("BackHair")]
    rig_path = manifest.parent/"rig.json"
    metadata = read(rig_path) if rig_path.is_file() else {}
    groups = {l["name"]:l["group"][-1] for l in metadata.get("layers",[])}
    ornaments = [n for n in names if n.startswith(("headwear","AutoHead"))
                 and groups.get(n) not in ("Dress","Prop","Chest")]
    ears = [n for n in ("earR", "earL") if n in names]
    if not {"jaw", "FrontHairBase", "BackHairBase"}.issubset(names):
        raise ValueError("Expected auto_export jaw, FrontHairBase and BackHairBase meshes")
    temples=[n for n in names if n.startswith(("TempleCover","FringeLining"))]
    caps=[n for n in names if n.startswith("ScalpCap")]
    lining = [n for n in names if n.startswith(("HairLining","SideRoot","innerCrown"))]
    props = [n for n in names if n == "objects"]
    eyes = [n for n in ("whiteL","whiteR") if n in names]
    selected = front+back+ears+["jaw"]+ornaments+temples+caps+lining+props+eyes
    textures = [cv2.imdecode(np.fromfile(manifest.parent/p, np.uint8), cv2.IMREAD_UNCHANGED)[:, :, 3]
                for p in model.refs["Textures"]]
    density={l["name"]:l.get("density",1) for l in metadata.get("layers",[])}
    cache = {n: texels(model.uv[i],textures[model.texture_indices[i]],density.get(n,1))
             for n in selected for i in [names[n]]}
    w, h = map(int, model.w)
    def project(pose):
        model.pose(pose)
        return {n: model.xy[names[n]]*[model.ppu.value, -model.ppu.value]+list(model.origin) for n in selected}

    def pixels(frame, name):
        ids, weights = cache[name]
        return np.einsum("ij,ijk->ik", weights, frame[name][ids]).T

    def mask(frame, parts):
        canvas = np.zeros((h, w), np.uint8)
        for n in parts:
            x, y = np.floor(pixels(frame, n)).astype(np.int32)
            keep = (x>=0) & (y>=0) & (x<w) & (y<h)
            canvas[y[keep], x[keep]] = 1
        # Close one-pixel sampling holes on the near side of the turned head.
        return cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))

    def cap_mask(frame, jaw):
        visible = [n for n in caps if model.opacity[names[n]] > .5
                   and model.order[names[n]] > model.order[names["jaw"]]]
        return mask(frame, visible) & jaw if visible else 0

    neutral = project({})
    baseline = {n: mask(neutral, [n]) for n in selected if n not in eyes}
    cheeks = cheek_probe(neutral,cache["jaw"])
    compact = [n for n in ornaments if groups.get(n)=="Pins"]
    jaw = baseline["jaw"]
    left, top, width, height = cv2.boundingRect(jaw)
    cx = left+.5*width
    neutral_hair=np.maximum.reduce([baseline[n] for n in front+back+lining])
    covered = None
    decorations = [n for n in ornaments+props if model.opacity[names[n]] > .5]
    if decorations:
        support = [n for n in lining if model.opacity[names[n]] > .5]
        bare = jaw | mask(neutral, front+temples) | mask(neutral, ears+back+support)
        covered = CoveredLoop(bare, mask(neutral, decorations), width)
    loops=crown_openings(manifest.parent.parent/"portrait/src_img.png",neutral,width,top,(h,w),
                         jaw,neutral_hair,covered)
    del covered
    common = baseline["FrontHairBase"] & baseline["BackHairBase"]
    crown = None
    if common.any():
        y = np.nonzero(common)[0].min()+.035*width
        crown = shared_point(model, names, neutral, "FrontHairBase", "BackHairBase", common, (cx,y))
    attachments = {a["name"]:a for a in metadata.get("attachments", [])}
    pins = {}
    for name in ornaments:
        meta = attachments.get(name, {})
        lock = meta.get("support")
        inferred = lock not in front+back
        if inferred:
            lock = max(front, key=lambda n: np.count_nonzero(baseline[n] & baseline[name]))
        shared = baseline[lock] & baseline[name]
        if not shared.any():
            continue
        target = meta.get("anchor")
        if target:
            target=canvas_point(metadata,target).tolist()
        if not target:
            y, x = np.unravel_index(cv2.distanceTransform(shared, cv2.DIST_L2, 5).argmax(), shared.shape)
            target = (x+.5, y+.5)
        pin = shared_point(model, names, neutral, name, lock, shared, target)
        if pin:
            pin[0]["inferred_support"] = inferred
            pins[name] = pin
    anchors = {"crown": crown[0] if crown else None,
               "pins": {n:pins[n][0] if n in pins else None for n in ornaments}}
    labels = {"earR":"screen_left", "earL":"screen_right"}
    ear_refs = {labels[n]: contact(baseline[n], jaw) for n in ears}
    attached = [n for n in ears if ear_refs[labels[n]]["overlap_px2"] > 0]

    # Track the same skin texels, not a fixed screen rectangle. Only count
    # newly visible skin bounded on both sides by narrow gaps in the hair.
    cover = np.maximum.reduce([baseline[n] for n in front+ornaments+temples])
    cover |= cap_mask(neutral, jaw)
    # Normalize opaque jaw texel positions once, independent of atlas packing.
    indices, coefficients = cache["jaw"]
    jaw_uv = np.einsum("ij,ijk->ik", coefficients, model.uv[names["jaw"]][indices])
    jaw_uv = (jaw_uv-jaw_uv.min(0))/np.maximum(np.ptp(jaw_uv, axis=0), 1e-8)
    jaw_uv[:,1] = 1-jaw_uv[:,1]
    # Track *observed* hair that was incorrectly assigned to bare skin.
    # Bind to jaw triangles in the neutral pose and follow those same points
    # throughout the sweep, including rotations of the input illustration.
    if temple_samples is None:
        temple_samples=metadata.get("temple_samples",[])
    checks=[]
    for point in temple_samples:
        hit=binding(neutral["jaw"],model.idx[names["jaw"]],canvas_point(metadata,point))
        if hit is not None:
            checks.append(hit)
    if checks:
        ids,weights=map(np.asarray,zip(*checks))
    x, y = np.floor(pixels(neutral, "jaw")).astype(int)
    inside = (x>=0) & (x<w) & (y>=0) & (y<min(h,top+.55*height))
    eligible = np.zeros_like(inside)
    eligible[inside] = cv2.erode(cover, np.ones((5,5),np.uint8))[y[inside],x[inside]]
    slit_width = 2*round(width*.055)+1
    def opening(frame, jaw):
        bare = mask(frame, front+temples)
        hair = mask(frame, front+temples+ornaments) if ornaments else bare
        hair = hair | cap_mask(frame, jaw)
        exposed=None
        if checks:
            projected=np.einsum("ij,ijk->ik",weights,frame["jaw"][ids])
            sx,sy=np.floor(projected).astype(int).T
            valid=(sx>=0)&(sx<w)&(sy>=0)&(sy<h)
            exposed=int(((hair[sy[valid],sx[valid]]==0)&(jaw[sy[valid],sx[valid]]>0)).sum())
        filled = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, np.ones((1,slit_width),np.uint8))
        jaw_xy = pixels(frame,"jaw")
        x,y = np.floor(jaw_xy[:,eligible]).astype(int)
        keep = (x>=0) & (x<w) & (y>=0) & (y<h)
        skin = np.zeros_like(hair)
        skin[y[keep],x[keep]] = 1
        gaps = skin & filled & (1-hair)
        _, _, stats, _ = cv2.connectedComponentsWithStats(gaps)
        hits = [s for s in stats[1:] if s[3]>=.10*width and s[4]>=.0004*width**2 and s[3]**2>4*s[4]]
        def describe(s):
            return dict(box=s[:4].tolist(), area_px2=int(s[4]))
        # Exclude the outside, the face opening, and isolated raster pinholes.
        # Check enclosed scalp regions for skin and for missing back coverage.
        def holes(opaque, visible):
            _, ids, stats, _ = cv2.connectedComponentsWithStats(1-opaque)
            areas = np.bincount(ids[visible != 0], minlength=len(stats))
            return [dict(**describe(s), exposed_px2=int(areas[i]))
                    for i,s in enumerate(stats) if i and
                    0 < s[0] < w-s[2] and 0 < s[1] < h-s[3] and
                    s[1] < top+.55*height and s[4]<.08*width**2 and
                    s[3]>=.04*width and areas[i]>=.0004*width**2]
        # Gaps between the outermost flowing strands are normal. Require part
        # of the transparent region to approach the face or cross the crown.
        r = max(1, round(.06*width))
        scalp = cv2.dilate(jaw, np.ones((2*r+1,2*r+1),np.uint8))
        if crown:
            # Center the crown test over the projected upper face.
            ax, ay, aw, _ = cv2.boundingRect(jaw)
            scalp[max(0,ay-round(.35*width)):ay, ax+aw//5:ax+aw*4//5] = 1
        # Count the real underpaint that is visible through a hair opening.
        # Still test without headwear so a bow cannot conceal a genuine seam.
        support = [n for n in lining if model.opacity[names[n]] > .5]
        base = jaw | mask(frame, ears+back+support)
        occupancy=bare | base
        detected=holes(occupancy,scalp)
        known=match_openings(detected,loops,frame,neutral,occupancy)
        return dict(possible_slits=[describe(s) for s in hits],temple_exposed=exposed,
                    scalp_skin=scalp_skin(jaw, hair, jaw_xy, jaw_uv, width),
                    enclosed_skin=holes(hair, skin),
                    scalp_holes=detected,source_openings=known,
                    new_scalp_holes=[hole for hole in detected if hole not in known],
                    head_holes=holes(hair | base, scalp))

    links=(metadata.get("pose_spec") or {}).get("restored_links",[])
    def link_gaps(frame):
        gaps={}
        for link in links:
            a,b=link["names"]
            def layer(n):
                return mask(frame,[part for part in (n,n+"Rim") if part in ornaments])
            gaps[a+"+"+b]=contact(layer(a),layer(b))["gap_px"]
        return gaps

    def evaluate(values):
        frame = project(values)
        jaw = mask(frame, ["jaw"])
        return dict(yaw_deg=round(values.get("ParamAngleX",0), 3),
                    cheek=cheeks(frame) if cheeks else None,
                    pin_aspect=pin_aspect(neutral,frame,compact),
                    crown=crown[1](frame) if crown else None,
                    pins={n:p[1](frame) for n,p in pins.items()},
                    ears={labels[n]:contact(mask(frame,[n]), jaw) for n in attached},
                    headwear_links=link_gaps(frame),
                    **opening(frame, jaw))

    yaw = {str(a):evaluate({"ParamAngleX":a}) for a in range(-30,31,5)}
    tilt = {f"{x},{y}":evaluate({"ParamAngleX":x,"ParamAngleY":y})
            for x in (-30,0,30) for y in (-30,30)}
    preview = {t:evaluate(pose) for t,pose in trace_preview(model,manifest)}
    poses = [*yaw.values(), *tilt.values(), *preview.values()]
    summary = dict(crown_max_px=max((p["crown"]["distance_px"] for p in poses if p["crown"]),default=None),
                   pin_max_px=max((pin["distance_px"] for p in poses for pin in p["pins"].values()),default=None))
    summary.update(skin_summary(poses, yaw["0"], width))
    surface=metadata.get("face_surface") or {}
    if (surface.get("model")=="head_mesh_v3" and
            surface.get("mesh",{}).get("chin_offset_px") is not None):
        summary["profile_motion"]=profile_motion(project,cache["jaw"])
    keys = [*yaw.values(), *tilt.values()]
    rims = [p["cheek"] for p in keys if p["cheek"]]
    # A cheek can buckle between diagonal keys while the lower jaw RMS
    # stays small. Sweep intermediate X/Y poses without rerasterizing masks.
    if cheeks is not None:
        sweep=[]
        for x in range(-30,31,5):
            for y in range(-30,31,15):
                model.pose(dict(ParamAngleX=x,ParamAngleY=y))
                frame={n:model.xy[names[n]]*[model.ppu.value,-model.ppu.value]+list(model.origin)
                       for n in ("whiteL","whiteR","jaw")}
                sweep.append((max(cheeks(frame)["bend_deg"]),x,y))
        peak,x,y=max(sweep)
        summary.update(cheek_bend_deg=peak, cheek_bend_pose=[x,y], cheek_bend_poses=len(sweep))
        model.pose({})
    summary["cheek_sag_max"]=max((max(r["sag"]) for r in rims),default=None)
    summary["cheek_recess_max"]=max((max(r["recess"]) for r in rims),default=None)
    narrow=[v for r in rims for v,m in zip(r["recess"],r["margin"]) if 0<m<.36]
    summary["socket_recess_max"]=max(narrow,default=None)
    summary["pin_aspect_max"]=max((q for p in keys for q in p["pin_aspect"].values()),default=None)
    summary.update(temple_samples=len(checks),poses=len(poses),
                   temple_peak_exposed=max((p["temple_exposed"] for p in poses),default=0) if checks else None,
                   ear_gap_max_px=max((e["gap_px"] for p in poses for e in p["ears"].values()
                                       if e["gap_px"] is not None),default=None),
                   headwear_gap_max_px=max((gap for p in poses for gap in p["headwear_links"].values()
                                            if gap is not None),default=None),
                   slit_candidate_poses=sum(bool(p["possible_slits"]) for p in poses),
                   enclosed_skin_poses=sum(bool(p["enclosed_skin"]) for p in poses),
                   scalp_hole_poses=sum(bool(p["scalp_holes"]) for p in poses),
                   source_opening_poses=sum(bool(p["source_openings"]) for p in poses),
                   new_scalp_hole_poses=sum(bool(p["new_scalp_holes"]) for p in poses),
                   head_hole_poses=sum(bool(p["head_holes"]) for p in poses))
    return dict(size=[w,h], anchors=anchors, neutral_ears=ear_refs, summary=summary,
                head=head_response(model,manifest,names),
                nod=nod_response(model,manifest,metadata,names,neutral),
                yaw=yaw, tilt=tilt, preview=preview)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--lib",type=Path,default=ROOT/".venv/psm.dll")
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()
    report = check(args.lib, args.manifest)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["summary"]))
