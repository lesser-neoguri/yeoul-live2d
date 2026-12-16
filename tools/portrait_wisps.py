"""Measure thin exterior strokes at input resolution, before PSD downsampling.

Only evidence is passed to the rig. The actual front/back hair masks decide
which curves have a root and which lock owns each one.
"""
import hashlib
import json

import cv2
import numpy as np
from PIL import Image


def _tracks(valid, strength, scale):
    # Subpixel centroid of each narrow cross-section. Join each sample at
    # most once so two neighbours don't collapse into a single wide stroke.
    active = []
    limit = max(3, round(4*scale))
    for y, row in enumerate(valid):
        remaining = []
        for path in active:
            if y-path[-1][1] > 2:
                yield path
            else:
                remaining.append(path)
        active = remaining
        if not row.any():
            continue
        runs = np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2)
        for l, r in runs:
            if r-l > limit:
                continue
            weights = strength[y,l:r]
            x = l+float(weights @ np.arange(r-l)/weights.sum())
            best = None
            error = 1.85
            for path in active:
                gap = y-path[-1][1]
                if not gap:
                    continue
                dx = x-path[-1][0]
                if abs(dx) > 1.7*gap:
                    continue
                p = path[-min(4,len(path))]
                slope = (path[-1][0]-p[0])/max(1,path[-1][1]-p[1])
                diff = abs(dx-gap*slope)/gap + .16*(gap-1)
                if diff < error:
                    best, error = path, diff
            if best is None:
                best = []
                active.append(best)
            best.append((x,y,float(weights.sum())))
    yield from active


def trace(rgb, base, prior, flat):
    """Reject matte noise, isolated dots, broad regions and unanchored marks."""
    h, w = base.shape
    scale = float(np.clip(min(h,w)/760, .6, 3.))
    dist = cv2.distanceTransform((base < .52).astype(np.uint8), cv2.DIST_L2, 5)
    if flat is not None:
        matte, bg = flat
        delta = np.max(np.abs(rgb.astype(np.int16)-bg),axis=2)
        # Use the flat matte as a line detector, not as the final alpha.
        strength = np.clip((delta.astype(np.float32)-7)/80,0,1)
        valid = (matte>.045) & (delta>12) & (prior>.035)
    else:
        # For patterned backgrounds require IS-Net support and a narrow ridge.
        strength = prior
        valid = (prior>.48) & (base>.004)
    valid &= (base<.21) & (dist<28*scale)
    curves = []
    for horizontal in (False, True):
        view = lambda a: a.T if horizontal else a
        for track in _tracks(view(valid), view(strength), scale):
            if len(track) < max(9,round(11*scale)):
                continue
            pts = np.asarray(track,np.float32)
            dx, dy = np.ptp(pts[:,:2],axis=0)
            # Both scans are already in their own row coordinates here.
            if dx>=dy or len(track)<.72*dy:
                continue
            if horizontal:
                pts[:,:2] = pts[:,1::-1]
            x,y = np.rint(pts[:,:2]).astype(int).T
            ds = dist[y,x]
            near = min(4,len(ds)//3)
            if min(ds[:near].min(),ds[-near:].min()) > max(2.4,2.6*scale):
                continue
            if (ds>max(2.3,2.1*scale)).sum()<max(6,len(ds)*.28):
                continue
            if ds[:near].mean()>ds[-near:].mean():
                pts=pts[::-1].copy()
            # Smooth along the measured path. Never blur across neighbouring locks.
            path = cv2.GaussianBlur(pts[:,None,:],(1,0),0,sigmaY=max(1.7,2.2*scale),
                                    borderType=cv2.BORDER_REPLICATE)[:,0,:]
            if flat is None:
                color = np.median(rgb[y,x],axis=0)
            else:
                # Undo background contamination using each stroke's own chroma.
                ink = rgb[y,x].astype(np.float32)-bg
                direction = np.median(ink/np.maximum(1,delta[y,x,None]),axis=0)
                color = bg+direction*max(80,np.percentile(delta[y,x],85))
            curves.append(dict(points=path.round(3).tolist(), color=np.rint(color.clip(0,255)).astype(int).tolist()))
    return curves


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(source, run, repair, *, conditioned_copy=False):
    """Translate original coordinates through a verified outpaint, once."""
    evidence = source.with_suffix(".wisps.json")
    if not evidence.is_file():
        return
    data = json.loads(evidence.read_text(encoding="utf8"))
    if data.get("sha256") != digest(source) or not data.get("curves"):
        return
    target = run/"portrait.png"
    with Image.open(target) as plate:
        width,height = plate.size
    # A separation retry receives an already padded plate, not the raw upload.
    if "offset" in data and (conditioned_copy or digest(target)==data["sha256"]):
        # The caller only sets this when it copied source and changed alpha-zero RGB.
        data["sha256"]=digest(target)
        (run/"portrait.wisps.json").write_text(json.dumps(data),encoding="utf8")
        return
    x,y,w,h = ((repair or {}).get("extension") or {}).get("original_box",[0,0,width,height])
    if [w,h]!=data["size"] or min(x,y)<0 or x+w>width or y+h>height:
        return
    data.update(offset=[x,y],sha256=digest(target))
    (run/"portrait.wisps.json").write_text(json.dumps(data),encoding="utf8")


def _owner(points, locks, reach):
    """Pick one mesh for the entire stroke. Splitting at seams causes flicker."""
    best, result = np.inf, None
    for lock in locks:
        x,y = lock["x"],lock["y"]
        alpha = lock["rgba"][:,:,3]
        h,w = alpha.shape
        ends = points[[0,-1],:2]-[x,y]
        if (np.linalg.norm(ends-np.clip(ends,0,[w-1,h-1]),axis=1)>reach).all():
            continue
        yy,xx = np.nonzero(alpha>135)
        if not len(xx):
            continue
        core = np.stack([xx+x,yy+y],axis=1)
        # Check both tips and several interior locations, in head space.
        sample = points[np.linspace(0,len(points)-1,9).astype(int),:2]
        dist = ((sample[:,None,:]-core)**2).sum(2)
        nearest = dist.argmin(1)
        radii = np.sqrt(dist[np.arange(len(sample)),nearest])
        end = 0 if radii[0]<=radii[-1] else -1
        if radii[end]>reach or np.median(radii)>3*reach:
            continue
        score = radii[end]+.39*radii.mean()
        if score<best:
            best=score
            ordered = points if end==0 else points[::-1]
            other = -1 if end==0 else 0
            tip = core[nearest[other]] if radii[other]<=reach else None
            result = lock,ordered.copy(),core[nearest[end]],tip
    return result


def _paint(lock, path, anchor, tip, ratio, color, size):
    # Pull the beginning into opaque hair, keeping the measured curvature
    # elsewhere. A smooth taper avoids square caps and strands floating free.
    s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))]
    for end,root,distance in ((0,anchor,s),(-1,tip,s[-1]-s)):
        if root is None:
            path[:,2] *= np.minimum(1.,distance/max(1.,s[-1]*.15))
            continue
        delta = root-path[end,:2]
        length = min(.46*s[-1],max(3.,5*np.linalg.norm(delta)))
        falloff = np.maximum(0.,1-distance/max(.01,length))**2
        path[:,:2] += falloff[:,None]*delta
    xy = path[:,:2]
    pixels = lock["rgba"]
    h,w = pixels.shape[:2]
    origin = np.array([lock["x"],lock["y"]])
    # Pad only this piece. The enlarged coverage is also used when pruning
    # transparent triangles, so that thin ink gets the parent's deformation.
    lo = np.maximum(0,np.floor(xy.min(0)-1)).astype(int)
    hi = np.minimum(size,np.ceil(xy.max(0)+2)).astype(int)
    left,top = np.maximum(0,origin-lo).tolist()
    right,bottom = np.maximum(0,hi-origin-[w,h]).tolist()
    lock["x"]-=left
    lock["y"]-=top
    xy -= [lock["x"],lock["y"]]
    for key,k in [("rgba",1),("texels",lock.get("density",1))]:
        if key not in lock:
            continue
        sheet = lock[key]
        if any((top,left,bottom,right)):
            sheet = cv2.copyMakeBorder(sheet,top*k,bottom*k,left*k,right*k,cv2.BORDER_CONSTANT)
            lock[key] = sheet
        # A continuous antialiased line in atlas texels, with opacity taken
        # from integrated local contrast, not a thresholded binary outline.
        radius = max(.55,.5*k*ratio)
        coords = (xy+.5)*k-.5
        v = np.maximum(0,np.floor(coords.min(0)-radius-2)).astype(int)
        u = np.minimum(sheet.shape[1::-1],np.ceil(coords.max(0)+radius+2)).astype(int)
        patch = sheet[v[1]:u[1],v[0]:u[0]]
        coverage = np.zeros(patch.shape[:2],np.float32)
        coords -= v
        for i,(a,b) in enumerate(zip(coords,coords[1:])):
            x0,y0 = np.maximum(0,np.floor(np.minimum(a,b)-radius-1)).astype(int)
            x1,y1 = np.ceil(np.maximum(a,b)+radius+2).astype(int)
            window = coverage[y0:y1,x0:x1]
            y,x = np.ogrid[y0:y0+window.shape[0],x0:x0+window.shape[1]]
            dx,dy = b-a
            t = np.clip(((x-a[0])*dx+(y-a[1])*dy)/max(.0001,dx*dx+dy*dy),0,1)
            d = np.hypot(x-a[0]-dx*t,y-a[1]-dy*t)
            opacity = path[i,2]*(1-t)+path[i+1,2]*t
            width = radius*np.clip(opacity,.72,1.6)
            amount = np.minimum(.94,opacity*(k*ratio)/(2*width))
            np.maximum(window,amount*np.clip(width+.53-d,0,1),out=window)
        # Composite underneath the original ink. Preserve all interior RGB.
        used = coverage>.001
        ink = patch[used].astype(np.float32)
        old = ink[:,3]/255.
        add = coverage[used]*(1-old)
        ink[:,:3] += (np.asarray(color)-ink[:,:3])*(add/(old+add))[:,None]
        ink[:,3] = 255*(old+add)
        patch[used] = np.rint(ink).astype(np.uint8)


def bind(source, p, pieces):
    """Register the original plate to the padded PSD and undo the fitted roll."""
    evidence = source.with_suffix(".wisps.json")
    plate = source.with_suffix(".png")
    if not evidence.is_file() or not plate.is_file() or p.w!=p.h:
        return None
    data = json.loads(evidence.read_text(encoding="utf8"))
    if data["sha256"] != digest(plate):
        return None
    with Image.open(plate) as image:
        w,h = image.size
    side = max(w,h)
    ratio = p.w/side
    offset = np.array([(side-w)//2,(side-h)//2])+data.get("offset",[0,0])
    transform = cv2.invertAffineTransform(p.to_canvas) if p.registration is not None else np.eye(2,3)
    locks = [piece for piece in pieces if piece["name"].startswith(("FrontHair","BackHair"))]
    matches = []
    for curve in data["curves"]:
        path = np.asarray(curve["points"],np.float32)
        canvas = (path[:,:2]+offset+.5)*ratio-.5
        path[:,:2] = canvas @ transform[:,:2].T + transform[:,2]
        if (path[:,:2]<0).any() or (path[:,:2]>=p.w).any():
            continue
        match = _owner(path,locks,max(1.85,.071*p.unit))
        if match is not None:
            matches.append((*match,curve["color"]))
    # Resolve all roots before painting so a second line cannot attach to
    # the preceding stroke instead of the underlying animated hair.
    owners = []
    for lock,ordered,anchor,tip,color in matches:
        _paint(lock,ordered,anchor,tip,ratio,color,(p.w,p.h))
        owners.append(lock["name"])
    return dict(candidates=len(data["curves"]), restored=len(owners), owners=owners)
