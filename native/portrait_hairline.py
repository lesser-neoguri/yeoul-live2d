"""Fit the hidden hair backing to the opening swept out by a moving fringe.

The neutral scalp underpaint belongs to the face plane. On yaw its lower
edge can emerge on the forehead. Track openings on the compiled head and
transfer only the face-connected opening back to the two backing textures.
"""

from pathlib import Path

import cv2
import numpy as np


def exposed_skin(exposed):
    """Separate the main face from gaps between locks in upright jaw coordinates."""
    h,w = exposed.shape
    core = cv2.erode(exposed.astype(np.uint8), np.ones((3,3),np.uint8))
    count, labels = cv2.connectedComponents(core)
    seeds = labels[round(.54*h):, round(.17*w):round(.83*w)]
    connected = np.zeros(count, np.uint8)
    connected[seeds.ravel()] = 1
    connected[0] = 0
    clear = connected[labels]
    return clear, core-clear


def swept_opening(openings, support, temples=()):
    """Protect the outer silhouette, observed temple ink and detached openings."""
    h,w = support.shape
    free = np.zeros_like(support, np.uint8)
    guard = np.zeros_like(free)
    for clear, reserve in openings:
        free |= clear
        guard |= reserve
    for x,y in temples:
        if 0 <= x < w and 0 <= y < h:
            guard[int(y),int(x)] = 1

    def ramp(t):
        v = np.clip(t, 0., 1.)
        return v*v*(3.-2.*v)

    # Only follow a connected, actually visible part of the backing.
    # Limiting expansion to this neighbourhood keeps hidden roots intact.
    seen = free & support
    if seen.sum() < max(3, .00024*h*w):
        return np.zeros((h,w),np.float32)
    distance = cv2.distanceTransform(1-seen,cv2.DIST_L2,5)
    reserve = cv2.distanceTransform(1-guard,cv2.DIST_L2,5)
    y,x = np.ogrid[:h,:w]
    removal = 1.-ramp((distance-.037*w)/max(1.,.047*w))
    removal *= ramp((reserve-1.)/max(1.,.038*w))
    removal *= ramp((y/h-.065)/.076)*ramp((.49-abs(x/w-.5))/.108)
    return removal


def sampler(model, i, piece, size):
    """Bind plate samples on the same triangular lattice used by the MOC3."""
    from validate_hair import texels
    pixels = piece.get("texels",piece["rgba"])
    d = piece.get("density",1)
    gutter = 2*d
    alpha = np.pad(pixels[:,:,3],gutter)
    local = model.uv[i].astype(float)*[size,-size]+[gutter-piece["u"],size+gutter-piece["v"]]
    uv = local/[alpha.shape[1],-alpha.shape[0]]+[0.,1.]
    ids, weights = texels(uv,alpha,d)
    def interpolate(vertices):
        return np.einsum("ij,ijk->ik",weights,vertices[ids])
    def project():
        return interpolate(model.xy[i])*[model.ppu.value,-model.ppu.value]+model.origin[:]
    return (interpolate(local)-gutter)/d, project


def apply_clearance(cap, jaw, clearance):
    """Apply the same subpixel boundary to base artwork, HD plate and texture page."""
    x,y = cap["x"]-jaw["x"],cap["y"]-jaw["y"]
    old = cap["rgba"]
    for key in ("rgba","texels"):
        if key not in cap:
            continue
        rows,cols = cap[key].shape[:2]
        sx,sy = old.shape[1]/cols,old.shape[0]/rows
        transform = np.array([[sx,0.,x+.5*sx-.5],[0.,sy,y+.5*sy-.5]],float)
        crop = cv2.warpAffine(clearance,transform,(cols,rows),
                              flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        cap[key] = cap[key].copy()
        a = cap[key][:,:,3]
        a[:] = np.rint(a*(1.-crop))


def fit(lib, manifest, pieces, size):
    """Measure the final overlapping plates before committing the texture pages."""
    plates = {p["name"]:p for p in pieces}
    cap, jaw = plates.get("ScalpCap"), plates.get("jaw")
    if not cap or not jaw or not Path(lib).is_file():
        return None
    from validate import Runtime
    model = Runtime(lib,manifest)
    ids = {n.removeprefix("Mesh_"):i for i,n in enumerate(model.names)}
    front = {i:sampler(model,i,plates[n],size)[1] for n,i in ids.items()
             if n.startswith(("FrontHair","CrownCurl","TempleCover","FringeLining"))}
    if not front or "jaw" not in ids:
        return None
    local, face = sampler(model,ids["jaw"],jaw,size)
    if not len(local):
        return None
    h,w = jaw["rgba"].shape[:2]
    u,v = np.floor(local).astype(np.int32).T
    valid = (u>=0)&(v>=0)&(u<w)&(v<h)
    if not valid.any():
        return None
    support = np.zeros((h,w),np.uint8)
    x,y = cap["x"]-jaw["x"],cap["y"]-jaw["y"]
    ch,cw = cap["rgba"].shape[:2]
    l,t,r,b = max(0,x),max(0,y),min(w,x+cw),min(h,y+ch)
    if r<=l or b<=t:
        return None
    support[t:b,l:r] = cap["rgba"][t-y:b-y,l-x:r-x,3]>127

    def sample(yaw,pitch):
        model.pose({"ParamAngleX":yaw, "ParamAngleY":pitch})
        points = np.floor(face()[valid]).astype(np.int32)
        origin = points.min(axis=0)-3
        width,height = points.max(axis=0)-origin+4
        cover = np.zeros((height,width),np.uint8)
        for i,project in front.items():
            if model.opacity[i]<.4:
                continue
            xx,yy = (np.floor(project()).astype(np.int32)-origin).T
            keep = (xx>=0)&(yy>=0)&(xx<width)&(yy<height)
            cover[yy[keep],xx[keep]] = 1
        cover = cv2.morphologyEx(cover,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        xx,yy = (points-origin).T
        visible = np.zeros((h,w),np.uint8)
        visible[v[valid],u[valid]] = 1-cover[yy,xx]
        return exposed_skin(visible)

    angles = (-30.,-15.,0.,15.,30.)
    openings = [sample(a,b) for a in angles for b in angles]
    temples = [(a-jaw["x"],b-jaw["y"]) for p in pieces
               if p["name"].startswith("TempleCover") for a,b in p.get("samples",())]
    clearance = swept_opening(openings,support,temples)
    if clearance.any():
        apply_clearance(cap,jaw,clearance)
    def peak(mask):
        return max(int(np.sum(mask & clear)) for clear,_ in openings)
    before = peak(support)
    after = peak(support & (clearance < .5))
    return dict(poses=len(openings), before_px=before, after_px=after,
                trimmed_pixels=int(np.sum(support & (clearance>=.5))))
