"""Attach the upper cut of a separated neck behind the jaw.

The head is fitted in level eye coordinates while the collar and the spine
are in canvas coordinates. Only the part of the neck that meets the jaw
uses this additional deformation. It precedes the shared body motion.
"""
import cv2
import numpy as np


def fit(p, neck):
    frame = p.body_frame
    d = frame.unit
    x0, y0 = neck["x"], neck["y"]
    ys, xs = np.nonzero(neck["rgba"][:,:,3]>132)
    if not len(xs):
        return None
    top = y0 + int(ys.min())
    limit = ys.min() + max(2., .125*d)
    upper = xs[ys<=limit]
    if len(upper)<4:
        return None
    left,right = np.quantile(upper,[.02,.98])+x0
    width = right-left+1
    cx = .5*(left+right)
    chin = float(frame.chin)
    if not (.17*d<width<1.55*d and .17*d<chin-top<1.48*d and
            abs(cx-frame.cx)<.95*d and y0+ys.max()>chin-.06*d):
        return None
    upper_limit = top+min(.12*d,.22*(chin-top))
    end = min(chin+.10*d,y0+ys.max())
    if end<=upper_limit+2:
        return None
    return dict(top=float(top),x=float(cx),width=float(width),seat=float(upper_limit),
                end=float(end))


def face_points(p,xy,turn,pitch,roll):
    """Map the same pixels through the jaw hinge, face surface and head pivot."""
    def transform(matrix,vertices):
        return vertices@matrix[:,:2].T+matrix[:,2]
    upright = transform(p.registration,xy) if p.registration is not None else xy
    jaw,_ = p.jaw(upright,dict(ParamAngleX=turn,ParamMouthOpenY=0.))
    delta = p.project("FaceContour",*jaw.T,turn/30.,pitch/30.)*[p.w,-p.w]
    theta = np.deg2rad(.51*roll)
    c,s = np.cos(theta),np.sin(theta)
    return delta@np.array([[c,s],[-s,c]])+[p.body_frame.px,p.body_frame.py]


def jaw_outline(p, jaw):
    runs,_ = cv2.findContours((jaw["rgba"][:,:,3]>128).astype(np.uint8),
                              cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not runs:
        return None
    path = max(runs,key=cv2.contourArea)[:,0].astype(float)
    path += [jaw["x"]+.5,jaw["y"]+.5]
    if p.registration is not None:
        path = path@p.to_canvas[:,:2].T+p.to_canvas[:,2]
    return path


def under_jaw(loop, samples):
    """Signed distance to the real lower contour in canvas space."""
    origin = np.floor(loop.min(0))-3.
    w,h = np.ceil(loop.max(0)-origin+4.).astype(int)
    support = np.zeros((h,w),np.uint8)
    cv2.fillPoly(support,[np.rint(loop-origin).astype(np.int32)],1)
    field = (cv2.distanceTransform(support,cv2.DIST_L2,5)-
             cv2.distanceTransform(1-support,cv2.DIST_L2,5))
    off = samples-origin
    xy = np.clip(off,0.,[w-1,h-1])
    distance = cv2.remap(field,xy.astype(np.float32),None,cv2.INTER_LINEAR)
    return distance-np.linalg.norm(xy-off,axis=2)


def anchors(neck,info,loop):
    # Test the actual top cut, including asymmetric, rotated attachments.
    mask = neck["rgba"][:,:,3]>132
    x = np.flatnonzero(mask.any(axis=0))
    y = np.argmax(mask[:,x],axis=0)
    xy = np.column_stack((x+neck["x"]+.5,y+neck["y"]+.5))
    xy = xy[xy[:,1]<=info["seat"]+1.]
    if len(xy)<3:
        return None
    inside = under_jaw(loop,xy[None])[0]
    keep = inside>=max(1.5,.033*info["width"])
    if keep.sum()<max(3,.32*len(xy)):
        return None
    return xy[keep]+[0.,1.15]


def offset(loop, cap, span, pressure):
    # Keep the throat upright. Prefer drawing its hidden end further behind
    # the cheek to pulling the entire side of the neck with the chin.
    target = np.clip(pressure*.18,-.145*span,.145*span)
    sx,up = np.meshgrid(np.linspace(-.58,.58,31),np.linspace(0.,.84,20))
    trials = span*np.column_stack((sx.ravel(),-up.ravel()))
    trials[:,0] = np.clip(trials[:,0]+target,-.56*span,.56*span)
    trial = cap[None]+trials[:,None]
    margins = under_jaw(loop,trial)
    error = np.maximum(max(2.25,span*.080)-margins,0.)
    loss = np.max(error,axis=1)**2+np.mean(error**2,axis=1)
    dx,dy = trials.T
    energy = loss+.022*(dx-target)**2+.006*dy**2
    return trials[energy.argmin()]


def attach(p,pieces):
    neck = next((q for q in pieces if q["name"]=="neck"),None)
    jaw = next((q for q in pieces if q["name"]=="jaw"),None)
    if not neck or not jaw or neck.get("params") or not neck.get("body_grid"):
        return None
    info = fit(p,neck)
    if info is None:
        return None
    loop = jaw_outline(p,jaw)
    if loop is None:
        return None
    cap = anchors(neck,info,loop)
    if cap is None:
        return None
    seat,end = info["seat"],info["end"]
    span = end-seat
    axes = ["ParamAngleX","ParamAngleY","ParamAngleZ"]
    original = neck["deform"]
    info.update(samples=len(cap))

    def solve(xy,v):
        vertices,alpha = original(xy,v)
        pose = tuple(v[k] for k in axes)
        if not any(pose):
            return vertices,alpha
        deformed = face_points(p,loop,*pose)
        flow = face_points(p,cap,*pose)-cap
        shift = offset(deformed,cap,span,float(np.median(flow[:,0])))
        t = np.clip((end-vertices[:,1])/span,0.,1.)
        weight = t*t*(3.-2.*t)
        return vertices+weight[:,None]*shift,alpha

    neck.update(params=axes,cell=min(neck["cell"],max(3,round(span*.14))),deform=solve)
    return info
