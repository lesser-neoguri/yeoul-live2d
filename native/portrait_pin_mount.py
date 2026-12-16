"""Local counter-deformation for compact ornaments attached to moving hair."""

import cv2
import numpy as np


def mounts(pieces, size, unit, start):
    """Keep the lock as parent so its inertial and visibility keys survive."""
    canvas = np.asarray(size, float)
    result = {}
    for part in pieces:
        name = part["name"]
        if (not name.startswith(("AutoHead", "headwear")) or "anchor" not in part
                or not part.get("support", "").startswith("FrontHair") or part["parent"] <= 0):
            continue
        a = part["rgba"][:,:,3]
        _, _, w, h = cv2.boundingRect((a > 90).astype(np.uint8))
        if max(w,h) > 1.02*unit or min(w,h) < max(3, .042*unit):
            continue
        # Wisps and reflective streaks can be segmented as clips. Never
        # stiffen a thin streak just because it lies inside a square crop.
        y,x = np.nonzero(a > 110)
        if len(x) < max(.01*unit**2, .14*w*h):
            continue
        spread = np.linalg.eigvalsh(np.cov(np.stack((x,y))))
        if spread[0] < .036*spread[1]:
            continue
        anchor = np.array(part["anchor"], float)
        reach = np.maximum(abs(anchor-[part["x"],part["y"]]),
                           abs(anchor-[part["x"]+a.shape[1],part["y"]+a.shape[0]]))
        radius = reach+max(4., .105*unit)
        result[name] = dict(index=start+len(result), parent=part["parent"], anchor=anchor,
                            corner=(anchor-radius)/canvas, span=2*radius/canvas,
                            dims=(6,6))
    return result


def sample(nodes, xy):
    """Bilinear local sample, extrapolating from border cells like a warp."""
    h,w = np.subtract(nodes.shape[:2],1)
    q = xy*[w,h]
    i = np.clip(np.floor(q).astype(int), [0,0], [w-1,h-1])
    x,y = i.T
    a,b = (q-i).T[:,:,None]
    return ((1-b)*((1-a)*nodes[y,x]+a*nodes[y,x+1])
             + b*((1-a)*nodes[y+1,x]+a*nodes[y+1,x+1]))


def counterpose(xy, anchor, transform):
    """Invert the parent's anisotropy around one fixed attachment point.

    Retain the local direction and a small amount of foreshortening.
    Evaluate only when exporting. Live2D needs one extra 2-D warp per pin.
    """
    n = len(xy)
    def differential(at):
        vals = transform(np.vstack((at,at+[.25,0.],at+[0.,.25])))
        m = len(at)
        deriv = np.stack((vals[m:2*m]-vals[:m], vals[2*m:]-vals[:m]),axis=1)*4.
        return vals[:m], deriv
    origin, slope = differential(anchor[None,:])
    u,s,v = np.linalg.svd(slope[0])
    if s[1] < .18 or np.linalg.det(u@v) <= 0:
        return xy
    goal = origin+(xy-anchor)@(u@np.diag(np.clip(s,.925,1.035))@v)
    value = xy.copy()
    # A damped solve avoids extrapolating a pin through a fold at the
    # silhouette. Bound each displacement relative to its own radius.
    bound = np.linalg.norm(xy-anchor,axis=1,keepdims=True)*.78
    for _ in range(5):
        pred, grad = differential(value)
        delta = np.einsum("ij,ijk->ik",goal-pred,np.linalg.pinv(grad,rcond=.09))
        step = value+.86*delta-xy
        value = xy+step*np.minimum(1.,bound/np.maximum(1e-7,np.linalg.norm(step,axis=1,keepdims=True)))
    # Keep all cells positively oriented even near a very oblique edge.
    side = int(np.sqrt(n))
    for ratio in (1., .65, .35, 0.):
        candidate = xy+ratio*(value-xy)
        q = candidate.reshape(side,side,2)
        dx,dy = np.diff(q,axis=1),np.diff(q,axis=0)
        if all(np.min(a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0])>1e-5
               for a in (dx[1:],dx[:-1]) for b in (dy[:,1:],dy[:,:-1])):
            return candidate
    return xy


def poses(mount, size, transforms, parent, keys):
    """Use the same key lattices as the MOC3, including a lock's own arc."""
    canvas=np.asarray(size,float)
    xx,yy=np.meshgrid(*(np.linspace(z,z+d,n+1) for z,d,n in
                         zip(mount["corner"],mount["span"],mount["dims"])))
    xy=np.column_stack([xx.ravel(),yy.ravel()])*canvas
    for key,(yaw,pitch) in enumerate(keys):
        if not yaw and not pitch:
            yield xy/canvas
            continue
        def project(points):
            q = points/canvas
            i = mount["parent"]
            while i:
                if i in transforms:
                    q = sample(transforms[i][key],q)
                i = parent[i-1]
            return q*[size[0],-size[0]]
        yield counterpose(xy,mount["anchor"],project)/canvas
