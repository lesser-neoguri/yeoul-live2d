"""Register the plain fitted body to the split portrait, independently of its clothes."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
from PIL import Image


def registration(reference, measured):
    """Robust similarity from the same person before/after PSD preparation.

    The automatic crop, padding and underpainting may alter the canvas. A
    long or loose garment makes a silhouette-based scale especially unsafe.
    """
    a,b=np.asarray(reference,float),np.asarray(measured,float)
    if (a.ndim!=2 or b.ndim!=2 or min(len(a),len(b))<17 or
            min(a.shape[1],b.shape[1])<3 or not np.isfinite(a[:17]).all() or
            not np.isfinite(b[:17]).all()):
        raise ValueError("Invalid body landmarks")
    indices=np.array([0,1,2,5,6,7,8,9,10,11,12,13,14,15,16])
    weight=np.minimum(a[indices,2],b[indices,2])
    source,target=a[indices,:2],b[indices,:2]
    keep=weight>=.25
    height=np.linalg.norm(b[15:17,:2].mean(0)-b[1:3,:2].mean(0))
    if (keep.sum()<6 or height<36 or np.ptp(target[keep,1])<.52*height):
        raise ValueError("Too few stable joints for the fitted body")
    # Weighted least squares with bounded outliers. Use one global rotation
    # and scale, never stretch the skeleton to the width of a dress.
    x,y=source.T
    ones,zero=np.ones(len(x)),np.zeros(len(x))
    system=np.stack((np.stack((x,-y,ones,zero),1),np.stack((y,x,zero,ones),1)),1)
    confidence=weight*keep
    for _ in range(4):
        w=np.sqrt(confidence)[:,None]
        solution=np.linalg.lstsq((system*w[:,:,None]).reshape(-1,4),(target*w).ravel(),rcond=None)[0]
        error=np.linalg.norm(system@solution-target,axis=1)/height
        confidence=weight*keep/np.maximum(1.,error/.012)**2
    u,v,tx,ty=solution
    rms=float(np.sqrt(np.average(error**2,weights=confidence)))
    if np.hypot(u,v)<.04 or abs(v)>u*.20 or rms>.035 or (keep&(error<.04)).sum()<6:
        raise ValueError("The prepared skeleton no longer matches the fitted body")
    return np.array([[u,-v,tx],[v,u,ty]]),rms


def project(landmarks,transform):
    return np.asarray(landmarks)[:,:2]@transform[:,:2].T+transform[:,2]


def standing_scale(stance,points,body,measured):
    """Use both independently observed leg chains when the eyes are small.

    The ankle anchor in Stance may be derived from a boot cuff. Accept it
    only near the projected ankle, with agreement on both sides of the body.
    """
    if not stance.planted or stance.cropped or body is None or measured is None:
        return None
    indices=[5,6,11,12,13,14,15,16]
    base,fit=np.asarray(body,float),np.asarray(measured,float)
    if any(t.ndim!=2 or t.shape[0]<17 or t.shape[1]<3 or
           not np.isfinite(t[indices,:3]).all() or (t[indices,2]<.28).any() for t in (base,fit)):
        return None
    shoulders,hips,knees,feet=points[indices].reshape(4,2,2)
    height=feet[:,1].mean()-stance.neck
    if (height<36 or abs(feet[:,1].mean()-stance.ankle)>.125*height or
            abs(hips[:,1].mean()-stance.hip)>.10*height or
            np.max(np.linalg.norm(points[indices]-fit[indices,:2],axis=1))>.065*height):
        return None
    limbs=np.diff(np.stack((shoulders,hips,knees,feet)),axis=0)/height
    if ((limbs[:,:,1]<.12).any() or (limbs[:,:,1]>.53).any() or
            (np.abs(limbs[:,:,0])>.86*limbs[:,:,1]).any()):
        return None
    return height


def anchors(stance,points,body=None,measured=None):
    """Use the uncluttered fit for the pelvis even if a bell skirt hides it."""
    sx,sy=points[5:7].mean(0)
    x,y=points[11:13].mean(0)
    kx,ky=points[13:15].mean(0)
    width=np.linalg.norm(points[5]-points[6])
    d=stance.unit
    height=standing_scale(stance,points,body,measured)
    if height is None:
        plausible=(1.5*d<y-stance.neck<8*d and 1.2*d<width<6.5*d)
        ref=d
    else:
        plausible=(.22*height<y-stance.neck<.55*height and .10*height<width<.40*height)
        ref=height/16
    if (not plausible or abs(sx-stance.rib_center)>1.5*ref or
            abs(sy-stance.neck)>1.9*ref or abs(stance.center-x)>1.6*ref or
            (stance.hem and y>stance.hem-.32*ref)):
        raise ValueError("Inconsistent fitted torso")
    updates=dict(hip=float(y),center=float(x),rib_center=float(sx),
                 shoulder_span=float(width),waist=float(np.clip(stance.waist,
                    stance.neck+.45*(y-stance.neck),y-.18*d)))
    if stance.planted and y+.80*d<ky<stance.ankle-.80*d:
        updates.update(knee_y=float(ky),knee_center=float(kx))
    return replace(stance,**updates)


def torso(base,images,points,transform,unit):
    """Retain the body on the core grid. Only the concealed part of the
    fitted training suit belongs here. Hands and hair have their own rigs.
    """
    h,w=images["topwear"].shape[:2]
    region=cv2.warpAffine(base,transform,(w,h),flags=cv2.INTER_LINEAR)
    sx,sy=points[5:7].mean(0)
    hx,hy=points[11:13].mean(0)
    y,x=np.ogrid[:h,:w]
    u=(y-sy)/max(1.,hy-sy)
    center=sx+(hx-sx)*u
    shoulder=np.linalg.norm(points[6]-points[5])
    pelvis=np.linalg.norm(points[12]-points[11])
    radius=np.interp(u,[.0,.35,.62,1.],[.41*shoulder,.45*shoulder,.55*pelvis,.59*pelvis])
    inside=(abs(x-center)<radius)&(u>.05)&(u<1.08)
    garment=images["topwear"][:,:,3].copy()
    for layer in ("bottomwear","neckwear","bottomwearBack"):
        if layer in images:
            garment=np.maximum(garment,images[layer][:,:,3])
    inset=cv2.distanceTransform((garment>235).astype("uint8"),cv2.DIST_L2,5)
    # Fall off inside the *opaque* overlap. The stitched hem and every
    # moving outer edge stay on the garment, never on the static core.
    inside &= (inset>.18*unit)&(region[:,:,3]>215)
    if np.count_nonzero(inside)<.40*unit*unit:
        raise ValueError("No concealed overlap for the body")
    edge=cv2.distanceTransform(inside.astype("uint8"),cv2.DIST_L2,5)
    region[:,:,3]=np.rint(255*np.clip(edge/max(1.,unit*.065),0,1)).astype("uint8")
    region[~inside,:3]=0
    return region


def attach(folder,p,images):
    folder=Path(folder)
    if not (folder/"design.json").is_file():
        return None,None
    data=json.loads((folder/"design.json").read_text(encoding="utf8"))
    base=folder/"body-base.png"
    if (not data.get("accepted") or data["body"]["sha256"]!=hashlib.sha256(base.read_bytes()).hexdigest()
            or data["outfit_sha256"]!=hashlib.sha256((folder/"outfit.png").read_bytes()).hexdigest()):
        raise ValueError("Fitted materials have changed")
    info=dict(height_cm=data["design"]["height"],build=data["design"]["build"],
              body_sha256=data["body"]["sha256"],bound=False)
    if not p.structure or "topwear" not in images:
        info["reason"]="Missing registered landmarks or garment"
        return None,info
    try:
        matrix,error=registration(data["landmarks"],p.structure.k)
        points=project(data["body"]["landmarks"],matrix)
        stance=anchors(p.body_frame.stance,points,data["body"]["landmarks"],p.structure.k)
        with Image.open(base) as im:
            core=torso(np.array(im.convert("RGBA")),images,points,matrix,stance.unit)
    except ValueError as exc:
        info["reason"]=str(exc)
        return None,info
    p.body_frame.stance=stance
    info.update(bound=True,matrix=matrix.round(6).tolist(),rms=round(error,6),
                core_px=int(np.count_nonzero(core[:,:,3])),
                landmarks=points.round(3).tolist())
    return core,info
