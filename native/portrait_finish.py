"""Antialias exterior ink at atlas resolution, keeping paint and seam ownership."""
import cv2
import numpy as np

from portrait_fringe import fair_curve


def _category(p,plates):
    name=p["name"]
    if p.get("hidden") or p.get("mask") or "casts_from" in p or "Shadow" in name:
        return None
    if name.startswith(tuple(plates)):
        return "restored hair"
    if name.startswith(("headwear","earwear","eyewear","objects","wing","tail","earL","earR")):
        return "trim"
    if p.get("group",("",))[0]=="Accessory":
        return "trim"
    if name.startswith(("handwear","ClothSleeve","footwear","bottomwear","legwear","topwear",
                        "neckwear","CoatUnder","ContactHand")):
        return "fabric"
    return None


def _bounds(p,shape):
    height,width=shape
    x,y=p["x"],p["y"]
    h,w=p["rgba"].shape[:2]
    x0,y0=max(0,x),max(0,y)
    x1,y1=min(width,x+w),min(height,y+h)
    if x1>x0 and y1>y0:
        return np.s_[y0:y1,x0:x1],np.s_[y0-y:y1-y,x0-x:x1-x]


def _rim(p,support,d,strength,kind):
    """Do not stamp bilateral outlines along internal cuts, braids or cuffs.

    The union is only a visibility test, never an image used for SR. Each
    piece retains its own subpixel coverage, original hues and interior ink.
    """
    tex=p.get("texels",p["rgba"])
    h,w=tex.shape[:2]
    scale=w/p["rgba"].shape[1]
    if min(w,h)<3 or not tex[:,:,3].any():
        return 0
    alpha=tex[:,:,3].astype(np.float32)/255.
    if alpha.max()<.55:
        return 0
    # First establish which edge really lies on the exposed silhouette.
    gate=cv2.resize(support,(w,h),interpolation=cv2.INTER_LINEAR)
    aa=max(.50,min(.39*scale,1.68))
    if h*w>1300000:
        # Limit the cost on full-body aprons while keeping the final edge
        # and all original paint at native atlas resolution.
        f=cv2.GaussianBlur(alpha,(0,0),aa)
    else:
        f=fair_curve(alpha,aa)
    radius=max(.72,min(.0062*d*scale,2.2*scale))
    # Reconstruct only the half-coverage crossing. Don't open transparent
    # holes, expand a mesh or merge faint lines into the silhouettes.
    exposed=np.clip(gate*1.32,0.,1.)
    if kind!="restored hair" and scale>1:
        g=np.clip((f-.5)*min(2.45,1.+aa)+.5,0.,1.)
        adjustment=np.clip(g-alpha,-.19,.19)*exposed*(alpha>.025)*(f>.16)
        # Protect small opaque points and narrow freestanding linework.
        adjustment*=np.clip((cv2.dilate(f,np.ones((3,3),np.uint8))-.51)*4,0,1)
        alpha=np.clip(alpha+adjustment,0.,1.)
        tex[:,:,3]=np.rint(255*alpha).astype(np.uint8)
    if not strength:
        return 0
    blur=cv2.GaussianBlur(alpha,(0,0),radius)
    edge=exposed*np.clip((.925-blur)/.45,0.,1.)*np.clip(alpha*3.,0,1.)
    pick=edge>.012
    if not pick.any():
        return 0
    # A thin tonal stroke, sampled from the local pigment. Dark line art
    # already carries ink and should never be crushed to a second black rim.
    rgb=tex[:,:,:3]
    base=rgb[pick].astype(np.float32)
    gray=base@np.array([.25,.64,.11],np.float32)
    weight=np.clip((gray-41)/129.,0.,1.)*edge[pick]
    gain={"fabric":.29,"trim":.35,"restored hair":.31}[kind]
    rgb[pick]=np.rint(base*(1.-(gain*strength/100.*weight)[:,None])).astype(np.uint8)
    return int(np.sum(weight>.05))


def _neck_meeting(neck,coat,d):
    """Level a small paint offset at a real, open neckline after separate SR.

    Only the low-frequency colour of matching, opaque material on the two
    sides of the cut is shared. A choker, coloured collar and the outside
    edge of the neck all keep their own ink. Coordinates are on the body.
    """
    left=max(neck["x"],coat["x"])
    top=max(neck["y"],coat["y"])
    right=min(part["x"]+part["rgba"].shape[1] for part in (coat,neck))
    bottom=min(part["y"]+part["rgba"].shape[0] for part in (coat,neck))
    if right-left<3 or bottom-top<2:
        return 0
    def patch(part):
        tex=part.get("texels",part["rgba"])
        sc=tex.shape[1]//part["rgba"].shape[1]
        x,y=part["x"],part["y"]
        return tex[(top-y)*sc:(bottom-y)*sc,(left-x)*sc:(right-x)*sc],sc
    a,scale=patch(coat)
    b,_=patch(neck)
    h,w=a.shape[:2]
    if b.shape!=a.shape:
        b=cv2.resize(b,(w,h),interpolation=cv2.INTER_LINEAR)
    # Include the actual top edge of a tightly cropped part, but never
    # invent a join at the left, right or bottom of the overlap rectangle.
    cover=a[:,:,3]>48
    outer=cover&~np.vstack((np.zeros((1,w),bool),cover[:-1]))
    inner=cv2.erode(b[:,:,3],np.ones((max(1,scale),)*2,np.uint8))>218
    if not np.any(outer&inner):
        return 0
    x=cv2.distanceTransform((~outer).astype(np.uint8),cv2.DIST_L2,5)
    span=max(2.5,.084*d)*scale
    error=b[:,:,:3].astype(np.float32)-a[:,:,:3]
    magnitude=np.linalg.norm(error,axis=2)
    sample=inner&(a[:,:,3]>190)&(magnitude<29.)&(x<span)
    if np.count_nonzero(sample)<max(8,scale*scale*4):
        return 0
    def blur(v):
        return cv2.GaussianBlur(v,(0,0),max(.7,.23*span))
    weights=blur(sample.astype(np.float32))
    pigment=blur(error*sample[:,:,None])/np.maximum(weights[:,:,None],.1)
    gate=np.clip((weights-.23)/.28,0.,1.)*np.clip((32.-magnitude)/12.,0.,1.)
    gate*=inner*cover*np.clip(1.-x/span,0.,1.)**1.5
    affected=gate>.015
    rgb=a[affected,:3].astype(np.float32)
    a[affected,:3]=np.rint(rgb+np.clip(pigment[affected],-12.,12.)*gate[affected,None]).clip(0,255)
    return int(affected.sum())


def finish(pieces,shape,unit,ink,plates):
    counts={}
    for kind in ("fabric","trim","restored hair"):
        parts=[p for p in pieces if _category(p,plates)==kind]
        if not parts:
            continue
        union=np.zeros(shape,np.float32)
        # A colour-continuous cut across the neck is inside the figure.
        # Count its backing only for visibility, never as garment paint.
        backing=[p for p in pieces if kind=="fabric" and p["name"]=="neck"]
        for part in parts+backing:
            bounds=_bounds(part,shape)
            if bounds:
                canvas,local=bounds
                a=part["rgba"][local][:,:,3].astype(np.float32)/255.
                union[canvas]+=(1.-union[canvas])*a
        # Suppress *all* newly introduced strokes at an overlapping seam.
        # Unlike a global erosion this has no effect on foreground alpha.
        distance=cv2.distanceTransform(np.pad((union>.44).astype(np.uint8),1),cv2.DIST_L2,5)
        exterior=np.clip((max(2.2,.025*unit)-distance[1:-1,1:-1])/1.32,0.,1.)
        affected=0
        aligned=0
        for part in parts:
            bounds=_bounds(part,shape)
            if not bounds:
                continue
            canvas,local=bounds
            support=np.zeros(part["rgba"].shape[:2],np.float32)
            support[local]=exterior[canvas]
            affected+=_rim(part,support,unit,ink,kind)
            if kind=="trim" and "texels" in part:
                from portrait_trim import follow_edge
                tex=part["texels"]
                scale=tex.shape[1]/part["rgba"].shape[1]
                gate=cv2.resize(support,tex.shape[1::-1],interpolation=cv2.INTER_LINEAR)
                aligned+=follow_edge(tex,gate,scale)
        counts[kind]=dict(parts=len(parts),ink_texels=affected)
        if aligned:
            counts[kind]["aligned_texels"]=aligned
        if backing:
            counts[kind]["neck_tone_texels"]=sum(_neck_meeting(backing[0],part,unit)
                for part in parts if part["name"].startswith("topwear") and not part.get("hidden"))
    return counts
