"""Registered hair group edits and independent material edits in neutral pose."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


GROUPS={"FrontHair":"front hair","BackHair":"back hair"}


def _read(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGBA"))


def _raster(rgba,size):
    # Area-filter in premultiplied space so a light matte cannot enter dark tips.
    a=rgba[:,:,3].astype(np.float32)/255.
    premul=np.dstack((rgba[:,:,:3]*a[:,:,None],a))
    small=cv2.resize(premul,size,interpolation=cv2.INTER_AREA)
    rgb=small[:,:,:3]/np.maximum(1.e-6,small[:,:,3:])
    return np.rint(np.dstack((rgb,small[:,:,3]*255))).clip(0,255).astype(np.uint8)


def _iou(a,b):
    return float((a & b).sum()/max(1,(a | b).sum()))


def load(folder,source,images,*,cleanup=None):
    """Validate first, then replace only the requested group(s) before strand fitting."""
    folder=Path(folder)
    meta=json.loads((folder/"redraw.json").read_text(encoding="utf8"))
    if meta["source_sha256"]!=hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError("Redraw plates and portrait PSD do not match")
    loaded={}
    for prefix,desc in meta["groups"].items():
        key=GROUPS[prefix]
        base=images[key]
        hi=_read(folder/(prefix+".png"))
        scale=desc["scale"]
        if not isinstance(scale,int) or not 1<=scale<=12:
            raise ValueError("Invalid plate scale")
        x,y=desc["origin"]
        h,w=hi.shape[:2]
        if [w,h]!=desc["size"] or w%scale or h%scale:
            raise ValueError("Plate size or registration changed")
        if cleanup is not None:
            desc=dict(desc,detached_at_import_px=cleanup(hi))
        small=_raster(hi,(w//scale,h//scale))
        canvas=np.zeros_like(base)
        u,v=max(x,0),max(y,0)
        r,b=min(base.shape[1],x+w//scale),min(base.shape[0],y+h//scale)
        if u>=r or v>=b:
            raise ValueError("Redraw outside head space")
        canvas[v:b,u:r]=small[v-y:b-y,u-x:r-x]
        overlap=_iou(canvas[:,:,3]>127,base[:,:,3]>127)
        if overlap<.77:
            raise ValueError(f"{prefix} silhouette drift ({overlap:.3f})")
        loaded[prefix]=(hi,canvas,dict(desc,registered_iou=round(overlap,4)))
    if not loaded and not meta.get("parts"):
        raise ValueError("No approved redraws")
    for prefix,(_,canvas,_) in loaded.items():
        images[GROUPS[prefix]]=canvas
    return loaded


def apply_parts(folder,pieces):
    """Use the fitted geometry as authority, including holes and translucent edges."""
    folder=Path(folder)
    parts=json.loads((folder/"redraw.json").read_text(encoding="utf8")).get("parts",{})
    accepted={}
    rejected={}
    by_name={p["name"]:p for p in pieces}
    for name,item in parts.items():
        part=by_name.get(name)
        if (part is None or name.startswith(tuple(GROUPS)) or Path(name).name!=name or
                [part["x"],part["y"]]!=item["origin"]):
            rejected[name]="layer registration changed"
            continue
        edited=_read(folder/(name+".png"))
        original=part.get("texels",part["rgba"])
        h,w=part["rgba"].shape[:2]
        d=item["density"]
        if (not isinstance(d,int) or d<1 or edited.shape[:2]!=(h*d,w*d) or
                item["size"]!=[w*d,h*d]):
            rejected[name]="texture dimensions changed"
            continue
        # The atlas can change density between passes. Preserve all source
        # pixels not covered by the approved delta, including underlaps.
        ref=original if original.shape==edited.shape else _raster(original,(w*d,h*d))
        alpha=ref[:,:,3]
        if _iou(alpha>127,edited[:,:,3]>127)<.99:
            rejected[name]="alpha registration changed"
            continue
        delta=edited[:,:,:3].astype(np.float32)-ref[:,:,:3]
        delta[alpha<195]=0.
        if np.max(np.abs(delta),initial=0)>12:
            rejected[name]="base paint changed"
            continue
        def update(base):
            change=delta
            if base.shape!=edited.shape:
                change=cv2.resize(change,base.shape[1::-1],interpolation=cv2.INTER_AREA)
            # A decoded image can be a read-only view shared with the base artwork.
            result=base.copy()
            paint=result[:,:,:3].astype(np.float32)
            paint+=change
            mask=result[:,:,3]>=195
            result[mask,:3]=np.rint(paint[mask]).clip(0,255).astype(np.uint8)
            return result
        if "texels" in part:
            part["texels"]=update(original)
        part["rgba"]=update(part["rgba"])
        accepted[name]=item
    return dict(applied=accepted,rejected=rejected)


def apply(plates,pieces):
    """Re-cut the generated pixels on the newly fitted strands, including their underlaps."""
    report={}
    for prefix,(hi,canvas,desc) in plates.items():
        scale=desc["scale"]
        x0,y0=desc["origin"]
        group=[p for p in pieces if p["name"].startswith(prefix)]
        total=np.zeros(canvas.shape[:2],np.float32)
        cuts=[]
        for part in group:
            x,y=part["x"],part["y"]
            h,w=part["rgba"].shape[:2]
            box=np.s_[y:y+h,x:x+w]
            a=part["rgba"][:,:,3].astype(np.float32)
            density=-np.log(np.maximum(1.,255.-a)/255.)
            total[box]+=density
            cuts.append((part,box,density))
        # Do not super-resolve a rendered composition. Sample the full resolution
        # master once per cut; optical thickness adds across feathered overlaps.
        for part,box,density in cuts:
            h,w=density.shape
            x,y=(part["x"]-x0)*scale,(part["y"]-y0)*scale
            patch=hi[y:y+h*scale,x:x+w*scale]
            if patch.shape[:2]!=(h*scale,w*scale):
                raise ValueError("Lock outside regenerated plate")
            d=max(1,min(scale,2000//max(w,h),int(np.sqrt(1750000/(w*h)))))
            tex=patch.copy() if d==scale else _raster(patch,(w*d,h*d))
            def up(a):
                return cv2.resize(a,(w*d,h*d),interpolation=cv2.INTER_LINEAR)
            thickness=up(total[box])
            share=up(density)/np.maximum(.00001,thickness)
            a=tex[:,:,3].astype(np.float32)/255.
            # Only increase optical thickness enough to reconstruct opaque
            # texels within rounding precision. Treating 255 as an enormous
            # density turns faint edge shares into solid duplicate strokes.
            budget=np.maximum(6.5,thickness)
            cut=-np.expm1(-np.minimum(-np.log(np.maximum(1.e-7,1.-a)),budget)
                          *share.clip(0,1))
            tex[:,:,3]=np.rint(255*cut)
            if d==1:
                part["rgba"]=tex
            else:
                part["texels"]=tex
                part["density"]=d
        report[prefix]=dict(desc,parts=len(cuts))
    return report
