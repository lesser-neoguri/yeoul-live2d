"""Recover the independent RGBA plates before generating the runtime atlas."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import portrait_registration as registration

WEIGHTS = Path(os.environ.get("YEOUL_FACE_SR", "I:/models/Yeoul-Structure/RealESRGAN_x4plus_anime_6B.pth"))
SHA256 = "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da"


@lru_cache(maxsize=1)
def _weights(path,stamp):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA256:
        raise ValueError("Unexpected face SR weights")
    import torch
    state=torch.load(path,map_location="cpu",weights_only=True)["params_ema"]
    return {k:v.to("cuda:0",dtype=torch.float16) for k,v in state.items()}


def super_resolve(rgb):
    """Frozen Real-ESRGAN x4plus anime 6B generator. No downloads at runtime."""
    if not WEIGHTS.is_file() or os.environ.get("YEOUL_FACE_SR_OFF")=="1":
        return rgb, "original"
    single=rgb.ndim==3
    os.environ.setdefault("CUDA_DEVICE_ORDER","PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES","0")
    import torch
    import torch.nn.functional as F
    if not torch.cuda.is_available():
        return rgb, "original"
    with torch.inference_mode():
        w=_weights(WEIGHTS,WEIGHTS.stat().st_mtime_ns)
        def conv(x,key,activate=True):
            z=F.conv2d(x,w[key+".weight"],w[key+".bias"],padding=1)
            return F.leaky_relu(z,.2) if activate else z
        batch=rgb[None] if single else rgb
        a=torch.from_numpy(np.ascontiguousarray(batch)).permute(0,3,1,2).to("cuda:0",dtype=torch.float16)/255.
        base=x=conv(a,"conv_first",False)
        for block in range(6):
            residual=x
            for dense in range(1,4):
                stack=[x]
                for i in range(1,6):
                    out=conv(torch.cat(stack,1),f"body.{block}.rdb{dense}.conv{i}",i<5)
                    stack.append(out)
                x=x+.2*out
            x=residual+.2*x
        x=base+conv(x,"conv_body",False)
        for i in (1,2):
            x=conv(F.interpolate(x,scale_factor=2,mode="nearest"),f"conv_up{i}")
        out=conv(conv(x,"conv_hr"),"conv_last",False)
        pixels=(out.permute(0,2,3,1).float().clamp(0,1)*255).round().byte().cpu().numpy()
        return (pixels[0] if single else pixels), WEIGHTS.stem


def matrix(p):
    return p.to_canvas if p.registration is not None else np.eye(2,3)


def _registered_rgba(image,mat,size):
    """Resample coverage and colour together.

    A transparent texel can still store the original ribbon, hand or object
    RGB. Never let it enter an interpolation kernel for a hidden hair plate.
    """
    premul=np.asarray(image.convert("RGBa"))
    data=cv2.warpAffine(premul,mat,size,flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
    data[:,:,:3]=np.minimum(data[:,:,:3],data[:,:,3:])
    return np.array(Image.fromarray(data,mode="RGBa").convert("RGBA"))


def reference(source,p):
    path=source.with_suffix("")/"src_img.png"
    if not path.exists():
        return None
    with Image.open(path) as im:
        if im.size!=(p.w,p.h):
            return None
        ref=_registered_rgba(im.convert("RGBA"),matrix(p),(p.w,p.h))
    # The clean image has a transparent notch at a newly restored lock.
    # Use its registered pigment for both coverage and local stroke fitting.
    repaired=getattr(getattr(p,"body_frame",p),"lock_source",None)
    if repaired is not None:
        patch=_registered_rgba(Image.fromarray(repaired),matrix(p),(p.w,p.h))
        take=(patch[:,:,3]>30)&(patch[:,:,3]>=ref[:,:,3])
        ref[take]=patch[take]
        p.lock_patch=take
    return ref


def source_crop(source,p,ref):
    # See-through pads in drawing space before reducing the whole figure.
    # Reject unrelated nearby files (including an edited PSD's stale plate).
    d=p.unit
    box=(max(0,int(p.cx-2.65*d)),max(0,int(p.cy-2.55*d)),
         min(p.w,int(p.cx+2.65*d)),min(p.h,int(p.cy+3.1*d)))
    l,t,r,b=box
    src=pigment(ref[t:b,l:r])
    srcsize=list(src.shape[1::-1])
    scale=1.
    if p.w==p.h:
        for suffix in (".png",".jpg",".jpeg",".webp"):
            path=source.with_suffix(suffix)
            if not path.is_file():
                continue
            with Image.open(path) as art:
                w,h=art.size
                ratio=max(w,h)/p.w
                if ratio<=1.01:
                    continue
                # Pull a padded crop, preserving subpixel registration with the UV map.
                # The crop spans the crown and both shoulders. Limiting that
                # entire window to face-atlas size discards the majority of
                # available strand samples on an extended full-body portrait.
                # Keep the native source for fitting. SR still runs per cut.
                sampling=min(ratio,max(1.,1152/max(r-l,b-t)))
                size=tuple(round(n*sampling) for n in (r-l,b-t))
                m=matrix(p).copy()
                m[:,2]+=m[:,:2]@np.array([l,t])
                m*=ratio
                m[:,2]-=[(max(w,h)-w)//2,(max(w,h)-h)//2]
                m[:,:2]/=sampling
                high=_registered_rgba(art.convert("RGBA"),m,size)
                if hasattr(p,"lock_patch"):
                    # The larger plate still has the notch. Sample original
                    # ink only there, before extending edge pigment for SR.
                    gate=cv2.resize(p.lock_patch[t:b,l:r].astype("uint8"),size,
                                    interpolation=cv2.INTER_NEAREST)>0
                    with Image.open(source.parent/"pose"/"dressed.png") as dressed:
                        if dressed.size==art.size:
                            paint=_registered_rgba(dressed.convert("RGBA"),m,size)
                            high[gate]=paint[gate]
                patch=pigment(high)
                check=cv2.resize(patch,(r-l,b-t),interpolation=cv2.INTER_AREA)
                valid=ref[t:b,l:r,3]>150
                if valid.any() and np.abs(check.astype(float)-src)[valid].mean()<18:
                    src=patch
                    scale=sampling
                    srcsize=[w,h]
                    break
    # This is an unscaled reference for masked sampling. Never feed the
    # portrait or a composite of two different pieces to the SR network.
    return src,box,dict(source_size=srcsize,source_scale=round(scale,3),model="original")


def resized(layer,w,h):
    premul=layer.astype(np.float32)
    premul[:,:,:3]*=premul[:,:,3:]/255.
    shrinking=w<layer.shape[1] and h<layer.shape[0]
    high=cv2.resize(premul,(w,h),interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)
    high[:,:,:3]*=255./np.maximum(1.,high[:,:,3:])
    return np.clip(high,0,255)


def pigment(rgba):
    """Extrude a part's own paint across the transparent texels."""
    alpha=rgba[:,:,3]
    core=alpha>=max(1,min(180,int(alpha.max()*.74)))
    if not core.any():
        return np.zeros_like(rgba[:,:,:3])
    _,ids=cv2.distanceTransformWithLabels((~core).astype(np.uint8),cv2.DIST_L2,5,
                                         labelType=cv2.DIST_LABEL_PIXEL)
    palette=np.zeros((ids.max()+1,3),np.uint8)
    palette[ids[core]]=rgba[core,:3]
    return np.where((alpha>32)[:,:,None],rgba[:,:,:3],palette[ids])


def sample_paint(piece,src,box,ratio,visibility):
    """Read registered original pigment only within this isolated cut.

    The visible portrait is not a valid source for occluded pixels, eyelids,
    expressions, skin or liners. Reject colour changes across silhouettes.
    """
    cut=piece["rgba"]
    key=piece["name"]
    h,w=cut.shape[:2]
    field=next((k for k in ("FrontHair","BackHair") if key.startswith(k)),key)
    if key=="mouth" and not piece.get("original_stroke"):
        return cut
    if src is None or ratio<1.1 or not visibility or field not in visibility:
        return cut
    x,y=piece["x"],piece["y"]
    l,t,r,b=box
    if x>=r or y>=b or x+w<=l or y+h<=t:
        return cut
    factor=min(ratio,896./max(h,w))
    if factor<1.1:
        return cut
    W,H=round(w*factor),round(h*factor)
    alpha=cv2.resize(cut[:,:,3],(W,H),interpolation=cv2.INTER_CUBIC)
    base=cv2.resize(pigment(cut),(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32)
    kx,ky=src.shape[1]/(r-l),src.shape[0]/(b-t)
    sx,sy=kx*w/W,ky*h/H
    m=np.array([[sx,0,(x-l)*kx+.5*(sx-1)],[0,sy,(y-t)*ky+.5*(sy-1)]])
    original=cv2.warpAffine(src,m,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    yy,xx=np.ogrid[:H,:W]
    valid=(xx*sx+m[0,2]>=0)&(xx*sx+m[0,2]<src.shape[1])
    valid=valid&(yy*sy+m[1,2]>=0)&(yy*sy+m[1,2]<src.shape[0])
    diff=np.mean(np.abs(original-base),axis=2)
    visible=visibility[field][y:y+h,x:x+w]
    if visible.shape!=(h,w) or not visible.any():
        return cut
    exposed=cv2.resize(visible,(W,H),interpolation=cv2.INTER_LINEAR)
    support=np.clip((alpha.astype(float)-185.)/65.,0.,1.)
    trust=valid*support*exposed*np.clip((50.-diff)/32.,0.,1.)
    if key in ("nose","mouth"):
        # Thin strokes can disappear entirely in a downsampled drawing.
        # Preserve those within the original cut, excluding synthetic poses.
        trust=valid*support*exposed
    if key.startswith("iris"):
        # A detached pupil and glint must never be stamped back onto the iris.
        inner=(xx/W-.5)**2+(yy/H-.51)**2<.09
        if piece.get("separate_pupil"):
            trust*=~inner
        else:
            trust=np.maximum(trust,inner*valid*support*exposed*np.clip((137.-diff)/47.,0.,1.))
    if trust.max()<.05:
        return cut
    base+=(original-base)*trust[:,:,None]
    return np.dstack((np.rint(base).clip(0,255).astype(np.uint8),alpha))


def resolve_part(cut):
    """Process one cut per invocation. RGB and alpha are distinct neural
    batch entries, so spatial convolutions cannot sample an adjacent part.
    Overlapping tiles bound GPU memory for long locks and clothing.
    """
    h,w=cut.shape[:2]
    rgb=pigment(cut)
    alpha=cut[:,:,3]
    batch=np.stack([rgb,np.repeat(alpha[:,:,None],3,axis=2)])
    pad=16
    out=np.empty((h*4,w*4,4),np.uint8)
    # Replicate pigment at a crop edge. Coverage continues to transparent.
    for y in range(0,h,352):
        for x in range(0,w,352):
            r,b=min(x+352,w),min(y+352,h)
            L,T=max(0,x-pad),max(0,y-pad)
            patch=batch[:,T:b+pad,L:r+pad]
            top,left=pad-y+T,pad-x+L
            bottom,right=b+pad-T-patch.shape[1],r+pad-L-patch.shape[2]
            if top or left or bottom or right:
                margins=((top,bottom),(left,right),(0,0))
                patch=np.stack((np.pad(patch[0],margins,mode="edge"),np.pad(patch[1],margins)))
            hd,method=super_resolve(patch)
            if method=="original":
                return None
            area=hd[:,4*pad:4*(pad+b-y),4*pad:4*(pad+r-x)]
            target=out[4*y:4*b,4*x:4*r]
            target[:,:,:3]=area[0]
            target[:,:,3]=area[1,:,:,1]
    return out


def round_chin(high,scale,unit):
    """Resample the lower ink and coverage together along a softened contour.

    Compare the column height with a local Gaussian fit. Round spikes only
    in the middle of the jaw, leaving the cheek, ears and mouth untouched.
    """
    h,w=high.shape[:2]
    solid=high[:,:,3]>128
    valid=np.flatnonzero(solid.any(axis=0))
    if len(valid)<10:
        return high
    u=unit*scale
    line=h-np.argmax(solid[::-1],axis=0).astype(np.float32)
    line=np.interp(np.arange(w),valid,line[valid]).astype(np.float32)
    def blur(a,s):
        return cv2.GaussianBlur(a.reshape(1,-1),(0,1),max(.7,s),borderType=cv2.BORDER_REPLICATE)[0]
    raw=blur(line,.009*u)
    rounded=blur(raw,.128*u)
    zone=np.clip((line-line.max()+.36*u)/(.22*u),0,1)
    delta=np.clip(rounded-raw,-.064*u,.026*u)*zone
    y,x=np.indices((h,w),dtype=np.float32)
    t=np.clip((y-line[None,:]+.29*u)/(.19*u),0.,1.)
    shift=t*t*(3.-2.*t)*delta
    return cv2.remap(high,x,y-shift.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)


def enhance_redrawn(pieces,plates):
    """Recover fine texture independently after re-cutting a generated plate.

    The source plate supplies the registered colour and transmission. No
    neighbouring lock enters the neural batch. Keep high-frequency highlights
    already present on that plate and never change the split's alpha budget.
    """
    if not plates or not WEIGHTS.is_file() or os.environ.get("YEOUL_FACE_SR_OFF")=="1":
        return 0
    count=0
    for piece in pieces:
        if not piece["name"].startswith(tuple(plates)):
            continue
        try:
            sr=resolve_part(piece["rgba"])
        except (ImportError,RuntimeError) as exc:
            print("Isolated hair SR unavailable, keeping registered texels:",exc,flush=True)
            break
        if sr is None:
            break
        scale=max(2,piece.get("density",1))
        h,w=piece["rgba"].shape[:2]
        size=(w*scale,h*scale)
        if "texels" in piece:
            paint=piece["texels"].astype(np.float32)
        else:
            paint=resized(piece["rgba"],*size)
        if paint.shape[:2]!=size[::-1]:
            paint=resized(paint,*size)
        neural=cv2.resize(sr[:,:,:3],size,interpolation=cv2.INTER_AREA).astype(np.float32)
        rgb=paint[:,:,:3]
        # Keep the artist's palette on pale hair. Only restore the residual
        # within an opaque lock, not a second outline along its underlap.
        delta=neural-rgb
        delta-=cv2.GaussianBlur(delta,(0,0),.63*scale)
        gain=np.clip((paint[:,:,3:]-100.)/135.,0.,1.)
        rgb+=.31*gain*np.clip(delta,-31.,31.)
        piece.update(texels=np.rint(paint).clip(0,255).astype(np.uint8),density=scale,sr=True)
        count+=1
    return count


def clean_lip_rim(high,under):
    """Suppress bright ringing around a thin, *closed* ink stroke after SR.

    Keep the stroke and enclosed highlights. Do not move the aperture or
    attach a patch of static skin to a lip. The chin is read for contrast
    only and is never used as part of the SR input.
    """
    h,w=high.shape[:2]
    a=high[:,:,3]
    _,_,width,height=cv2.boundingRect((a>108).astype(np.uint8))
    if width<7 or height>.37*width or under.size==0:
        return 0
    skin=cv2.resize(under.astype(np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
    valid=(skin[:,:,3]>226)&(a>2)
    if not valid.any():
        return 0
    delta=high[:,:,:3]-skin[:,:,:3]
    light=delta.mean(axis=2)
    dark=(light<-22)&valid&(a>90)
    if dark.sum()<.055*valid.sum() or (light[valid]>5.).mean()<.024:
        return 0
    enclosed=np.maximum.accumulate(dark,axis=0)&np.maximum.accumulate(dark[::-1],axis=0)[::-1]
    # A single central catchlight or tooth is not a doubled fringe.
    bright=valid & (light>1.) & ~enclosed
    if np.unique(np.nonzero(bright)[1]).size<.20*width:
        return 0
    transparency=np.clip((light+1.)/11.,0.,1.)*.92
    chroma=np.ptp(delta,axis=2)
    gain=transparency*np.clip((50.-chroma)/19.,0.,1.)*valid*~enclosed
    a*=1.-gain
    return int(np.count_nonzero(gain>.25))


def enhance(p,source,pieces,ref,visibility=None,contours=None):
    if p is None:
        return dict(model="none")
    if ref is None:
        src,box,report=None,None,dict(source_scale=1.,model="original")
    else:
        src,box,report=source_crop(source,p,ref)
    left,top,right,bottom=p.face_box
    factor=int(np.clip(np.ceil(512./(right-left)),2,8))
    report.update(face_base_px=[right-left,bottom-top],factor=factor,
                  face_atlas_px=[(right-left)*factor,(bottom-top)*factor],
                  method="isolated_rgba",isolated_features=0,enhanced_layers=0,registered_paint={})
    enabled=WEIGHTS.is_file() and os.environ.get("YEOUL_FACE_SR_OFF")!="1"
    import portrait_retouch
    stamps=portrait_retouch.load(source,p,matrix(p),contours) if source is not None and contours else {}
    if stamps:
        report["repair_mask_px"]={k:int(np.sum(v.coverage>.5)) for k,v in stamps.items()}
    edges={}
    if src is not None and visibility:
        from portrait_fringe import StrandGuide
        # A restored backing can be opaque beyond the visible source.
        # It owns that pigment, including along the newly exposed edge.
        valid=np.clip((ref[:,:,3].astype(np.float32)-72.)/154.,0.,1.)
        visibility={k:v*valid for k,v in visibility.items()}
        for prefix,c in (contours or {}).items():
            if prefix in visibility:
                if prefix in stamps:
                    stamps[prefix].exclude_source(prefix,visibility)
                c.guide=StrandGuide(src,box,visibility[prefix],c.hair,c.skin,p.unit,
                                    visibility.get(prefix+"Zone"),c.protected)
                if prefix in stamps:
                    stamps[prefix].exclude_guide(c.guide)
    for part in pieces:
        for prefix,contour in (contours or {}).items():
            if part["name"].startswith(prefix):
                edges[part["name"]]=contour
                contour.register(part)
    pupils={part["name"][-1] for part in pieces if part["name"].startswith("pupil")}
    jaw=next((part for part in pieces if part["name"]=="jaw"),None)
    for piece in pieces:
        key=piece["name"]
        rgba=piece["rgba"]
        h,w=rgba.shape[:2]
        # Cast shadows and lighting are intentionally soft procedural masks.
        if key.startswith(("PlaneShade","jawShadow","fringeShadow","hairShadow","capShade","bowShade","crownLight")):
            continue
        head=key.startswith(("FrontHair","BackHair","CrownCurl","SideRoot","TempleCover","HairLining","ScalpCap",
             "headwear","ear","eyewear","jaw","iris","lash","brow","eyeLight","nose","blink",
             "white","pupil","mouth","lip","lidLower","tongue","teeth","starEye","tear"))
        target=factor if head else (min(4,factor) if key in ("neck","topwear") else 2)
        info=piece.get("paint_source")
        if info:
            target=max(target,int(np.ceil(registration.sampling(info))))
        # The atlas can span pages. Keep at least 2x on full-length coats,
        # even when their bounding box is larger than a head close-up.
        scale=min(target,max(2,int(3000/max(h,w))),max(2,int(np.sqrt(2500000/(h*w)))))
        if scale<2 and key not in edges:
            if key=="jaw":
                piece["rgba"]=round_chin(rgba,1,p.unit)
            continue
        if key.startswith("iris"):
            piece["separate_pupil"]=key[-1] in pupils
        if info:
            sample=registration.sample(piece,info)
            if sample is not rgba:
                report["registered_paint"][key]=round(sample.shape[1]/w,3)
        else:
            sample=sample_paint(piece,src,box,report["source_scale"],visibility)
        if key in edges:
            sample=edges[key].texture(piece,sample)
        sharp=None
        if enabled and scale>1:
            try:
                sharp=resolve_part(sample)
            except (ImportError,RuntimeError) as exc:
                print("Part SR unavailable, retaining isolated paint:",exc,flush=True)
                enabled=False
        if sharp is None:
            if sample is rgba and key not in edges:
                # Keep the contour correction for CPU-only rebuilds, too.
                if key=="jaw":
                    piece["rgba"]=round_chin(rgba,1,p.unit)
                continue
            scale=min(scale,max(2 if key in edges else 1,int(np.ceil(sample.shape[1]/w))))
        W,H=w*scale,h*scale
        high=resized(sample,W,H)
        if sharp is not None:
            interp=cv2.INTER_AREA if W<=sharp.shape[1] else cv2.INTER_CUBIC
            sr=cv2.resize(sharp,(W,H),interpolation=interp).astype(np.float32)
            a=high[:,:,3]
            # SR may invent opaque pixels outside thin hairs. Clamp coverage
            # to the original support and keep soft artwork translucent.
            edge=np.clip((a-4.)/44.,0.,1.)*np.clip((251.-a)/44.,0.,1.)
            if key!="nose":
                a+=edge*np.clip(sr[:,:,3]-a,-106.,106.)*.89
            rgb=high[:,:,:3]
            amount=.59 if key.startswith(("iris","pupil","eyeLight","mouth","neck")) else .93
            if key in report["registered_paint"]:
                # The native illustration retains very fine one-pixel strokes.
                amount=.39
            if key=="nose":
                # A soft skin highlight is not an opaque ink edge.
                amount=(.08+.43*np.clip((a-115.)/112.,0.,1.))[:,:,None]
            rgb+=amount*np.clip(sr[:,:,:3]-rgb,-62.,62.)
            report["model"]=WEIGHTS.stem
            report["isolated_features"]+=1
            piece["sr"]=True
        if key in edges:
            for prefix,stamp in stamps.items():
                if key.startswith(prefix):
                    restored=stamp.recover(piece,high)
                    if restored:
                        report.setdefault("isolated_detail_texels",{})[key]=restored
            edges[key].finish(piece,high)
        if key in ("lashL","lashR"):
            from portrait_ink import lash_crease
            joined=lash_crease(high)
            if joined:
                report.setdefault("crease_segments",{})[key]=joined
        if key.startswith("eyeLight"):
            from portrait_optics import refine_light
            refine_light(piece,high)
        if key.startswith("pupil"):
            from portrait_optics import refine_pupil
            refine_pupil(piece,high)
        if key=="mouth" and piece.get("original_stroke") and jaw is not None:
            x,y=piece["x"]-jaw["x"],piece["y"]-jaw["y"]
            if x>=0 and y>=0:
                skin=jaw["rgba"][y:y+h,x:x+w]
                if skin.shape[:2]==(h,w):
                    report["lip_rim_texels"]=clean_lip_rim(high,skin)
        if key=="jaw":
            high=round_chin(high,scale,p.unit)
        if scale==1:
            piece["rgba"]=np.rint(np.clip(high,0,255)).astype(np.uint8)
            continue
        piece["texels"]=np.rint(np.clip(high,0,255)).astype(np.uint8)
        piece["density"]=scale
        report["enhanced_layers"]+=1
    return report
