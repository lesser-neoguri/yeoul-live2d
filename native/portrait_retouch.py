"""Keep repaired hair and its ink separate from occluding clothes at every scale."""

import json

import cv2
import numpy as np
from PIL import Image


class Retouch:
    """Read the registered repair in drawing space and sample it on each lock."""

    def __init__(self,coverage,unit):
        self.coverage=coverage
        # Source sampling and edge estimation have separate footprints.
        # Give both a short transition in the coordinate system of the head.
        dist=cv2.distanceTransform((coverage<.05).astype("uint8"),cv2.DIST_L2,5)
        self.allow=np.clip((dist-.035*unit)/max(2.,.055*unit),0.,1.)
        self.art=None

    def exclude_source(self,name,visibility):
        for key in (name,name+"Zone"):
            if key in visibility:
                visibility[key]=visibility[key]*self.allow

    def exclude_guide(self,guide):
        l,t,r,b=guide.box
        fade=cv2.resize(self.allow[t:b,l:r],guide.shape.shape[1::-1],interpolation=cv2.INTER_LINEAR)
        guide.paint[:,:,3]*=fade
        guide.shape[:,:,1]*=fade

    def set_detail(self,fine,box,to_canvas):
        l,t,r,b=box
        w,h=fine.size
        sx,sy=w/(r-l),h/(b-t)
        if min(sx,sy)<1.12:
            return
        m=np.array([[sx,0.,-l*sx],[0.,sy,-t*sy]])
        self.to_art=m@np.vstack((to_canvas,[0.,0.,1.]))
        self.art=np.asarray(fine.convert("RGBa"))

    def recover(self,piece,texels):
        """Recover actual linework from this plate without growing its silhouette."""
        if self.art is None:
            return 0
        x,y=piece["x"],piece["y"]
        ph,pw=piece["rgba"].shape[:2]
        patch=self.allow[y:y+ph,x:x+pw]
        if patch.shape!=(ph,pw) or np.min(patch,initial=1.)>=1.:
            return 0
        h,w=texels.shape[:2]
        local=np.array([[pw/w,0.,x],[0.,ph/h,y],[0.,0.,1.]])
        sample=self.to_art@local
        sample[:,2]+=.5*sample[:,:2].sum(1)-.5
        registered=cv2.warpAffine(self.art,sample,(w,h),
                                  flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
        a=registered[:,:,3].astype("float32")
        pigment=np.minimum(registered[:,:,:3].astype("float32")*255./np.maximum(a[:,:,None],1.),255.)
        rgb=texels[:,:,:3]
        support=1.-cv2.resize(patch,(w,h),interpolation=cv2.INTER_LINEAR)
        weight=support*np.clip((a-140.)/92.,0,1)*np.clip((texels[:,:,3]-48.)/134.,0.,1.)
        # Recover fine strokes while retaining the visible source colour,
        # including the original gradients on multicoloured locks.
        delta=pigment-rgb
        weight*=np.clip((79.-np.mean(abs(delta),axis=2))/43.,0.,1.)
        rgb+=weight[:,:,None]*.75*np.clip(delta,-49.,49.)
        return int(np.sum(weight>.35))


def load(source,p,to_canvas,contours):
    if not contours:
        return {}
    sidecar=source.with_suffix(".psd.json")
    if not sidecar.is_file():
        return {}
    parts=json.loads(sidecar.read_text(encoding="utf8")).get("parts",{})
    root=source.with_suffix("")/"retouch"
    stamps={}
    for stem,name in (("FrontHair","front hair"),("BackHair","back hair")):
        if stem not in contours:
            continue
        part=parts.get(name,{})
        path=root/(stem+".png")
        if path.is_file() and part.get("isolated_pixels"):
            with Image.open(path) as im:
                if im.size!=(p.w,p.h):
                    raise ValueError("Retouch map does not match the drawing")
                mask=np.asarray(im.convert("L"),dtype=np.float32)/255.
            opacity=cv2.warpAffine(mask,to_canvas,(p.w,p.h),
                                   flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        elif stem=="FrontHair" and part.get("shoulder_lock"):
            # Previous layered projects do not have a repair map. Preserve
            # the separated ends at the collar without masking the fringe.
            own=contours[stem].hair[:,:,3]>8
            opacity=(own&(np.arange(p.h)[:,None]>p.chin-.14*p.unit)).astype("float32")
        else:
            continue
        if not opacity.any():
            continue
        stamp=stamps[stem]=Retouch(opacity,p.unit)
        detail=root/(stem+"-detail.png")
        box=part.get("isolated_crop")
        if detail.is_file() and box:
            l,t,r,b=box
            if not (0<=l<r<=p.w and 0<=t<b<=p.h):
                raise ValueError("Invalid isolated lock crop")
            with Image.open(detail) as im:
                stamp.set_detail(im,box,to_canvas)
    return stamps
