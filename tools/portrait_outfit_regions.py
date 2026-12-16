"""Extract small garment regions from the registered body, without rescaling the art."""
import cv2
import numpy as np


def lower_border(alpha,centers):
    """Find where a coat or skirt gives way to two legs below the hip.

    Use the change in occupied horizontal run length on both sides. Count
    material, not total width (a hand or a single long lock can stick out).
    """
    a=np.asarray(alpha)
    g=np.asarray(centers)
    sy,hy,ay=g[[1,4,6],1]
    cx=g[4,0]
    scale=ay-sy
    if scale<64 or hy>=ay or not 0<=cx<a.shape[1]:
        return None
    start=max(0,round(hy+.01*scale))
    stop=min(len(a),round(ay-.015*scale))
    radius=max(1,round(.007*scale))
    band=3*radius
    l,m,r=max(0,round(cx-.38*scale)),round(cx),min(a.shape[1],round(cx+.38*scale))
    if stop-start<2*band or min(r-m,m-l)<band:
        return None
    fg=(a[start:stop,l:r]>115).astype(np.uint8)
    roi=cv2.morphologyEx(fg,cv2.MORPH_OPEN,np.ones((radius,radius),np.uint8))
    kernel=np.r_[-np.ones(band),np.ones(band)]/band
    changes=[]
    for half in (roi[:,:m-l],roi[:,m-l:]):
        width=half.sum(1)/scale
        changes.append(np.convolve(width,kernel,mode='valid'))
    both=np.sum(changes,axis=0)
    target=int(np.argmax(both))
    if both[target]<.049:
        return None
    # Check for drops on both sides, allowing a slanted hem.
    spread=round(.06*scale)
    if any(np.max(t[max(0,target-spread):target+spread+1])<.016 for t in changes):
        return None
    return start+target+band


def regions(cut,pose):
    """Landmark-relative crops of a geometrically accepted candidate."""
    g=np.asarray(pose["centers"],float)
    w,h=cut.size
    sy,ey,wy,hy,ky,ay=g[[1,2,3,4,5,6],1]
    cx=g[4,0]
    size=ay-sy
    def box(x,y,width,above,below):
        return [max(0,round(x-size*width)),max(0,round(y-size*above)),
                min(w,round(x+size*width)),min(h,round(y+size*below))]
    crops=dict(cuffs=box(g[3,0],wy,.36,.118,.035),
               collar=box(g[1,0],sy,.17,.085,.127),
               chest=box(g[1,0],sy,.18,.02,.225),
               waist=box(cx,sy+.71*(hy-sy),.20,.094,.10),
               shoes=box(g[6,0],ay,.24,.15,.18))
    hem=lower_border(cut.getchannel("A"),g)
    lengths={}
    if hem is not None:
        crops["hem"]=box(cx,hem,.315,.10,.095)
        lengths={"kneeLength":bool(abs(hem-ky)<.28*(ky-hy)),
                 "thighLength":bool(hy<hem<ky-.17*(ky-hy)),
                 "calfLength":bool(ky+.12*(ay-ky)<hem<ay-.12*(ay-ky)),
                 "ankleLength":bool(abs(hem-ay)<.22*(ay-ky))}
    return dict(crops={k:v for k,v in crops.items() if v[2]>v[0] and v[3]>v[1]},
                lengths=lengths,hem=hem)


def edit_area(size,pose,review,missing):
    """Focus the next attempt on requested details; keep successful parts exact.

    Return None for a whole-garment correction when any missed item has
    no unambiguous location. The existing neck mask is applied separately.
    """
    from PIL import Image
    evidence=review.get("regions",{})
    crops=evidence.get("crops",{})
    if not crops or not missing:
        return None
    marks=[c for c in review.get("locations",[]) if c["vote"]==0]
    if not set(missing).issubset({c["item"] for c in marks}):
        return None
    g=np.asarray(pose["centers"],float)
    sy,hy,ky,ay=g[[1,4,5,6],1]
    scale=ay-sy
    targets=dict(kneeLength=ky,ankleLength=ay,calfLength=(ky+ay)/2,thighLength=(hy+ky)/2)
    w,h=size
    mask=np.zeros((h,w),np.uint8)
    for check in marks:
        key=check["zone"]
        if key in targets and "hem" in crops:
            left,top,right,bottom=crops["hem"]
            top=min(top,round(targets[key]-.14*scale))
            bottom=max(bottom,round(targets[key]+.10*scale))
        elif key in crops:
            left,top,right,bottom=crops[key]
        else:
            return None
        mask[max(top,0):min(h,bottom),max(left,0):min(w,right)]=255
    if not np.any(mask):
        return None
    return Image.fromarray(cv2.GaussianBlur(mask,(0,0),max(2.,scale*.011)))
