"""Estimate local garment compliance from the registered, clothed silhouette.
This measures image cues only. Monocular depth cannot identify fabric material.
"""
import cv2
import numpy as np
from export import smooth
from portrait_thorax import field, locate

CHANNELS=tuple("ParamBodyChest"+side+axis for side in "LR" for axis in "XY")


def calibrate(fit,images,stance,structure):
    plate=images["topwear"]
    h,w=plate.shape[:2]
    cover=np.zeros((h,w),bool)
    for key in ("handwear","handwear-r","handwear-l"):
        if key in images:
            cover|=images[key][:,:,3]>110
    if locate(fit,plate,cover,stance,structure) is False:
        return False
    if "region" not in fit:
        # No trustworthy pose. Keep a smaller, damped patch inside the shirt.
        span=fit["bottom"]-fit["top"]
        fit["region"]=dict(y=(fit["top"]+fit["bottom"])*.5,half_height=.35*span,
                           slope=0.,drift=0.,confidence=0.,pelvis=False,seams=0,peaks=[None,None],
                           silhouette_only=True)
        fit["radius"]*=.90
    region=fit["region"]
    cx,r,top,end=(fit[k] for k in ("x","radius","top","bottom"))
    span=end-top
    shoulder=max(stance.unit,stance.shoulder_span or 2.*r)
    # Keep wide sleeves out of the taper estimate.
    rows=[]
    for j in range(max(0,round(top)),min(h,round(end))):
        x=np.flatnonzero(plate[j,:,3]>125)
        x=x[abs(x-cx)<1.45*r]
        if len(x)>.44*r:
            l,b=np.percentile(x,[5,95])
            rows.append(((j-top)/span,b-l))
    taper=0.
    if rows:
        t,width=np.array(rows).T
        a=(t>.16)&(t<.52)
        b=t>.74
        if a.any() and b.any():
            taper=float(np.clip(1.-np.median(width[b])/np.median(width[a]),-.35,.45))
    shape=float(np.clip(.44+.86*(2*r/shoulder-.9)+.92*taper-.17*(span/shoulder-1.),0.,1.))
    sl=np.s_[max(0,int(top)):min(h,int(end)+1),max(0,int(cx-1.5*r)):min(w,int(cx+1.5*r)+1)]
    yy,xx=np.ogrid[sl]
    offset=region["drift"]*span
    u,weight,_=field(xx,yy,fit)
    mask=plate[sl][:,:,3]>125
    cover=cover[sl]
    gray=cv2.cvtColor(plate[sl],cv2.COLOR_RGB2GRAY)
    gray=cv2.GaussianBlur(gray,(0,0),max(.6,stance.unit*.019))
    edges=cv2.magnitude(*(cv2.Sobel(gray,cv2.CV_32F,i,1-i) for i in (0,1)))>78
    inner=cv2.erode(mask.astype('uint8'),np.ones((5,5),np.uint8))>0
    profiles={}
    measured=[]
    for side,sign in (("L",-1),("R",1)):
        band=(u*sign>.06)&(weight>.03)
        area=band&mask
        visible=band&inner&~cover
        overlap=float(np.count_nonzero(area&cover)/max(1,area.sum()))
        seams=float(edges[visible].mean()) if visible.any() else .1
        relief=0.
        if getattr(getattr(structure,"depth",None),"shape",None)==(h,w) and structure.conf.shape==(h,w):
            z=structure.depth[sl]
            usable=visible&(structure.conf[sl]>.25)
            center=usable&(weight>.72)
            edge=usable&(weight<.30)
            if min(center.sum(),edge.sum())>12 and usable.sum()>.35*visible.sum():
                measured.append(side)
                relief=float(np.clip((np.median(z[center])-np.median(z[edge]))*6,-.45,.65))
        compliance=float(np.clip(.43+.50*shape+.34*relief-1.16*seams-.38*overlap,.13,.94))
        profiles[side]=dict(overlap=overlap,seams=seams,relief=relief,compliance=compliance)
    # A vertically straight placket on a flat shirt must not bulge just
    # because it is bright, narrow or bordered by a pair of dark lapels.
    # A strong crest in depth on both axes supports the full motion.
    gain=1.
    if len(measured)==2 and not region.get("silhouette_only"):
        relief=np.mean([max(0.,v["relief"]) for v in profiles.values()])
        evidence=.74*region["confidence"]+.26*np.clip(relief/.42,0.,1.)
        gain=.20+.80*smooth((evidence-.29)/.39)
        if region["confidence"]<.50 and any(v["overlap"]>.60 for v in profiles.values()):
            gain=max(.46,gain)
    fit.update(channels=list(CHANNELS),sides=profiles,offset=offset,taper=taper,shape=shape,
               relief_gain=float(gain),measured_sides=measured)
    return True


def side_skin(x,y,fit,side,horizontal,vertical):
    t=np.clip((y-fit["top"])/(fit["bottom"]-fit["top"]),0.,1.)
    sign=-1 if side=="L" else 1
    u=sign*(x-fit["x"]-fit["offset"]*(t-.5))/fit["radius"]
    if fit.get("region"):
        local,free,_=field(x,y,fit,spring=True)
        u=sign*local
    c=fit["sides"][side]["compliance"]
    # Partition of unity through the centre seam, pinned collar and waist.
    mix=smooth((u+.38)/.76)
    if fit.get("region"):
        weight=free*mix
    elif fit.get("surface"):
        from portrait_volume import section
        local,free,_=section(x,y,fit)
        weight=free*mix*(1-smooth((np.abs(local)-.64)/.70))
    else:
        weight=16*t*t*(1-t)**2*mix*(1-smooth((u-.61)/.58))
    mobility=.67+.62*c
    if fit.get("region"):
        region=fit["region"]
        gain=.55 if region.get("silhouette_only") else .30+.31*region["confidence"]
        # A folded arm lowers the measured relief AND the local compliance.
        # Multiplying both penalties can pin one half of the fabric. Leave
        # ~1.2% panel travel at full input, still tapered to zero at the edge.
        limit=.65*region["half_height"]/fit["scale"]
        fitted=mobility*min(gain,limit)*fit.get("relief_gain",1.)
        mobility=max(fitted,min(.066+.007*c,mobility*limit))
    amount=fit["scale"]*weight*mobility
    dx=.184*horizontal+sign*.026*vertical*(1-u)
    dy=-.206*vertical+.038*sign*horizontal
    return x+amount*dx,y+amount*dy


def chest_physics(params,chains,pendulum,fit=None):
    for key in CHANNELS:
        side,axis=key[-2:]
        sign=-1 if side=="L" else 1
        # Without measured anatomy, default to a damped, supported garment.
        c=fit["sides"][side]["compliance"] if fit else .04
        # Roll raises one side and lowers the other. Turn and shift carry both.
        if axis=="X":
            inputs=(("BodyAngleX",43+sign*7),("BodyShift",36),("BodyAngleZ",21-sign*7))
            length=1.15
        else:
            inputs=(("BodyAngleY",64),("AngleY",10),("BodyAngleZ",sign*18),("Breath",8))
            length=.91
        params[key]=([-1.,0.,1.],0.)
        group=pendulum([key],length,-.46)
        group["Input"]=[dict(Source=dict(Target="Parameter",Id="Param"+name),
                             Type="X",Weight=abs(w),Reflect=w>0) for name,w in inputs]
        group["Vertices"][1].update(Mobility=.837+.055*c,Acceleration=1.35-.31*c,
                                    Delay=.56-.092*c)
        group["Output"][0]["Scale"]=1.68
        chains.append(("Chest "+side+axis,group))
