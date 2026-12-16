"""Contour reconstruction and hair fall over the measured eyes, in head space."""
import cv2
import numpy as np
from export import smooth


def orbital_clearance(p, hair, alpha, box, cover):
    """Estimate new occlusion in the actual rest frame before making keys.

    Trace the visible eye samples back through the projected fringe. Only
    correct *additional* obstruction. Intentionally covered eyes keep their
    independently fitted sweep, and the neutral painting stays untouched.
    """
    if cover >= .40 or not hasattr(p, "project"):
        return None
    x,y,w,h=box
    rows,cols=np.nonzero(alpha[y:y+h,x:x+w]>45)
    step=max(1,len(cols)//350)
    u=cols[::step].astype(float)+x
    v=rows[::step].astype(float)+y
    weights=alpha[v.astype(int),u.astype(int)].astype(float)
    weights/=weights.sum()
    d=p.unit
    def pixels(delta):
        delta=delta*[p.w,-p.w]
        if p.registration is not None:
            delta=delta@p.registration[:,:2].T
        return delta
    def sample(q):
        vals=cv2.remap(hair,q.astype(np.float32),None,cv2.INTER_LINEAR)
        return vals@weights/255.
    keys={}
    # Prefer following the orbital plane near the eye over simply
    # lifting all tips. Do not pull a long lock across the nose.
    for a in (-1.,0.,1.):
        for b in (-1.,0.,1.):
            if not a and not b:
                continue
            target=p.project("Face",u,v,a,b)
            uv=np.stack((u,v),axis=1)
            q=uv.copy()
            for _ in range(3):
                error=pixels(target-p.project("Fringe",*q.T,a,b))
                q+=np.clip(error,-.45*d,.45*d)
            base=sample(q[None])[0]
            if base<max(.24,cover+.11):
                continue
            dx=np.clip(np.median(q[:,0]-u)/d,-.215,.215)
            candidates=np.array([[dx*f,-lift] for f in (0.,.55,1.)
                                 for lift in (0.,.055,.105,.16)])
            exposure=sample(q[None]-candidates[:,None,:]*d)
            score=np.maximum(0.,exposure-cover-.035)+.45*np.linalg.norm(candidates,axis=1)
            j=int(np.argmin(score))
            if base-exposure[j]>.075:
                keys[f"{int(a)},{int(b)}"]=np.round(candidates[j],4).tolist()
    return keys or None


def eye_regions(images,p):
    """Weight by how much of the aperture the FRONT hair actually covers."""
    result=[]
    hair=images["front hair"][:,:,3]
    for side,suffix in (("L","r"),("R","l")):
        aperture=images.get("eyewhite-"+suffix)
        if aperture is None:
            continue
        alpha=aperture[:,:,3]
        x,y,w,h=cv2.boundingRect((alpha>96).astype(np.uint8))
        if min(w,h)<2:
            continue
        box=np.s_[y:y+h,x:x+w]
        weight=alpha[box].astype(float)
        cover=float(np.average(hair[box],weights=weight)/255)
        clearance=orbital_clearance(p,hair,alpha,(x,y,w,h),cover)
        if cover<.14 and not clearance:
            continue
        strength=float(smooth((cover-.14)/.58))
        result.append(dict(side=side,x=x+.5*w,y=y+.5*h,width=w,height=h,
                           coverage=round(cover,4),gain=round(strength,4)))
        if clearance:
            result[-1]["clearance"]=clearance
    return result


def sweep(p,x,y,turn=0.,pitch=0.,swing=0.):
    """A lifting arc over the orbital plane, shared by all overlapping cuts.

    Reduce the effect away from the eyes. Use the maximum across the two
    eyes so a dense straight fringe never receives a double displacement.
    Output in inter-eye units, before the global head transform.
    """
    d=p.unit
    amp=np.zeros_like(x,dtype=float)
    follow,lift,total=0.,0.,0.
    for eye in getattr(p,"curtains",()):
        u=(x-eye["x"])/d
        v=(y-eye["y"])/d-p.slope*u
        width=np.clip(eye["width"]/d,.27,.65)
        depth=np.clip(eye["height"]/d,.15,.36)
        fall=smooth((v+1.43)/1.43)*(1.-smooth((v-.19)/1.37))
        envelope=np.exp(-.5*(u/(.74+.40*width))**2)*fall
        amp=np.maximum(amp,eye["gain"]*envelope*(.78+.92*depth))
        if (turn or pitch) and eye.get("clearance"):
            local=np.exp(-.5*(u/.57)**2)*fall
            ox,oy=0.,0.
            for key,(dx,dy) in eye["clearance"].items():
                a,b=map(int,key.split(","))
                k=max(0.,1-abs(turn-a))*max(0.,1-abs(pitch-b))
                ox+=k*dx
                oy+=k*dy
            follow+=local*ox
            lift+=local*oy
            total+=local
    # Bank the ends up with yaw, and allow the driving pendulum to trail
    # through a reversal. At rest the original occlusion is unchanged.
    lean=turn*(1.-.42*abs(pitch))
    dx=amp*(.18*lean+.18*swing)+follow/np.maximum(total,1.)
    # Distribute the lift over the entire forelock. At combined yaw and
    # pitch the crown already rolls up, so leave room for the spring chain.
    rise=.486*abs(turn)**1.18*(1.-.66*abs(pitch))
    dy=-amp*(rise+.069*pitch+.072*abs(swing))+p.slope*dx+lift/np.maximum(total,1.)
    return dx,dy


def fill_pinholes(alpha,unit,rear_ref=None):
    """Close pinholes. Repair longer rear gaps only over opaque source paint."""
    void=(alpha<124).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(void,8)
    size=max(2,round(.073*unit))
    h,w=void.shape
    keep=[]
    for i in range(1,count):
        x,y,r,b,area=stats[i]
        if x>0 and y>0 and x+r<w and y+b<h and max(r,b)<=size and area<=.68*size*size:
            keep.append(i)
    holes=np.isin(labels,keep)
    if rear_ref is not None:
        # The back plate can have a partially erased stroke where a sleeve
        # or the neck used to sit. A hard edge would turn it into a window.
        count,labels,stats,_=cv2.connectedComponentsWithStats((alpha<178).astype(np.uint8),8)
        for i in range(1,count):
            x,y,r,b,area=stats[i]
            if min(x,y)<1 or x+r>=w or y+b>=h or min(r,b)>.18*unit or max(r,b)>.52*unit:
                continue
            region=np.s_[y:y+b,x:x+r]
            gap=labels[region]==i
            if (rear_ref[region][gap]>222).mean()>.90:
                holes[region]|=gap
    return holes


def _nearest(color,core):
    _,labels=cv2.distanceTransformWithLabels((~core).astype(np.uint8),cv2.DIST_L2,5,
                                           labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.zeros((labels.max()+1,3),np.float32)
    lut[labels[core]]=color[core]
    return lut[labels]


def _blur(a,sigma):
    return cv2.GaussianBlur(a,(0,0),sigma,borderType=cv2.BORDER_REPLICATE)


def fair_curve(a,sigma):
    """Average along the local tangent of long edges, retaining corners at tips."""
    fine=_blur(a,sigma)
    coarse=_blur(a,2.85*sigma)
    gx=cv2.Sobel(coarse,cv2.CV_32F,1,0,ksize=3,scale=.125)
    gy=cv2.Sobel(coarse,cv2.CV_32F,0,1,ksize=3,scale=.125)
    norm=np.hypot(gx,gy)+1.e-6
    # The two sides of a thin strand cancel. Fall back to the fine contour
    # in those places, and where there is no dominant boundary direction.
    flat=smooth((norm*sigma-.042)/.077)
    y,x=np.indices(a.shape,dtype=np.float32)
    tangent=fine*.25
    for step,weight in ((1.45,.24),(3.1,.135)):
        for sign in (-1.,1.):
            scale=sign*step*sigma/norm
            tangent+=weight*cv2.remap(fine,x+scale*gy,y-scale*gx,cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)
    # Retain the descending points of short locks across the brow.
    ends=smooth((-gy/norm-.32)/.55)
    detailed=_blur(a,max(.45,.74*sigma))
    return fine+.97*flat*(1.-.82*ends)*(tangent-fine)+.52*ends*(detailed-fine)


def _local_mean(rgb,mask,radius):
    weight=_blur(mask,radius)
    return _blur(rgb*mask[:,:,None],radius)/np.maximum(.001,weight[:,:,None]),weight


def connect_forelocks(images,p,ref):
    if ref is None or "front hair" not in images:
        return 0
    x,y,r,b=p.face_box
    # Work in registered head coordinates even when the source is tilted.
    top=max(y,round(p.cy-1.18*p.unit))
    bottom=min(b,round(p.cy+.14*p.unit))
    if bottom<=top:
        return 0
    sl=np.s_[top:bottom,x:r]
    hair=images["front hair"][sl]
    face=images["face"][sl]
    clear=np.ones(face.shape[:2],bool)
    brows=np.zeros_like(clear)
    for key,layer in images.items():
        if key.startswith("eyebrow"):
            brows|=layer[sl][:,:,3]>12
        elif key.startswith(("eyelash","eyewhite","irides","mouth","nose","ear",
                             "eyewear","handwear","objects","headwear")):
            if p.body_alpha and key in p.body_alpha:
                clear&=p.body_alpha[key][sl]<12
            else:
                clear&=layer[sl][:,:,3]<12
    before=hair[:,:,3].copy()
    new=restore_tips(hair,face,ref[sl],clear&~brows,brows&clear,p.unit)
    additions=(hair[:,:,3]>before)&(new>.6)
    if additions.any() and hasattr(p,"front_support"):
        p.front_support[sl][additions]=new[additions]
    return int(np.count_nonzero(additions))


def restore_tips(hair,skin,source,clear,brow,unit):
    """Recover visible starts and ends lost where a thin eyebrow crosses.

    Match pigment to nearby exposed roots along the hair/skin axis. Fill a
    hidden crossing only between observations of the same lock. Never transfer
    the overlay itself, even if its ink is close to the colour of the hair.
    """
    a=hair[:,:,3].astype(np.float32)/255.
    clean=(clear>.82)&(skin[:,:,3]>190)&(source[:,:,3]>222)
    known=(a>.9)&clean
    if not known.any():
        return np.zeros_like(a)
    original=source[:,:,:3].astype(np.float32)
    dermis=skin[:,:,:3].astype(np.float32)
    rgb=hair[:,:,:3].astype(np.float32)
    error=np.linalg.norm(original-rgb,axis=2)
    # Learn a local pigment distribution on both sides of each missing cut.
    confirmed=known&(error<45.)
    if not confirmed.any():
        return np.zeros_like(a)
    sigma=max(2.,.135*unit)
    color,mass=_local_mean(original,confirmed.astype(np.float32),sigma)
    axis=color-dermis
    span=np.linalg.norm(axis,axis=2)
    amount=np.sum((original-dermis)*axis,axis=2)/np.maximum(1.,span*span)
    residual=original-(dermis+amount[:,:,None]*axis)
    colour_error=np.linalg.norm(residual,axis=2)
    agree=smooth((span-34.)/33.)*smooth((mass-.018)/.085)
    agree*=1.-smooth((colour_error-13.-.07*span)/(10.+.05*span))
    agree*=1.-smooth((amount-1.26)/.19)
    observed=agree*smooth((amount-.44)/.38)*clean
    # Limit continuation to areas connected to the hair rather than nearby
    # cheeks, eyebrows, or the independent dark upper lash.
    distance=cv2.distanceTransform((a<.68).astype(np.uint8),cv2.DIST_L2,5)
    observed*=1.-smooth((distance-.10*unit)/max(1.,.09*unit))
    # Interpolate through a short brow only if there is a painted span both
    # above and below it. An eye-shaped opening must never be closed this way.
    support=np.maximum(observed,a*confirmed)
    radius=max(2,round(.105*unit))
    kernel=np.ones((radius+1,max(3,round(.042*unit))),np.uint8)
    mid=kernel.shape[1]//2
    upper=cv2.dilate(support,kernel,anchor=(mid,radius))
    lower=cv2.dilate(support,kernel,anchor=(mid,0))
    bridge=np.minimum(upper,lower)*brow*smooth((span-34.)/33.)
    candidate=np.maximum(observed,bridge)
    anchor=(a>.72)|(candidate>.54)
    _,islands=cv2.connectedComponents(anchor.astype(np.uint8),8)
    ids=np.unique(islands[confirmed])
    candidate*=np.isin(islands,ids[ids>0])
    # A single dark stroke cannot independently seed a new lock.
    increase=candidate-a
    count,labels,stats,_=cv2.connectedComponentsWithStats((increase>.10).astype(np.uint8))
    # A brow or a narrow lash can match a dark lock. Reject a proposal
    # supported primarily by the interpolation itself, or by just one line.
    area=stats[:,4]
    painted=np.bincount(labels[clean],minlength=count)
    registered=np.bincount(labels[a>.035],minlength=count)
    keep=(area>=max(7,.003*unit**2))&(painted>.56*area)
    keep&=(registered>.51*area)|(area>.014*unit**2)
    keep&=(stats[:,3]>=max(3,.072*unit))
    keep[0]=False
    candidate*=keep[labels]
    accept=candidate>a
    if accept.any():
        pigment=np.where(clean[:,:,None],original,color)
        hair[accept,:3]=np.rint(pigment[accept]).clip(0,255)
        hair[accept,3]=np.rint(255*candidate[accept]).clip(0,255)
    return candidate


def _chroma(rgb):
    return rgb-rgb.mean(2,keepdims=True)


def _fringe_ink(original,face,paint,a,clear,skin_zone,margin,d):
    """Measure the skin-to-hair transition, keeping a dark stroke on its hair side."""
    skin=face[:,:,:3]
    axis=paint-skin
    # Suppress value changes from blush, cast shadows and dark line work.
    # Fall back to value where pigment and skin have similar chroma.
    colour=_chroma(axis)
    chroma=np.linalg.norm(colour,axis=2)
    axis=colour+axis.mean(2,keepdims=True)*(.035+.78*(1.-smooth((chroma-5.)/15.)))[:,:,None]
    norm=np.maximum(1.,np.sum((paint-skin)*axis,axis=2))
    f=np.sum((original-skin)*axis,axis=2)/norm
    contrast=smooth((np.sqrt(norm)-6.)/9.)
    # Detect the narrow dark trough in the original ink, without assuming
    # pure black. Disallow isolated freckles and an adjacent eyelid.
    value=original.mean(2)
    ridge=_blur(value,max(1.2,.027*d))-value
    ink=smooth((ridge-3.)/15.)*smooth((skin.mean(2)-value-5.)/16.)
    inside=smooth((_blur(f.clip(0,1),.62)-.26)/.38)
    close=cv2.dilate(inside,np.ones((3,3),np.uint8))
    ink*=clear*close
    matte=np.maximum(inside,ink)
    # A dark eye visible through pale hair is not a hole. Carve a parting
    # only if the gap leads to exposed skin or exists in the original cut.
    _,void=cv2.connectedComponents((matte<.5).astype(np.uint8),8)
    exterior=np.zeros(void.max()+1,bool)
    exterior[void[a<.32]]=True
    exterior[0]=True
    matte[~exterior[void]]=1.
    core=smooth((_blur(a,max(.76,d*.026))-.60)/.31)
    matte=np.maximum(matte,core*(1.-clear))
    # In a protected eye region only allow the existing lock to contract.
    matte=np.minimum(matte,np.maximum(clear,smooth((a-.24)/.52)))
    # The feature exclusion is absolute for colour sampling. Where a cut
    # meets an eye, geometry can still be trimmed using local chroma alone.
    zone=skin_zone*smooth((face[:,:,3]-182.)/60.)*smooth((margin-.18)/.6)
    # Residual skin colour from the face plate may be a stronger signal
    # than the actual pigment difference. Shrink ambiguous observations
    # towards the independently separated coverage, not a binary decision.
    separation=np.linalg.norm(paint-skin,axis=2)
    trust=smooth((separation-16.)/28.)
    trust*=smooth((chroma-3.)/12.)*.55+.45
    prior=fair_curve(a,float(np.clip(.010*d,.60,1.35)))
    prior=smooth((prior-.25)/.46)
    # Preserve tapered tips, but require agreement along the stroke before
    # cutting across an existing lock at an eyelid or a specular reflection.
    outlier=abs(matte-prior)
    stable=_blur(outlier,max(.83,min(2.,.015*d)))
    trust*=1.-.77*smooth((outlier-.35)/.55)*(1.-smooth((stable-.16)/.36))
    matte=prior+trust*(matte-prior)
    matte=fair_curve(matte,float(np.clip(.008*d,.43,1.36)))
    matte=smooth((matte-.23)/.51)
    zone*=contrast
    return matte,zone,ink


def _continue_paint(original, base, matte, a, visible, zone, d):
    """Advect pigment and fine strokes through a short brow occlusion.

    Both ends must land on observed hair. Never read skin, lashes or the
    brow itself to fill this band. A longer or uncertain gap retains the
    independent separated hair texture.
    """
    hole=(visible<.97)&(zone>.5)&(a>.02)
    y,x=np.where(hole)
    if not len(y):
        return base
    sample=_blur(original.mean(2),max(.52,.005*d))
    gx=cv2.Sobel(sample,cv2.CV_32F,1,0)
    gy=cv2.Sobel(sample,cv2.CV_32F,0,1)
    strength=np.minimum(1.,(66.**2)/(gx*gx+gy*gy+1.))*(visible>.97)
    radius=max(1.2,.066*d)
    xx=_blur(gx*gx*strength,radius)[y,x]
    xy=_blur(gx*gy*strength,radius)[y,x]
    yy=_blur(gy*gy*strength,radius)[y,x]
    alignment=smooth((xx/(xx+yy+1.)-.19)/.41)
    slope=np.clip(-xy/(xx+5.),-1.45,1.45).astype(np.float32)
    steps=np.arange(1,max(5,round(.21*d))+1,dtype=np.float32)
    support=(visible>.96)&(a>.67)&(matte>.60)
    safe_ink=support.astype(np.uint8)
    for start in range(0,len(x),12288):
        sl=slice(start,start+12288)
        px,py=x[sl],y[sl]
        def ray(sign):
            u=(px[:,None]+slope[sl,None]*steps*sign).astype(np.float32)
            v=(py[:,None]+sign*steps).astype(np.float32)
            seen=cv2.remap(visible,u,v,cv2.INTER_LINEAR)>.96
            idx=(np.arange(len(px)),np.argmax(seen,1))
            sx,sy=u[idx][:,None],v[idx][:,None]
            points=cv2.remap(original,sx,sy,cv2.INTER_LINEAR)[:,0]
            safe=cv2.remap(safe_ink,sx,sy,cv2.INTER_NEAREST)[:,0]>0
            return points,idx[1]+1,seen.any(1)&safe
        above,up,top=ray(-1)
        below,down,bottom=ray(1)
        length=up+down
        weight=top*bottom*(1.-smooth((length-.15*d)/max(2.,.11*d)))
        weight*=.64+.36*alignment[sl]
        proposed=above+(below-above)*(up/length)[:,None]
        weight*=1.-smooth((np.linalg.norm(above-below,axis=1)-46.)/76.)
        anchor=base[py,px]
        shift=proposed-anchor
        base[py,px]=anchor+weight[:,None]*shift.clip(-52.,42.)
    return base


def _crossing_ink(original,clear,a,d):
    """Only continue narrow ink ridges rooted in exposed hair above a feature."""
    lum=original.mean(2)
    sigma=max(.8,.021*d)
    ridge=cv2.GaussianBlur(lum,(0,0),sigma,sigmaY=.52)-_blur(lum,.52)
    gx=cv2.Sobel(lum,cv2.CV_32F,1,0)
    gy=cv2.Sobel(lum,cv2.CV_32F,0,1)
    xx=_blur(gx*gx,sigma)
    yy=_blur(gy*gy,sigma)
    vertical=smooth((xx/(xx+yy+1.)-.37)/.41)
    candidate=(ridge>1.5)&(vertical>.12)&(a>.30)
    # Propagate down the stroke. A lash, a glint or an isolated pupil
    # inside the exclusion cannot start a new line on the hair texture.
    root=candidate&(clear>.95)&(a>.91)
    for row in range(1,len(root)):
        prev=root[row-1]
        link=prev.copy()
        link[1:]|=prev[:-1]
        link[:-1]|=prev[1:]
        root[row]|=candidate[row]&link
    return np.minimum(39.,1.8*ridge.clip(0)*vertical)*root


def _hair_extension(original, a, direct, d):
    """Follow an exposed lock into the next occluded band in head space."""
    visible=(direct>.79)&(a>.87)
    h,w=a.shape
    if min(h,w)<3 or not visible.any():
        return original, np.zeros_like(direct)
    # Respect edge derivatives only if the whole stencil belongs to the lock.
    exposed=cv2.erode(visible.astype(np.uint8),np.ones((5,5),np.uint8))
    lum=_blur(original.mean(2),.78)
    gx=cv2.Sobel(lum,cv2.CV_32F,1,0)*exposed
    gy=cv2.Sobel(lum,cv2.CV_32F,0,1)*exposed
    # Robust estimate of horizontal advance for one row of descent.
    evidence=gx*gx+gy*gy
    weight=1./np.maximum(1.,evidence/6500.)
    radius=max(1.5,.09*d)
    ax=cv2.Sobel(a,cv2.CV_32F,1,0)*90.
    ay=cv2.Sobel(a,cv2.CV_32F,0,1)*90.
    strength=_blur(gx*gx*weight+ax*ax,radius)
    slope=(-_blur(gx*gy*weight+ax*ay,radius)/np.maximum(3.,strength)).clip(-.78,.78)
    # Extrapolate the tangent into unsupported rows before tracing. Do not
    # take new directions from the garment or bend every strand to vertical.
    xx=np.arange(w,dtype=np.float32)
    sx=np.zeros((w,),np.float32)
    decay=np.exp(-1./max(1.,1.28*d))
    provenance=np.zeros((w,4),np.float32)
    paint=np.zeros_like(original)
    confidence=np.zeros_like(direct)
    for y in range(h):
        incoming=xx-sx
        ix=incoming.astype(np.int32).clip(0,w-2)
        share=(incoming-ix).clip(0.,1.)[:,None]
        a0=provenance[ix]
        a1=provenance[ix+1]
        provenance=a0+(a1-a0)*share
        # The first three channels are premultiplied by transported mass.
        cur=visible[y]
        provenance[cur,:3]=original[y,cur]
        provenance[cur,3]=1.
        confidence[y]=provenance[:,3]
        paint[y]=provenance[:,:3]/np.maximum(.01,provenance[:,3:])
        inherited=sx[ix]+(sx[ix+1]-sx[ix])*share[:,0]
        sx=inherited+(slope[y]-inherited)*(np.clip(strength[y]/290.,0.,1.)*np.clip(.8*exposed[y]+.095,0.,1.))
        sx=cv2.GaussianBlur(sx[None,:],(0,1),.66)[0]
        # Do not carry colour through a real split between tails.
        provenance*=decay*np.clip(a[y,:,None]*4.,0.,1.)
    return paint,smooth((confidence-.31)/.45)


def _rear_paint(original,coat,clear,uncovered,d):
    """Continue the local colour through a moving overlap, never copy the occluder."""
    rgb=coat[:,:,:3]
    a=coat[:,:,3]/255.
    # Pale shirts can have nearly the same hue as hair. Do not recover a
    # stroke from the reference merely because the two pigments agree.
    direct=clear*uncovered*smooth((a-.71)/.28)*(1.-smooth((np.abs(original-rgb).mean(2)-58.)/50.))
    local,s=_local_mean(original,direct,max(2.,.24*d))
    hidden=smooth((s-.014)/.16)*smooth((a-.40)/.45)
    bias=_chroma(local)-_chroma(rgb)
    lift=np.clip((local-rgb).mean(2,keepdims=True),-32,32)
    backing=rgb+np.clip(bias,-14,14)+.30*lift
    continuation,strength=_hair_extension(original,a,direct,d)
    stretch=smooth((a-.12)/.53)*(1.-direct)*strength
    residual=.78*hidden*(1.-direct-stretch)
    trust=direct+stretch+residual
    paint=(original*direct[:,:,None]+continuation*stretch[:,:,None]+
           backing*residual[:,:,None])/np.maximum(.001,trust[:,:,None])
    paint[trust<.001]=rgb[trust<.001]
    # Smoothly leave the high-resolution patch at its limits.
    h,w=a.shape
    sy,sx=np.ogrid[:h,:w]
    border=np.minimum(np.minimum(sx,w-1-sx),np.minimum(sy,h-1-sy))
    trust*=smooth(border.astype(np.float32)/max(2.,.16*d))
    return paint.clip(0,255),trust


class StrandGuide:
    """Recover fine lines from a registered crop, in unmoving head coordinates.

    A skin/hair mixture at a fringe tip contains information that the smaller
    segmentation lost. Estimate it once, then sample it on each lock's UVs.
    The source is never rendered as a layer or sent through SR as a whole.
    """
    def __init__(self,src,box,visible,hair,skin,unit,zone=None,protected=None):
        self.box=box
        l,t,r,b=box
        h,w=src.shape[:2]
        self.density=(w/(r-l),h/(b-t))
        d=unit*self.density[0]
        def crop(a):
            return cv2.resize(a[t:b,l:r].astype(np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
        original=src.astype(np.float32)
        clear=np.clip(crop(visible),0,1)
        # Fade to the separated artwork before reaching the eyelid mask.
        distance=cv2.distanceTransform((clear>.2).astype(np.uint8),cv2.DIST_L2,5)
        safe=clear*smooth(distance/max(1.5,.09*d))
        coat=crop(hair)
        a=coat[:,:,3]/255.
        core=smooth((a-.86)/.13)*clear
        sigma=max(1.5,.155*d)
        mass=_blur(core,sigma)
        paint=_blur(original*core[:,:,None],sigma)/np.maximum(.001,mass[:,:,None])
        trusted=smooth((mass-.009)/.091)
        # Use registered ink for the shape even when the low-resolution
        # separator has blunted the end or filled the gap between two tips.
        soft_clear=crop(zone) if zone is not None else clear
        matte=np.zeros_like(a)
        opacity=np.zeros_like(a)
        if skin is not None:
            face=crop(skin)
            radius=max(1,round(.18*d))
            brush=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,)*2)
            margin=cv2.morphologyEx(a,cv2.MORPH_GRADIENT,brush)
            matte,opacity,ink=_fringe_ink(original,face,paint,a,clear,soft_clear,margin,d)
            opacity*=trusted
            # Keep enclosed highlights. Reject detached flecks where no lock
            # supplies support, even if the source contains dark eye detail.
            _,labels,stats,_=cv2.connectedComponentsWithStats((matte>.45).astype(np.uint8),8)
            speck=stats[:,4]<max(4,.0015*d*d)
            speck[0]=False
            matte[speck[labels]]=0.
            holes=fill_pinholes(matte*255.,d)
            matte[holes & (a>.72)]=1.
            if protected is not None:
                # Respect the same lock ownership during high-resolution
                # contour fitting as in the initial cut. Never grow the cut.
                matte=np.maximum(matte,np.minimum(a,crop(protected)))
            diff=np.mean(np.abs(original-coat[:,:,:3]),axis=2)
            interior=safe*smooth((a-.66)/.28)*(1.-smooth((diff-38.)/53.))
            stroke=opacity*clear*np.maximum(ink,smooth((matte-.26)/.63))
            interior=np.maximum(interior,stroke)
            # Extend this lock's own colour into the excluded eye band
            # instead of amplifying the model's skin-coloured residuals.
            line=_crossing_ink(original,clear,a,d)
            under=soft_clear*trusted*(1.-clear)*smooth((a-.12)/.65)
            under*=np.maximum(opacity,smooth(line/6.))
            tone=paint+np.clip((coat[:,:,:3]-paint).mean(2,keepdims=True),-6,6)
            tone-=line[:,:,None]
            tone=_continue_paint(original,tone,matte,a,clear,soft_clear*trusted,d)
            original=original*clear[:,:,None]+tone*(1.-clear[:,:,None])
            interior=np.maximum(interior,under)
        elif zone is not None:
            original,interior=_rear_paint(original,coat,clear,soft_clear,d)
        else:
            interior=safe*smooth((a-.72)/.24)
        # Sharpen existing brushwork only. An edge with no detail remains flat.
        high=original-_blur(original,max(.62,.011*d))
        original=np.clip(original+.32*high.clip(-26,26),0,255)
        self.paint=np.dstack((original,interior)).astype(np.float32)
        self.shape=np.dstack((matte,opacity)).astype(np.float32)

    def project(self,piece,w,h):
        l,t,r,b=self.box
        x,y=piece["x"],piece["y"]
        ph,pw=piece["rgba"].shape[:2]
        if x>=r or x+pw<=l or y>=b or y+ph<=t:
            return None
        kx,ky=self.density
        sx,sy=kx*pw/w,ky*ph/h
        m=np.array([[sx,0,(x-l)*kx+.5*(sx-1)],[0,sy,(y-t)*ky+.5*(sy-1)]])
        def aligned(a):
            return cv2.warpAffine(a,m,(w,h),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
        return aligned(self.paint),aligned(self.shape).clip(0,1)


def keep_rooted(alpha,original,confidence):
    """Remove only newly opaque islands in a cut's faint overlap margin."""
    count,ids=cv2.connectedComponents((alpha>71).astype(np.uint8),8)
    if count<=2:
        return
    anchored=np.bincount(ids[original>=96],minlength=count)>0
    if not anchored[1:].any():
        return
    touched=np.bincount(ids[confidence>.25],minlength=count)>0
    loose=touched & ~anchored
    loose[0]=False
    if loose.any():
        # Include the antialiasing skirt but never erase a neighbouring cut.
        skirt=cv2.dilate(loose[ids].astype(np.uint8),np.ones((5,5),np.uint8))
        alpha[(skirt!=0) & ((ids==0)|loose[ids]) & (original<96)]=0


def remove_detached_haze(alpha,original):
    """Drop weak remnants cut loose by the rebuilt silhouette.

    Work within a single lock, after SR, not on the assembled portrait.
    A fine tip can have arbitrarily low coverage if it still joins the
    strand. Keep isolated opaque strokes and uniformly translucent paint.
    """
    if not np.any(alpha>=144):
        return 0
    count,ids=cv2.connectedComponents((alpha>=3).astype(np.uint8),8)
    if count<=2:
        return 0
    anchored=np.bincount(ids[(alpha>=144)|(original>=128)],minlength=count)>0
    area=np.bincount(ids.ravel(),minlength=count)
    faint=np.bincount(ids[alpha<32],minlength=count)
    # A broken halo consists mostly of low opacity dots. An intentional
    # separate line usually has a consistent core even if it is narrow.
    residue=(~anchored) & (2*faint>area)
    residue[0]=False
    if not residue.any():
        return 0
    drop=residue[ids]
    skirt=cv2.dilate(drop.astype(np.uint8),np.ones((3,3),np.uint8))
    alpha[drop | ((ids==0)&(skirt>0))]=0
    return int(residue.sum())


def stroke_support(a,unit):
    """Locate narrow, connected brush strokes in a coverage matte.

    A wisp can be narrower than the PSF of the silhouette filter. At a
    junction the nearby heavy lock was enough to switch that filter on,
    cutting a visible line halfway along its length. Look for a ridge with
    *two* clear sides, never just the boundary of the main mass. Require
    persistence along the tangent to exclude dust and background stipple.
    """
    radius=int(np.clip(round(.026*unit),2,6))
    h,w=a.shape
    pad=np.pad(a,radius,mode="edge")
    def tap(x,y):
        return pad[radius+y:radius+y+h,radius+x:radius+x+w]
    score=np.zeros_like(a)
    for x,y in ((1,0),(0,1),(1,1),(1,-1)):
        wall=np.maximum(tap(radius*x,radius*y),tap(-radius*x,-radius*y))
        along=np.minimum(tap(y,-x),tap(-y,x))
        np.maximum(score,np.minimum(a-wall,along),out=score)
    mask=(score>.085).astype(np.uint8)
    # A weak link between two sections of the same line is still a link.
    linked=cv2.dilate(mask,np.ones((3,3),np.uint8))
    n,ids,stats,_=cv2.connectedComponentsWithStats(linked,8)
    long=(np.max(stats[:,2:4],axis=1)>=max(6,.065*unit))
    long[0]=False
    if n==1 or not np.any(long):
        return np.zeros_like(a)
    weight=smooth((score-.065)/.16)*long[ids]
    return _blur(cv2.dilate(weight,np.ones((3,3),np.uint8)),.57)


class Contour:
    """A common exterior field, with independent paint and alpha on every cut."""
    def __init__(self,rgba,unit,skin=None,rear_ref=None,ink=45,protected=None):
        self.ink=ink
        self.protected=protected
        self.unit=unit
        self.hair=rgba
        self.skin=skin
        self.guide=None
        alpha=rgba[:,:,3]
        rgb=rgba[:,:,:3]
        missing=fill_pinholes(alpha,unit,rear_ref)
        self.filled=int(missing.sum())
        self.detached=0
        if self.filled:
            rgb[missing]=_nearest(rgb,(alpha>148)&~missing)[missing]
            alpha[missing]=255
        a=alpha.astype(np.float32)/255.
        # Use a low-pass occupancy field as an implicit curve. The fine
        # coverage ramp is evaluated at atlas resolution, after SR.
        sigma=float(np.clip(.0175*unit,.66,2.8))
        field=fair_curve(a,sigma)
        self.strokes=stroke_support(a,unit)
        self.edge_tone=None
        rim=cv2.distanceTransform((alpha>=140).astype(np.uint8),cv2.DIST_L2,5)
        core=(rim>=max(1.8,.067*unit))&(a>.89)
        if core.any():
            clean=_nearest(rgb,core)
            # Avoid copying a distant lock over an airy, disconnected wisp.
            reach=cv2.distanceTransform((~core).astype(np.uint8),cv2.DIST_L2,5)
            near=1.-smooth((reach-.09*unit)/max(2.,.11*unit))
            blend=near*(1.-smooth((rim-.022*unit)/max(1.1,.054*unit)))
            if skin is not None:
                # Sample this portrait's own skin and hair, including pale
                # silver / pastel hair where luminance is a poor classifier.
                dermis=skin[:,:,:3].astype(np.float32)
                delta=clean-dermis
                t=np.sum((clean-rgb)*delta,axis=2)/np.maximum(64.,np.sum(delta*delta,axis=2))
                mix=smooth((t-.18)/.54)*(skin[:,:,3]/255.)*near
                blend=np.maximum(.55*blend,mix*(1.-smooth((rim-.06*unit)/(.085*unit))))
                # Remove a skin-coloured fringe even if it came from a
                # very light original layer. Estimate chroma from adjacent
                # roots of this colour instead of imposing a palette.
                deep=(rim>max(2.5,.11*unit)).astype(np.float32)
                radius=max(1.75,.135*unit)
                coverage=_blur(deep,radius)
                tone=_blur(rgb*deep[:,:,None],radius)/np.maximum(.001,coverage[:,:,None])
                difference=tone-dermis
                color=difference-difference.mean(2,keepdims=True)
                support=smooth((np.linalg.norm(color,axis=2)-5.)/17.)*smooth(coverage/.095)
                support*=1.-smooth((rim-.055*unit)/(.18*unit))
                support*=skin[:,:,3]/255.
                self.spill=support.astype(np.float32)
                if protected is not None:
                    blend*=1.-protected
                    support*=1.-protected
                self.edge_tone=(tone.astype(np.float32),support.astype(np.float32))
            else:
                blend*=.42
            blend*=a>0
            rgb[:]=np.rint(rgb+(clean-rgb)*blend[:,:,None]).clip(0,255)
        # Preserve thin flyaways if there is no neighbouring opaque mass.
        thick=cv2.dilate(field,np.ones((5,5),np.uint8))
        self.solid=smooth((thick-.43)/.38).astype(np.float32)
        self.field=field
        self.sigma=sigma
        self.opacity=np.zeros_like(a)

    def register(self,piece):
        # Optical density is additive under alpha compositing. Normalize
        # the shares after cut overlaps have been assigned.
        box=self._box(piece)
        self.opacity[box]+=self._density(piece)

    @staticmethod
    def _box(piece):
        x,y=piece["x"],piece["y"]
        h,w=piece["rgba"].shape[:2]
        return np.s_[y:y+h,x:x+w]

    @staticmethod
    def _density(piece):
        return -np.log(np.maximum(1.,255.-piece["rgba"][:,:,3].astype(np.float32))/255.)

    def texture(self,piece,sample):
        """Pass this cut's own exposed strokes to its independent SR invocation."""
        h,w=sample.shape[:2]
        projection=self.guide.project(piece,w,h) if self.guide else None
        if projection is None:
            return sample
        paint,shape=projection
        matte,confidence=shape.transpose(2,0,1)
        alpha=sample[:,:,3].astype(np.float32)/255.
        trust=paint[:,:,3].clip(0,1)*smooth((alpha-.05)/.48)
        if not trust.any():
            return sample
        out=sample.copy()
        rgb=sample[:,:,:3].astype(np.float32)
        rgb+=(paint[:,:,:3]-rgb)*trust[:,:,None]
        out[:,:,:3]=np.rint(rgb).clip(0,255)
        # Limit coverage here to the stroke's original support. Its final
        # outer edge is reconciled with the neighbouring cuts after SR.
        out[:,:,3]=np.rint(255.*alpha*(1.-confidence*(1.-matte)))
        return out

    def finish(self,piece,high):
        """Draw one continuous outer ink line, never an outline on each seam."""
        h,w=high.shape[:2]
        def sample(a,mode=cv2.INTER_CUBIC):
            return cv2.resize(a,(w,h),interpolation=mode)
        box=self._box(piece)
        field=sample(self.field[box])
        band=sample(self.solid[box],cv2.INTER_LINEAR)
        # Avoid painting into a different lock. Give partly transparent
        # antialiasing pixels their share of this same silhouette.
        share=sample(self._density(piece),cv2.INTER_LINEAR)/np.maximum(.0001,sample(self.opacity[box],cv2.INTER_LINEAR))
        # Convert local coverage to a distance in source pixels near the rim.
        dist=(field-.46)*(2.55*self.sigma)
        line_width=max(.15,.0046*self.unit)
        aa=max(.118,.54*piece["rgba"].shape[1]/w)
        target=smooth(.5+dist/(2.*aa))
        guided=self.guide.project(piece,w,h) if self.guide else None
        if guided is not None:
            paint,shape=guided
            matte,confidence=shape.transpose(2,0,1)
            # Keep the subpixel tips. Fair them along, not across, their edges.
            radius=max(.54,.28*w/piece["rgba"].shape[1])
            matte=smooth((fair_curve(matte,radius)-.30)/.42)
            target+=confidence*(matte-target)
        strokes=self.strokes[box]
        if strokes.any():
            # Supersample the measured support, keeping the owner's optical
            # share. Do not add an extra stroke on top of two moving layers.
            original=sample(self.hair[box][:,:,3].astype(np.float32)/255.).clip(0.,1.)
            strength=sample(strokes,cv2.INTER_LINEAR)
            if guided is not None:
                strength*=1.-confidence*(1.-matte)
            ridge=original+.37*original*(1.-original)
            target+=strength*np.maximum(0.,ridge-target)
        cut=1.-np.maximum(.00001,1.-target)**np.clip(share,0.,1.)
        # Only replace outer coverage. Preserve the optical overlap on
        # interior cuts, particularly where several locks cross the crown.
        factor=band*(1.-smooth((dist-.42)/max(.62,line_width)))
        if guided is not None:
            factor=np.maximum(factor,confidence)
        if strokes.any():
            factor=np.maximum(factor,strength)
        high[:,:,3]+=factor*(255.*cut-high[:,:,3])
        ink=np.exp(-.5*((dist-.47*line_width)/(.50*line_width))**2)*band
        rgb=high[:,:,:3]
        # A new subpixel coverage sample may fall just beyond the last
        # opaque texel. Extend this cut's paint before drawing the ink.
        weak=(high[:,:,3]>1)&(sample(piece["rgba"][:,:,3],cv2.INTER_LINEAR)<38)
        if guided is not None:
            weak|=(high[:,:,3]>1)&(sample(piece["rgba"][:,:,3],cv2.INTER_LINEAR)<100)&(confidence>.3)
        if weak.any() and (piece["rgba"][:,:,3]>95).any():
            plate=piece["rgba"]
            rgb[weak]=sample(_nearest(plate[:,:,:3],plate[:,:,3]>95),cv2.INTER_LINEAR)[weak]
        if self.edge_tone is not None:
            tone,amount=self.edge_tone
            if amount[box].max()>.01:
                tint=sample(tone[box],cv2.INTER_LINEAR)
                delta=tint-rgb
                # Correct the colour cast and preserve the line luminance.
                y=delta.mean(2,keepdims=True)
                rgb+=sample(amount[box],cv2.INTER_LINEAR)[:,:,None]*(delta-.69*y)
        support=sample(piece["rgba"][:,:,3],cv2.INTER_LINEAR)
        if guided is not None:
            keep_rooted(high[:,:,3],support,confidence)
            trust=paint[:,:,3].clip(0,1)
            # Constrain the upscaled paint to the measured hue and the
            # registered stroke. Keep only bounded, local SR detail.
            delta=paint[:,:,:3]-rgb
            detail=delta.mean(2,keepdims=True)
            # Keep crisp high-resolution strokes; limit local luminance
            # error and correct the colour from the measured surface.
            contrast=.59 if piece.get("sr") else .14
            rgb+=trust[:,:,None]*(.94*delta-contrast*detail.clip(-32,32))
            ink*=1.-confidence
            # At a recovered point follow the new edge, never leave a
            # second line at the position of the original rounded cut.
            # An opaque lock must receive zero rim shading, even directly
            # above a protected eye. Trace inside the recovered silhouette.
            inside=cv2.distanceTransform((matte>.5).astype(np.uint8),cv2.DIST_L2,5)
            width=max(1.,1.24*line_width*w/piece["rgba"].shape[1])
            depth=np.maximum(0.,inside-.5)+matte-.5
            rim=(1.-smooth((depth-.33*width)/max(.92,width)))*smooth(matte/.48)
            ink+=1.15*_blur(rim,.52)*confidence
        # A contour pixel sampled through a skin matte is already a blend.
        # Moving it a second time exposes a skin-coloured outline even when
        # the hair texture is opaque. Estimate the pigment again on this
        # lock's final texels, independently from the geometry protection.
        if self.edge_tone is not None and self.skin is not None:
            strength=sample(self.spill[box],cv2.INTER_LINEAR)
            if strength.max()>.01:
                tone=sample(self.edge_tone[0][box],cv2.INTER_LINEAR)
                background=sample(self.skin[box][:,:,:3].astype(np.float32),cv2.INTER_LINEAR)
                delta=tone-background
                vector=_chroma(delta)
                length=np.sqrt(np.sum(vector**2,axis=2))
                k=np.sum((rgb-background)*vector,axis=2)/np.maximum(36.,length*length)
                fit=_chroma(rgb-background-k[:,:,None]*delta)
                err=np.linalg.norm(fit,axis=2)
                weight=strength*smooth((length-7.)/15.)
                weight*=1.-smooth((k-.16)/.65)
                weight*=1.-smooth((err-10.-length*.33)/30.)
                value=(tone-rgb).mean(2,keepdims=True)
                shift=tone-rgb-value
                rgb+=weight[:,:,None]*(shift+.88*np.minimum(0.,value+.08*abs(delta.mean(2,keepdims=True))))
        tint=rgb*np.array([.38,.33,.44],np.float32)
        rgb+=(tint-rgb)*np.minimum(.9,(self.ink/100.)*ink[:,:,None])
        self.detached+=remove_detached_haze(high[:,:,3],support)


def recover_iris(parts,eyes):
    """Recover the pupil in tiny, heavily occluded, unsplit irises.

    Reuse only a compatible, clearly visible iris of the same portrait.
    Transport its interior detail without mirroring the gaze, changing the
    lens outline, or touching the independent lid, glint or pupil controls.
    """
    coverage={e["side"]:e["coverage"] for e in eyes}
    if not coverage:
        return None
    side=max(coverage,key=coverage.get)
    other="R" if side=="L" else "L"
    if coverage[side]<.55 or coverage.get(other,0.)>.22:
        return None
    by_name={q["name"]:q for q in parts}
    if any(k.startswith(("pupil","eyeLight")) for k in by_name):
        return None
    dest=by_name.get("iris"+side)
    src=by_name.get("iris"+other)
    if not src or not dest or not all("texels" in q for q in (src,dest)):
        return None
    def describe(q):
        raw=q["rgba"]
        a=raw[:,:,3]>165
        if a.sum()<14:
            return None
        _,_,w,h=cv2.boundingRect(a.astype(np.uint8))
        return np.median(raw[a,:3],axis=0),w,h
    left,right=describe(dest),describe(src)
    if left is None or right is None:
        return None
    color,w,h=left
    donor,dw,dh=right
    if (min(w,h)>16 or not .72<w/dw<1.38 or not .72<h/dh<1.38
            or np.linalg.norm((color-color.mean())-(donor-donor.mean()))>19
            or abs(color.mean()-donor.mean())>38):
        return None
    lens=dest["texels"]
    H,W=lens.shape[:2]
    other_lens=cv2.resize(src["texels"],(W,H),interpolation=cv2.INTER_CUBIC)
    y,x=np.ogrid[:H,:W]
    distance=np.hypot((x+.5)/W-.5,(y+.5)/H-.5)
    inside=(distance<.173)&(lens[:,:,3]>225)&(other_lens[:,:,3]>225)
    if inside.sum()<32:
        return None
    def contrast(rgba):
        gray=rgba[:,:,:3].mean(2)
        return np.percentile(gray[inside],80)-np.percentile(gray[inside],15)
    if contrast(other_lens)<max(34.,1.22*contrast(lens)):
        return None
    amount=smooth((.355-distance)/.122)*smooth((other_lens[:,:,3].astype(float)-165)/80)
    amount*=smooth((lens[:,:,3].astype(float)-165)/80)
    rgb=lens[:,:,:3].astype(float)
    detail=other_lens[:,:,:3]+(color-donor)
    lens[:,:,:3]=np.rint(rgb+amount[:,:,None]*(detail-rgb)).clip(0,255)
    return side


def prepare(images,p,ref):
    p.curtains=eye_regions(images,p)
    strength=getattr(getattr(p,"options",None),"ink",45)
    return {"FrontHair":Contour(images["front hair"],p.unit,skin=images["face"],ink=strength,
                               protected=getattr(p,"front_support",None)),
            "BackHair":Contour(images["back hair"],p.unit,ink=strength,
                               rear_ref=ref[:,:,3] if ref is not None else None)}
