"""Reconcile the separated skin plates with their registered input.

Only the original alpha can authorise filling a hole at an exposed collar.
Detect a broad pigment shift on the jaw without copying any facial features.
All distances are in the current extraction, so a re-crop changes the scale.
"""
import json

import cv2
import numpy as np
from PIL import Image


def _box(alpha):
    return cv2.boundingRect((alpha>128).astype(np.uint8))


def _max_alpha(parts,region,size,keys):
    covered=np.zeros(size,np.uint8)
    for name,im in parts.items():
        if name.startswith(keys):
            np.maximum(covered,im[region][:,:,3],out=covered)
    return covered


def face_tone(parts,reference):
    """Return observed plate bias and, only on consistent evidence, repair it."""
    if "face" not in parts:
        return {}
    x,y,w,h=_box(parts["face"][:,:,3])
    if min(w,h)<28:
        return {}
    sl=np.s_[y:y+h,x:x+w]
    layer=parts["face"][sl]
    src=reference[sl]
    occupied=_max_alpha(parts,sl,(h,w),("front hair","ears","eyelash","eyewhite",
            "eyebrow","irides","nose","mouth","eyewear","earwear","headwear","objects",
            "neckwear","handwear","wink-","blush","beard","facewear"))
    valid=(layer[:,:,3]>232)&(src[:,:,3]>233)&(occupied<32)
    skin=cv2.distanceTransform(valid.astype(np.uint8),cv2.DIST_L2,5)>max(1.6,min(w,h)*.027)
    area=int(skin.sum())
    if area<max(140,.075*w*h):
        return {}
    paint=layer[:,:,:3].astype(np.float32)
    residual=src[:,:,:3].astype(np.float32)-paint
    values=residual[skin]
    bias=np.median(values,axis=0)
    length=float(np.linalg.norm(bias))
    metric=dict(samples=area,bias=np.round(bias,1).tolist())
    if length<29.:
        return metric
    delta=np.linalg.norm(residual-bias,axis=2)
    good=skin&(delta<max(18.,.43*length))
    agree=float(good.sum()/area)
    metric.update(agreement=round(agree,3))
    if agree<.61:
        return metric
    # A local reflection or a dark cast shadow does not justify changing
    # the entire base. Require agreement across both horizontal and vertical
    # parts of the visible face.
    ys,xs=np.nonzero(skin)
    if min(np.ptp(xs)/w,np.ptp(ys)/h)<.3:
        return metric
    for v in (xs,ys):
        mid=np.median(v)
        if min(good[skin][v<=mid].mean(),good[skin][v>=mid].mean())<.55:
            return metric
    # No eye, brow, contour, blush stamp or part alpha is transferred. Only
    # a slowly varying colour field observed on the interior is applied.
    sigma=max(2.,.064*min(w,h))
    def blur(img):
        return cv2.GaussianBlur(img,(0,0),sigma)
    support=blur(good.astype(np.float32))
    local=blur((residual-bias)*good[:,:,None])/np.maximum(.20,support[:,:,None])
    correction=bias+.84*local
    # Strong ink at the jaw and the shadow at the hairline retain detail.
    level=paint.mean(2)
    value=float(np.median(level[skin]))
    weight=np.clip(1.-np.maximum(0.,np.abs(level-value)-.18*value)/max(16.,.6*value),0,1)
    active=layer[:,:,3]>0
    revised=np.clip(paint+correction*weight[:,:,None],0,255)
    before=np.median(np.linalg.norm(values,axis=1))
    after=np.median(np.linalg.norm((src[:,:,:3]-revised)[skin],axis=1))
    if after>max(.4*before,12.):
        return metric
    layer[active,:3]=np.rint(revised[active]).astype(np.uint8)
    metric.update(corrected=True,before=round(float(before),2),after=round(float(after),2))
    return metric



def _pockets(neck,shirt,ref,hair,width):
    """Detect a concave bite in the neck under a movable forelock.

    Use two observed banks (neck and garment) in the same row. A cut-out
    between loose locks in open air cannot join a garment bank. Never use
    the lock's own pigment, even if that lock happens to match the skin.
    """
    if hair is None:
        return np.zeros_like(shirt,bool)
    bound=shirt>152
    n=neck[:,:,3]>184
    middle=bound.any(1)&n.any(1)
    # For each row the missing pixels must lie between a registered neck
    # and an independently observed bank of cloth, with opaque input.
    grid=np.arange(shirt.shape[1])[None,:]
    left=(grid>bound.argmax(1)[:,None])&(grid<n.argmax(1)[:,None])
    right=(grid<shirt.shape[1]-1-bound[:,::-1].argmax(1)[:,None])&(grid>shirt.shape[1]-1-n[:,::-1].argmax(1)[:,None])
    blocked=(neck[:,:,3]<152)&(shirt<132)&(ref[:,:,3]>212)
    loose=(left|right)&middle[:,None]&blocked
    keep=np.zeros_like(loose)
    if not (loose&(hair>150)).any():
        return keep
    _,labels,stats,_=cv2.connectedComponentsWithStats(loose.astype(np.uint8))
    dist=cv2.distanceTransform((~n).astype(np.uint8),cv2.DIST_L2,5)
    edge=cv2.distanceTransform((~bound).astype(np.uint8),cv2.DIST_L2,5)
    hidden=cv2.distanceTransform((hair<105).astype(np.uint8),cv2.DIST_L2,5)
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not max(8,.0015*width**2)<=area<.225*width**2 or max(w,h)>.72*width:
            continue
        zone=labels==i
        if (np.mean(hair[zone]>105)<.66 or np.max(hidden[zone])>.065*width
                or dist[zone].max()>.36*width or edge[zone].max()>.33*width):
            continue
        if np.sum(zone&(dist<3))<.14*h or np.sum(zone&(edge<3))<.14*h:
            continue
        keep|=zone
    return keep


def trim_neck_residue(parts,reference):
    """Prevent the old hood from reappearing at the neck alpha cutoff."""
    if not {"neck","topwear"}<=parts.keys():
        return 0
    x,y,w,h=_box(parts["neck"][:,:,3])
    if min(w,h)<9:
        return 0
    radius=max(2,round(.048*min(w,h)))
    region=np.s_[max(0,y-radius):y+h+radius,max(0,x-radius):x+w+radius]
    ref=reference[region]
    neck=parts["neck"][region]
    cloth=parts["topwear"][region]
    blocked=_max_alpha(parts,region,neck.shape[:2],("face","front hair","ear",
                        "handwear","arm","headwear","objects","neckwear"))
    clear=(ref[:,:,3]>232)&(blocked<9)
    residual=cv2.absdiff(neck[:,:,:3],ref[:,:,:3]).max(2)
    seed=clear&(neck[:,:,3]>150)&(residual<32)
    if seed.sum()<.045*w*h:
        return 0
    # Compare the visible source to a nearby *known skin* sample, not to a
    # fixed complexion. A necklace, shadow or garment piping stays intact.
    distance=cv2.distanceTransform((~seed).astype(np.uint8),cv2.DIST_L2,5)
    mismatch=cv2.absdiff(cloth[:,:,:3],ref[:,:,:3]).max(2)
    near=clear&(distance<=radius+1)&(cloth[:,:,3]>219)&(mismatch>29)&(neck[:,:,3]<=8)
    if not near.any():
        return 0
    from portrait_ends import _nearest
    tone=_nearest(ref[:,:,:3],seed)
    touch=near&(cv2.absdiff(tone,ref[:,:,:3]).max(2)<21)
    # Partial removal of an extended outline would strand a jagged dark line.
    # Treat a mark only if the *entire* connected discrepancy is explained.
    mask=(mismatch>29)&(cloth[:,:,3]>150)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    accepted=np.bincount(labels[touch],minlength=n)==stats[:,cv2.CC_STAT_AREA]
    accepted&=stats[:,cv2.CC_STAT_AREA]<=max(18,.012*w*w)
    accepted[np.unique(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]])]=False
    accepted[0]=False
    touch=accepted[labels]
    cloth[touch,:3]=ref[touch,:3]
    return int(touch.sum())


def release_collar_tip(parts, reference, *, protected=None):
    """Keep a narrow forelock from becoming part of the cloth silhouette.

    At the bottom of the neck a segmenter may carry a spike of shirt up
    the centre of the hair. Require actual open air on *both* sides, two
    banks of cloth below it and stronger evidence for the moving strand.
    Work before head alignment, while all the masks share one canvas.
    """
    if not {"neck", "front hair", "topwear"} <= parts.keys():
        return 0
    x, y, width, height = _box(parts["neck"][:,:,3])
    if min(width, height) < 12 or height < .47*width:
        return 0
    top = max(0, y+height-round(.84*width))
    pad = round(.68*width)
    box = np.s_[top:y+height+round(.55*width), max(0,x-pad):x+width+pad]
    cloth = parts["topwear"][box]
    hair = parts["front hair"][box]
    ref = reference[box]
    solid = cloth[:,:,3] > 110
    edge = np.where(solid.any(0), solid.argmax(0), len(cloth))
    radius = max(2, round(.16*width))
    bank = cv2.morphologyEx(edge.astype(np.float32)[None,:], cv2.MORPH_CLOSE,
                            np.ones((1,2*radius+1), np.uint8))[0]
    inside = (bank-edge > max(1.9, .04*width)).astype(np.uint8)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(inside[None,:])
    changed = 0
    for start, _, span, _, _ in boxes[1:]:
        stop = start + span
        if start <= 1 or stop+1 >= len(edge) or span < 2:
            continue
        lo = int(edge[start:stop].min())
        hi = max(edge[start-1], edge[stop])
        if hi >= len(cloth) or not max(.07*width, .78*span) < hi-lo < .5*width:
            continue
        # Exclude a real lapel or standing ruffle, including one just behind
        # an equally coloured fringe. Exterior on one side alone is not enough.
        air = ref[lo:hi,:,3] < 50
        if min(air[:,max(0,start-radius):start].any(1).mean(),
               air[:,stop:stop+radius].any(1).mean()) < .46:
            continue
        cols = np.arange(start, stop)
        line = np.interp(cols, [start-1,stop], edge[[start-1,stop]])
        if abs(line[-1]-line[0]) > .41*span:
            continue
        yy = np.arange(len(cloth))[:,None]
        cut = np.s_[:,start:stop]
        raised = (yy < line) & solid[cut]
        if raised.sum() < max(6, .0014*width*width):
            continue
        strand = hair[cut][raised]
        pixels = ref[cut][raised,:3].astype(np.int16)
        err = np.max(abs(pixels-strand[:,:3]),axis=1)
        alt = np.max(abs(pixels-cloth[cut][raised,:3]),axis=1)
        if np.mean((strand[:,3] > 70) & (err+5 < alt)) < .58:
            continue
        if protected is not None:
            # The loose point continues beyond the high-confidence matte.
            # Do not repaint its contour onto the exposed sweater at the
            # neck seam. Only shield a narrow continuation of this lock.
            near = cv2.distanceTransform((hair[:,:,3] < 55).astype(np.uint8),
                                         cv2.DIST_L2, 5) <= max(2., .074*width)
            xx = np.arange(len(edge))
            reach = round(.24*width)
            tip = near & (xx >= start-reach) & (xx < stop+reach)
            tip &= (yy >= hi-.09*width) & (yy <= hi+reach)
            diff = cv2.absdiff(cloth[:,:,:3], ref[:,:,:3]).max(axis=2)
            protected[box][tip & (diff > 12)] = True
        # Retain a subpixel lip and the inward continuation of the weave.
        fade = np.clip(yy-line+1.0, 0., 1.)
        tile = cloth[cut]
        before = tile[:,:,3].copy()
        tile[:,:,3] = np.rint(before*fade)
        tile[tile[:,:,3] == 0] = 0
        changed += int((tile[:,:,3] != before).sum())
    return changed


def seal_return(parts,reference):
    """The runtime draws the neckline over its support, the PSD above it.

    Provide a narrow return behind the animated garment only after the PSD
    has been registered and the neckline has been cleaned. Source cut-outs
    and exterior contours are excluded.
    """
    if not {"neck","topwear"}<=parts.keys():
        return 0
    neck=parts["neck"]
    shirt=parts["topwear"][:,:,3]
    x,y,w,h=_box(neck[:,:,3])
    if min(w,h)<12:
        return 0
    pad=max(2,round(.027*min(w,h)))
    region=np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    patch=neck[region]
    near=patch[:,:,3]>210
    back=shirt[region]
    d=cv2.distanceTransform((~near).astype(np.uint8),cv2.DIST_L2,5)
    ink=reference[region][:,:,3]>225
    below=(back>18)&(d<=pad)&(patch[:,:,3]<220)&ink
    if not below.any():
        return 0
    from portrait_ends import _nearest
    colors=patch[:,:,:3]
    safe=cv2.erode(near.astype(np.uint8),np.ones((5,5),np.uint8))>0
    if not safe.any():
        return 0
    pigment=_nearest(colors,safe)
    patch[below,:3]=pigment[below]
    patch[below,3]=255
    return int(below.sum())


def collar(parts,reference):
    """Restore missing neckline pixels with measured pigment, behind trim."""
    if not {"neck","face","topwear"}<=parts.keys():
        return {}
    x,y,w,h=_box(parts["neck"][:,:,3])
    fx,fy,fw,fh=_box(parts["face"][:,:,3])
    if min(w,h,fw,fh)<12 or not .095*fw<w<.87*fw:
        return {}
    l=max(0,x-round(.75*w))
    t=max(0,y+h-round(.64*w))
    sl=np.s_[t:min(len(reference),y+h+round(.82*w)),l:x+w+round(.75*w)]
    neck=parts["neck"][sl]
    shirt=parts["topwear"][sl][:,:,3]
    src=reference[sl]
    occupied=_max_alpha(parts,sl,shirt.shape,("front hair","face","ear","eyewear",
                        "handwear","arm","neckwear","objects","headwear","ribbon"))
    bare=(neck[:,:,3]<66)&(shirt<70)&(src[:,:,3]>224)&(occupied<46)
    solid=neck[:,:,3]>220
    if solid.sum()<.065*w*w:
        return {}
    swatch=np.median(neck[solid,:3],axis=0)
    distance=np.linalg.norm(src[:,:,:3]-swatch,axis=2)
    candidates=bare&(distance<64.)
    count,labels,stats,_=cv2.connectedComponentsWithStats(candidates.astype(np.uint8))
    xn=np.arange(l,l+shirt.shape[1])[None,:]
    edge=max(2,round(.038*w))
    near=cv2.distanceTransform((~solid).astype(np.uint8),cv2.DIST_L2,5)
    trim=cv2.distanceTransform((shirt<158).astype(np.uint8),cv2.DIST_L2,5)
    picked=np.zeros_like(solid)
    for i,(_,_,iw,ih,area) in enumerate(stats[1:],1):
        if area<max(16,.014*w*w) or area>1.25*w*w or iw<.12*w:
            continue
        zone=labels==i
        if (np.sum(zone&(near<=edge))<max(4,.14*w)
                or np.sum(zone&(trim<=edge))<max(4,.15*w)):
            continue
        if (np.mean(distance[zone]<34.)<.69 or
                np.mean((np.abs(xn-x-.5*w)<.76*w)[0,np.nonzero(zone)[1]])<.62):
            continue
        # Cropping at the frame itself is not a missing collar.
        if zone[-1].any() or np.median(np.nonzero(zone)[0])+t<y+h-.23*w:
            continue
        picked|=zone
    from portrait_ends import _nearest
    extend=np.zeros_like(picked)
    if picked.any():
        dist=cv2.distanceTransform((~picked).astype(np.uint8),cv2.DIST_L2,5)
        connect=(dist<=max(1.5,.016*w))&(occupied<55)&(shirt<140)&(src[:,:,3]>204)
        extend=(picked|connect)&(neck[:,:,3]<248)
        pigment=_nearest(src[:,:,:3],picked)
        neck[extend,:3]=pigment[extend]
        neck[extend,3]=255
    lock=parts.get("front hair")
    pocket=_pockets(neck,shirt,src,None if lock is None else lock[sl][:,:,3],w)
    if pocket.any():
        inside=cv2.erode((neck[:,:,3]>210).astype(np.uint8),np.ones((5,5),np.uint8))>0
        pigment=_nearest(neck[:,:,:3],inside)
        # Smooth only newly hidden paint, keeping all visible detail.
        pigment=cv2.GaussianBlur(pigment,(0,0),max(1.,.018*w))
        neck[pocket,:3]=pigment[pocket]
        neck[pocket,3]=255
    if not extend.any() and not pocket.any():
        return {}
    return dict(corrected=True,pixels=int(extend.sum()+pocket.sum()),observed=int(picked.sum()),
                under_hair=int(pocket.sum()),source_median=np.round(swatch,1).tolist())


def collar_copies(parts,reference):
    """Find a second copy of the collar riding on the head deformer.

    A hair ribbon can be at neck height too. Only suppress entire islands
    which sit across the neck, have a matching garment behind them and add
    virtually no source detail. Keep long attached ribbons and real pins.
    """
    if not {"headwear","face","neck","topwear"}<=parts.keys():
        return {}
    def _disk(r):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
    hat=parts["headwear"]
    alpha=hat[:,:,3]
    if not (alpha>94).any():
        return {}
    jaw=parts["face"][:,:,3]>132
    neck=parts["neck"][:,:,3]>128
    cloth=parts["topwear"][:,:,3]>128
    _,y,w,h=cv2.boundingRect(jaw.astype(np.uint8))
    nx,_,nw,nh=cv2.boundingRect(neck.astype(np.uint8))
    if min(h,w)<30 or nw<8 or nh<6:
        return {}
    floor=y+.83*h
    size=max(1,round(min(w,h)*.012))
    use=cv2.dilate((alpha>41).astype(np.uint8),_disk(size))
    n,ids,st,_=cv2.connectedComponentsWithStats(use)
    discard=[]
    for i in range(1,n):
        u,v,a,b,_=st[i].tolist()
        if (v<floor or v>y+h+.25*h or b>.65*h or a<.33*nw or
                u>nx+.73*nw or u+a<nx+.27*nw):
            continue
        cut=np.s_[v:v+b,u:u+a]
        pixels=(ids[cut]==i)&(alpha[cut]>122)
        if pixels.sum()<max(32,.018*w*h):
            continue
        # Alpha alone lies on overlaps. Check matching paint and colour
        # evidence against the registered original at full resolution.
        if (np.mean(cloth[cut][pixels])<.70 or np.mean(neck[cut][pixels])<.18 or
                np.mean((cloth[cut]|neck[cut]|jaw[cut])[pixels])<.935):
            continue
        opaque=pixels&cloth[cut]&(reference[cut][:,:,3]>145)
        if opaque.sum()<.66*pixels.sum():
            continue
        observed=reference[cut][opaque,:3].astype(np.int16)
        accessory=hat[cut][opaque,:3].astype(np.int16)
        backing=parts["topwear"][cut][opaque,:3].astype(np.int16)
        own=np.abs(observed-accessory).max(-1)
        other=np.abs(observed-backing).max(-1)
        delta=np.abs(accessory-backing).max(-1)
        if ((delta<30).mean()<.72 or (other<36).mean()<.56 or
                ((own+18<other)&(own<35)).mean()>.095):
            continue
        # Folds and piping should point in the same direction. Exclude
        # alpha rims, where black padding can create a spurious agreement.
        live=cv2.erode(opaque.astype(np.uint8),np.ones((5,5),np.uint8),
                       borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        if live.sum()<32:
            continue
        def gradient(image):
            gray=image[cut][:,:,:3].astype(np.float32).mean(axis=2)
            gray=cv2.GaussianBlur(gray,(3,3),.6)
            return np.stack([cv2.Sobel(gray,-1,1,0)[live],
                             cv2.Sobel(gray,-1,0,1)[live]],-1)
        line=gradient(hat)
        folds=gradient(parts["topwear"])
        energy=np.linalg.norm(line)*np.linalg.norm(folds)
        if energy<60*live.sum() or np.sum(line*folds)<.56*energy:
            continue
        discard.append(i)
    if not discard:
        return {}
    remove=np.isin(ids,discard)
    # Only reclaim antialiasing connected to the rejected paint.
    edge=cv2.dilate(remove.astype(np.uint8),_disk(size+1))>0
    remove|=edge&(alpha<=41)
    removed=int(np.count_nonzero(remove&(alpha>0)))
    hat[remove]=0
    return {"corrected":True,"collar_copies":len(discard),"pixels":removed}


def reconcile(parts,reference):
    copy=collar_copies(parts,reference)
    result=dict(face=face_tone(parts,reference),neck=collar(parts,reference))
    if copy:
        result["headwear"]=copy
    return result


def dress_returns(run,images):
    """Backfill a legacy separation only where the registered clean plate
    actually lost coverage. No colour is taken from the removed accessory.
    """
    folder=run/"pose"
    spec=folder/"manifest.json"
    bare=folder/"underpaint.png"
    full=folder/"dressed.png"
    if "topwear" not in images or not all(p.is_file() for p in (spec,full,bare)):
        return {}
    if not json.loads(spec.read_text(encoding="utf8")).get("automatic"):
        return {}
    from portrait_cutline import seal_dropped_paint
    with Image.open(full) as src,Image.open(bare) as plate:
        if src.size!=plate.size:
            return {}
        dressed=np.array(src.convert("RGBA"))
        painted=np.array(plate.convert("RGBA"))
    before=painted[:,:,3].copy()
    if not seal_dropped_paint(dressed,painted):
        return {}
    h,w=painted.shape[:2]
    H,W=images["topwear"].shape[:2]
    scale=min(W/w,H/h)
    affine=np.array([[scale,0.,(W-scale*w)/2],[0.,scale,(H-scale*h)/2]])
    supported=cv2.warpAffine((painted[:,:,3]>before).astype(np.uint8),affine,(W,H))
    radius=1+2*max(1,int(np.ceil(scale)))
    covered=cv2.dilate(supported,np.ones((radius,radius),np.uint8))>0
    result={}
    for key in ("topwear","bottomwear","handwear"):
        if key not in images or not np.any(images[key][covered,3]<235):
            continue
        tile=images[key]
        fill=tile.copy()
        # The registration alone cannot authorise a hole outside the plate.
        if not seal_dropped_paint(cv2.warpAffine(dressed,affine,(W,H)),fill,scale=min(h,w)*scale):
            continue
        changed=covered&(fill[:,:,3]>tile[:,:,3])
        if changed.any():
            tile[changed]=fill[changed]
            result[key]=dict(corrected=True,under_accessory=int(changed.sum()))
    return result


def for_export(path,parts):
    """Legacy direct PSD export stays read-only, even when correction is needed."""
    sidecar=path.with_suffix(path.suffix+".json")
    ref=path.with_suffix("")/"src_img.png"
    if not (ref.is_file() and sidecar.is_file()):
        return {}
    prior=json.loads(sidecar.read_text(encoding="utf8")).get("plate_check")
    if prior and ("headwear" not in parts or "headwear" in prior):
        return prior
    with Image.open(ref) as im:
        if im.size!=parts["face"].shape[1::-1]:
            return {}
        reference=np.asarray(im.convert("RGBA"))
        result={"headwear":collar_copies(parts,reference)} if prior else reconcile(parts,reference)
    if result.get("headwear") and parts["headwear"][:,:,3].max()<=20:
        del parts["headwear"]
    if prior:
        return {**prior,**result}
    result.update(dress_returns(path.parent,parts))
    return result


def check(run):
    """Calibrate before registration and hashing in fresh and re-used jobs."""
    from psd_tools import PSDImage
    from portrait_ends import save_plates
    path=run/"portrait.psd.json"
    ref=run/"portrait"/"src_img.png"
    if not ref.is_file() or not path.is_file():
        return {}
    meta=json.loads(path.read_text(encoding="utf8"))
    prior=meta.get("plate_check",{})
    if prior and ("headwear" not in meta.get("parts",{}) or "headwear" in prior):
        return prior
    psd=PSDImage.open(run/"portrait.psd")
    with Image.open(ref) as im:
        if im.size!=psd.size:
            return {}
        original=np.array(im.convert("RGBA"))
    data={}
    for layer in psd:
        if layer.kind!="pixel" or not layer.visible:
            continue
        canvas=Image.new("RGBA",psd.size)
        canvas.paste(layer.topil().convert("RGBA"),(layer.left,layer.top))
        data[layer.name]=np.array(canvas)
    if prior:
        result={"headwear":collar_copies(data,original)}
        if not result["headwear"]:
            return prior
    else:
        result=reconcile(data,original)
        result.update(dress_returns(run,data))
    changed={key:data[key] for key,detail in result.items() if detail.get("corrected")}
    result={**prior,**result}
    if changed:
        # Each modified layer needs the corresponding raw depth. An imported
        # art-only PSD is not eligible for rewriting.
        for key in changed:
            if key not in meta["parts"] or any(not (run/"portrait"/(key+s)).is_file()
                    for s in (".png","_depth.png")):
                return {}
        work=run/("collar-check" if prior else "paint-check")
        work.mkdir()
        meta["plate_check"]=result
        save_plates(run,work,(0,0,*psd.size),meta,changed,"pigment_repaired")
        print("Reconciled registered plates:",result,flush=True)
    return result
