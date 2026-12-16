"""Head-local fitting and articulated foreground layers for non-neutral portraits."""
import json

import cv2
import numpy as np
from PIL import Image

from export import smooth
from portrait_registration import register as _register

BODY = ["ParamBodyAngleX","ParamBodyAngleZ","ParamBreath"]
HEAD = {"back hair","front hair","headwear","ears-l","ears-r","earwear","eyewear","wink-r","wink-l",
        "mouth","nose","face",*(f"{k}-{s}" for k in ("eyelash","eyebrow","eyewhite","irides") for s in "lr")}


def recover_sclera(images, structure):
    """Recover an unsplit white plate only when two open eyes are measured.

    Small, shaded eyes can retain both original irises and lashes but only
    one patch of sclera. Never mirror the iris or replace the lash line.
    """
    keys = ("eyewhite-r", "eyewhite-l")
    if (all(k in images for k in keys) or not getattr(structure, "face_ok", False)
            or not all(k+"-"+s in images for k in ("irides","eyelash") for s in "rl")):
        return
    eyes = np.asarray(structure.eyes, float)
    axis = eyes[1]-eyes[0]
    d = np.linalg.norm(axis)
    if not np.isfinite(d) or d < 16 or axis[0] < .6*d:
        return
    axis /= d
    centers = []
    irises = []
    for eye, side in zip(eyes,"rl"):
        iris = images["irides-"+side][:,:,3] > 96
        lash = images["eyelash-"+side][:,:,3] > 80
        x,y,w,h = cv2.boundingRect(lash.astype(np.uint8))
        cy,cx = np.nonzero(iris)
        if (len(cx) < 10 or not .15*d < w < .95*d or np.ptp(cy) < .09*d
                or np.linalg.norm([cx.mean()-eye[0],cy.mean()-eye[1]]) > .24*d):
            return
        center = np.array([x+.5*(w-1), y+.5*(h-1)])
        if np.linalg.norm(center-eye) > .23*d:
            return
        centers.append(center)
        irises.append(iris)
    raw = images.get("eyewhite")
    pair = [images.get(k) for k in keys]
    if raw is not None:
        y,x = np.nonzero(raw[:,:,3] > 0)
        positions = np.column_stack((x,y))
        for i, center in enumerate(centers):
            if pair[i] is not None:
                continue
            select = np.linalg.norm(positions-center, axis=1) < .43*d
            patch = np.zeros_like(raw)
            patch[y[select],x[select]] = raw[y[select],x[select]]
            if np.mean(patch[:,:,3][irises[i]] > 80) >= .68:
                pair[i] = patch
    if all(p is None for p in pair):
        return
    for i, patch in enumerate(pair):
        if patch is not None:
            continue
        j = 1-i
        src = pair[j]
        h,w = src.shape[:2]
        widths = structure.widths
        scale = np.clip(widths[i]/max(1.,widths[j]), .86, 1.15)
        flip = scale*(np.eye(2)-2*np.outer(axis,axis))
        mat = np.column_stack((flip, centers[i]-flip@centers[j]))
        mirrored = _register(src,mat,(w,h))
        if np.mean(mirrored[:,:,3][irises[i]] > 80) < .70:
            return
        pair[i] = mirrored
    images.update(zip(keys,pair))
    images.pop("eyewhite",None)
    print("Recovered sclera using both measured open eyes",flush=True)


def recover_wink(images,structure=None):
    """See-through labels a single visible iris and sclera without a side."""
    pair=("irides","eyewhite")
    needed={"face",*pair,*(k+"-"+s for k in ("eyebrow","eyelash") for s in "rl")}
    if not needed.issubset(images) or any(k+"-"+s in images for k in pair for s in "rl"):
        return
    def box(name):
        x,y,w,h=cv2.boundingRect((images[name][:,:,3]>96).astype(np.uint8))
        return np.array([x+.5*w,y+.5*h]),w,h
    lashes=[box("eyelash-"+s) for s in "rl"]
    brows=[]
    for s in "rl":
        # Thin pale brows disappear at high thresholds. Measure their
        # whole span or the remaining inner corners will skew the roll.
        x,y,bw,bh=cv2.boundingRect((images["eyebrow-"+s][:,:,3]>20).astype(np.uint8))
        if not bw:
            return
        brows.append(np.array([x+.5*bw,y+.5*bh]))
    gap=lashes[1][0][0]-lashes[0][0][0]
    eye,w,h=box("eyewhite")
    iris,iw,ih=box("irides")
    if (gap<16 or not .13*gap<w<.8*gap or min(h,iw,ih)<3 or
            np.linalg.norm(eye-iris)>.54*w or brows[1][0]-brows[0][0]<.45*gap):
        return
    i=int(eye[0]>.5*(lashes[0][0][0]+lashes[1][0][0]))
    src,sw,_=lashes[i]
    dst,dw,_=lashes[1-i]
    if min(sw,dw)<.17*gap or np.linalg.norm(src-eye)>.4*gap:
        return
    # The closed lash sits below the normal upper rim. The two brows
    # estimate head roll independently of this change in lid height.
    axis=brows[1]-brows[0]
    axis/=np.linalg.norm(axis)
    if abs(axis[1])>.6:
        return
    reflect=np.eye(2)-2.*np.outer(axis,axis)
    # A closed fan of lashes is usually wider than the open upper lid.
    # Its projected span is a weak size cue, not an eyeball diameter.
    scale=float(np.clip(np.sqrt(dw/sw),.92,1.08))
    linear=reflect*scale
    target=dst+linear@(eye-src)
    target[1]=eye[1]+(target[0]-eye[0])*axis[1]/axis[0]
    if (structure and structure.face_ok and np.linalg.norm(structure.eyes[i]-eye)<.20*gap
            and np.linalg.norm(structure.eyes[1-i]-target)<.20*gap):
        # Eyelid closure collapses height, not orbital spacing. Transfer only
        # along the brow axis, using the observed corners to fit perspective.
        target+=.82*axis*((structure.eyes[1-i]-target)@axis)
        ratio=structure.widths[1-i]/structure.widths[i]
        scale=float(np.clip(.42*scale+.58*ratio,.82,1.18))
        linear=reflect*scale
    mat=np.column_stack([linear,target-linear@eye])
    height,width=images["face"].shape[:2]
    visible,closed="rl"[i],"lr"[i]
    parts={k:images[k] for k in pair}
    parts["eyelash"]=images["eyelash-"+visible]
    # Mirror lid anatomy only. Inverting the lens also reverses the gaze,
    # the iris tilt and the light source. Transport the original pigment
    # along the eye line, leaving a small vergence allowance at the nose.
    sign=1 if i==0 else -1
    inward=max(0.,float((iris-eye)@axis)*sign)
    fixation=target-axis*sign*min(.045*w,inward)
    lens=np.column_stack([np.eye(2)*scale,fixation-scale*eye])
    restored={k:_register(v,lens if k=="irides" else mat,(width,height)) for k,v in parts.items()}
    # Reject an out-of-frame lens rather than clipping it to a sliver.
    pigmented=restored["irides"][:,:,3]>96
    if not pigmented.any() or np.mean(restored["eyewhite"][:,:,3][pigmented]>96)<.66:
        return
    region=restored["eyewhite"][:,:,3]>96
    if not region.any() or np.mean(images["face"][:,:,3][region]>96)<.75:
        return
    images["wink-"+closed]=images["eyelash-"+closed]
    for key in pair:
        images[key+"-"+visible]=images.pop(key)
    for key,image in restored.items():
        images[key+"-"+closed]=image
    print("Retained painted wink and fitted missing open eye:",closed,flush=True)


def detach_headwear(images,p):
    # The segmenter sometimes labels the frill above the ears as a piece of
    # the dress. Split only disconnected islands, never an attached sleeve.
    if "topwear" not in images:
        return
    src = images["topwear"]
    n,labels,stats,_ = cv2.connectedComponentsWithStats((src[:,:,3]>20).astype("uint8"))
    d = p.unit
    if not any(y+h > p.chin for x,y,w,h,a in stats[1:]):
        return
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if (y+h > p.cy-.12*d or w < .33*d or area < .035*d*d or
                abs(x+w/2-p.cx)>1.7*d):
            continue
        region=cv2.dilate((labels==i).astype("uint8"),np.ones((3,3),np.uint8))>0
        cap=images.setdefault("headwear",np.zeros_like(src))
        keep=region & (cap[:,:,3]<src[:,:,3])
        cap[keep]=src[keep]
        src[region]=0


def retrieve_prop(images,source,p):
    """Preserve a large prop that vanishes during segmentation near a raised hand."""
    file=source.with_suffix("")/"src_img.png"
    if "objects" in images or not file.exists():
        return
    hands=[images[k][:,:,3] for k in ("handwear-r","handwear-l") if k in images]
    if not hands:
        return
    ref=np.asarray(Image.open(file).convert("RGBA"))
    if ref.shape != images["face"].shape or not np.any(ref[:,:,3]<16):
        return
    d=p.unit
    missing=(ref[:,:,3]>140)&(np.maximum.reduce([a[:,:,3] for a in images.values()])<70)
    n,lab,stats,_=cv2.connectedComponentsWithStats(missing.astype("uint8"))
    hand=np.maximum.reduce(hands)
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<.28*d*d or y>p.chin+.65*d or w<.74*d or abs(x+w/2-p.cx)<1.18*d:
            continue
        group=lab==i
        if not np.any((hand>100)&(cv2.dilate(group.astype("uint8"),np.ones((11,11),np.uint8))>0)):
            continue
        # Reclaim the visible prop where a hallucinated empty hand or long
        # hair lies behind it. Stop at the low edge of the observed island.
        yy,xx=np.ogrid[:p.h,:p.w]
        search=((ref[:,:,3]>40)&(abs(xx-x-w/2)<w/2+1.25*d)&
                (abs(yy-y-h/2)<h/2+.50*d)&(abs(xx-p.cx)>.86*d))
        iy,ix=np.nonzero(search)
        matches=np.zeros(len(ix),bool)
        for src in images.values():
            rgb=src[iy,ix]
            error=abs(ref[iy,ix,:3].astype(np.int16)-rgb[:,:3]).max(axis=1)
            matches|=(rgb[:,3]>76)&(error<38)
        search[iy[matches],ix[matches]]=False
        radius=max(2,round(.035*d))
        brush=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
        expanded=cv2.morphologyEx((search|group).astype("uint8"),cv2.MORPH_CLOSE,brush)
        expanded=cv2.morphologyEx(expanded,cv2.MORPH_OPEN,brush)
        _,ids=cv2.connectedComponents(expanded)
        use=np.bincount(ids[group],minlength=2)[1:].argmax()+1
        contours,_=cv2.findContours((ids==use).astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cover=cv2.drawContours(np.zeros_like(hand),contours,-1,1,-1)>0
        ob=images.setdefault("objects",np.zeros_like(ref))
        keep=(cover|group)&(ref[:,:,3]>0)
        ob[keep]=ref[keep]
    if "objects" in images:
        from portrait_contact import settle_prop
        hands=[images[k] for k in ("handwear-r","handwear-l") if k in images]
        settle_prop(images["objects"],ref,hands,d)


def raised_arms(images,frame):
    """Infer conservative gesture pivots only for clearly separated, bent arms."""
    d=frame.unit
    poses={}
    for side,key,sign in [("L","handwear-r",-1),("R","handwear-l",1)]:
        if key not in images:
            continue
        a=images[key][:,:,3]>127
        y,x=np.nonzero(a)
        if not len(y):
            continue
        top,bottom=np.percentile(y,[1,99])
        if top>frame.chin-.04*d or bottom<frame.chin+.95*d or bottom-top<2*d:
            continue
        if bottom>=.985*frame.h or sign*(np.median(x)-frame.cx)<.85*d:
            continue
        # The top of a raised hand is outside the torso. A sleeve starting at
        # the shoulder or a long partly cropped cuff shouldn't become a hand.
        tip=x[y<top+.36*d]
        if not len(tip) or sign*(np.median(tip)-frame.cx)<1.05*d:
            continue
        forearm=top+min(.40*(bottom-top),1.06*d)
        elbow=bottom-.22*d
        poses[side]=dict(elbow=np.array([np.median(x[y>elbow]),elbow]),
                         wrist=np.array([np.median(tip),forearm]),
                         angle=sign*5.,twist=-sign*4.,lift=-.075*d)
    return poses


def attach_grip(item,structure,images,joints,unit,scale,offset):
    """Accept only when the outpaint and the independently split arm agree."""
    side=item["grip"].get("side")
    if (side not in ("L","R") or structure is None or structure.linked or
            structure.joined_hands or side not in structure.arms):
        return None
    arm=structure.arms[side]
    label="handwear-r" if side=="L" else "handwear-l"
    if arm.get("touch") or label not in images or not arm.get("measured"):
        return None
    def convert(name):
        return offset+scale*np.asarray(item["grip"][name],float)
    names=["shoulder","elbow","wrist"]
    recorded=np.array([convert(name) for name in names])
    measured=np.array([arm[name] for name in names])
    target=convert("contact")
    if (not np.isfinite([*recorded,target]).all() or
            np.max(np.linalg.norm(recorded-measured,axis=1))>.46*unit):
        return None
    shoulder,elbow,wrist=measured
    x,y=np.rint(target).astype(int)
    alpha=images[label][:,:,3]
    r=max(3,round(.26*unit))
    if (not 0<=x<alpha.shape[1] or not 0<=y<alpha.shape[0] or
            not (alpha[max(0,y-r):y+r,max(0,x-r):x+r]>110).any() or
            np.linalg.norm(wrist-target)>1.85*unit):
        return None
    from portrait_grip import influence
    if influence(*target,shoulder,elbow,wrist)<.99:
        return None
    sign=-1 if side=="L" else 1
    joints[side]=dict(elbow=elbow,wrist=wrist,shoulder=shoulder,grip=target,
                      angle=sign*5.,twist=-sign*2.8,lift=-.03*unit)
    return "hand"+side,"Prop"


def automatic_attachment(role,alpha,scale,offset,frame,joints,layers=None):
    """Resolve semantic masks in body space before the head is levelled."""
    pts=cv2.findNonZero((alpha>64).astype("uint8"))
    if pts is None:
        raise ValueError("Empty automatic overlay")
    x,y,w,h=cv2.boundingRect(pts)
    if role in ("autohead","autowear") and layers and y*scale+offset[1]>frame.chin:
        # A costume bow or cuff button can have the same mask label as
        # a hair ribbon. Sample the underlying plate in original pose space.
        xy=np.rint(pts[:,0]*scale+offset).astype(int)
        def overlap(name):
            if name not in layers:
                return 0.
            layer=layers[name]
            u,v=xy.T
            valid=(u>=0)&(u<layer.shape[1])&(v>=0)&(v<layer.shape[0])
            return np.count_nonzero(layer[v[valid],u[valid],3]>64)/len(xy)
        for side,key in (("L","handwear-r"),("R","handwear-l")):
            sleeve=overlap(key)
            if side in joints and sleeve>.55:
                return "cuff"+side,"Dress"
            # Lowered arms have a body mesh too. A ribbon crossing its
            # sleeve edge may have less than half its pixels over fabric.
            # Do not let these pieces spin with the skull on a head turn.
            if (sleeve>.26 and max(w,h)*scale<1.45*frame.unit and
                    sleeve>max(overlap(k) for k in ("topwear","bottomwear"))+.14):
                radius=max(1,round(.103*frame.unit))
                a=layers[key][:,:,3]
                u,v=xy.T
                valid=(u>=0)&(u<a.shape[1])&(v>=0)&(v<a.shape[0])
                near=cv2.dilate(a,np.ones((2*radius+1,)*2,np.uint8))
                if (near[v[valid],u[valid]]>64).sum()>.63*len(xy):
                    return "cuff"+side,"Dress"
        if max(overlap(k) for k in ("topwear","bottomwear","neck"))>.40:
            role="autowear"
    if role=="autohead":
        return ("pin","Pins") if max(w,h)*scale<=.85*frame.unit else ("crown","Headwear")
    if role=="autoheld":
        if joints:
            xy=pts[:,0]*scale+offset
            distance,side=min((np.linalg.norm(xy-j["wrist"],axis=1).min(),s) for s,j in joints.items())
            if distance<=1.65*frame.unit:
                return "hand"+side,"Prop"
        # A tiny item against the collar with no supporting hand is often
        # a pendant. Keep its visibility with the rest of the costume.
        cx,cy=offset+np.array([x+w/2,y+h/2])*scale
        if max(w,h)*scale<.5*frame.unit and abs(cx-frame.cx)<frame.unit and cy>frame.chin:
            return "chest","Chest"
        return "carried","Prop"
    if role=="autowear":
        cy=(y+h/2)*scale+offset[1]
        return "chest","Chest" if cy<=frame.chin+2.*frame.unit else "Dress"
    raise ValueError("Unknown automatic attachment")


def duplicated_ear(plate, images, unit):
    """Check an unanchored automatic prop against the actual head registered ears.

    An occluded ear can be returned as a prop by the first segmentation and
    completed by the layer model. Colour alone would remove earrings and
    crossing hands. Require coverage in both directions and matching pigment.
    """
    x,y,w,h=cv2.boundingRect((plate[:,:,3]>96).astype(np.uint8))
    if not h or max(w,h)>1.20*unit:
        return None
    cut=np.s_[y:y+h,x:x+w]
    chip=plate[cut]
    visible=chip[:,:,3]>96
    n=np.count_nonzero(visible)
    if n<max(8,.012*unit**2):
        return None
    for name in ("ears-r","ears-l"):
        if name not in images:
            continue
        ear=images[name]
        target=ear[cut]
        common=visible & (target[:,:,3]>96)
        overlap=np.count_nonzero(common)
        if overlap<.81*n or overlap<.20*np.count_nonzero(ear[:,:,3]>96):
            continue
        delta=chip[common,:3].astype(np.float32)-target[common,:3]
        # Different underpainted shadows can change the luminance. Compare
        # local chroma as well as the overall per-channel bias.
        chroma=np.max(abs(delta-delta.mean(1,keepdims=True)),1)
        if np.percentile(chroma,80)<22 and np.max(abs(delta.mean(0)))<27:
            return name
    return None


def support_hair(images, dressed, bare, decoration, unit, chin, centre=None):
    """Extend the hair just under a removable headdress at lost matte seams."""
    hair=images["back hair"]
    # Only recover original foreground removed by cleaning the plate. Never
    # bridge transparent space between an ear and a loose ribbon.
    loss=(dressed>170)&(bare<120)
    loss[int(chin):]=False
    if centre is not None:
        # Limit backing to the actual skull, even in a three-quarter or
        # tilted pose. A dangling ribbon next to a long tail is not scalp.
        cx,cy=centre
        y,x=np.ogrid[:loss.shape[0],:loss.shape[1]]
        loss &= ((x-cx)/(1.43*unit))**2+((y-cy+.76*unit)/(1.74*unit))**2<1.
    if not loss.any() or not decoration.any():
        return
    distance=cv2.distanceTransform((decoration<96).astype("uint8"),cv2.DIST_L2,5)
    bare_distance=cv2.distanceTransform((bare<160).astype("uint8"),cv2.DIST_L2,5)
    seam=(distance+bare_distance<.15*unit)&loss&(decoration<120)
    if not seam.any():
        return
    # Grow only from an actual uncovered seam. Do not extrude the outer
    # shape of the headdress when its visibility is switched off.
    depth=cv2.distanceTransform((~seam).astype("uint8"),cv2.DIST_L2,5)
    near=(depth<.105*unit)&loss
    opaque=hair[:,:,3]>205
    if not opaque.any() or not near.any():
        return
    reach,ids=cv2.distanceTransformWithLabels((~opaque).astype("uint8"),cv2.DIST_L2,5,
                                              labelType=cv2.DIST_LABEL_PIXEL)
    # Match the nearest painted hair, including an overlap for head turns.
    # Fade the last pixels instead of extruding a hard horizontal ledge.
    take=near & (reach<.18*unit)
    # A detached strip cannot cover a scalp gap.
    _,parts=cv2.connectedComponents(take.astype("uint8"))
    connected=np.unique(parts[take & (reach<2)])
    take &= np.isin(parts,connected)
    if not take.any():
        return
    samples=np.zeros((ids.max()+1,3),np.uint8)
    samples[ids[opaque]]=hair[opaque,:3]
    fade=np.minimum(.18*unit-reach[take],.105*unit-depth[take])
    alpha=np.rint(dressed[take]*np.clip(fade/max(1,.045*unit),0,1))
    hair[take,:3]=samples[ids[take]]
    hair[take,3]=np.maximum(hair[take,3],alpha)


def recover_crown(images, original, bare, decoration, frame):
    """Restore foreground cut from between the two sides of a crown.

    Only use the registered, visible paint in the dressed source. A region
    inside an accessory mask or outside the source silhouette stays empty.
    """
    d=frame.unit
    end=int(max(0,frame.cy-.67*d))
    if not end or not np.any(original[:end,:,3]<10):
        return 0
    hair=images["back hair"][:end]
    src=original[:end]
    centre=round(frame.cx)
    cols=abs(np.arange(frame.w)-centre)<1.16*d
    visible=(bare[:end]>160)&cols
    # Require paint on both sides of the cut, in the same row.
    between=np.maximum.accumulate(visible,axis=1)&np.maximum.accumulate(visible[:,::-1],axis=1)[:,::-1]
    gap=between & (bare[:end]<105) & (decoration[:end]<60) & (src[:,:,3]>126)
    n,labels,stats,_=cv2.connectedComponentsWithStats(gap.astype("uint8"))
    restored=0
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not (.015*d*d<area<.55*d*d and .1*d<w<.78*d and h>.1*d):
            continue
        # Merge antialiased edges, but never a removable ornament. Original
        # colour continues to the cut so no exposed strip is extruded.
        radius=max(4,round(.075*d))
        roi=np.s_[max(0,y-radius):y+h+radius,max(0,x-radius):x+w+radius]
        patch=hair[roi]
        grown=cv2.dilate((labels[roi]==i).astype("uint8"),np.ones((2*radius+1,)*2,np.uint8))>0
        fill=grown & (src[roi][:,:,3]>=patch[:,:,3]) & (src[roi][:,:,3]>0) & (decoration[roi]<45)
        patch[fill]=src[roi][fill]
        restored+=int(fill.sum())
    return restored


def reconnect_lock_tips(hair, source, bare, decoration, frame):
    """Restore source paint where accessory removal severed a short lock."""
    d=frame.unit
    left=max(0,int(frame.cx-2.65*d))
    right=min(frame.w,int(frame.cx+2.65*d)+1)
    top=max(0,int(frame.cy-.94*d))
    bottom=min(len(hair),int(frame.chin+.72*d))
    if left>=right or top>=bottom:
        return 0
    box=np.s_[top:bottom,left:right]
    original=source[box]
    alpha=original[:,:,3]
    base=hair[box]
    lost=(alpha>120)&(bare[box]<130)&(decoration[box]<60)
    if lost.sum()<.03*d*d:
        return 0
    # The smaller island must actually join a larger root through the
    # original artwork. Never draw across air or copy removable decoration.
    _,roots,areas,_=cv2.connectedComponentsWithStats((hair[:,:,3]>80).astype("uint8"))
    _,components,stats,_=cv2.connectedComponentsWithStats(lost.astype("uint8"))
    radius=max(2,round(.045*d))
    kernel=np.ones((2*radius+1,)*2,np.uint8)
    restored=0
    for i,(x,y,w,h,size) in enumerate(stats[1:],1):
        if not (.03*d*d<=size<.48*d*d and max(w,h)<1.25*d and h>.1*d):
            continue
        if abs(left+x+.5*w-frame.cx)<.53*d:
            continue
        patch=cv2.dilate((components==i).astype("uint8"),kernel)>0
        patch &= (decoration[box]<60)&(alpha>30)
        _,labels=cv2.connectedComponents((patch&(alpha>80)).astype("uint8"))
        bridge=labels[lost&(components==i)][0]
        ids=np.unique(roots[box][labels==bridge])
        sizes=areas[ids[ids!=0],4]
        if not (np.any(sizes>.75*d*d) and np.any((sizes>.005*d*d)&(sizes<.22*d*d))):
            continue
        fill=patch & ((labels==bridge)|(alpha<=80)) & (alpha>=base[:,:,3])
        base[fill]=original[fill]
        if not restored:
            frame.lock_source=np.zeros_like(hair)
        frame.lock_source[box][fill]=original[fill]
        restored+=int(fill.sum())
    return restored


def restore_underlap(folder,spec,images,frame):
    if not spec.get("automatic") or "back hair" not in images:
        return
    pins=[m["name"] for m in spec["parts"] if m["anchor"]=="autohead" and m["name"].isalnum()]
    if not pins or not (folder/"dressed.png").exists():
        return
    w,h=spec["size"]
    k=min(frame.w/w,frame.h/h)
    def matte(name):
        with Image.open(folder/(name+".png")) as im:
            a=im.getchannel("A").resize((round(w*k),round(h*k)),Image.Resampling.BILINEAR)
        canvas=Image.new("L",(frame.w,frame.h))
        canvas.paste(a,((frame.w-a.width)//2,(frame.h-a.height)//2))
        return np.asarray(canvas)
    bare=matte("underpaint")
    decoration=np.maximum.reduce([matte(n) for n in pins])
    with Image.open(folder/"dressed.png") as im:
        size=(round(w*k),round(h*k))
        original=Image.new("RGBA",(frame.w,frame.h))
        original.paste(im.convert("RGBA").resize(size,Image.Resampling.BILINEAR),
                       ((frame.w-size[0])//2,(frame.h-size[1])//2))
    source=np.asarray(original)
    spec["crown_restored_pixels"]=recover_crown(images,source,bare,decoration,frame)
    spec["lock_restored_pixels"]=reconnect_lock_tips(images["back hair"],source,bare,decoration,frame)
    support_hair(images,source[:,:,3],bare,decoration,frame.unit,frame.chin,(frame.cx,frame.cy))


def hidden_fingers(hand,occupied,contact,dressed,clean,unit,grip=None):
    """Fit the locally redrawn bare hand behind an object supported from below."""
    y,x=np.where(contact)
    if len(x)<.06*unit**2:
        return
    cx,cy=int(np.median(x)),int(np.median(y))
    # Do not move paint into a side grip or an unrelated object.
    if cy<unit or not occupied[cy-round(.55*unit),cx]:
        return
    r=round(1.55*unit)
    x0,y0=max(0,cx-r),max(0,cy-r)
    tile=clean[y0:cy+r,x0:cx+r,:3]
    color=np.median(dressed[contact,:3],axis=0)
    # Infer the contact colour from the actual painting. Abstain on neutral
    # tones where it cannot be distinguished from a white background.
    contrast=np.diff(color)
    if min(abs(contrast))<5:
        return
    diff=np.diff(tile.astype(np.float32),axis=2)
    same=np.all(diff*np.sign(contrast)>.10*abs(contrast),axis=2)
    same &= np.linalg.norm(tile-color,axis=2)<120
    _,labels,stats,_=cv2.connectedComponentsWithStats(same.astype("uint8"))
    candidates=[]
    for i,(left,top,w,h,area) in enumerate(stats[1:],1):
        if not (.4*unit<w<1.5*unit and .50*unit<h<1.6*unit and area>.28*w*h):
            continue
        py,px=np.where(labels==i)
        nearby=np.count_nonzero(contact[py+y0,px+x0])
        if nearby>.05*area:
            candidates.append((nearby,i))
    if not candidates:
        return
    _,i=max(candidates)
    left,top,w,h,_=stats[i]
    mask=cv2.morphologyEx((labels==i).astype("uint8"),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    py,px=np.where(mask)
    base=px[py>top+.65*h]
    if not len(base):
        return
    u=px+cx-int(np.median(base))
    v=py+cy-int(top+.75*h)
    inside=(u>=0)&(u<hand.shape[1])&(v>=0)&(v<hand.shape[0])
    use=inside.copy()
    use[inside]=occupied[v[inside],u[inside]]
    if use.sum()<.08*unit**2:
        return
    if grip is not None:
        # Older plates may need a thin contact line. Never take a slab of
        # the palm away from the hand; this would shear when a prop moves.
        edge=cv2.distanceTransform((~occupied).astype("uint8"),cv2.DIST_L2,5)
        rim=contact & ~occupied & (hand[:,:,3]>240) & (edge<max(1.5,.048*unit))
        grip[rim]=hand[rim]
    hand[v[use],u[use],:3]=tile[py[use],px[use]]
    hand[v[use],u[use],3]=255


def restore_grip(hand,prop,dressed,bare,unit,clean=None,grip=None):
    """Recover the visible hand where removing a prop repainted its support."""
    occupied=prop>64
    painted=hand[:,:,3]>100
    if not occupied.any() or not painted.any():
        return
    def distance(mask):
        return cv2.distanceTransform((~mask).astype("uint8"),cv2.DIST_L2,5)
    gap=distance(occupied)
    # Only a hand actually in contact with this object can be restored.
    if gap[painted].min()>.18*unit:
        return
    near=(gap<1.55*unit)&(distance(painted)<.52*unit)
    changed=cv2.absdiff(dressed,bare).max(2)>12
    # Work just outside the prop. Leave the hidden fingers in the clean
    # plate and preserve white space between them when the prop is hidden.
    restore=near & changed & ~occupied & ((dressed[:,:,3]>96)|painted)
    if not restore.any():
        return
    pad=max(1,round(unit*.038))
    restore=cv2.dilate(restore.astype("uint8"),np.ones((2*pad+1,)*2,np.uint8))>0
    restore &= ~occupied
    hand[restore]=dressed[restore]
    if clean is not None:
        contact=(gap<.46*unit)&(distance(painted)<.42*unit)&~occupied&(dressed[:,:,3]>155)
        contact &= cv2.absdiff(dressed,bare).max(2)>22
        hidden_fingers(hand,occupied,contact,dressed,clean,unit,grip)


def refine_pin(overlay, dressed, hair, unit):
    """Recover a truncated coloured pin using the connected paint at its seed."""
    x,y,w,h=cv2.boundingRect((overlay[:,:,3]>96).astype("uint8"))
    pad=max(w,h)
    if min(w,h)<5 or pad>.65*unit:
        return False
    box=np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    plate=hair[box]
    art=dressed[box]
    seed=overlay[box][:,:,3]>96
    solid=(plate[:,:,3]>210)&(art[:,:,3]>220)
    if (seed&solid).sum()<.75*seed.sum() or (solid&~seed).sum()<.5*seed.sum():
        return False
    # Use local chromatic contrast, independent of the hair/pin colours.
    chroma=art[:,:,:3].astype(np.float32)
    chroma-=chroma.mean(2,keepdims=True)
    delta=chroma-np.median(chroma[solid&~seed],axis=0)
    contrast=np.linalg.norm(delta,axis=2)
    high=np.percentile(contrast[seed&solid],82)
    if high<18:
        return False
    direction=np.median(delta[seed&solid&(contrast>=high)],axis=0)
    strength=delta@direction/max(1.,np.linalg.norm(direction))
    possible=(strength>.42*high)&solid
    _,labels,stats,_=cv2.connectedComponentsWithStats(possible.astype("uint8"))
    if len(stats)<2:
        return False
    i=1+np.bincount(labels[seed],minlength=len(stats))[1:].argmax()
    left,top,bw,bh,count=stats[i]
    core=labels==i
    # Ignore tiny highlights or an unrelated costume / hair mass at a border.
    if (min(left,top)<2 or left+bw>=seed.shape[1]-2 or top+bh>=seed.shape[0]-2 or
            max(bw,bh)>1.65*pad or (core&seed).sum()<.21*seed.sum() or
            (core&~seed).sum()<.16*count or count<.38*seed.sum() or count>2.1*seed.sum()):
        return False
    radius=max(1,round(.018*unit))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
    matte=cv2.dilate(core.astype("uint8"),kernel)
    alpha=cv2.GaussianBlur(matte.astype(np.float32),(5,5),.78)
    # Preserve clean underlying paint. Repaint only the remaining coloured outline.
    residual=cv2.dilate(matte,kernel)>0
    local=plate[:,:,:3].astype(np.float32)
    local-=local.mean(2,keepdims=True)
    stain=((local-np.median(local[solid&~residual],axis=0))@direction
           >.21*high*np.linalg.norm(direction)) if (solid&~residual).any() else False
    mask=cv2.dilate((residual&stain&solid).astype("uint8"),kernel)
    if mask.any():
        fill=cv2.inpaint(plate[:,:,:3],mask,radius+1,cv2.INPAINT_NS)
        plate[mask>0,:3]=fill[mask>0]
    overlay[:]=0
    out=overlay[box]
    out[:,:,:3]=art[:,:,:3]
    out[:,:,3]=np.rint(alpha*art[:,:,3])
    return True


def clear_duplicate_tip(fringe,hand,face,visible,source,unit):
    """Drop thin hallucinated hair tips under a visible cheek-touching finger."""
    # A finger-shaped wisp in the clean hair layer becomes a second fingertip
    # during a turn. Require the registered source to favour the hand over
    # this terminal branch. Broad locks and neighbouring wisps are preserved.
    touch=visible & face & (fringe[:,:,3]>65)
    if not touch.any():
        return 0
    radius=max(2,round(.055*unit))
    brush=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
    occupied=(fringe[:,:,3]>65).astype("uint8")
    core=cv2.morphologyEx(occupied,cv2.MORPH_OPEN,brush)
    _,ids,stats,_=cv2.connectedComponentsWithStats(occupied-core)
    cleared=0
    for i in np.unique(ids[touch]):
        if not i:
            continue
        x,y,w,h,area=stats[i]
        if max(w,h)>.65*unit or area<.001*unit**2:
            continue
        patch=ids==i
        shared=patch&visible
        if shared.sum()<.55*area or (patch&touch).sum()<.10*area:
            continue
        ref=source[shared,:3].astype(np.int16)
        hidden=abs(fringe[shared,:3]-ref).max(1)
        drawn=abs(hand[shared,:3]-ref).max(1)
        if np.median(hidden-drawn)<12:
            continue
        bleed=cv2.dilate(patch.astype("uint8"),np.ones((5,5),np.uint8))
        fringe[(bleed>0)&(core==0),3]=0
        cleared+=1
    return cleared


def cheek_contacts(images,frame,source):
    """Find drawn fingertips in front of the cheek before levelling the head."""
    result={}
    if not source.is_file():
        return result
    d=frame.unit
    face=images["face"][:,:,3]>165
    hair=images["front hair"][:,:,3]>165
    for suffix in "rl":
        key="handwear-"+suffix
        if key not in images:
            continue
        hand=images[key]
        strong=hand[:,:,3]>160
        y,x=np.where(strong&face)
        if len(x)<.008*d*d or y.min()<frame.cy or y.min()>frame.chin-.07*d:
            continue
        if not strong[int(frame.chin+.65*d):].any():
            continue
        with Image.open(source) as im:
            if im.size!=(frame.w,frame.h):
                continue
            src=np.asarray(im.convert("RGBA"))
        diff=cv2.absdiff(hand[:,:,:3],src[:,:,:3]).max(axis=2)
        if np.median(diff[y,x])>28:
            continue
        # Keep the upper arm on the far side of the sleeve. At the wrist
        # the underpaint may include a hidden shoulder on this same layer.
        row=np.arange(frame.h)[:,None]
        near=row<frame.chin+.78*d
        seen=(diff<34)&(src[:,:,3]>200)&strong&near
        if (seen&hair).sum()<.01*d*d:
            continue
        radius=max(2,round(.038*d))
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
        patch=cv2.morphologyEx(seen.astype("uint8"),cv2.MORPH_CLOSE,kernel)
        _,ids=cv2.connectedComponents(patch)
        selected=ids[y,x]
        i=np.bincount(selected,minlength=2)[1:].argmax()+1
        if (selected==i).sum()<.55*len(x):
            continue
        claim=cv2.dilate((ids==i).astype("uint8"),kernel)
        opacity=cv2.GaussianBlur(claim.astype(np.float32),(5,5),1.)
        # Full opacity over the cheek and taper only on the shared forearm.
        opacity*=smooth((frame.chin+.56*d-row)/(.31*d))
        tips=clear_duplicate_tip(images["front hair"],hand,face,(opacity>.5)&strong,src,d)
        if tips:
            print("Removed duplicate fingertip contours from fringe:",tips,flush=True)
        result[key]=(opacity,(float(np.mean(x)),float(np.mean(y))))
    return result


def bind_touch(p,pieces):
    """Split only the visible hand in depth and let both sides follow one wrist."""
    for key,(matte,point) in p.cheek_contacts.items():
        original=next((piece for piece in pieces if piece["name"]==key),None)
        if not original or original.get("params") or not original.get("body_grid"):
            continue
        x,y=original["x"],original["y"]
        tex=original["rgba"]
        h,w=tex.shape[:2]
        coverage=matte[y:y+h,x:x+w]
        front=tex.copy()
        front[:,:,3]=np.rint(coverage*tex[:,:,3])
        tex[coverage>=.995,3]=0
        # Both halves use the same sampling grid and deformation so the seam
        # cannot split apart when the user turns or tilts the head.
        root=p.registration@[*point,1.] if p.registration is not None else point
        top=p.body_frame.chin
        side="L" if key.endswith("-r") else "R"
        arm=p.skeleton.arms.get(side,{}) if getattr(p,"structure",None) else {}
        contact=arm.get("touch",False)
        def follow(xy,v,root=root,arm=arm,contact=contact,point=point):
            a,b=v["ParamAngleX"]/30,v["ParamAngleY"]/30
            ax,ay=np.asarray(root)[:,None]
            delta=(p.project("FaceContour",ax,ay,a,b)-p.local(ax,ay))[0]*[p.w,-p.w]
            if not contact:
                delta=np.clip(delta,-.40*p.unit,.40*p.unit)
            if contact:
                # Rotate the fingertip with NeckPivot, easing down the actual
                # forearm. The shoulder and elbow are pinned to the body.
                angle=np.deg2rad(v["ParamAngleZ"]*.51)
                base=np.array([p.body_frame.px,p.body_frame.py])
                delta=_rotate(np.array(point)+delta,base,angle)-point
                elbow=np.array(arm["elbow"])
                axis=np.array(point)-elbow
                t=((xy-elbow)@axis)/max(1.,axis@axis)
                weight=smooth(t/.86)
                return xy+weight[:,None]*delta,1.
            weight=smooth((top+1.39*p.unit-xy[:,1])/(1.52*p.unit))
            return xy+weight[:,None]*delta*.81,1.
        axes=["ParamAngleX","ParamAngleY"]+(["ParamAngleZ"] if contact else [])
        original.update(params=axes,deform=follow,cell=8)
        pieces.append(dict(original,name=key+"-touch",rgba=front))


def setup(source,images,frame,portrait_cls):
    """Level a tilted head for blink, lip and hair fitting. Leave the body in canvas space."""
    if "ears" in images and not {"ears-l","ears-r"}.intersection(images):
        ear=images.pop("ears")
        x,y,w,h=cv2.boundingRect(ear[:,:,3])
        images["ears-r" if x+w*.5<frame.cx else "ears-l"]=ear
    detach_headwear(images,frame)
    folder=source.parent/"pose"
    specfile=folder/"manifest.json"
    spec=json.loads(specfile.read_text(encoding="utf-8")) if specfile.exists() else {}
    if not spec:
        retrieve_prop(images,source,frame)
    else:
        restore_underlap(folder,spec,images,frame)
        # The base plate already contains the hand, blouse and hair under the cuts.
        if any(m["anchor"].startswith(("hand","autoheld")) for m in spec["parts"]):
            images.pop("objects",None)
    def center(layer):
        x,y,w,h=cv2.boundingRect((images[layer][:,:,3]>20).astype("uint8"))
        return np.array([x+w/2,y+h/2])
    contacts=cheek_contacts(images,frame,source.with_suffix("")/"src_img.png")
    dx,dy=center("eyewhite-l")-center("eyewhite-r")
    angle=float(np.degrees(np.arctan2(dy,dx)))
    structure=getattr(frame,"structure",None)
    if structure:
        angle=structure.roll(angle,frame)
        dy=angle
    frame.registration=None
    frame.pose_spec=spec
    frame.extra=[]
    p=frame
    rear_at_rest=images.get("back hair")
    # Roll is continuous. Fit even a small tilt in eye coordinates. If the
    # rotated hair would leave the sheet, pack it uniformly and undo the
    # packing in to_canvas. The body and props stay in the original space.
    if dy:
        rot=cv2.getRotationMatrix2D((frame.cx,frame.cy),angle,1.)
        a=np.maximum.reduce([images[k][:,:,3] for k in HEAD if k in images])
        hull=cv2.convexHull(cv2.findNonZero(a))
        pts=cv2.transform(hull.astype(float),rot)[:,0]
        pad=.10*frame.unit
        canvas=np.array([frame.w,frame.h])
        scale=min(1.,np.min((canvas-2*pad)/np.maximum(1,np.ptp(pts,axis=0))))
        rot*=scale
        pts*=scale
        rot[:,2]+=np.clip([0,0],pad-pts.min(axis=0),canvas-pad-pts.max(axis=0))
        for key in HEAD.intersection(images):
            images[key]=_register(images[key],rot,(frame.w,frame.h))
        p=portrait_cls(images,registration=rot)
        p.to_canvas=cv2.invertAffineTransform(rot)
        p.pose_spec=spec
        p.extra=[]
    # Use the actual neck in both the upright and the tilted case.
    if "neck" in images:
        x,y,w,h=cv2.boundingRect((images["neck"][:,:,3]>127).astype(np.uint8))
        if w and h:
            origin=np.array([x+w/2, y+h/2, 1.])
            p.px=(p.registration@origin)[0] if dy else origin[0]
    else:
        p.px=p.cx
    if dy:
        frame.px,frame.py=p.to_canvas @ [p.px,p.py,1.]
    p.body_frame=frame
    p.cheek_contacts=contacts
    p.rest_roll=angle if p.registration is not None else 0.
    p.joints=raised_arms(images,frame) if not spec or spec.get("automatic") else {}
    p.structure=structure
    if structure:
        structure.skeleton(images,frame,contacts,p.joints,not spec or bool(spec.get("automatic")))
    if spec:
        w,h=spec["size"]
        scale=min(frame.w/w,frame.h/h)
        offset=(np.array([frame.w,frame.h])-[w*scale,h*scale])/2
        matrix=np.array([[scale,0.,offset[0]],[0.,scale,offset[1]]])
        for side,j in spec["joints"].items():
            p.joints[side]=dict(j,elbow=offset+scale*np.array(j["elbow"]),
                               wrist=offset+scale*np.array(j["wrist"]),lift=scale*j["lift"])
        from portrait_cutline import saved_parts
        refinements=saved_parts(folder,spec)
        p.registered_sources={}
        for item in spec["parts"]:
            name=item["name"]
            if not name.isalnum() or not item["group"].isalnum():
                raise ValueError("Expected simple part and parameter names")
            src=refinements.get(name)
            if src is None:
                src=np.asarray(Image.open(folder/(name+".png")).convert("RGBA"))
            auto_prop=spec.get("automatic") and item["anchor"]=="autoheld"
            bound=None
            if auto_prop and item.get("grip"):
                bound=attach_grip(item,structure,images,p.joints,frame.unit,scale,offset)
            if item.get("kind")=="cord":
                item["anchor"],item["group"]="chest","Headwear"
            elif bound:
                item["anchor"],item["group"]=bound
            elif item["anchor"].startswith("auto"):
                item["anchor"],item["group"]=automatic_attachment(
                    item["anchor"],src[:,:,3],scale,offset,frame,p.joints,images)
            transform=matrix
            if item["anchor"] in ("pin","crown","ear") and p.registration is not None:
                transform=p.registration @ np.vstack((matrix,[0,0,1]))
            overlay=_register(src,transform,(p.w,p.h))
            if auto_prop and item["anchor"]=="carried":
                aligned=overlay
                if p.registration is not None:
                    aligned=_register(src,p.registration @ np.vstack((matrix,[0,0,1])),(p.w,p.h))
                match=duplicated_ear(aligned,images,p.unit)
                if match:
                    spec.setdefault("duplicates",{})[name]=match
                    continue
            if (spec.get("automatic") and item["anchor"]=="pin" and
                    not item.get("detail_cut") and (folder/"dressed.png").is_file()):
                with Image.open(folder/"dressed.png") as im:
                    dressed=_register(np.asarray(im.convert("RGBA")),transform,(p.w,p.h))
                if refine_pin(overlay,dressed,images["front hair"],p.unit):
                    item["restored_pin"]=True
            if item["anchor"]=="fixed" and "topwear" in images:
                # A painted costume cut can include the ends of a moving
                # lock or the jaw. Reveal the underlying separated costume
                # there instead of leaving a second tip glued to the collar.
                cover=np.maximum(images["face"][:,:,3],images["front hair"][:,:,3])
                if p.registration is not None:
                    cover=cv2.warpAffine(cover,p.to_canvas,(p.w,p.h))
                radius=max(1,round(frame.unit*.025))
                cover=cv2.dilate(cover,np.ones((2*radius+1,)*2,np.uint8))
                overlay[:,:,3]=np.rint(overlay[:,:,3]*(1.-cover/255.))
            if (spec.get("automatic") and item["anchor"] in ("handL","handR")
                    and not item.get("completed_support")):
                key="handwear-r" if item["anchor"]=="handL" else "handwear-l"
                if key in images and (folder/"dressed.png").is_file():
                    def aligned(filename):
                        with Image.open(folder/filename) as im:
                            return _register(np.asarray(im.convert("RGBA")),matrix,(p.w,p.h))
                    clean=None
                    full=folder.parent/"repair"/"clean.png"
                    if full.is_file():
                        with Image.open(full) as paint:
                            if abs(paint.width/paint.height-w/h)<.02:
                                work=np.array([[scale*w/paint.width,0.,offset[0]],
                                               [0.,scale*h/paint.height,offset[1]]])
                                clean=_register(np.asarray(paint.convert("RGBA")),work,(p.w,p.h))
                    restore_grip(images[key],overlay[:,:,3],aligned("dressed.png"),
                                 aligned("underpaint.png"),frame.unit,clean,overlay)
            if (spec.get("automatic") and name not in refinements and not item.get("restored_pin")
                    and (not item["anchor"].startswith("hand") or item.get("completed_support"))):
                p.registered_sources[name]=(folder/(name+".png"),transform.copy())
            p.extra.append((item,overlay))
        spec["parts"]=[i for i,_ in p.extra]
        if (spec.get("automatic") and rear_at_rest is not None and
                any(i["anchor"].startswith("cuff") for i,_ in p.extra)
                and (folder/"dressed.png").is_file()):
            from portrait_straps import sleeve_ties
            with Image.open(folder/"dressed.png") as im:
                reference=_register(np.asarray(im.convert("RGBA")),matrix,(p.w,p.h))
            ties=sleeve_ties(images,rear_at_rest,reference,p.extra,frame.unit,p.registration)
            if ties:
                spec["sleeve_ties"]=ties
                for name in ties:
                    p.registered_sources.pop(name,None)
        if (spec.get("automatic") and sum(i["anchor"]=="crown" for i,_ in p.extra)>1
                and (folder/"dressed.png").is_file()):
            from portrait_motion import join_headwear
            transform=matrix if p.registration is None else p.registration @ np.vstack((matrix,[0,0,1]))
            with Image.open(folder/"dressed.png") as im:
                dressed=_register(np.asarray(im.convert("RGBA")),transform,(p.w,p.h))
            spec["restored_links"]=join_headwear(p.extra,dressed,p.unit)
            for repair in spec["restored_links"]:
                # Newly painted links only exist in the repaired overlay.
                p.registered_sources.pop(repair["names"][0],None)
    return p


def artwork_frame(p,piece):
    """Map the head layer back to the artist's original tilted canvas for PSD editing."""
    if p.registration is None or piece["parent"]<0 or piece.get("body_grid"):
        return piece["rgba"],piece["x"],piece["y"]
    mat=p.to_canvas.copy()
    mat[:,2]+=mat[:,:2] @ [piece["x"],piece["y"]]
    h,w=piece["rgba"].shape[:2]
    vertices=np.array([[0,0,1],[w,0,1],[0,h,1],[w,h,1]]) @ mat.T
    offset=np.floor(vertices.min(0)).astype(int)-2
    size=np.ceil(vertices.max(0)).astype(int)+2-offset
    mat[:,2]-=offset
    return _register(piece["rgba"],mat,tuple(map(int,size))),int(offset[0]),int(offset[1])


def _rotate(xy,pivot,angle):
    x,y=(xy-pivot).T
    c,s=np.cos(angle),np.sin(angle)
    return pivot+np.stack((x*c-y*s,x*s+y*c),axis=-1)


def arm_motion(p,side,body,carried=False,articulated=False):
    joint=p.joints[side]
    elbow,wrist=joint["elbow"],joint["wrist"]
    def deform(xy,v):
        strength=v["ParamGesture"+side]
        if "palm" in joint and not carried:
            from portrait_palm import bend
            pos=bend(*xy.T,joint,p.body_frame.unit,strength,-.55*strength)
            return body(np.column_stack(pos),v)
        # The elbow swings, while the wrist counter-rotates a supported tray.
        theta=np.deg2rad(joint["angle"])*strength
        twist=np.deg2rad(joint["twist"])*strength
        if "grip" in joint:
            from portrait_grip import transport
            pos=transport(*xy.T,joint,theta,twist,strength*joint["lift"],carried)
            return body(np.column_stack(pos),v)
        span=max(1.,elbow[1]-wrist[1])
        free=smooth((elbow[1]-xy[:,1])/(span*.85))
        ease=1 if carried else smooth((wrist[1]+.32*p.unit-xy[:,1])/(.38*p.unit))
        pos=_rotate(xy,wrist,twist*ease)
        pos=_rotate(pos,elbow,theta)
        pos[:,1]+=strength*joint["lift"]*(free if articulated else 1)
        if not (carried or articulated):
            pos=xy+(pos-xy)*free[:,None]
        return body(pos,v)
    return deform


def visibility(piece,key,params,inverse=False):
    params[key]=([0,1],1)
    base=piece.get("deform")
    def show(xy,v):
        pos,alpha=base(xy,v) if base else (xy,1.)
        return pos,alpha*(1-v[key] if inverse else v[key])
    piece.update(params=piece["params"]+[key],deform=show)


def finger_support(layer, plates, arms, unit):
    """Fasten small jewellery to a lowered hand, even without a gesture."""
    x,y,w,h=cv2.boundingRect((layer[:,:,3]>110).astype("uint8"))
    if min(w,h)<2 or max(w,h)>1.12*unit:
        return None
    rows,cols=np.nonzero(layer[y:y+h,x:x+w,3]>110)
    rows,cols=rows+y,cols+x
    hits=[]
    for side,part in plates.items():
        if side not in arms:
            continue
        wrist=arms[side]["wrist"]
        wide = max(w,h)>.68*unit
        if np.hypot(cols.mean()-wrist[0],rows.mean()-wrist[1])>(.32 if wide else 1.78)*unit:
            continue
        u,v=cols-part["x"],rows-part["y"]
        a=part["rgba"][:,:,3]
        inside=(u>=0)&(v>=0)&(u<a.shape[1])&(v<a.shape[0])
        if (a[v[inside],u[inside]]>108).sum()>(.43 if wide else .55)*len(rows):
            hits.append(side)
    return hits[0] if len(hits)==1 else None


def hanging_support(layer, plates, unit):
    """Locate the unique sleeve tip overlapping the top of a hanging accessory."""
    y,x=np.nonzero(layer[:,:,3]>120)
    if not len(y):
        return None
    h,w=np.ptp(y),np.ptp(x)
    if not (1.15*unit<h<3.8*unit and w<.69*h):
        return None
    hits=[]
    for side,part in plates.items():
        a=part["rgba"][:,:,3]
        rows=np.flatnonzero((a>115).any(axis=1))
        if not len(rows) or np.ptp(rows)<2.8*unit:
            continue
        tip=part["y"]+rows[-1]
        if not y.min()<tip<y.min()+.50*h:
            continue
        u,v=x-part["x"],y-part["y"]
        inside=(u>=0)&(v>=0)&(u<a.shape[1])&(v<a.shape[0])&(y>tip-.80*unit)
        if (a[v[inside],u[inside]]>115).sum()>max(12,.02*unit**2,.014*len(y)):
            hits.append(side)
    return hits[0] if len(hits)==1 else None


def panel_support(item,layer,stance,pieces):
    """Resolve costume trim against a front or rear drape in rest space."""
    if (item.get("anchor") not in ("carried","chest") or item.get("grip")
            or not getattr(stance,"hem",None) or item.get("kind")=="cord"):
        return None
    y,x=np.nonzero(layer[:,:,3]>118)
    if not len(y):
        return None
    d=stance.unit
    width=np.ptp(x)+1
    height=np.ptp(y)+1
    if (max(width,height)>1.65*d or np.median(y)<stance.waist+.45*d
            or np.min(y)>stance.hem+.28*d):
        return None
    def support(piece):
        iy=y-piece["y"]
        ix=x-piece["x"]
        h,w=piece["rgba"].shape[:2]
        valid=(iy>=0)&(ix>=0)&(iy<h)&(ix<w)
        select=np.zeros_like(valid)
        select[valid]=piece["rgba"][iy[valid],ix[valid],3]>96
        return select
    # Do not claim an object supported by an independently moving hand.
    if any(support(p).mean()>.25 for p in pieces if p["name"].startswith("handwear")):
        return None
    choices=[]
    for p in pieces:
        if p["name"] not in ("bottomwear","bottomwearBack"):
            continue
        hit=support(p)
        seam=hit[y<np.min(y)+max(3.,height*.28)].mean()
        if hit.mean()>.60 or (seam>.62 and hit.mean()>.18):
            choices.append((.73*hit.mean()+.27*seam,p["name"]))
    if choices:
        return max(choices)[1]
    return None


def seat_rear_ribbon(part, pieces, p):
    """Find a low tie where a long accessory crosses the root of a rear lock.

    A high twin-tail has its own knot warp. Low ties are often classified
    as ordinary headwear, even when most of the ribbon is below the chin.
    Anchor at the painted contact, excluding overlap with the bangs. Let
    the free end take the differential motion of its actual support.
    """
    unit = p.unit
    if getattr(p, "tails", None) or not part["name"].startswith(("AutoHead", "headwear")):
        return False
    a = part["rgba"][:,:,3]
    if max(a.shape) < .9*unit or min(a.shape) < .27*unit:
        return False
    v, u = np.nonzero(a > 110)
    x, y = u+part["x"], v+part["y"]
    if len(x) < .027*unit**2 or np.ptp(y) < .85*unit:
        return False
    # Must begin at the side of the head and continue downwards. A crown,
    # a pin sitting on the fringe and an arch spanning both ears stay put.
    radius = np.hypot(x-p.cx, .77*(y-p.cy))/unit
    if not .82 < radius.min() < 2.15 or np.min(abs(x-p.cx)) < .70*unit:
        return False
    if np.min(x) < p.cx < np.max(x) or np.max(y) < p.chin:
        return False
    near = radius < radius.min()+.48
    x, y = x[near], y[near]
    if np.median(y) < p.cy-.65*unit or np.median(y) > p.chin+.32*unit:
        return False
    front = np.zeros(len(x), bool)
    matches = []
    for lock in pieces:
        name = lock["name"]
        if not name.startswith(("FrontHair","BackHair")):
            continue
        mask = lock["rgba"][:,:,3]
        xx, yy = x-lock["x"], y-lock["y"]
        valid = (xx>=0) & (xx<mask.shape[1]) & (yy>=0) & (yy<mask.shape[0])
        if not valid.any():
            continue
        hit = valid.copy()
        hit[valid] = mask[yy[valid],xx[valid]] > 94
        if name.startswith("FrontHair"):
            front |= hit
        elif not lock.get("fixed") and lock.get("deform"):
            matches.append((lock, hit))
    if not matches or front.mean() > .35:
        return False
    support, shared = max(matches, key=lambda m: np.count_nonzero(m[1] & ~front))
    shared &= ~front
    if shared.sum() < max(.008*unit**2, .14*len(x)):
        return False
    common = np.zeros_like(a)
    common[y[shared]-part["y"],x[shared]-part["x"]] = 1
    depth = cv2.distanceTransform(np.pad(common,1),cv2.DIST_L2,5)[1:-1,1:-1]
    py, px = np.unravel_index(depth.argmax(), depth.shape)
    if depth[py,px] < max(1.2, .019*unit):
        return False
    anchor = np.array([part["x"]+px,part["y"]+py], float)
    direction = np.asarray(support["tip"],float)-anchor
    length = np.linalg.norm(direction)
    extent = max(.6*unit, part["y"]+a.shape[0]-anchor[1])
    sample = anchor+direction*min(.9,extent/max(1.,length))
    probes = np.stack([anchor,sample])
    bend = support["deform"]
    # Collapse the linear basis at two points. The ribbon shares the root
    # offsets and gain. A long strip does not need a full copy of every
    # joint in the parent chain at every vertex.
    keys = [k for k in support["params"] if k!="ParamHairPower"]
    deltas = {}
    for active in keys:
        ctrl = {k:float(k==active) for k in keys}
        lo = bend(probes, ctrl)[0]-probes
        hi = bend(probes, dict(ctrl,ParamHairPower=100.))[0]-probes
        if np.max(abs(hi)) > .015:
            deltas[active] = (lo,hi-lo)
    signals = sorted(deltas, key=lambda k:
                     -np.max(abs(deltas[k][0]+deltas[k][1])*np.array([[5.],[1.]])))[:4]
    def follow(xy, values):
        gain = values.get("ParamHairPower",0.)/100.
        change = np.zeros((2,2))
        for key in signals:
            low, extra = deltas[key]
            change += values[key]*(low+gain*extra)
        free = smooth(((xy[:,1]-anchor[1])/extent-.15)/.85)
        return xy+change[0]+.8*free[:,None]*(change[1]-change[0]), 1.
    part.update(support=support["name"], anchor=anchor.tolist(), parent=support["parent"],
                params=signals+(["ParamHairPower"] if signals and "ParamHairPower" in support["params"] else []),
                deform=follow)
    return True


def apply(p,pieces,params,body,crop,crown,bind_accessories,front):
    # Bind each raised hand and everything it carries to the same effector.
    by_side={}
    variants={i["anchor"][-1] for i,_ in p.extra if i["anchor"].startswith("rest")}
    split={i["anchor"][-1] for i,_ in p.extra if i["anchor"].startswith("arm")}
    for piece in pieces.copy():
        if piece["name"] not in ("handwear-l","handwear-r"):
            continue
        side="L" if piece["name"].endswith("-r") else "R"
        by_side[side]=piece
        piece["limb"]=side
        if side in p.joints:
            params["ParamGesture"+side]=([-1,0,1],0)
            if side in split:
                pieces.remove(piece)
            else:
                piece.update(params=BODY+["ParamGesture"+side],deform=arm_motion(p,side,body),cell=9)
    for piece in pieces:
        if piece["name"].startswith("headwear"):
            visibility(piece,"ParamShowHeadwear",params)
        if piece["name"]=="objects" and p.joints:
            # Follow the closest raised hand only if it actually supports the prop.
            pts=cv2.findNonZero((piece["rgba"][:,:,3]>127).astype("uint8"))
            if pts is None:
                continue
            xy=pts[:,0]+[piece["x"],piece["y"]]
            distance,side=min((np.linalg.norm(xy-j["wrist"],axis=1).min(),s) for s,j in p.joints.items())
            if distance<1.25*p.unit and np.ptp(xy[:,0])<4.5*p.unit:
                piece.update(params=BODY+["ParamGesture"+side],limb=side,deform=arm_motion(p,side,body,True))
                visibility(piece,"ParamShowProp",params)
    for item,layer in p.extra:
        anchor=item["anchor"]
        name=item["name"]
        support=None
        if p.pose_spec and p.pose_spec.get("automatic"):
            if anchor=="carried" and not item.get("grip"):
                side=finger_support(layer,by_side,getattr(getattr(p,"structure",None),"arms",{}),
                                    p.body_frame.stance.unit)
                if not side and item.get("group")=="Prop" and not p.joints:
                    side=hanging_support(layer,by_side,p.body_frame.stance.unit)
                if side:
                    anchor="cuff"+side
                    item.update(anchor=anchor,support=by_side[side]["name"])
            support=panel_support(item,layer,p.body_frame.stance,pieces)
            if support:
                anchor="panel"
                item.update(anchor=anchor,group="Dress",support=support)
        mesh=dict(crop(name,layer),cell=6,parent=crown,params=[],group=("Accessory",item["group"]))
        if item.get("kind")=="cord":
            mesh["flex_cord"]=True
        if name in getattr(p,"registered_sources",{}):
            mesh["paint_source"]=p.registered_sources[name]
        if anchor.startswith(("arm","cuff","hand")):
            mesh["limb"]=anchor[-1]
        if anchor=="ear":
            continue
        if anchor=="fixed" or anchor.startswith(("upper","rest","arm")):
            side=anchor[-1]
            mesh.update(parent=-1,params=BODY,deform=body,group=("Body",item["group"]),cell=12)
            if anchor.startswith("arm"):
                mesh.update(params=BODY+["ParamGesture"+side],cell=7,
                            deform=arm_motion(p,side,body,articulated=True))
            if side in variants:
                hidden=anchor.startswith("rest")
                visibility(mesh,"ParamRaise"+side,params,hidden)
                mesh["hidden"]=hidden
            if anchor=="fixed" or anchor=="restR":
                idx=next(i for i,v in enumerate(pieces) if v["name"]=="jaw")
                pieces.insert(idx,mesh)
            elif anchor.startswith(("upper","rest")):
                idx=next(i for i,v in enumerate(pieces) if v["name"]=="jawShadow" or v["name"]=="jaw")
                pieces.insert(idx,mesh)
            else:
                pieces.append(mesh)
            continue
        if anchor=="crown" and p.pose_spec and p.pose_spec.get("automatic"):
            seat_rear_ribbon(mesh, pieces, p)
        if anchor=="pin":
            # Keep the full cutout, including any detached antialiasing islands.
            part=next(bind_accessories(layer,front,p.unit),None)
            if part:
                mesh.update({k:part[k] for k in ("parent","params","deform","support","anchor") if k in part})
        elif anchor.startswith("cuff"):
            sleeve=by_side[anchor[-1]]
            mesh.update(params=sleeve["params"],parent=-1,deform=sleeve["deform"])
        elif anchor.startswith("hand"):
            side=anchor[-1]
            if side not in by_side:
                raise ValueError("No separated hand for "+name)
            mesh.update(params=BODY+["ParamGesture"+side],parent=-1,cell=11,
                        deform=arm_motion(p,side,body,True))
            if side in variants:
                visibility(mesh,"ParamRaise"+side,params)
        elif anchor=="panel":
            mesh.update(params=BODY,parent=-1,deform=body,on_panel=support)
        elif anchor in ("chest","carried"):
            mesh.update(params=BODY,parent=-1,deform=body,on_shirt=anchor=="chest")
            if anchor=="carried":
                # Include costume trim misclassified as a hand-held object
                # only when it lies almost entirely over the blouse.
                base=next((part for part in pieces if part["name"]=="topwear"),None)
                if base:
                    x,y=base["x"],base["y"]
                    a=base["rgba"][:,:,3]
                    overlap=layer[y:y+a.shape[0],x:x+a.shape[1],3]>127
                    mesh["on_shirt"]=np.sum(overlap&(a>127))>.85*np.sum(layer[:,:,3]>127)
        visibility(mesh,"ParamShow"+item["group"],params)
        if anchor=="panel":
            idx=next(i for i,v in enumerate(pieces) if v["name"]==support)
            pieces.insert(idx+1,mesh)
        elif anchor=="chest":
            idx=next(i for i,v in enumerate(pieces) if v["name"]=="jaw")
            pieces.insert(idx,mesh)
        else:
            pieces.append(mesh)


def expressions(params):
    toggles={"Hide"+k[9:]:{k[5:]:0} for k in params if k.startswith("ParamShow") and k!="ParamShowHeart"}
    for side in "LR":
        if "ParamGesture"+side in params:
            toggles["Gesture"+side]={"Gesture"+side:1}
    rest={key[5:]:0 for key in params if key.startswith("ParamRaise")}
    if rest:
        toggles["ArmsDown"]=rest
    return toggles


def idle_sway(base,params):
    # A separate loop channel leaves all three live tracking axes writable.
    curves=[c for c in base["Curves"] if c["Id"] in params]
    steps=sum((len(c["Segments"])-2)//3 for c in curves)
    sway=motion_curves({"BodySway":[(0,0),(1.42,-.83),(3.64,.91),(5.37,-.56),
                                    (6.89,.49),(8,0)]},params)
    curves.extend(sway["Curves"])
    cubic=sway["Meta"]["TotalSegmentCount"]
    base["Curves"]=curves
    base["Meta"].update(CurveCount=len(curves),TotalSegmentCount=steps+cubic,
                        TotalPointCount=len(curves)+steps+3*cubic)


def turn_motion(base,params):
    """Keep the demo's gaze, but carry each turn through the torso and knees."""
    body=motion_curves({
        "BodyAngleX":[(0,0),(.40,0),(1.56,-7.4),(1.88,-7),(2.94,1.2),(3.27,0),
                      (4.41,7.5),(4.70,7),(5.72,-.85),(6,0)],
        "BodyAngleY":[(0,0),(.68,-3.4),(1.47,3.5),(2.52,-4.1),(3.12,1.4),
                      (3.56,-2.7),(4.27,3.8),(5.17,-4),(5.78,1),(6,0)],
        "BodyAngleZ":[(0,0),(.55,0),(1.75,-5.5),(2.87,.8),(3.38,0),(4.64,5.5),(5.55,-.6),(6,0)]
    },params)
    curves=[c for c in base["Curves"] if not c["Id"].startswith("ParamBody")]+body["Curves"]
    n=sum((len(c["Segments"])-2)//7 for c in curves)
    base["Curves"]=curves
    base["Meta"].update(CurveCount=len(curves),TotalSegmentCount=n,TotalPointCount=len(curves)+3*n)
    return base


def gesture_motion(params):
    # One-shot keys, independent of the tracking channels in the idle loop.
    keys={
        "GestureL":[(0,0),(.42,-.25),(1.06,1),(1.28,.52),(1.52,.94),(2.13,0),(3.9,-.26),(5.15,.70),(6,0)],
        "GestureR":[(0,0),(.7,-.28),(1.36,.16),(2.4,1),(2.94,.91),(3.76,-.40),(4.59,.25),(6,0)],
        "AngleX":[(0,0),(.9,-14),(1.29,-14),(2.48,20),(3,19),(3.77,-5),(5.1,-10),(6,0)],
        "AngleY":[(0,0),(1,8),(2.61,6),(3.72,-13),(4.04,5),(6,0)],
        "AngleZ":[(0,0),(1,-7),(2.68,14),(3.7,4),(5.16,-5),(6,0)],
        "MouthOpenY":[(0,0),(.89,.96),(1.47,.67),(2.05,.16),(2.41,.8),(3.4,.1),(4.61,.78),(5.27,.43),(6,0)],
        "EyeLOpen":[(0,1),(.59,1),(.85,0),(1.28,0),(1.5,1),(6,1)],
        "BodyAngleX":[(0,0),(.38,1.6),(1.04,-7),(1.36,-6.5),(2.54,7.6),(3,6.8),
                      (3.87,-3.1),(4.42,2.6),(5.22,-6.4),(5.82,1),(6,0)],
        "BodyAngleY":[(0,0),(.39,-4.5),(1.04,5.8),(1.69,-5.4),(2.44,4.4),(3.16,1.8),
                      (3.76,-7.2),(4.16,2.8),(4.76,-3),(5.3,5.8),(5.8,-2),(6,0)],
        "BodyAngleZ":[(0,0),(1.25,-5.5),(2.73,6.8),(3.8,-3.5),(4.49,1.8),(5.31,-4.8),(6,0)]}
    return motion_curves(keys,params)


def lean_motion(params):
    """Record one move each way, a stop and a bow. All filters use elapsed seconds."""
    duration,fps=6,60
    times=np.arange(duration*fps+1)/fps
    def pose(knots):
        t,v=np.array(knots).T
        idx=np.clip(np.searchsorted(t,times)-1,0,len(t)-2)
        return v[idx]+(v[idx+1]-v[idx])*smooth((times-t[idx])/(t[idx+1]-t[idx]))
    shift=pose([(0,0),(.9,.83),(1.24,.83),(2.45,-.92),(2.8,-.92),(3.55,0),(6,0)])
    pitch=pose([(0,0),(.82,-5),(1.9,4),(2.55,-5),(3.56,0),(4.12,-23),(4.52,-23),(5.21,4),(5.54,0),(6,0)])
    yaw=pose([(0,0),(.72,19),(1.01,19),(2.24,-21),(2.63,-21),(3.35,0),(6,0)])
    lid=pose([(0,1),(1.41,1),(1.5,0),(1.56,0),(1.72,1),(3.94,1),(4.13,0),(4.4,0),(4.6,1),(6,1)])
    def follow(values,tau):
        trace=np.zeros_like(times)
        for i in range(1,len(times)):
            speed=tau if np.isscalar(tau) else tau[int(values[i]>trace[i-1])]
            trace[i]=trace[i-1]+(values[i]-trace[i-1])*(-np.expm1(-1/(fps*speed)))
        return trace*(1.-smooth((times-5.54)/.46))
    eyes=follow(lid-1,(.013,.039))+1
    signals=dict(AngleX=follow(yaw,.055),AngleY=follow(pitch,.055),AngleZ=follow(shift*15,.065),
                 BodyAngleX=follow(.28*yaw,.18),BodyAngleY=follow(.30*pitch,.18),
                 BodyAngleZ=follow(shift*7.5,.18),BodyShift=follow(.68*shift,.14),
                 BodySway=follow(.67*shift,.29),EyeLOpen=eyes,EyeROpen=eyes,
                 MouthOpenY=pose([(0,0),(.74,.37),(1.3,0),(2.4,.72),(3.1,0),(6,0)]))
    if "ParamBodyChestY" in params or "ParamBodyChestLY" in params:
        signals["Breath"]=.38-.38*np.cos(4*np.pi*times/duration)
    curves=[]
    for name,values in signals.items():
        if "Param"+name not in params:
            continue
        segments=[0,float(values[0])]
        for t,v in zip(times[1:],values[1:]):
            segments.extend([0,round(float(t),6),round(float(v),6)])
        curves.append(dict(Target="Parameter",Id="Param"+name,Segments=segments))
    n=duration*fps*len(curves)
    return dict(Version=3,Meta=dict(Duration=duration,Fps=fps,Loop=False,AreBeziersRestricted=True,
                CurveCount=len(curves),TotalSegmentCount=n,TotalPointCount=n+len(curves),
                UserDataCount=0,TotalUserDataSize=0),Curves=curves,UserData=[])


def motion_curves(keys,params):
    curves=[]
    count=0
    for name,points in keys.items():
        key="Param"+name
        if key not in params:
            continue
        segments=list(points[0])
        for (ta,va),(tb,vb) in zip(points,points[1:]):
            segments.extend([1,round((2*ta+tb)/3,6),va,round((ta+2*tb)/3,6),vb,tb,vb])
            count+=1
        curves.append(dict(Target="Parameter",Id=key,Segments=segments))
    meta=dict(Duration=6,Fps=60,Loop=False,AreBeziersRestricted=True,
              CurveCount=len(curves),TotalSegmentCount=count,TotalPointCount=len(curves)+3*count,
              UserDataCount=0,TotalUserDataSize=0)
    return dict(Version=3,Meta=meta,Curves=curves,UserData=[])
