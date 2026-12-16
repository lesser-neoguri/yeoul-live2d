"""Cross-check coloured proposals with anatomy and visible source contours.

A partly-coloured editor response can contain natural red lips or blue eyes.
Use the detected face only to veto small *unchanged* components. For linked
headphones, require the object classifier, both ear markers, the segmenter,
and independent evidence in the registered clean plate.
"""
import cv2
import numpy as np
from PIL import Image


def frame(raw, rgb):
    import portrait_feedback as feedback
    if not feedback.st.available():
        return None
    pose=feedback.detector()(Image.fromarray(raw))
    group=pose[59:71]
    if min(np.median(p[:,2]) for p in np.split(group,2))<.34:
        return None
    lr=np.array([g[:,:2].mean(0) for g in np.split(group,2)])
    c=lr.mean(0)
    d=float(np.linalg.norm(lr[1]-lr[0]))
    if d<19 or d>.56*min(raw.shape[:2]):
        return None
    # A conservative first window from DWPose. Get the actual eye contours,
    # nose and lip boundary from the anime landmark detector before cutting.
    from anime_face_detector._landmark import load_landmark_model
    boxes=np.array([[*(c-[1.22*d*r,d*r]),*(c+[1.22*d*r,1.1*d*r])] for r in (.84,1.,1.19)],np.float32)
    model=load_landmark_model(str(feedback.st.MODELS/"anime-hrnet.safetensors"),device="cuda:0")
    marks=np.median(model.detect(rgb[:,:,::-1].copy(),boxes),axis=0)
    if marks.shape!=(28,3) or not np.isfinite(marks).all():
        return None
    seen=np.array([g[:,:2].mean(0) for g in np.split(marks[11:23],2)])
    if np.linalg.norm(seen-lr,axis=1).max()>.33*d:
        return None
    return lr,marks


def veto_features(labels, difference, face):
    """Erase an entire false marker, never cut a hole in a larger accessory."""
    lr,marks=face
    unit=float(np.linalg.norm(lr[1]-lr[0]))
    note={}
    for name,group in (("mouth",marks[24:28]),("eye_L",marks[11:17]),
                       ("eye_R",marks[17:23]),("nose",marks[23:24])):
        if np.median(group[:,2])<.47:
            continue
        zone=np.zeros(labels.shape,"uint8")
        hull=cv2.convexHull(np.rint(group[:,:2]).astype("int32"))
        cv2.fillConvexPoly(zone,hull,1)
        p=max(2,int(unit*.06))
        zone=cv2.dilate(zone,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*p+1,)*2))
        for category in np.unique(labels[zone>0]):
            if not category:
                continue
            _,ids,stats,_=cv2.connectedComponentsWithStats((labels==category).astype("uint8"))
            for i in np.unique(ids[zone>0]):
                if i==0 or stats[i,4]>.245*unit*unit:
                    continue
                mask=ids==i
                if zone[mask].mean()>.84 and np.median(difference[mask])<40:
                    labels[mask]=0
                    note[name]=note.get(name,0)+int(stats[i,4])
    return note


def band_prompts(labels, source, difference, face):
    lr,_=face
    d=np.linalg.norm(lr[1]-lr[0])
    axis=(lr[1]-lr[0])/d
    down=np.array([-axis[1],axis[0]])
    c=lr.mean(0)
    y,x=np.ogrid[:labels.shape[0],:labels.shape[1]]
    u=((x-c[0])*axis[0]+(y-c[1])*axis[1])/d
    v=((x-c[0])*down[0]+(y-c[1])*down[1])/d
    fg=source[:,:,3]>109
    active=fg&(difference>26)
    def peak(mask):
        depth=cv2.distanceTransform(mask.astype("uint8"),cv2.DIST_L2,5)
        _,r,_,pt=cv2.minMaxLoc(depth)
        return list(pt) if r>=max(1.75,.012*d) else None
    sides=[]
    for s in (-1,1):
        at=(u*s>1.03)&(u*s<2.48)&(v>-.93)&(v<.72)
        point=peak((labels==1)&fg&at)
        if point is None:
            return None
        sides.append(point)
    crown=peak(active&(np.abs(u)<.52)&(v<-1.29)&(v>-3.72))
    if crown is None or abs((np.array(sides[0])-sides[1])@down)>.47*d:
        return None
    # Avoid prompts on the face or in the underpainted mass of hair.
    stable=peak(fg&(difference<24)&(np.abs(u)<.4)&(v<-.72)&(v>-1.88))
    if stable is None:
        return None
    refs=lr.round().astype(int).tolist()+[stable]
    clicks=[[sides[0],sides[1],[-1,-1]],sides+[crown],
            [sides[0],[-1,-1],[-1,-1]],[sides[1],[-1,-1],[-1,-1]],
            [crown,[-1,-1],[-1,-1]]]
    prompts=[p+refs for p in clicks]
    flags=[[1 if x>=0 else -1 for x,_ in p]+[0,0,0] for p in clicks]
    valid=((np.abs(u)>1.)|(v<-.95))&(v<.85)&(v>-3.85)&(np.abs(u)<2.65)
    return prompts,flags,valid,d


def recover_band(labels,raw,rgb,difference,face,segment):
    result=band_prompts(labels,raw,difference,face)
    if result is None:
        return None
    pts,flags,valid,d=result
    shape=labels.shape
    seeds=pts[1][:3]
    probs,scores=segment(raw,pts,flags)
    proposals=[]
    for masks,conf in zip(probs,scores):
        for low,q in zip(masks,conf):
            if q<.45:
                continue
            candidate=cv2.resize(low,shape[::-1])>0
            area=int(candidate.sum())
            if area<.06*d*d or area>3.2*d*d or valid[candidate].mean()<.965:
                continue
            if (difference[candidate]>28).mean()<.53:
                continue
            votes=sum(int(candidate[y,x]) for x,y in seeds)
            if not votes:
                continue
            proposals.append((votes,float(q),candidate&valid))
    if not any(n==3 and q>=.55 for n,q,_ in proposals):
        return None
    # A thinner headband can disappear from the high-IoU proposal. Accept
    # compatible local evidence for both ear pads and the bridge.
    whole=np.logical_or.reduce([m for n,q,m in proposals if n==3 or q>=.56])
    orig=raw[:,:,3]>12
    available=valid&orig
    core=whole&available
    r=max(2,round(.065*d))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
    support=(cv2.dilate(core.astype("uint8"),kernel)>0)&available
    # Restore omitted thin arcs against the bare painting, without ever
    # drawing outside the registered art. Require connection to a prompt.
    evidence=(difference>36)&support
    ink=core|evidence
    _,cc,stats,_=cv2.connectedComponentsWithStats(ink.astype("uint8"))
    keep=np.zeros(shape,bool)
    for i,(_,_,_,_,area) in enumerate(stats[1:],1):
        if area<max(9,.0007*d*d):
            continue
        m=cc==i
        if (core&m).sum()>=.3*area:
            keep|=m
    if not all(keep[y,x] for x,y in seeds):
        return None
    # Colour-sensitive final matte at full sampling resolution.
    from portrait_mask_fit import _refine
    mask=_refine(keep,rgb,difference,min(shape))&support
    if not all(mask[y,x] for x,y in seeds):
        return None
    _,ids,stats,_=cv2.connectedComponentsWithStats(mask.astype("uint8"))
    anchored={int(ids[y,x]) for x,y in seeds}
    # Discard disconnected slivers of hair left by graph cut. Keep a
    # separately drawn hinge only when supported by both predictions.
    for i,(_,_,_,_,area) in enumerate(stats[1:],1):
        if i not in anchored:
            island=ids==i
            if area<.019*d*d or (evidence[island]&core[island]).mean()<.72:
                mask[island]=False
    if mask.sum()>3.35*d*d or not (.78*core.sum()<=mask.sum()<=1.47*core.sum()):
        return None
    report=dict(source="wd+sam2.1+registered",evidence=len(proposals),
                pixels=int(mask.sum()),agreement=round(float((difference[mask]>28).mean()),4))
    return mask.astype("uint8"),report




def preserve_trim(candidates,scale):
    """Leave small regularly spaced teeth and stitches on the fabric.

    They have to follow one cloth surface. A pin or independent button
    should remain separate. Look for long thin runs of similar fragments.
    """
    pieces=[]
    for i,(role,m) in enumerate(candidates):
        if role!="wear":
            continue
        x,y,w,h=cv2.boundingRect(m)
        a=int(m.sum())
        if a==0 or a>.00054*scale**2 or max(w,h)>.037*scale:
            continue
        pieces.append((i,np.array([x+.5*w,y+.5*h]),np.sqrt(a)))
    drop=set()
    pool={i:(c,z) for i,c,z in pieces}
    while pool:
        k=next(iter(pool))
        line={k:pool.pop(k)}
        pending=[k]
        while pending:
            c,a=line[pending.pop()]
            for i,(p,t) in list(pool.items()):
                if .48<t/a<2.1 and np.linalg.norm(c-p)<1.05*(a+t):
                    pending.append(i)
                    line[i]=pool.pop(i)
        if len(line)<4:
            continue
        centres=np.array([pt for pt,_ in line.values()])
        thickness=np.median([v for _,v in line.values()])
        along,across=np.linalg.svd(centres-centres.mean(0),compute_uv=False)
        if along>3.6*max(across,.25*thickness) and along>2.1*thickness:
            drop.update(line)
    return [part for i,part in enumerate(candidates) if i not in drop],len(drop)

def complete_handle(labels,raw,rgb,difference,segment):
    """Test small held markers together with nearby changed, unclaimed paint.

    A model can return the handle as 'held' and just the logo as 'wear'.
    Require a common, high confidence whole object *and* independent masks
    of the two components before assigning both to the same wrist.
    """
    from portrait_mask_fit import _seed
    h,w=labels.shape
    scale=min(h,w)
    held=labels==2
    if not (.0006*scale**2<held.sum()<.019*scale**2) or not (labels==3).any():
        return None
    _,_,stats,_=cv2.connectedComponentsWithStats(held.astype("uint8"))
    if max(stats[1:,4])<.82*held.sum():
        return None
    r=max(2,round(.004*scale))
    m=(difference>67)&(raw[:,:,3]>60)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
    opened=cv2.morphologyEx(m.astype("uint8"),cv2.MORPH_OPEN,kernel)
    _,ids,s,_=cv2.connectedComponentsWithStats(opened)
    gap=cv2.distanceTransform((~held).astype("uint8"),cv2.DIST_L2,5)
    near=[]
    for i in sorted(range(1,len(s)),key=lambda k:-s[k,4]):
        area=s[i,4]
        if area<.0033*scale**2:
            break
        if area>.064*scale**2:
            continue
        ink=ids==i
        if gap[ink].min()>.09*scale or (ink&(labels==3)).sum()<.003*area:
            continue
        near.append(_seed(ink))
        if len(near)>=6:
            break
    if not near:
        return None
    p=_seed(held)
    points=[[q,[-1,-1]] for q in [p]+near]+[[p,q] for q in near]
    preds,scores=segment(raw,points,[[1,-1]]*(len(near)+1)+[[1,1]]*len(near))
    def proposals(i,cutoff):
        for low,q in zip(preds[i],scores[i]):
            if q<cutoff:
                continue
            mask=cv2.resize(low,(w,h))>0
            if mask.sum()>.077*scale**2 or (raw[:,:,3][mask]>85).mean()<.966:
                continue
            if not all(mask[y,x] for x,y in points[i] if x>=0):
                continue
            yield mask,float(q)
    handle=next((mask for mask,_ in proposals(0,.79)
                 if mask[held].mean()>.8 and mask.sum()<2.2*held.sum()),None)
    if handle is None:
        return None
    best=None
    for i in range(len(near)):
        for top,a in proposals(i+1,.82):
            if (difference[top]>38).mean()<.76 or top[held].mean()>.33:
                continue
            if (labels[top]==3).mean()<.016 or (labels[top]==1).mean()>.018:
                continue
            union=top|handle
            for both,b in proposals(i+1+len(near),.72):
                agreement=(union&both).sum()/(union|both).sum()
                if agreement<.82 or both[held].mean()<.8 or (difference[both]>32).mean()<.66:
                    continue
                rank=a+b+agreement
                if best is None or rank>best[0]:
                    best=rank,union|both,dict(agreement=round(float(agreement),4),
                                               confidence=round(float(b),4))
    if best is None:
        return None
    _,mask,note=best
    area=mask.sum()
    # Keep the grip even if its paint matches the pale clothing behind it.
    core=cv2.erode(mask.astype("uint8"),kernel)>0
    free=cv2.dilate(mask.astype("uint8"),kernel)>0
    flags=np.where(free,cv2.GC_PR_BGD,cv2.GC_BGD).astype("uint8")
    flags[mask]=cv2.GC_PR_FGD
    flags[core]=cv2.GC_FGD
    if core.any() and (~free).any():
        cv2.grabCut(rgb.copy(),flags,None,None,None,2,cv2.GC_INIT_WITH_MASK)
        aligned=(flags&1)>0
        if .94*area<aligned.sum()<1.11*area and aligned[held].mean()>.78:
            mask=aligned
    note["pixels"]=int(mask.sum())
    return mask.astype("uint8"),note

def reconcile(labels,raw,rgb,difference,traits):
    """Only consume coloured seeds after the entire reconstruction passes."""
    notes={}
    band=None
    if not traits.get("views"):
        return band,notes
    try:
        face=frame(raw,rgb)
        if face is None:
            return band,notes
        filtered=veto_features(labels,difference,face)
        if filtered:
            notes["protected_features"]=filtered
        if max(view.get("headphones",0.) for view in traits["views"])>=.68:
            import portrait_segment as sam
            if sam.installed():
                fitted=recover_band(labels,raw,rgb,difference,face,sam.segments)
                if fitted is not None:
                    band,notes["headphones"]=fitted
                    r=max(2,round(.06*np.linalg.norm(face[0][1]-face[0][0])))
                    zone=cv2.dilate(band,np.ones((2*r+1,)*2,np.uint8))>0
                    labels[zone]=0
    except (ImportError,ValueError,RuntimeError,OSError,cv2.error) as exc:
        notes["face_check_error"]=type(exc).__name__
        print("Accessory check skipped:",str(exc)[:180],flush=True)
    return band,notes
