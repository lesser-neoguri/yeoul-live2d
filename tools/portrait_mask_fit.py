"""Verify partial accessory masks against registered paint and the local segmenter.

A colour map sometimes marks only the two tails of a bow. Never expand a
label into a face or shirt on proximity alone. The segmenter must see the
same object in both the marked and the unclaimed, changed area, and the
underpainting must actually have removed it.
"""
import cv2
import numpy as np


def _seed(mask):
    distance=cv2.distanceTransform(mask.astype("uint8"),cv2.DIST_L2,5)
    return list(cv2.minMaxLoc(distance)[3])


def _clicks(masks,change):
    size=min(change.shape)
    occupied=np.maximum.reduce([piece for _,piece in masks])>0
    orphan=(change>39)&~occupied
    r=max(1,int(.004*size))
    core=cv2.morphologyEx(orphan.astype("uint8"),cv2.MORPH_OPEN,np.ones((2*r+1,2*r+1),np.uint8))
    count,regions,stats,_=cv2.connectedComponentsWithStats(core)
    if count==1:
        return
    for index,(role,piece) in enumerate(masks):
        mask=piece>0
        x,y,w,h=cv2.boundingRect(piece)
        if role=="held" or min(w,h)<.014*size or max(w,h)>.4*size:
            continue
        gap=cv2.distanceTransform((~mask).astype("uint8"),cv2.DIST_L2,5)
        candidates=np.unique(regions[(gap>0)&(gap<max(.025*size,.55*min(w,h)))])
        seed=_seed(mask)
        found=0
        for i in sorted(candidates,key=lambda i:-stats[i,-1]):
            if not i or stats[i,-1]<max(18,.17*mask.sum()) or min(stats[i,2:4])<7:
                continue
            point=_seed(regions==i)
            if gap[point[1],point[0]]>max(.13*size,min(w,h)*1.3):
                continue
            yield index,[point,seed],[1,1]
            yield index,[point,point],[1,-1]
            found+=1
            if found==2:
                break


def _refine(mask,rgb,change,scale):
    """Snap the outline at paint resolution, keeping the thin ink with the part."""
    pad=max(2,round(.009*scale))
    x,y,w,h=cv2.boundingRect(mask.astype("uint8"))
    box=np.s_[max(0,y-2*pad):y+h+2*pad,max(0,x-2*pad):x+w+2*pad]
    seed=mask[box].astype("uint8")
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(pad*2+1,)*2)
    free=cv2.dilate(seed,kernel)>0
    core=cv2.erode(seed,kernel)>0
    flags=np.zeros_like(seed)
    flags[free]=cv2.GC_PR_BGD
    flags[seed!=0]=cv2.GC_PR_FGD
    flags[core&(change[box]>32)]=cv2.GC_FGD
    if not ((flags==0).any() and (flags==cv2.GC_FGD).any()):
        return mask
    cv2.grabCut(rgb[box].copy(),flags,None,None,None,3,cv2.GC_INIT_WITH_MASK)
    altered=(flags&1)>0
    if not .79*seed.sum()<altered.sum()<1.22*seed.sum():
        return mask
    refined=mask.copy()
    refined[box]=altered
    return refined


def complete(masks,raw,rgb,change,segment=None):
    """Return disjoint masks and a record of evidence for every accepted merge."""
    report={"accepted":[]}
    masks=[(r,m.copy()) for r,m in masks]
    if not masks:
        return masks,report
    h,w=change.shape
    scale=min(w,h)
    from itertools import islice
    probes=list(islice(_clicks(masks,change),24))
    if not probes:
        return masks,report
    if segment is None:
        import portrait_segment as sam
        if not sam.installed():
            report["status"]="unavailable"
            return masks,report
        segment=sam.segments
    points=[p for _,p,_ in probes]
    labels=[l for _,_,l in probes]
    report["prompts"]=len(points)
    try:
        predictions,scores=segment(raw,points,labels)
    except (ValueError,RuntimeError,OSError,ImportError) as exc:
        report["status"]="unavailable"
        report["error"]=type(exc).__name__
        return masks,report
    foreground=raw[:,:,3]>85
    maximum=min(.093*foreground.sum(),.090*scale*scale)
    occupied=np.maximum.reduce([m for _,m in masks])>0
    # First rank candidates on the original masks, then resolve duplicates.
    pool=[]
    for index,((i,pts,_),row) in enumerate(zip(probes,scores)):
        piece=masks[i][1]>0
        count=piece.sum()
        if not count:
            continue
        for k,score in enumerate(row):
            if not .74<=score<=1.1:
                continue
            pred=predictions[index,k]
            if (pred>0).mean()*w*h>1.25*maximum:
                continue
            region=cv2.resize(pred,(w,h),interpolation=cv2.INTER_LINEAR)>0
            area=region.sum()
            if not 1.15*count<area<min(maximum,8.5*count):
                continue
            x,y,bw,bh=cv2.boundingRect(region.astype("uint8"))
            if max(bw,bh)>.44*scale or (region&foreground).sum()<.92*area:
                continue
            affinity=(piece&region).sum()/count
            agreement=(change[region]>35).mean()
            extra=region&~occupied
            if (affinity<.74 or agreement<.78 or extra.sum()<max(20,.17*count) or
                    (change[extra]>35).mean()<.74 or not all(region[y,x] for x,y in pts)):
                continue
            pool.append((float(score)*.44+agreement*.36+affinity*.2,i,index,k))
    spent=set()
    for _,i,index,k in sorted(pool,reverse=True):
        if i in spent:
            continue
        region=cv2.resize(predictions[index,k],(w,h))>0
        region=_refine(region,rgb,change,scale)&foreground
        role,part=masks[i]
        join,conflict=[],False
        for j,(kind,layer) in enumerate(masks):
            common=(region&(layer>0)).sum()
            if not common:
                continue
            if j in spent or kind=="held" or kind!=role:
                conflict=True
                break
            if common>=.69*layer.sum():
                join.append(j)
            else:
                conflict=True
                break
        if conflict or i not in join:
            continue
        new=region&~occupied
        if not new.any() or (change[new]>32).mean()<.76:
            continue
        area=int(region.sum())
        if area>maximum*1.15:
            continue
        # Keep the original outline near each trusted seed, never a long
        # disconnected stroke that happened to share a semantic label.
        shell=cv2.dilate(region.astype("uint8"),np.ones((5,5),np.uint8))>0
        for j in join:
            region|=shell&(masks[j][1]>0)
            masks[j][1][:]=0
        part[region]=1
        occupied|=region
        spent.update(join)
        report["accepted"].append(dict(role=role,fragments=len(join),added_px=int(new.sum()),
                                  confidence=round(float(scores[index,k]),3)))
    return [(r,m) for r,m in masks if m.any()],report
