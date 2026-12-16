"""Re-segment small adornments near their original drawing resolution.

The global label map provides meaning and position, not the final coverage.
A partial earring should not carry neighbouring hair or leave a fixed copy.
"""
import cv2
import numpy as np


def _kernel(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,)*2)


def _local_marks(labels,change,traits):
    """Find pin-sized evidence within an oversized guessed headpiece.

    A generator sometimes marks an entire headband while restoring only
    a hair clip. Restrict only the *additional SAM queries* to changed,
    high-contrast islands. The original semantic masks still gate the
    regular accessory pass, ownership and landmark vetoes.
    """
    views=(traits or {}).get("views") or ()
    if max((view.get("hair_ornament",0.) for view in views),default=0.)<.70:
        return None
    h,w=labels.shape
    s=min(w,h)
    n,idx,st,_=cv2.connectedComponentsWithStats((labels==1).astype(np.uint8))
    if n<2:
        return None
    big=np.max(st[:,2:4],axis=1)>.078*s
    big[0]=False
    if not big.any():
        return None
    changed=big[idx]&(change>60)
    # The bulk of the proposed band must be identical in the aligned
    # clean plate. A real large ribbon should not become a series of pins.
    amount=np.bincount(idx[changed],minlength=n)
    eligible=big&(amount<.23*st[:,4])
    evidence=changed&eligible[idx]
    if evidence.sum()<.000046*s*s:
        return None
    _,seeds,stats,_=cv2.connectedComponentsWithStats(evidence.astype(np.uint8))
    strong=np.bincount(seeds[change>92],minlength=len(stats))
    a=stats[:,4]
    box=stats[:,2]*stats[:,3]
    accept=((a>=max(8,.000041*s*s))&(a>=.14*box)&(strong>=.30*a)&
            (np.max(stats[:,2:4],axis=1)<.078*s))
    accept[0]=False
    if not accept.any():
        return None
    return accept[seeds].astype(np.uint8)


def _queries(labels,change,source):
    h,w=labels.shape
    s=min(w,h)
    scale=np.array([source.shape[1]/w,source.shape[0]/h])
    # Join disjoint strokes of a single tiny object. Keep the original
    # sparse label as independent validation of any locally proposed mask.
    raw=labels==1
    close=cv2.morphologyEx(raw.astype("uint8"),cv2.MORPH_CLOSE,_kernel(max(2,round(.003*s))))
    _,idx,stats,_=cv2.connectedComponentsWithStats(close)
    for i in sorted(range(1,len(stats)),key=lambda j:-stats[j,4]):
        x,y,bw,bh,area=map(int,stats[i])
        if min(bw,bh)<max(.009*s,6) or max(bw,bh)>.078*s or area<.000046*s*s:
            continue
        seed=(idx==i)&raw
        if (change[seed]>43).mean()<.46:
            continue
        d=max(bw,bh)
        side=int(np.clip(round(5.9*d),round(.15*s),round(.38*s)))
        l=max(0,min(x+bw//2-side//2,w-side))
        t=max(0,min(y+bh//2-side//2,h-side))
        corners=np.rint(np.array([[l,t],[l+side,t+side]])*scale).astype(int)
        (x0,y0),(x1,y1)=corners
        box=np.s_[t:t+side,l:l+side]
        cut=np.s_[y0:y1,x0:x1]
        ink=seed[box]
        core=(change[box]>53)&ink
        if not core.any():
            continue
        hit=cv2.minMaxLoc(cv2.distanceTransform(core.astype("uint8"),cv2.DIST_L2,5))[3]
        cx,cy=np.argwhere(ink).mean(0)[::-1]
        points=[hit,[cx,cy]]
        # A two-colour pin may be labelled on just one half. Ask for a
        # second point on each side and let geometry reject other objects.
        for dx,dy in ((.36,0.),(-.36,0.),(0.,.33),(0.,-.33)):
            points.append([cx+d*dx,cy+d*dy])
        yield dict(box=box,cut=cut,xy=(x-l,y-t),wh=(bw,bh),side=side,
                   seeds=ink,others=raw[box]&~ink,points=points)


def _infer(tiles,source,segment):
    # One encoder pass per sheet of up to four local crops. Padding stops
    # two unrelated ribbons on adjacent tiles becoming a single prediction.
    n=1 if len(tiles)==1 else 2
    step=512
    edge=8
    width=step-2*edge
    mosaic=np.full((step*n,step*n,4),255,np.uint8)
    points=[]
    marks=[]
    for k,m in enumerate(tiles):
        x=k%n*step+edge
        y=k//n*step+edge
        m["tile"]=np.s_[y:y+width,x:x+width]
        mosaic[m["tile"]]=cv2.resize(source[m["cut"]],(width,width),interpolation=cv2.INTER_CUBIC)
        pos=np.rint((np.array(m["points"])+.5)*width/m["side"]+[x,y]-.5).astype(int)
        for j in range(1,len(pos)):
            points.append([pos[0].tolist(),pos[j].tolist()])
            marks.append([1,1])
    masks,scores=segment(mosaic,points,marks)
    z=0
    for tile in tiles:
        for _ in tile["points"][1:]:
            for mask,score in zip(masks[z],scores[z]):
                if not .76<float(score)<1.1:
                    continue
                high=cv2.resize(mask,mosaic.shape[:2])
                local=high[tile["tile"]]
                if (local>0).sum()<.96*(high>0).sum():
                    continue
                yield tile,local,float(score)
            z+=1


def _score(q,logit,conf,change):
    side=q["side"]
    region=cv2.resize(logit,(side,side))>0
    x,y,bw,bh=cv2.boundingRect(region.astype("uint8"))
    u,v=q["xy"]
    w,h=q["wh"]
    d=max(w,h)
    area=region.sum()
    seed=q["seeds"]
    if (area<.43*seed.sum() or area>4.5*seed.sum() or
            max(bw,bh)>1.98*d or min(x,y)<3 or max(x+bw,y+bh)>side-3 or
            abs(x+bw*.5-u-w*.5)>.62*d or abs(y+bh*.5-v-h*.5)>.62*d):
        return
    recall=(region&seed).sum()/seed.sum()
    agreement=(change[q["box"]][region]>35).mean()
    if (recall<.38 or agreement<.47 or (region&q["others"]).sum()>(.08 if agreement>.80 else .045)*area or
            area<.20*bw*bh):
        return
    # Reward a clearly registered, complete object over a bright highlight.
    fill=min(1.,area/(w*h))
    return float(.48*conf+.19*recall+.17*agreement+.16*fill)


def restore(candidates,source,labels,change,segment=None,*,traits=None):
    """Return refined candidates plus independent high-resolution alpha patches."""
    from itertools import islice
    from portrait_segment import installed,segments
    extra={}
    note=dict(accepted=[])
    if segment is None:
        if not installed():
            return candidates,extra,note
        segment=segments
    tiles=list(islice(_queries(labels,change,source),8))
    if len(tiles)<8:
        local=_local_marks(labels,change,traits)
        if local is not None:
            more=list(islice(_queries(local,change,source),8-len(tiles)))
            for q in more:
                q["localized"]=True
            if more:
                note["local_queries"]=len(more)
                tiles.extend(more)
    if not tiles:
        return candidates,extra,note
    note["crops"]=len(tiles)
    for i in range(0,len(tiles),4):
        try:
            for q,m,conf in _infer(tiles[i:i+4],source,segment):
                score=_score(q,m,conf,change)
                if score and score>q.get("score",.65):
                    q.update(score=score,logit=m,conf=conf)
        except (RuntimeError,OSError,ValueError,ImportError) as exc:
            note["unavailable"]=type(exc).__name__
            return candidates,extra,note
    pieces=list(candidates)
    for q in sorted(tiles,key=lambda q:-q.get("score",0)):
        if "score" not in q:
            continue
        box,cut=q["box"],q["cut"]
        sh=source[cut].shape[:2]
        mag=cv2.resize(q["logit"],sh[::-1])
        # Interpolate only the one-pixel transition at the actual contour.
        inside=(mag>0).astype("uint8")
        count,ids,stats,_=cv2.connectedComponentsWithStats(inside)
        if count<2:
            continue
        core=ids==(1+stats[1:,4].argmax())
        if core.sum()<.94*inside.sum() or (source[cut][core,3]>128).mean()<.92:
            continue
        alpha=cv2.GaussianBlur(core.astype(np.float32),(3,3),.55)
        mask=cv2.resize(alpha,(q["side"],q["side"]),interpolation=cv2.INTER_AREA)>.42
        support=cv2.dilate(mask.astype("uint8"),_kernel(max(1,round(.09*max(q["wh"])))))>0
        replace=None
        conflict=False
        detach=[]
        for j,(role,part) in enumerate(pieces):
            old=part[box]>0
            common=(old&support).sum()
            if not common:
                continue
            if role=="head" and j not in extra and common<.58*part.sum():
                # A low-resolution mask can attach a disconnected pin to a
                # much larger headpiece. Only release whole surface islands.
                _,ids,stats,_=cv2.connectedComponentsWithStats(part)
                islands=np.unique(ids[box][mask&old])
                if len(islands) and stats[islands,4].sum()<1.25*mask.sum():
                    dots=np.isin(ids,islands)
                    if (dots[box]&support).sum()>.79*dots.sum():
                        detach.append((j,dots))
                        continue
            if role!="head" or j in extra or replace is not None or common<.58*part.sum():
                if (old&mask).sum()>.032*mask.sum():
                    conflict=True
                    break
                continue
            replace=j
        if conflict:
            continue
        if q.get("localized") and (q["conf"]<.81 or
                (mask&q["seeds"]).sum()<.72*q["seeds"].sum() or
                (change[box][mask]>50).mean()<.52):
            continue
        if replace is None and ((mask&q["seeds"]).sum()<.49*q["seeds"].sum() or
                                 (change[box][mask]>61).mean()<.49):
            continue
        for j,dots in detach:
            role,layer=pieces[j]
            item=layer.copy()
            item[dots]=0
            pieces[j]=(role,item)
        if replace is None:
            replace=len(pieces)
            pieces.append(None)
        for j,piece in enumerate(pieces):
            if j!=replace and piece is not None:
                overlap=piece[1][box]>0
                if overlap.any():
                    mask[overlap]=False
                    alpha[cv2.resize(overlap.astype("uint8"),sh[::-1],interpolation=cv2.INTER_NEAREST)>0]=0.
        part=np.zeros_like(labels)
        part[box]=mask
        pieces[replace]=("head",part)
        extra[replace]=(cut,alpha)
        note["accepted"].append(dict(index=replace,confidence=round(q["conf"],3),
                                     pixels=int(core.sum())))
    return pieces,extra,note
