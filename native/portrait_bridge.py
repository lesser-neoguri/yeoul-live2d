"""Continue a truncated hair lock in the occluded area behind a moving limb.

Work in the unrolled input frame. Both the cut and the two visible tangents
must be supported by the painting. Only change hidden hair, before locks are
traced, textured and rigged. The hand is never used as a paint source.
"""
import cv2
import numpy as np


def _smooth(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def _edge(mask):
    return np.where(mask.any(axis=1),mask.shape[1]-1-np.argmax(mask[:,::-1],axis=1),-1)


def _candidate(edge,cover,y,d,solid):
    """Find a root clipped against a palm and its two exposed endpoints."""
    x0,x1=edge[y-1:y+1]
    delta=x1-x0
    if not max(6.,.115*d)<=delta<=1.20*d:
        return
    radius=max(2,round(.049*d))
    if not cover[y,x1] or x0<0:
        return
    window=max(4,round(.21*d))
    tip=min(len(edge)-window,y+round(2.65*d))
    if tip-y<window or y<window+1 or x0+window>=cover.shape[1]:
        return
    # Suppress isolated specks, natural notches on an unconstrained contour,
    # and a second ponytail that never reconnects under the occluding limb.
    ys=np.arange(y,tip)
    ex=edge[ys]
    hidden=cover[ys,np.maximum(0,ex)]&(ex>=0)
    clear=np.flatnonzero(np.convolve((~hidden).astype(int),[1]*radius,"valid")==radius)
    if not len(clear):
        return
    end=y+int(clear[0])
    if end-y<.22*d or np.mean(hidden[:end-y])<.77:
        return
    last=int(edge[end])
    if not .055*d<last-x0<2.60*d:
        return
    # The far end must actually join the original contour in this
    # neighbourhood. A free curl crossing a wrist can be a separate lock.
    lo=max(0,int(min(x0,x1,last)-.47*d))
    hi=min(solid.shape[1],int(max(x0,x1,last)+radius*2+1))
    section=solid[y-2:end+radius+2,lo:hi].astype("uint8")
    _,ids=cv2.connectedComponents(section)
    owner=ids[1,x0-lo]
    if not owner or ids[2,x1-lo]!=owner or ids[end-y+2,last-lo]!=owner:
        return
    # A separate strand can meet this one *after* the arm. Require
    # support at the entry too, before the two locks converge.
    _,entry=cv2.connectedComponents(section[:2+max(2,round(.72*(end-y)))])
    if entry[1,x0-lo]!=entry[2,x1-lo]:
        return
    before=edge[y-window:y].astype(float)
    after=edge[end:end+window].astype(float)
    if np.max(abs(np.diff(before)))>max(4,.050*d) or np.max(abs(np.diff(after)))>max(4,.065*d):
        return
    left=np.polyfit(np.arange(-window,0),before,1)
    right=np.polyfit(np.arange(window),after,1)
    if min(left[0],right[0])<-.52 or max(left[0],right[0])>2.8:
        return
    # Locate the entry of the previous visible contour into the same limb.
    span=np.arange(y,end)
    prior=np.rint(np.polyval(left,span-y)).astype(int).clip(0,cover.shape[1]-1)
    join=cover[span,prior]
    a=np.flatnonzero(join)
    if not len(a) or join[a[0]:].mean()<.77:
        return
    start=y+int(a[0])
    # Refine the entry against the last *visible* edge, not a long
    # extrapolation. The hair may already be turning as it reaches the arm.
    local=solid[y:start+1]&~cover[y:start+1]
    visible=_edge(local)
    idx=np.arange(len(visible))
    good=np.flatnonzero((abs(visible-prior[idx])<.14*d)&(visible>=x0))
    if len(good)>=4:
        peak=good[np.argmax(visible[good])]
        if peak>2:
            start=y+int(peak)+1
            first_slope=np.clip((visible[peak]-visible[max(0,peak-window)])/
                                min(peak,window),0.,1.6)
            left[0]=max(left[0],first_slope)
            left[1]=visible[peak]-left[0]*(start-y-1)
    if end-start<max(7,.15*d):
        return
    first=float(np.polyval(left,start-y))
    if not 0<last-first<3.6*(end-start):
        return
    # The plate must cover the entire new contour. Never manufacture hair
    # in open air or erase the beginning of a legitimate switchback curl.
    tt=(span-start).clip(0)/(end-start)
    pos=first+(last-first)*tt+tt*(1-tt)*((1-tt)*((end-start)*left[0]-(last-first))
                                     -tt*((end-start)*right[0]-(last-first)))
    pos[span<start]=np.polyval(left,span[span<start]-y)+.35
    if (edge[span]<pos-max(3,.07*d)).mean()>.17:
        return
    return start,end,pos,left


def _bridge(layer,edge,cover,y,box,d):
    start,end,pos,left=box
    yy=np.arange(y,end)[:,None]
    u=max(0,int(min(pos)-.56*d))
    v=min(layer.shape[1],int(max(edge[y:end+1])+.14*d+1))
    src=layer[y:end,u:v]
    before=src.copy()
    xx=np.arange(u,v)[None,:]
    dist=pos[:,None]-xx
    line=np.polyval(left,yy-y)
    band=xx-line
    # Both samples come from the hair's own visible side. A side is
    # trusted only where it has pigment and support from the opposite end.
    width=max(4,round(.17*d))
    yy1=max(y-1,0)
    yy2=end
    def sample(row,edge_x):
        sx=(edge_x-np.maximum(dist,1.)).astype(np.float32)
        sy=np.full_like(sx,row)
        return cv2.remap(layer,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    incoming=sample(yy1,edge[yy1])
    outgoing=sample(yy2,edge[yy2])
    a,b=incoming[:,:,3]/255.,outgoing[:,:,3]/255.
    look=(dist>=1)&(dist<width)&(a>.85)&(b>.85)
    if look.sum()<max(10,.15*width*(end-y)):
        return
    color_in=np.median(incoming[look,:3],axis=0)
    color_out=np.median(outgoing[look,:3],axis=0)
    diff=color_out-color_in
    if abs(diff.mean())>82 or np.max(abs(diff-diff.mean()))>59:
        return
    # Ensure the two masks already touch. No bridge between distant locks.
    probe=(yy>=start)&(yy<end)&(dist>=1)&(dist<width)
    if np.mean(src[probe,3]>81)<.66:
        return
    t=_smooth((yy-start)/(end-start))
    w0=(1.-t)*a
    w1=t*b
    paint=(w0[:,:,None]*incoming[:,:,:3]+w1[:,:,None]*outgoing[:,:,:3])
    paint/=np.maximum(.01,w0+w1)[:,:,None]
    # Blend a narrow strip into the original drawing along the hair flow.
    # Stop at a true gap inside the lock or the edge of the occluder.
    amount=_smooth((band+width)/width)*_smooth((yy-start+1)/max(2,width*.5))
    amount*=_smooth((end-yy)/max(2,width*.46))
    amount*=cover[y:end,u:v]*np.clip((w0+w1)*2.,0.,1.)
    keep=np.minimum(1.,_smooth((dist+1.28)/1.56))
    use=(cover[y:end,u:v]&(dist<1.0))|(amount>0)
    ink=src[:,:,:3].astype(float)
    pigment=ink+(paint-ink)*amount[:,:,None]
    alpha=src[:,:,3].astype(float)
    alpha=np.maximum(alpha,255.*amount)*keep
    src[use,:3]=np.rint(pigment[use]).clip(0,255).astype(np.uint8)
    src[use,3]=np.rint(alpha[use]).astype(np.uint8)
    return int(np.count_nonzero(np.any(src!=before,axis=2)))


def restore(images,frame):
    """Repair a sudden exposed cut only when a moving hand covers that cut."""
    hands=[a[:,:,3] for name,a in images.items() if name.startswith("handwear")]
    hair=images.get("back hair")
    if hair is None or not hands or frame.unit<12:
        return []
    cover=np.maximum.reduce(hands)>85
    if not cover.any():
        return []
    d=frame.unit
    radius=max(1,min(3,round(.031*d)))
    cover=cv2.dilate(cover.astype("uint8"),cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,(2*radius+1,)*2))>0
    reports=[]
    for sign in (1,-1):
        layer=hair[:,::sign]
        occ=cover[:,::sign]
        solid=layer[:,:,3]>109
        edge=_edge(solid)
        centre=frame.cx if sign==1 else hair.shape[1]-1-frame.cx
        jumps=np.flatnonzero((np.diff(edge)>max(5.,.11*d))&(edge[:-1]>centre+.53*d))+1
        last=0
        for y in jumps:
            if y<max(last,frame.cy-.55*d):
                continue
            candidate=_candidate(edge,occ,int(y),d,solid)
            if not candidate:
                continue
            changed=_bridge(layer,edge,occ,int(y),candidate,d)
            if changed:
                last=candidate[1]
                reports.append(dict(side="R" if sign==1 else "L",start=int(y),
                                    end=last,pixels=changed))
    return reports
