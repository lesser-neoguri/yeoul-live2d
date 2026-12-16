"""Reconstruct the narrow lead crossing a garment around a registered clip.

A clip may have its own alpha while the connected cable disappears halfway
through a sleeve or a pale shirt. Follow *two* thin parallel strokes from the
actual clip. Nothing is synthesised when either path lacks image evidence.
"""
import cv2
import numpy as np
from PIL import Image


def _score(rgb,radius,polarity=1.):
    """Match light and dark ridges of several widths, with a strong centre."""
    rgb=rgb.astype(np.float32)
    value=rgb.mean(2)
    result=np.zeros_like(value)
    width=np.zeros_like(value)
    ext=max(1,int(round(radius*.53)))
    for r in range(max(2,round(.58*radius)),max(3,round(1.47*radius))+1):
        image=value*polarity
        low=cv2.erode(image,np.ones((1,max(1,round(.75*radius))),np.uint8))
        left,right=(np.roll(low,s,1) for s in (r,-r))
        strength=np.minimum(image-left,image-right)
        # Reject an arbitrary expanse between distant unrelated edges.
        shoulder=(np.roll(image,r-1,1)+np.roll(image,1-r,1))*.5
        line=np.minimum(strength,(image-shoulder)*.5+strength*.76)
        other=(np.roll(image,r+ext,1)-left+np.roll(image,-r-ext,1)-right)*.5
        score=np.clip(line/32.,0.,1.)*(.70+.30*np.clip(other/35.,0,1))
        score-=.14*abs(r/radius-1.)
        win=score>result
        result[win]=score[win]
        width[win]=r
    result[:,:r+ext]=0
    result[:,-r-ext:]=0
    return result,width


def path(score,width,x0,radius):
    """Finite horizon shortest path starting at the registered socket."""
    h,w=score.shape
    if min(h,w)<12:
        return None
    weight=score-.40
    prev=-.79*np.square((np.arange(w)-x0)/max(1.,radius))
    back=np.zeros(score.shape,np.int8)
    trace=[]
    gain=0.
    # Lateral slope is in pixels per scanline, independent of resolution.
    shifts=np.arange(-2,3)
    for i in range(h):
        state=np.array([np.roll(prev,shift)-.085*shift**2 for shift in shifts])
        k=state.argmax(0)
        back[i]=shifts[k]
        prev=weight[i]+state.max(0)
        prev[[0,1,-1,-2]]=-1e5
        p=int(np.argmax(prev))
        trace.append((prev[p],i,p))
        gain=max(gain,prev[p])
        # Never chase a neighbouring fold after a real occlusion.
        if gain-prev[p]>max(4.,2.05*radius):
            break
    p,y,x=max(trace)
    curve=np.zeros(y+1,np.int32)
    for row in range(y,-1,-1):
        curve[row]=x
        x-=int(back[row,x])
    rows=np.arange(len(curve))
    signal=score[rows,curve]
    if len(curve)<4:
        return None
    widths=width[rows,curve]
    return curve,widths,signal


def trace(src,alpha,unit,polarity=1.):
    x,y,w,h=cv2.boundingRect((alpha>110).astype("uint8"))
    if (h<.09*unit or h>.56*unit or w<.036*unit or w>.20*unit or h<1.38*w):
        return None
    cx=x+.5*w
    radius=max(2.,min(.034*unit,.195*w))
    left=max(0,x-int(1.92*unit))
    right=min(src.shape[1],x+int(1.92*unit))
    top=max(0,y-int(1.11*unit))
    bottom=min(len(src),y+h+int(3.83*unit))
    crop=src[top:bottom,left:right]
    score,width=_score(crop[:,:,:3],radius,polarity)
    score[crop[:,:,3]<180]=0
    # No assumption of centre-screen placement. Search from both terminals.
    tails=[]
    for sign,start in [(-1,y),(1,y+h-1)]:
        sl=slice(start-top,None,sign)
        line=path(score[sl],width[sl],cx-left,radius)
        if line is None:
            return None
        u,v,confidence=line
        rows=start+np.arange(len(u))*sign
        tails.append((rows,u+left,v,confidence))
    return tails

def _visible_ends(trace,unit):
    for i,(rows,_,rad,confidence) in enumerate(trace):
        if (len(rows)<(.21 if i==0 else .74)*unit or np.mean(confidence>.47)<.64
                or float(np.std(rad))>.54*np.median(rad)):
            return False
    return True


def _behind(trace,src,unit,radius,polarity=1.):
    """Reacquire a lead on the other side of a foreground hand."""
    rows,xx,_,_=trace[1]
    top=rows[-1]
    x0=xx[-1]
    k=min(len(xx),max(4,round(.23*unit)))
    slope=np.clip((float(x0)-xx[-k])/k,-1.,1.)
    left=max(0,x0-round(1.93*unit))
    right=min(src.shape[1],x0+round(1.93*unit))
    area=src[top:top+round(2.43*unit),left:right]
    if min(area.shape[:2])<.64*unit:
        return None
    score,width=_score(area[:,:,:3],radius,polarity)
    score[area[:,:,3]<150]=0.
    choices=[]
    for offset in np.arange(.39,1.04,.08):
        skip=round(unit*offset)
        guess=x0+skip*slope-left
        for delta in (-.18,0.,.18):
            p=path(score[skip:],width[skip:],guess+delta*unit,radius)
            if p is None:
                continue
            xs,v,c=p
            if len(xs)<.61*unit or np.mean(c>.5)<.6:
                continue
            start=np.flatnonzero(c>.5)[0]
            if abs(xs[start]-guess)>.26*unit:
                continue
            gain=c.sum()-.39*len(xs)-.10*abs(xs[start]-guess)
            choices.append((gain,skip+start,xs[start:],v[start:],c[start:]))
    if not choices:
        return None
    _,skip,xs,v,c=max(choices,key=lambda q:q[0])
    y=np.arange(len(xs))+skip
    # A garment's outer stroke can continue beyond a lead. Stop at contact
    # with the silhouette, never steal a piece of the actual shirt outline.
    rim=cv2.distanceTransform((area[:,:,3]>160).astype("uint8"),cv2.DIST_L2,5)
    ends=np.flatnonzero(rim[y,xs]<1.48*radius)
    n=int(ends[0]) if len(ends) else len(y)
    if n<.57*unit:
        return None
    return y[:n]+top,xs[:n]+left,v[:n],c[:n]


def _paint(src,slices,unit,radius):
    """Keep original line work and both terminals. No flat replacement wire."""
    mask=np.zeros(src.shape[:2],np.uint8)
    soft=np.zeros_like(mask)
    for j,(rows,centers,width,signal) in enumerate(slices):
        if j==0:
            # Stop at the upper edge of the garment, behind any hair.
            opaque=src[rows,centers,3]>235
            pad=max(2,round(.059*unit))
            left=src[rows,np.maximum(0,centers-pad),3]
            right=src[rows,np.minimum(src.shape[1]-1,centers+pad),3]
            end=np.flatnonzero(~opaque|(np.minimum(left,right)<115))
            if len(end):
                n=min(len(rows),max(round(.14*unit),end[0]+1))
                rows,centers,width,signal=(a[:n] for a in (rows,centers,width,signal))
        z=cv2.GaussianBlur(centers.astype(np.float32)[:,None],(1,0),sigmaX=.1,
                           sigmaY=max(1.,.78*radius)).ravel()
        local=cv2.GaussianBlur(width.astype(np.float32)[:,None],(1,0),sigmaX=.1,
                               sigmaY=max(1.,.82*radius)).ravel()
        rad=np.clip(local+.58,.89*radius,1.48*radius)
        if j==0:
            rad=np.minimum(rad,1.02*radius)
        # A long interval with weak measurements at either end is a real cut.
        for i,y in enumerate(rows):
            cx=z[i]
            lo=max(0,int(cx-3.6*radius))
            hi=min(src.shape[1],int(cx+3.6*radius)+1)
            diff=np.abs(np.arange(lo,hi)-cx)
            mask[y,lo:hi]=255*(diff<=rad[i]+1.37*radius)
            fade=np.clip(rad[i]+.48-diff,0,1)
            if j==0:
                fade*=np.clip((len(rows)-i)/2.,0,1)
            soft[y,lo:hi]=np.rint(255*fade)
    return soft,mask


def _between(tails,wire,radius):
    """Continue the observed profile behind the hand, interpolating both tangents."""
    rows,xs,_,_=tails[1]
    below,x1,_,_=tails[2]
    n=int(below[0]-rows[-1])
    if n<2:
        return 0
    k=min(len(rows),len(below),max(4,round(6*radius)))
    reach=min(1.,2*abs(float(xs[-1])-x1[0])/n+.36)
    a=np.clip((float(xs[-1])-xs[-k])/(k-1),-reach,reach)
    b=np.clip((float(x1[k-1])-x1[0])/(k-1),-reach,reach)
    i=np.arange(1,n)
    t=i/n
    q=t*t*(3.-2.*t)
    center=xs[-1]*(1.-q)+x1[0]*q+n*t*(1.-t)*(a*(1.-t)-b*t)
    half=int(np.ceil(radius*2.))
    offset=np.arange(-half,half+1)
    def profile(yy,xx):
        left=np.clip(xx[:,None]+offset,0,wire.shape[1]-1)
        return np.median(wire[yy[:,None],left,:].astype(np.float32),axis=0)
    start=profile(rows[-k:],xs[-k:])
    end=profile(below[:k],x1[:k])
    # Sample in subpixel coordinates so the exposed edge cannot stair-step
    # if the hand shifts away from this originally hidden span.
    palette=start*(1.-t[:,None,None])+end*t[:,None,None]
    palette[:,:,:3]*=palette[:,:,3:]/255.
    cols=np.rint(center[:,None]+offset).astype(int)
    uv=(cols-center[:,None]+half).astype(np.float32)
    v=np.broadcast_to((i-1)[:,None],uv.shape).astype(np.float32)
    patch=cv2.remap(palette.astype(np.float32),uv,v,cv2.INTER_LINEAR)
    patch[:,:,:3]*=255./np.maximum(1.,patch[:,:,3:])
    target=rows[-1]+i
    ok=(cols>=0)&(cols<wire.shape[1])&(patch[:,:,3]>0)
    wire[np.broadcast_to(target[:,None],cols.shape)[ok],cols[ok]]=np.rint(patch[ok]).clip(0,255)
    return int(ok.sum())


def separate(src,under,clip,unit,forearm=None):
    """Keep traceable headset cords with their clip; require both directions."""
    if min(src.shape[:2])<48 or unit<28:
        return None
    # A thin cable has consistent polarity. Picking either side at each row
    # independently causes the trace to wander over its own rim or a cuff.
    candidates=[]
    for sign in (1.,-1.):
        line=trace(src,clip[:,:,3],unit,sign)
        if line and _visible_ends(line,unit):
            colour=np.vstack([src[t[0],t[1],:3] for t in line]).astype(np.float32)
            spread=np.std(colour,axis=0).mean()
            strength=np.mean([np.mean(t[3]) for t in line])
            support=min(1.,len(line[1][0])/(1.5*unit))
            if spread<47.:
                candidates.append((strength+.18*support-.004*spread,sign,line))
    if not candidates:
        return None
    _,sign,tracks=max(candidates,key=lambda c:c[0])
    radius=float(np.median(tracks[1][2]))
    if forearm is not None:
        rows,x,_,_=tracks[1]
        if np.hypot(x[-1]-forearm[0],rows[-1]-forearm[1])<1.18*unit:
            tail=_behind(tracks,src,unit,radius,sign)
            if tail is not None:
                tracks.append(tail)
    matte,mask=_paint(src,tracks,unit,radius)
    # A mask independently extracted at the connector owns the detail.
    wire=clip.copy()
    draw=(matte>wire[:,:,3])&(src[:,:,3]>162)
    wire[draw]=src[draw]
    wire[draw,3]=np.minimum(wire[draw,3],matte[draw])
    hidden=_between(tracks,wire,radius) if len(tracks)==3 else 0
    x,y,w,h=cv2.boundingRect(mask)
    edge=round(4.*radius)
    rect=np.s_[max(0,y-edge):y+h+edge,max(0,x-edge):x+w+edge]
    plate=under.copy()
    allowed=(mask[rect]>0)&(under[rect][:,:,3]>195)&(clip[rect][:,:,3]<25)
    if not allowed.any():
        return None
    # Fill only the narrow strip on the isolated shirt. Avoid any spread of
    # black transparent texels or the clip removed by the earlier edit.
    region=plate[rect]
    data=region[:,:,:3].copy()
    valid=region[:,:,3]>195
    data[~valid]=255
    cleaned=cv2.inpaint(data,allowed.astype(np.uint8),max(2.,1.5*radius),cv2.INPAINT_NS)
    region[allowed,:3]=cleaned[allowed]
    return wire,plate,dict(lengths=[len(t[0]) for t in tracks],radius=radius,
                           scored=round(float(np.mean(np.hstack([t[3] for t in tracks]))),3),
                           pixels=int(draw.sum()),hidden=hidden)


def cut_lead(src,clip,unit):
    """Recognise an already separated cord with a wider inline control.

    It may be grouped with the headphones by the marker model. Attaching
    this whole span to the skull drags it over a stationary garment. Look
    for a continuous paired stroke on both sides of a wider connector.
    """
    opaque=(clip[:,:,3]>110)&(src[:,:,3]>145)
    x,y,w,h=cv2.boundingRect(opaque.astype(np.uint8))
    if h<1.02*unit or w>.68*h:
        return None
    mask=opaque[y:y+h,x:x+w]
    sizes=mask.sum(1)
    median=float(np.median(sizes))
    if not .013*unit<=median<=.095*unit or np.count_nonzero(sizes)<.95*h:
        return None
    span=np.where(sizes>0,w-np.argmax(mask[:,::-1],1)-np.argmax(mask,1),0)
    if (span>sizes+1).mean()>.12:
        return None
    broad=(sizes>=max(1.44*median,median+2.))
    sections=np.diff(np.r_[0,broad.astype(np.int8),0])
    boxes=[(l,r) for l,r in zip(np.flatnonzero(sections>0),np.flatnonzero(sections<0))
           if .083*unit<=r-l<=.52*unit and min(l,h-r)>.16*unit]
    if not boxes:
        return None
    l,r=max(boxes,key=lambda k:k[1]-k[0])
    radius=max(2.,.42*median)
    pad=int(np.ceil(3.*radius+2))
    start=max(0,x-pad)
    region=src[y:y+h,start:x+w+pad,:3]
    score=0.
    for sign in (1.,-1.):
        ridge,_=_score(region,radius,sign)
        response=(ridge[:,x-start:x-start+w]*mask).max(1)
        score=max(score,min(np.mean(response[:l]>.43),np.mean(response[r:]>.43)))
    if score<.58:
        return None
    return dict(lengths=[int(l),int(h-r)],radius=round(radius,2),
                scored=round(float(score),3),pixels=int(opaque.sum()),hidden=0,existing=True)


def recover(folder,dressed,parts):
    """Promote a tiny inline control to a complete movable lead, if present."""
    head=next((p for p in parts if p.get("kind")=="headphones"),None)
    items=[p for p in parts if p.get("role") in ("head","wear") and not p.get("kind")]
    if not head or not items:
        return []
    src=np.asarray(dressed.convert("RGBA"))
    def read(name):
        with Image.open(folder/(name+".png")) as image:
            return np.array(image.convert("RGBA"))
    seen=read(head["name"])[:,:,3]
    x,y,w,h=cv2.boundingRect((seen>128).astype(np.uint8))
    unit=w/3.
    if unit<28 or h<.55*unit:
        return []
    hand=next((p["grip"]["contact"] for p in parts if (p.get("grip") or {}).get("contact")),None)
    proposals=[]
    for item in items:
        clip=read(item["name"])
        if clip.shape!=src.shape:
            continue
        u,v,c,r=cv2.boundingRect((clip[:,:,3]>110).astype(np.uint8))
        if v<y+.56*h or v>y+h+2.8*unit or u<x-.65*unit or u>x+w+.65*unit:
            continue
        existing=cut_lead(src,clip,unit)
        if existing:
            item.update(kind="cord",role="wear")
            print(f"Confirmed separated inline lead: {item['name']}",flush=True)
            return [dict(name=item["name"],**existing)]
        if item.get("role")!="wear":
            continue
        proposal=separate(src,read("underpaint"),clip,unit,hand)
        if proposal is None:
            continue
        wire,shirt,report=proposal
        if report["pixels"]<item.get("area",0)*.8:
            continue
        proposals.append((report["scored"],item,wire,shirt,report))
    if not proposals:
        return []
    _,item,wire,shirt,report=max(proposals,key=lambda c:c[0])
    name=item["name"]
    # Commit the two corresponding images as one unit, retaining both inputs
    # for diagnosis if a subsequent render fails.
    from portrait_publish import install
    stage=folder/"cable"
    stage.mkdir()
    names=[name+".png","underpaint.png"]
    Image.fromarray(wire).save(stage/names[0])
    Image.fromarray(shirt).save(stage/names[1])
    install(folder,stage,stage/"original",names)
    item.update(kind="cord",area=int((wire[:,:,3]>128).sum()))
    print(f"Connected lead and clip: {name}, {report['pixels']} samples",flush=True)
    return [dict(name=name,**report)]
