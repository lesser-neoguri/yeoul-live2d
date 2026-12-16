"""Complete a mobile prop when a close-up ends in the middle of its grip.

The close-up gives accurate art around a face. It cannot define the far
end of a prop on the newly drawn torso. Find a continuation on the joined
painting and verify the contact at the new hand before moving any pixels.
"""
import cv2
import numpy as np
from PIL import Image


def request(mask,pose,placement):
    if not placement or len(pose)<133:
        return None
    x,y,w,h=placement["original_box"]
    seam=y+h
    px,py,pw,ph=cv2.boundingRect((mask>128).astype("uint8"))
    unit=max(pw,ph)
    if unit<56 or py+ph<seam-1 or py+ph>seam+1 or seam>=len(mask)-6:
        return None
    # Use a continuous chord of paint across the crop, never a single pixel
    # on an independent mark or a fully visible object.
    row=np.flatnonzero(np.diff(np.r_[0,mask[seam-1]>112,0])).reshape(-1,2)
    if not len(row):
        return None
    left,right=max(row,key=lambda a:a[1]-a[0])
    if right-left<max(4,.035*unit):
        return None
    root=np.array([.5*(left+right),seam-1.])
    hands=[]
    for index,wrist in ((91,9),(112,10)):
        k=pose[index+1:index+21]
        fingers=k[k[:,2]>.36,:2]
        if pose[wrist,2]<.37 or len(fingers)<12:
            continue
        c=np.median(fingers,0)
        if not .27*unit<c[1]-seam<3.4*unit:
            continue
        if abs(c[0]-root[0])>min(2.*unit,1.24*(c[1]-seam)):
            continue
        palm=pose[wrist,:2]
        if not .10*unit<np.linalg.norm(c-palm)<1.38*unit:
            continue
        hands.append((index,palm,c,fingers))
    if len(hands)!=1:
        return None
    index,palm,c,fingers=hands[0]
    span=c[1]-seam
    # Both sides of a slender handle form long edges. Require line support
    # back to the marked cut and forward to detected finger landmarks.
    rx=max(0,int(min(px,c[0])-.32*unit))
    ry=max(0,round(seam-.08*unit))
    rr=min(mask.shape[1],int(max(px+pw,c[0])+.32*unit))
    rb=min(mask.shape[0],round(c[1]+.03*unit))
    if min(rb-ry,rr-rx)<16:
        return None
    centre=np.array([.5*(px+pw*.5+c[0]),.5*(py+c[1])])
    size=int(np.ceil(max(2.3*unit,1.57*(c[1]-py),2.7*abs(c[0]-root[0]))))
    size=min(size,*mask.shape)
    a,b=np.clip(np.rint(centre-size/2),0,np.array(mask.shape[::-1])-size).astype(int)
    if not (a<=min(px,c[0])<max(px+pw,c[0])<a+size and b<=py<c[1]<b+size):
        return None
    return dict(unit=unit,seam=seam,root=root,chord=(left,right),bounds=(rx,ry,rr,rb),
                tile=(a,b,size),joints=index,negative=(c,palm),fingers=fingers,span=span)


def tracks(raw,req):
    unit=req["unit"]
    span=req["span"]
    rx,ry,rr,rb=req["bounds"]
    left,right=req["chord"]
    c,_=req["negative"]
    gray=cv2.cvtColor(raw[ry:rb,rx:rr,:3],cv2.COLOR_RGB2GRAY)
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return []
    options=[]
    for a,b in lines.reshape(-1,2,2)+np.array([rx,ry]):
        if abs(a[1]-b[1])<max(.17*span,.16*unit):
            continue
        slope=(b[0]-a[0])/(b[1]-a[1])
        if abs(slope)>1.45:
            continue
        entry=a[0]+(req["seam"]-a[1])*slope
        stop=a[0]+(c[1]-a[1])*slope
        if not left-.1*unit<=entry<=right+.1*unit or abs(stop-c[0])>.39*unit:
            continue
        # Proximity to the measured finger pad, not to the wrist or sleeve.
        if np.min(np.abs(req["fingers"][:,0]-stop-(req["fingers"][:,1]-c[1])*slope))>.12*unit:
            continue
        quality=abs(a[1]-b[1])/span-.55*abs(stop-c[0])/unit
        options.append((quality,float(entry),float(slope)))
    return sorted(options,reverse=True)[:6]


def predict(raw,alpha,req,segment):
    paths=tracks(raw,req)
    if not paths:
        return None
    u=req["unit"]
    seam=req["seam"]
    x0,y0,size=req["tile"]
    patch=np.s_[y0:y0+size,x0:x0+size]
    frame=raw[patch]
    source=alpha[patch]>110
    c,palm=req["negative"]
    span=req["span"]
    offset=np.array([x0,y0])
    start=int(seam-y0)
    end=round(np.percentile(req["fingers"][:,1],12)-y0)
    if end<start+.28*u:
        return None
    l,r=req["chord"]
    root=req["root"].copy()
    root[1]-=max(2,.04*u)
    if alpha[tuple(np.rint(root[::-1]).astype(int))]<100:
        root=req["root"]
    def pt(p):
        return np.clip(np.rint(np.asarray(p)-offset),0,size-1).astype(int).tolist()
    probes=[]
    for _,x,slope in paths[:4]:
        y=.54*span
        centre=np.array([x+slope*y,seam+y])
        for dx in (-.031*u,.031*u,0):
            mid=centre+[dx,0]
            probes.append([root,mid])
            probes.append([root,mid,[x+slope*.77*span+dx,seam+.77*span]])
    opts=[[pt(v) for v in p]+[pt(c),pt(palm)]+[[-1,-1]]*(3-len(p)) for p in probes]
    flags=[[1]*len(p)+[0,0]+[-1]*(3-len(p)) for p in probes]
    pred,scores=segment(frame,opts,flags)
    # Sample the hand end with a protected interior around the knuckles.
    yy,xx=np.ogrid[:size,:size]
    palm_area=np.hypot(xx-(c[0]-x0),yy-(c[1]-y0))<.135*u
    yy0=max(start-4,0)
    gate=np.zeros((size,size),bool)
    gate[yy0:start+2,max(0,l-x0-3):r-x0+3]=True
    eligible=[]
    for q,proposals in enumerate(pred):
        for k,low in enumerate(proposals):
            confidence=float(scores[q,k])
            if confidence<.48:
                continue
            m=cv2.resize(low,(size,size))>0
            if m.sum()>.18*size**2 or (m&palm_area).sum()>.007*u*u:
                continue
            # Stray islands on a cable, hair or jacket do not move with
            # the held object. Keep the portion connected across the join.
            ext=m.copy()
            ext[:yy0]=False
            _,ids=cv2.connectedComponents(ext.astype("uint8"))
            crossing=np.unique(ids[gate&m])
            if not len(crossing):
                continue
            claim=np.isin(ids,crossing)
            rows=claim[start:end]
            widths=rows.sum(axis=1)
            if (widths>0).mean()<.90 or widths[0]<.34*(r-l):
                continue
            if np.median(widths)>.24*u or np.median(widths)<max(2,.014*u):
                continue
            e=np.flatnonzero(claim.any(axis=1))[-1]
            if not end-.07*u<=e<=c[1]-y0+.15*u:
                continue
            if (frame[:,:,3][claim]>180).mean()<.978:
                continue
            # The spine must stay near one of the observed long segments.
            centres=np.argmax(rows,axis=1)+(size-1-np.argmax(rows[:,::-1],axis=1))
            residual=min(np.median(abs(centres*.5+x0-x-slope*np.arange(len(rows))))
                         for _,x,slope in paths)
            if residual>.105*u:
                continue
            rank=confidence-.6*residual/u+.13*min(1.,widths[0]/(r-l))
            eligible.append((rank,claim,q,confidence))
    if len(eligible)<2:
        return None
    eligible.sort(key=lambda sample:-sample[0])
    _,winner,q,score=eligible[0]
    compatible=[]
    for _,candidate,j,_ in eligible[1:]:
        if j==q or (candidate&winner).sum()<.74*(candidate|winner).sum():
            continue
        compatible.append(candidate)
    if not compatible:
        return None
    confident=np.mean([winner,*compatible],0)
    mask=winner|(confident>.46)
    mask[:start-2]=False
    mask[:start]&=~source[:start]
    return patch,mask,dict(confidence=round(score,4),support=len(compatible)+1,
                           hand=int(req["joints"]),seam=int(seam),added_px=int(mask.sum()))

def link(req,addition,pose):
    """Require measured bones on the same side, in source coordinates."""
    x,y,w=req["tile"]
    arm=(6,8,10) if req["joints"]==112 else (5,7,9)
    bones=pose[list(arm),:3]
    if not np.isfinite(bones).all() or np.min(bones[:,2])<.39:
        return None
    s,e,p=bones[:,:2].astype(float)
    unit=req["unit"]
    upper,fore=np.linalg.norm(s-e),np.linalg.norm(p-e)
    if not .36*unit<fore<4.5*unit or not .3*upper<fore<2.7*upper:
        return None
    rows,cols=np.where(addition)
    if not len(rows):
        return None
    end=rows.max()
    target=np.array([x+np.mean(cols[rows==end]),float(end+y)])
    if np.linalg.norm(target-req["negative"][0])>.49*unit:
        return None
    if np.min(np.linalg.norm(req["fingers"]-target,axis=1))>.21*unit:
        return None
    if np.dot((target-e),(p-e))<.81*fore**2:
        return None
    return dict(side="L" if s[0]<pose[11-arm[0],0] else "R",
                shoulder=s.tolist(),elbow=e.tolist(),wrist=p.tolist(),contact=target.tolist())


def gap_to(m):
    return cv2.distanceTransform((~m).astype("uint8"),cv2.DIST_L2,5)


def review(original,plate,prop,added,unit):
    """Compare proposed fabric with the visible rim and reject copied ink."""
    strong=prop&~added
    if not strong.any() or not added.any():
        return None
    outside=gap_to(prop)
    rim=(outside>.048*unit)&(outside<.10*unit)
    if not rim.any():
        return None
    src=original[:,:,:3].astype(np.float32)
    paint=plate[:,:,:3].astype(np.float32)
    difference=np.abs(src-paint).mean(axis=2)
    # Inspect contrast against the surrounding material, not any specific
    # colour of the jacket or the prop. One candidate can remove the shaft
    # but leave an exact copy of the logo behind.
    ref=np.median(src[rim],axis=0)
    salient=strong&(np.abs(src-ref).mean(2)>32.)
    if salient.sum()<.07*strong.sum():
        salient=strong
    old=float(np.mean(difference[salient]<14.))
    if old>.65 or np.percentile(difference[strong],90)<19:
        return None
    edge=float(np.mean(np.minimum(60,difference[rim])))
    if edge>25:
        return None
    def edges(rgb):
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        return cv2.magnitude(cv2.Sobel(gray,-1,1,0),cv2.Sobel(gray,-1,0,1))
    g,h=edges(src),edges(paint)
    tested=(g>34)&(gap_to(added)<2.2)
    echo=float(np.mean(h[tested]>28.)) if tested.any() else 0.
    if echo>.52:
        return None
    return dict(score=round(52*old+edge+20*echo,3),remaining=round(old,4),
                edge_mae=round(edge,3),shaft_echo=round(echo,4))


def recover(folder,dressed,parts,pose,placement,render,seed,solid,segment=None):
    if pose is None or not placement:
        return []
    if segment is None:
        from portrait_segment import installed,segments
        if not installed():
            return []
        segment=segments
    attempts=[]
    for part in parts:
        if part.get("role")!="held" or part.get("completed_support"):
            continue
        path=folder/(part["name"]+".png")
        with Image.open(path) as im:
            obj=np.array(im.convert("RGBA"))
        req=request(obj[:,:,3],pose,placement)
        if req is None:
            continue
        raw=np.asarray(dressed)
        result=predict(raw,obj[:,:,3],req,segment)
        if result is None:
            continue
        window,add,report=result
        contact=link(req,add,pose)
        if contact is None:
            continue
        report.update(part=part["name"],candidates=[])
        attempts.append(report)
        src=raw[window]
        cut=obj[window]
        unit=req["unit"]
        prop=(cut[:,:,3]>60)|add
        gap=gap_to(prop)
        if np.mean(src[:,:,3][gap<.045*unit]>205)<.988:
            report["reason"]="crosses-silhouette"
            continue
        work=folder/("extension-"+part["name"])
        work.mkdir(exist_ok=True)
        size=(896,896)
        solid(Image.fromarray(src)).resize(size,Image.Resampling.LANCZOS).save(work/"reference.png")
        mask=np.clip((.145*unit-gap)/(.035*unit),0,1)
        Image.fromarray((mask*255).astype("uint8")).resize(size,Image.Resampling.LANCZOS).save(work/"edit.png")
        prompts=[
            "Remove the single object held above the clenched fingers, including the entire handle, from this cropped anime illustration. Restore the uninterrupted clothing underneath, matching the existing fabric, zipper, folds, lighting and outlines. Keep the hand clenched in the same place. Do not repaint any overlapping hair, jewellery or face. No new symbols, gear or text.",
            "Erase the whole raised prop and its shaft. Continue the existing shirt and its zipper behind it. Preserve the exact hand pose, hair ends, cords and the style of the drawing. A clean empty chest and no extra object. No letters."]
        tasks=[dict(source="reference.png",reference="reference.png",mask="edit.png",
                    output=f"bare-{i}.png",seed=int((seed+idx)%2147483647),prompt=prompt)
               for i,(idx,prompt) in enumerate(zip([246,928],prompts))]
        print("Checking continuation into outpainted hand",part["name"],flush=True)
        render(work,tasks)
        best=None
        for task in tasks:
            with Image.open(work/task["output"]) as im:
                candidate=np.array(im.convert("RGB").resize(src.shape[:2][::-1],Image.Resampling.LANCZOS))
            metrics=review(src,candidate,prop,add,unit)
            report["candidates"].append(dict(seed=task["seed"],metrics=metrics))
            if metrics and (best is None or best[0]>metrics["score"]):
                best=metrics["score"],candidate,task["seed"]
        if best is None:
            report["reason"]="prop-or-border-retained"
            continue
        _,paint,selected=best
        with Image.open(folder/"underpaint.png") as im:
            canvas=np.array(im.convert("RGBA"))
        bare=canvas[window]
        others=np.zeros(prop.shape,bool)
        for item in parts:
            if item is part:
                continue
            with Image.open(folder/(item["name"]+".png")) as im:
                others|=np.asarray(im.getchannel("A"))[window]>32
        # The first underpainting stops at the original crop and may have
        # an unrelated line there. Restore original paint beyond the grip,
        # leaving regions belonging to other removable parts untouched.
        backup=gap_to(others)
        reset=(gap<.27*unit)&(gap+.05*unit<backup)
        bare[reset]=src[reset]
        head_gap=gap_to((cut[:,:,3]>60)&~add)
        mix=np.maximum(np.clip((.066*unit-gap)/(.044*unit),0.,1.),
                       np.clip((.132*unit-head_gap)/(.049*unit),0.,1.))
        mix*=np.clip(backup/3.,0,1)
        rgb=bare[:,:,:3]
        rgb[:]=np.round(rgb+mix[:,:,None]*(paint.astype(float)-rgb)).astype("uint8")
        # A narrow oblique handle needs antialiasing without feathering
        # its texture into the clothing or clipping the finger line.
        added=cv2.GaussianBlur(add.astype("float32"),(5,5),.74)
        ink=np.rint(255.*np.clip(1.48*added,0,1)).astype("uint8")
        ink=np.minimum(ink,src[:,:,3])
        new=ink>cut[:,:,3]
        cut[new]=src[new]
        cut[:,:,3][new]=ink[new]
        # The two antialiased crop boundaries are now an interior seam.
        # Take the actual painted overlap only between opaque neighbours.
        row=req["seam"]-window[0].start
        cross=(cut[row-4,:,3]>228)&(cut[row+1,:,3]>228)
        cut[row-3:row+1,cross]=src[row-3:row+1,cross]
        Image.fromarray(canvas).save(folder/"underpaint.png")
        Image.fromarray(obj).save(path)
        part.update(completed_support=True,grip=contact,area=int((obj[:,:,3]>110).sum()))
        report.update(selected_seed=selected,grip=contact)
    return attempts
