"""Restore hand silhouettes erased when a hair ornament overlaps a fingertip.

Use a local crop only when the visible hand really lost foreground in the
first proposal. Never use a markup colour or an absolute hand position.
"""
import cv2
import numpy as np
from PIL import Image

from portrait_hold import clean_matte, composite, distance, fade

PROMPT="Edit the hair of this illustration in place. Remove the detachable ribbon bow and all the hair ornaments from the hair. Leave long natural flowing locks of hair with continuous uninterrupted smooth curves and very fine ink lines behind the hand. Preserve the original hand exactly, including every visible fingertip and nail, finger position, shadows, and the gesture. Do not change the face, hairstyle or the camera framing. Pure white background. The rest of the illustration stays exactly the same."


def candidates(pose,size):
    if pose is None or len(pose)<133 or not np.isfinite(pose[:133,:3]).all():
        return
    width,height=size
    breadth=np.linalg.norm(pose[5,:2]-pose[6,:2])
    if min(pose[5:7,2])<.29 or breadth<39:
        return
    for start,elbow,wrist in ((91,7,9),(112,8,10)):
        h=pose[start:start+21]
        points=h[h[:,2]>.43,:2]
        if len(points)<14 or min(pose[wrist,2],pose[elbow,2])<.36:
            continue
        span=float(np.ptp(points,axis=0).max())
        if span<max(36.,.11*breadth) or span>.82*breadth or span>1040:
            continue
        # Raised hand, near the head rather than the hanging hem.
        if points[:,1].min()>pose[5:7,1].max()+.17*breadth:
            continue
        if points[:,1].mean()>=pose[elbow,1] or not -span<points[:,1].min()<height:
            continue
        dim=int(min(round(3.34*span),width,height))
        if dim<2.3*span:
            continue
        cx,cy=points.mean(0)-[0,.73*span]
        x=max(0,min(int(cx-dim/2),width-dim))
        y=max(0,min(int(cy-dim/2),height-dim))
        yield wrist,(x,y,x+dim,y+dim),points-[x,y],span


def contact_losses(affected,hand,span):
    """Limit the second edit to occlusions connected to the hand.

    A single ribbon can stretch all the way to a headdress. A missing
    silhouette at its other end is not a missing finger.
    """
    n,labels=cv2.connectedComponents(affected.astype("uint8"))
    support=np.bincount(labels[hand<.47*span],minlength=n)
    linked=support>max(5.,.00045*span**2)
    linked[0]=False
    return linked[labels]&(hand<.84*span)


def join_silhouettes(base,corrected,amount,span):
    """Blend on a signed-distance contour so a new lock joins the old
    outline instead of tapering to a semi-transparent rectangle.
    """
    patch=composite(base,corrected,amount)
    soft=(amount>0.)&(amount<1.)
    a=base[:,:,3]>126
    b=corrected[:,:,3]>126
    if not (soft&(a!=b)).any():
        return patch
    scale=max(1.,span*.012)
    def field(mask):
        # The transform of a fully opaque or empty crop uses FLT_MAX.
        phi=np.clip(distance(~mask)-distance(mask),-span,span)
        return cv2.GaussianBlur(phi-.5*np.sign(phi),(0,0),scale)
    pa,pb=field(a),field(b)
    shape=(1.-amount)*pa+amount*pb
    opacity=np.clip(.5+shape/2.,0.,1.)
    # Only alter the boundary in dispute. Preserve alpha of fine details
    # found on both surfaces and take exact input ink outside the transition.
    both=(base[:,:,3]>0)&(corrected[:,:,3]>0)
    taper=fade(np.minimum(amount,1.-amount),0.,.12)*both
    mixed=np.rint(patch[:,:,3]*taper+255*opacity*(1.-taper))
    region=soft&((a!=b)|((~a)&(~b)))
    patch[region,3]=np.minimum(np.maximum(base[region,3],corrected[region,3]),mixed[region])
    return patch


def analyze(src,base,hat,alpha,hits,span):
    hand=np.zeros_like(alpha)
    cv2.fillConvexPoly(hand,cv2.convexHull(np.rint(hits).astype(np.int32)),255)
    palm=distance(hand>0)
    gap=distance(hat>55)
    yy,xx=np.ogrid[:len(hand),:hand.shape[1]]
    center=hits.mean(0)
    field=np.hypot(xx-center[0],yy-center[1]+.75*span)
    affected=(src[:,:,3]>215)&(alpha<55)&(base[:,:,3]<96)&(field<1.2*span)&(gap<.82*span)
    return palm,gap,field,contact_losses(affected,palm,span)


def evaluate(src,paint,hat,span,state):
    hand,gap,field,miss=state
    if not miss.any():
        return None
    diff=np.max(cv2.absdiff(src[:,:,:3],paint[:,:,:3]),2).astype(np.float32)
    near=distance(miss)
    expected=(hat>159)&(near<.5*span)&(hand>.29*span)
    common=(src[:,:,3]>215)&(hand<.15*span)&(gap>.042*span)
    if expected.sum()<.004*span**2 or common.sum()<.22*span**2:
        return None
    changed=np.maximum(diff,(255-paint[:,:,3]).astype(np.float32))
    removed=(changed[expected]>56).mean()
    reach=(paint[miss,3]>174).mean()
    restored=(changed[miss]<46).mean()
    trust=(changed[common]<55).mean()
    if removed<.36 or reach<.46 or trust<.78:
        return None
    score=1.-(.42*restored+.24*reach+.23*trust+.11*removed)
    return dict(score=round(float(score),5),recovered=round(float(restored),4),
                retained=round(float(trust),4),removed=round(float(removed),4))


def compose(src,base,paint,hat,span,state):
    hand,_,field,miss=state
    # If the same line and colour remain after inpainting near the
    # fingertips, assign them to the hand rather than the headdress.
    diff=np.max(cv2.absdiff(src[:,:,:3],paint[:,:,:3]),2).astype(np.float32)
    sim=(diff<37)&(paint[:,:,3]>186)&(src[:,:,3]>205)
    around=hand<.385*span
    brush=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    close=cv2.morphologyEx((sim&around).astype("uint8"),cv2.MORPH_CLOSE,brush)
    n,ids=cv2.connectedComponents(close)
    support=np.bincount(ids[hand<.12*span],minlength=n)>.024*span**2
    support[0]=False
    preserve=(support[ids]&(hand<.365*span)&(hat>8))
    keep=distance(preserve) if preserve.any() else np.full_like(hand,2*span)
    remove=fade(keep,.005*span,.013*span)*fade(diff,37.,90.)
    hat=np.rint(hat*(1.-remove)).astype('uint8')
    news=distance(hat>50)
    # Paint one continuous hair mass behind the ornament. Restore only
    # visible, registered strokes and the actual fingertips from the source.
    patch=(paint[:,:,3]>160)&(src[:,:,3]>138)
    unclaimed=1.-fade(news,.009*span,.024*span)
    original=(fade(diff,18.,64.)*patch)*unclaimed
    fingers=fade(hand,.085*span,.145*span)*unclaimed*(src[:,:,3]>45)
    stroke=fade(keep,.015*span,.032*span)*unclaimed*(src[:,:,3]>98)*fade(diff,55.,98.)
    corrected=composite(paint,src,np.maximum.reduce([original,fingers,stroke]))
    area=distance(miss)
    amount=fade(area,.62*span,.77*span)*fade(field,1.15*span,1.36*span)
    amount*=fade(hand,.57*span,1.02*span)
    patch=join_silhouettes(base,corrected,amount,span)
    # Do not create isolated coloured dots in the backdrop or an extra
    # lock hanging beyond the silhouette. Preserve subpixel ink at the edge.
    n,labels,stats,_=cv2.connectedComponentsWithStats((patch[:,:,3]>51).astype("uint8"))
    prune=stats[:,4]<max(32.,.003*span**2)
    prune[0]=False
    speck=(distance(prune[labels])<.01*span)&(amount>.58)
    patch[speck,3]=0
    recovery=fade(hand,.22*span,.32*span)*(1.-fade(news,.013*span,.055*span))
    stable=fade(diff,31.,67.)*recovery*(src[:,:,3]>224)
    patch=composite(patch,src,np.minimum(stable,amount))
    rim_region=(hand<.55*span)&(field<1.24*span)&(amount>.08)
    # Keep the original wrist and the negative space beside it, without
    # cutting a new hair strip to the exact shape of a hanging ribbon.
    occupied=src[:,:,3]>119
    inner=distance(~occupied)
    edge=distance(occupied)
    d0=inner-edge
    smooth=cv2.GaussianBlur(d0,(0,0),max(1.,.008*span))
    opacity=np.clip(.5+smooth/2.6,0.,1.)
    uncovered=occupied&(hat<62)
    depth=distance(uncovered)
    sigma=max(2.,.066*span)
    density=cv2.GaussianBlur(occupied.astype(np.float32),(0,0),sigma)
    evidence=cv2.GaussianBlur(uncovered.astype(np.float32),(0,0),sigma)
    absent=fade(density,.66,.79)*fade(evidence,.19,.33)*(1.-fade(depth,0.,1.75))
    opacity*=1.-absent
    alpha=patch[:,:,3]/255.
    alpha=np.minimum(alpha,opacity)
    patch[rim_region,3]=np.uint8(255*alpha[rim_region])
    n,labels,stats,_=cv2.connectedComponentsWithStats((patch[:,:,3]>57).astype('uint8'))
    drop=stats[:,4]<.004*span**2
    drop[0]=False
    fleck=(distance(drop[labels])<2.)&(news<4.)&rim_region
    patch[fleck,3]=0
    return patch,hat


def repair(folder,dressed,parts,pose,render,seed,prepare,solid,align):
    notes=[]
    if not any(item["role"]=="head" for item in parts):
        return notes
    for wrist,box,points,span in candidates(pose,dressed.size):
        src=np.asarray(dressed.crop(box))
        with Image.open(folder/"underpaint.png") as img:
            bare=img.convert("RGBA")
        base=np.asarray(bare.crop(box))
        if np.count_nonzero((src[:,:,3]>215)&(base[:,:,3]<96))<.025*span**2:
            continue
        head=np.zeros(base.shape[:2],"uint8")
        all_parts=head.copy()
        protect=head.copy()
        paths=[]
        for item in parts:
            path=folder/(item["name"]+".png")
            with Image.open(path) as overlay:
                a=np.asarray(overlay.crop(box).getchannel("A"))
            if not a.any():
                continue
            if item["role"]=="head":
                np.maximum(head,a,out=head)
                paths.append(path)
            else:
                np.maximum(protect,a,out=protect)
            np.maximum(all_parts,a,out=all_parts)
        if not paths:
            continue
        state=analyze(src,base,head,all_parts,points,span)
        palm,_,field,miss=state
        # Exclude a hand carrying a tray, a microphone, or a separate prop.
        if np.count_nonzero((protect>80)&(palm<.39*span))>.023*span**2:
            continue
        if np.count_nonzero(miss&(palm<.47*span))<.021*span**2:
            continue
        if np.count_nonzero((head>91)&(palm<.46*span))<.006*span**2:
            continue
        region=(field<1.2*span)&(all_parts>60)
        amount=np.clip((.22*span-distance(region))/(.07*span),0.,1.)
        work=folder/("contact-"+str(wrist))
        work.mkdir(exist_ok=True)
        print("Checking hair behind raised fingers",wrist,flush=True)
        flat=solid(dressed.crop(box))
        flat.resize((896,896),Image.Resampling.LANCZOS).save(work/"base.png")
        image=Image.fromarray(np.uint8(255.*amount))
        image.resize((896,896),Image.Resampling.LANCZOS).save(work/"mask.png")
        tasks=[dict(source="base.png",reference="base.png",mask="mask.png",prompt=PROMPT,
                    seed=(int(seed)+key)%2147483647,output=f"clean{key}.png")
               for key in (687,928)]
        render(work,tasks)
        selected=None
        record=dict(wrist=wrist,box=list(box),missing_px=int(miss.sum()),checks=[])
        notes.append(record)
        for task in tasks:
            try:
                with Image.open(work/task["output"]) as im:
                    result=im.convert("RGB").resize(flat.size,Image.Resampling.LANCZOS)
                valid=(all_parts<66)&(src[:,:,3]>180)
                matrix,matches=align(np.asarray(flat),np.asarray(result),valid.astype("uint8"))
                painted=np.array(prepare(result,"auto")[0])
                clean_matte(painted)
                paint=cv2.warpAffine(painted,matrix,flat.size)
                verdict=evaluate(src,paint,head,span,state)
            except (ValueError,cv2.error):
                record["checks"].append(dict(rejected="alignment"))
                continue
            record["checks"].append(verdict or dict(rejected="pose"))
            if verdict and (selected is None or verdict["score"]<selected[0]):
                selected=(verdict["score"],paint,task["seed"],matches)
        if selected is None:
            continue
        _,best,chosen,matches=selected
        fixed,new=compose(src,base,best,head,span,state)
        if protect.any():
            fixed=composite(fixed,base,fade(distance(protect>16),.015*span,.075*span))
        recovered=int(np.count_nonzero(miss&(fixed[:,:,3]>159)))
        if recovered<.65*miss.sum():
            record["rejected"]="coverage"
            continue
        removed=(new<head)
        if (removed&(head>72)).sum()>.12*np.count_nonzero(head>72):
            record["rejected"]="excess"
            continue
        for path in paths:
            with Image.open(path) as overlay:
                piece=overlay.convert("RGBA")
            tile=np.array(piece.crop(box))
            apply=removed&(tile[:,:,3]>0)
            if not apply.any():
                continue
            tile[apply,3]=np.minimum(tile[apply,3],new[apply])
            piece.paste(Image.fromarray(tile),box)
            piece.save(path)
        bare.paste(Image.fromarray(fixed),box)
        bare.save(folder/"underpaint.png")
        record.update(selected_seed=chosen,matches=matches,recovered_px=recovered,
                      released_px=int(np.count_nonzero((head>155)&(new<64))))
    return notes
