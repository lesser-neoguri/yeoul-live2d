"""Local portrait completion. Never use a registered character as a template."""
import json
import os
from pathlib import Path
import runpy
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

import portrait_proportions as proportions
from portrait_edges import clean_extension, seam_profile

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
PREPARE = runpy.run_path(str(TOOLS/"prepare-portrait.py"))["prepare"]
EXTEND = "Outpaint this exact illustration onto a larger white canvas to reveal the entire character, from the top of the hair to both complete shoes. Extend the clipped outer locks of hair, fabric, props and limbs seamlessly, following their existing lines, colors and shading. Continue the outfit below with matching legwear and shoes in the existing pose. Preserve the exact character, face, expression, accessories, pose, hands and objects. One single character. Pure white background and a small empty margin on all sides. Do not add any text, watermark, ground, border or other subject."


def cut_edges(image):
    alpha = np.asarray(image.getchannel("A")) > 127
    if alpha.all():
        return []
    return [k for k,v in zip(("left","right","top","bottom"),
                             (alpha[:,0],alpha[:,-1],alpha[0],alpha[-1]))
            if v.sum() >= max(3,.003*v.size)]


def solid(image):
    rgb = Image.new("RGB",image.size,"white")
    rgb.paste(image,mask=image.getchannel("A"))
    return rgb


def available():
    python = Path(os.environ.get("YEOUL_IMAGE_PYTHON",ROOT/".local/image-venv/Scripts/python.exe"))
    model = Path(os.environ.get("ATUBER_IMAGE_MODEL","I:/MODELS/Qwen-Image-2.1-Turbo"))
    return python.is_file() and (model/"model_index.json").is_file()


def edit(folder, tasks, gpu):
    if int(gpu)!=0:
        raise ValueError("Only GPU 0 is available for avatar creation")
    python = Path(os.environ.get("YEOUL_IMAGE_PYTHON",ROOT/".local/image-venv/Scripts/python.exe"))
    request = folder/"requests.json"
    request.write_text(json.dumps(tasks,indent=2),encoding="utf8")
    subprocess.run([python,"-X","utf8","-B","-u",TOOLS/"restore-portrait.py",request,
                    "--gpu",str(gpu)],cwd=ROOT,check=True)


def portrait_scale(image):
    """Estimate how much vertical space is missing from a bust crop.

    See whether the silhouette actually narrows at the neck and widens at
    the shoulders. Loose long hair or props can obscure this cue.
    """
    a=np.asarray(image.getchannel("A"))>127
    heights=np.flatnonzero(a.any(1))
    if not len(heights):
        return None
    start=int(heights[0])
    profile=np.array([row.mean() for row in np.array_split(a[start:],80) if len(row)])
    if len(profile)<80:
        return None
    neck=30+int(profile[30:60].argmin())
    before=np.median(profile[neck-18:neck-5])
    after=np.median(profile[neck+6:neck+18])
    if profile[neck]>.65*min(before,after) or after<.5:
        return None
    return (neck+.5)/len(profile)*(image.height-start)


def body_scale(image, folder, gpu, seed):
    """Read source anatomy independently of the generated continuation."""
    solid(image).save(folder/"reference.png")
    factor=min(1440/max(image.size),(1_500_000/(image.width*image.height))**.5)
    size=[max(256,round(n*factor/32)*32) for n in image.size]
    try:
        edit(folder,[dict(source="reference.png",output="anatomy.png",
                          prompt=proportions.ANATOMY,seed=seed,size=size)],gpu)
        with Image.open(folder/"anatomy.png") as mask:
            result=proportions.estimate(image,labels_for(mask))
            if result:
                return result
    except (ValueError,OSError,subprocess.CalledProcessError,cv2.error) as exc:
        print("Source anatomy unavailable:",str(exc)[:160],flush=True)
    head=portrait_scale(image)
    if head:
        return dict(method="neck",head_px=round(head,2),wide_hem=False)
    return None


def canvas(image, edges, folder, body=None):
    # Keep the working area bounded even with a 24 MP upload. Downsampling
    # here only affects inference. The original goes back into the final art.
    w,h = image.size
    margins = [.11*w if k in edges else .025*w for k in ("left","right")]
    below=.028*h
    if "bottom" in edges:
        if not body:
            raise ValueError("Missing source body scale")
        # A standing pose is a framing prior only. Verify the actual drawing
        # separately, since the model may use the space for a second skirt.
        target=body.get("target_px",6.2*body["head_px"]+body.get("top_px",0))
        below=h*max(.12,min(3.,round((target/h-1)/.04)*.04))
        margins[:2]=[max(.17*w,n) for n in margins[:2]]
    top=(body or {}).get("crown_margin",.23*h) if "top" in edges else .028*h
    margins.extend([top,below])
    W,H = w+sum(margins[:2]),h+sum(margins[2:])
    cap=body.get("canvas_side",1792) if body else 1792
    scale = min(cap/max(W,H), (1_850_000/(W*H))**.5)
    width,height = [max(256,round(v*scale/32)*32) for v in (W,H)]
    x,y = round(margins[0]*scale),round(margins[2]*scale)
    iw,ih = round(w*scale),round(h*scale)
    ref = solid(image)
    ref.save(folder/"reference.png")
    pad = Image.new("RGB",(width,height),"white")
    pad.paste(ref.resize((iw,ih),Image.Resampling.LANCZOS),(x,y))
    pad.save(folder/"padded.png")
    mask = Image.new("L",pad.size,255)
    box = [x,y,x+iw,y+ih]
    for i,k in enumerate(("left","top","right","bottom")):
        box[i] += (1 if i<2 else -1)*(22 if k in edges else -10)
    ImageDraw.Draw(mask).rectangle(box,fill=0)
    mask.save(folder/"extend-mask.png")
    return x,y,iw,ih


def short_arc(painted,unit):
    """Fit the remaining height of a smooth, single-colour crown segment."""
    alpha=painted[:,:,3]>127
    trace=np.flatnonzero(alpha[0])
    if not len(trace) or len(trace)<.065*unit or len(trace)>.60*unit:
        return 0
    if np.ptp(trace)+1>1.03*len(trace) or painted[0,trace,:3].std(axis=0).max()>20:
        return 0
    # Near the apex, squared chord length varies linearly with depth.
    section=alpha[:max(5,round(.035*unit))]
    widths=section.sum(1).astype(float)
    depth=np.arange(len(widths))
    slope,intercept=np.polyfit(depth,widths**2,1)
    if slope<=0 or np.std(widths**2-(depth*slope+intercept))>.065*intercept:
        return 0
    height=intercept/slope
    return round(height) if 1<height<.10*unit else 0


def join_extension(original, proposal, box, edges, body=None, reviews=None,*,detect=None):
    """Keep original texels and add only connected, plausible continuations."""
    x,y,w,h = box
    result, method = PREPARE(proposal, "auto")
    raw = np.array(result)
    painted = np.array(original.resize((w,h),Image.Resampling.LANCZOS))
    # A generated RGB continuation is usually smaller than the source.
    # Fair its matte along the contour before enlarging, leaving the
    # original art and any artist-supplied alpha untouched.
    removed = 0
    if method == "anime-seg + flat background":
        from portrait_hair_edge import fair_edge
        removed = clean_extension(raw, box, source_alpha=painted[:,:,3])
        if (original.width > w and fair_edge(raw)) or removed:
            result = Image.fromarray(raw)
    a = painted[:,:,3] > 127
    b = raw[y:y+h,x:x+w,3] > 127
    if a.shape!=b.shape:
        raise ValueError("Unexpected outpaint canvas")
    intersection = float((a & b).sum()/max(1,(a | b).sum()))
    if intersection < .86:
        raise ValueError(f"Restored silhouette does not match the original ({intersection:.2f})")
    # Verify that foreground continues through the cut, not merely that
    # a white border was added. Reject a second figure or another hard crop.

    # A clipped hair tip can be only a few pixels wide at inference scale.
    # Close just this short chord from its observed colour and width before
    # measuring connectivity. Never extrapolate an entire crown this way.
    cap=0
    if "top" in edges and body and body.get("pose"):
        chord=np.flatnonzero(a[0])
        unit=body["head_px"]*h/original.height
        tiny=len(chord) and chord[-1]-chord[0]+1<.065*unit
        fitted=short_arc(painted,unit)
        if (tiny or fitted) and (raw[:y,:,3]>110).sum()<.6*len(chord):
            cap=min(y-1,max(2,fitted or round(.42*len(chord))))
            for j in range(1,cap+1):
                u=j/(cap+.35)
                shrink=np.sqrt(1-u if fitted else 1-u**2)
                pick=chord[abs(chord-chord.mean())<=.5*len(chord)*shrink]
                sample=np.rint(np.linspace(0,len(chord)-1,len(pick))).astype(int)
                raw[y-j,x+pick]=painted[0,chord[sample]]
            raw[y:y+2,x+chord]=painted[:2,chord]
            result=Image.fromarray(raw)
    fg=raw[:,:,3]>110
    reach={}
    issues=[]
    for side in edges:
        if side=="left":
            band,trace,axis=fg[y:y+h,:x][:,::-1],a[:,0],w
        elif side=="right":
            band,trace,axis=fg[y:y+h,x+w:],a[:,-1],w
        elif side=="top":
            band,trace,axis=fg[:y,x:x+w][::-1].T,a[0],h
        else:
            band,trace,axis=fg[y+h:,x:x+w].T,a[-1],h
        count = np.count_nonzero(band[:,:4].any(1)&trace)
        reach[side] = round(float(count/max(1,trace.sum())),3)
        minimum=.002*axis*trace.sum()
        if side=="top" and cap:
            minimum=.5*cap*trace.sum()
        if reach[side] < .30 or band.sum() < minimum:
            issues.append("No continuation at the "+side+" edge")
        if side=="bottom" and reach[side]<.65:
            issues.append("The lower silhouette stops abruptly at the original crop")
        if side=="bottom":
            if (body or {}).get("pose",{}).get("known_ankles"):
                # Shoes cropped below the ankles need only their missing
                # ends. Test each substantial cut independently of padding.
                unit=body["head_px"]*h/original.height
                starts=np.flatnonzero(np.diff(np.r_[0,trace,0])).reshape(-1,2)
                for start,end in starts:
                    need=max(2,round(.045*unit))
                    connected=band[start:end,:need].sum(axis=0)
                    if end-start>.08*unit and (len(connected)<need or
                            np.any(connected<.25*(end-start))):
                        issues.append("Incomplete shoe")
                        break
            elif np.count_nonzero(band[:,band.shape[1]//2:])<.002*w*h:
                issues.append("Incomplete lower body")
    if body and body.get("pose") and "top" in edges:
        rows=fg[:y].sum(1)
        # A new crown cannot be wider than the entire head when only a
        # narrow arc was clipped. A disconnected second copy can otherwise
        # pass the contact test on a few strands.
        chord=a[0].sum()
        unit=body["head_px"]*h/original.height
        if rows.max(initial=0)>max(1.42*chord,.58*unit):
            issues.append("duplicated crown")
    unit=(body or {}).get("head_px",0)*h/original.height
    seams=seam_profile(a,fg,box,edges,unit)
    broken=sorted({s["side"] for s in seams if s["broken"]})
    if broken:
        issues.append("Contour mismatch at "+", ".join(broken)+" edge")
    if cut_edges(result):
        issues.append("The extended illustration still touches the frame")
    if "bottom" in edges:
        if not body:
            raise ValueError("Missing source body scale")
        metrics=proportions.measure(fg,body,h/original.height)
        metrics["seams"]=seams
        if detect is not None and body.get("pose"):
            import portrait_feedback as feedback
            pose=detect(result)
            joints=feedback.joint_metrics(pose,body,box,original.height)
            if not joints["issues"]:
                feedback.check_merged_calves(metrics,raw,pose,body,body["head_px"]*h/original.height)
            metrics.update(joints=joints,continuity=reach)
            metrics["issues"].extend(joints["issues"])
            if metrics["issues"]:
                metrics["status"]="rejected"
        if reviews is not None:
            reviews.append(metrics)
        if metrics["issues"]:
            issues.append("Body proportions: "+", ".join(metrics["issues"]))
    if issues:
        raise ValueError(" / ".join(issues))
    # Anchor the input at original resolution. Blend only in the narrow
    # transition at a real cut. Alpha from the matte keeps old see-through gaps.
    factor=original.width/w
    W,H=round(result.width*factor),round(result.height*factor)
    out=np.array(result.resize((W,H),Image.Resampling.LANCZOS))
    u,v=round(x*factor),round(y*factor)
    region=out[v:v+original.height,u:u+original.width]
    border=np.full(a.shape,1.,np.float32)
    yy,xx=np.ogrid[:h,:w]
    for side,d in zip(("left","right","top","bottom"),(xx,w-1-xx,yy,h-1-yy)):
        if side in edges:
            border=np.minimum(border,d/18.)
    mix=cv2.resize(border.astype(np.float32),original.size)[:,:,None]
    # Interpolate coverage before colour. Hidden matte RGB is often white
    # or black, and a straight RGBA crossfade leaves a fringe on dark stages.
    band=mix[:,:,0]<1
    new=region[band]
    region[:]=np.asarray(original)
    if new.size:
        old=region[band]
        t=mix[band]
        t=t*t*(3-2*t)
        before=old[:,3:]*t
        after=new[:,3:]*(1-t)
        coverage=before+after
        rgb=(old[:,:3]*before+new[:,:3]*after)/np.maximum(coverage,1e-6)
        region[band]=np.rint(np.column_stack((rgb,coverage))).clip(0,255).astype(np.uint8)
    return Image.fromarray(out),dict(overlap=round(intersection,4),continuity=reach,crown_tip_px=cap,
                                    seams=seams, detached_pixels=removed,
                                    original_box=[u,v,original.width,original.height])


def extension_task(seed,box,edges):
    return dict(source="padded.png",mask="extend-mask.png",reference="reference.png",
                prompt=EXTEND,seed=seed,output="extended.png",check_edges=[box,edges],
                refine_prompt="Complete the abruptly cut-off edges of this illustration on its white background. Continue the dangling strands of hair smoothly into fine curved tapered tips in the empty space. Preserve every detail of the existing character and clothing, the face, accessories, pose and camera framing. Do not introduce additional objects or text.")


SEGMENT = "Generate a precise flat semantic segmentation mask for the input drawing. Full image, identical layout. Pure black background, body, hands, fingers, face, ears, hair and clothing are ALL pure black. Fill only removable head accessories (headband with ruffles, hats, bows in the hair, hairpins, clips and ribbons) with solid pure red. Fill only held objects, including plates with food on top, with solid bright green. Fill detachable jewelry, chest bows and neck ornaments with solid blue. Pixel-aligned outer contours, no shading, no outlines, no labels. Only 4 flat colors in the entire output."
UNDER = "Edit this illustration in place to prepare the underlying drawing for a Live2D puppet. Remove all detachable accessories from the head, hair and neck including frilly headpieces, any hats, ribbon bows, hair pins, clips, chest bows and necklaces. Remove any held props including their contents from the hands, leaving the same hands empty in the exact same positions. Reconstruct all hair behind the accessories, following the existing strand direction and preserving the exact head silhouette, hairstyle and existing anatomy, and restore missing fingers, clothing, collar fabric and sleeves naturally. Do not change the framing, identity, facial features, expression, pose, size or white background. Keep the exact same pixel positions everywhere else."


DETAILS = "Make a pixel-aligned segmentation map of the visible accessories in this portrait. Solid black canvas. Only paint existing small hair ornaments, pins or other removable hair decorations in pure red. Paint existing jewelry, pendants and necklaces pure blue. Only a prop actually carried in a hand is green. Every category may be absent. Skin, face, ears, hair, eyes, clothing, sleeves and hands stay completely black. Do not invent decorations. Preserve precise locations, shapes and sizes. No outlines or text."


def labels_for(mask):
    a=np.asarray(mask.convert("RGB"),dtype=np.int16)
    peak=a.max(2)
    other=np.partition(a,1,axis=2)[:,:,1]
    return np.where((peak>140)&(peak-other>100),1+a.argmax(2),0).astype(np.uint8)


def ellipse(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)


def components(mask, size):
    # Separate broad shapes joined by a few ambiguous pixels. Return the
    # removed thin perimeter to its nearest surviving island.
    opened=cv2.morphologyEx(mask,cv2.MORPH_OPEN,ellipse(max(1,round(size*.0028))))
    n,ids,stats,_=cv2.connectedComponentsWithStats(opened)
    keep=np.flatnonzero(stats[:,4]>size*size*.000095)
    keep=keep[keep>0]
    seed=np.isin(ids,keep)
    if not seed.any():
        return
    dist,near=cv2.distanceTransformWithLabels((~seed).astype("uint8"),cv2.DIST_L2,5,
                                              labelType=cv2.DIST_LABEL_PIXEL)
    lookup=np.zeros(near.max()+1,dtype=int)
    lookup[near[seed]]=ids[seed]
    labels=np.where((dist<.012*size)&(mask>0),lookup[near],0)
    for i in sorted(keep,key=lambda k:-stats[k,4])[:18]:
        yield (labels==i).astype(np.uint8)


def head_components(mask,size):
    """Keep long trailing cords on their knots and don't lose pin fragments."""
    count,ids,stats,_=cv2.connectedComponentsWithStats(mask)
    remaining=mask.copy()
    strands=[]
    for i in sorted(range(1,count),key=lambda j:-stats[j,-1])[:18]:
        x,y,w,h,n=stats[i]
        if n<size*size*.000095:
            break
        if max(w,h)>.072*size and n<.22*w*h:
            item=(ids==i).astype(np.uint8)
            remaining[item>0]=0
            strands.append(item)
    # Small surface islands close to a pin rely on the global assignment.
    # In particular an enamel heart or outline can be a few pixels away.
    from itertools import islice, chain
    for item in islice(chain(strands,components(remaining,size)),18):
        yield item


def fit_region(candidate, edges, rgb, fg, change, size, *, traced=False):
    # Register the predicted outline to the actual ink. Editing networks
    # often move a small brooch by a few pixels even with an unchanged pose.
    pad=round(.032*size)
    x,y,w,h=cv2.boundingRect(candidate)
    l,t=max(0,x-pad),max(0,y-pad)
    r,b=min(fg.shape[1],x+w+pad),min(fg.shape[0],y+h+pad)
    window=np.s_[t:b,l:r]
    line=cv2.morphologyEx(candidate,cv2.MORPH_GRADIENT,ellipse(1))[y:y+h,x:x+w]
    score=cv2.matchTemplate(edges[window],line.astype(np.float32),cv2.TM_CCORR)/max(1,line.sum())
    dy,dx=np.indices(score.shape)
    score-=.14*((dx+l-x)**2+(dy+t-y)**2)/(pad*pad)
    oy,ox=np.unravel_index(score.argmax(),score.shape)
    local=np.zeros_like(fg[window],np.uint8)
    local[oy:oy+h,ox:ox+w]=candidate[y:y+h,x:x+w]
    inside=local.astype(bool)
    occupied=fg[window]
    # Require actual changed pixels. Decorations the clean drawing kept
    # intact (e.g. embroidered shoes) must not acquire a duplicate layer.
    if occupied[inside].mean()<.57 or change[window][inside].mean()<.34:
        return None
    radius=max(2,min(round(size*.011),round(.14*min(w,h))))
    if traced and inside.sum()<.22*w*h:
        radius=min(radius,max(2,round(.0034*size)))
    free=cv2.dilate(local,ellipse(radius)).astype(bool)
    core=cv2.erode(local,ellipse(max(1,radius//2))).astype(bool)
    if not np.any(core & occupied):
        return None
    flags=np.zeros_like(local)
    flags[free & occupied]=cv2.GC_PR_BGD
    flags[inside & occupied]=cv2.GC_PR_FGD
    flags[core & occupied]=cv2.GC_FGD
    if (flags==0).any():
        cv2.grabCut(rgb[window].copy(),flags,None,None,None,3,cv2.GC_INIT_WITH_MASK)
    use=(flags & 1)>0
    if use.sum()<.5*inside.sum() or use.sum()>1.5*inside.sum():
        use=inside & occupied
    part=np.zeros_like(fg,np.uint8)
    part[window]=use
    return part


def align_clean(colored,clean,protected):
    """Use reliable keypoint correspondences to compensate small camera drift."""
    sift=cv2.SIFT_create(nfeatures=1800)
    k1,d1=sift.detectAndCompute(cv2.cvtColor(colored,cv2.COLOR_RGB2GRAY),protected)
    k2,d2=sift.detectAndCompute(cv2.cvtColor(clean,cv2.COLOR_RGB2GRAY),None)
    if d1 is None or d2 is None or min(len(k1),len(k2))<12:
        raise ValueError("Too few stable points in clean drawing")
    pairs=[m for m,n in cv2.BFMatcher().knnMatch(d1,d2,k=2) if m.distance<.72*n.distance]
    if len(pairs)<10:
        raise ValueError("No reliable alignment with the original")
    a=np.float32([k1[m.queryIdx].pt for m in pairs])
    b=np.float32([k2[m.trainIdx].pt for m in pairs])
    mat,inliers=cv2.estimateAffinePartial2D(b,a,ransacReprojThreshold=4)
    h,w=clean.shape[:2]
    if (mat is None or inliers.sum()<9 or np.linalg.norm(mat[:,:2]-np.eye(2))>.1
            or np.linalg.norm(mat[:,2])>.055*max(h,w)):
        raise ValueError("Excess pose drift in clean drawing")
    return mat, int(inliers.sum())


def underpaint_prompt(traits):
    if traits.get("retain_ears"):
        return UNDER.replace("following the existing strand direction and preserving the exact head "
                             "silhouette, hairstyle and existing anatomy",
                             "retaining the exact hairstyle and animal ears")
    return UNDER


def check_silhouette(folder,task,report,gpu):
    """Keep a registered candidate if the semantic repair fails or drifts."""
    traits=report.get("traits",{})
    if not traits.get("views"):
        return
    # No head pixels are used from a clean proposal without a head cut.
    # In particular, skip unrelated experimental hallucinations in empty sky.
    with Image.open(folder/"labels.png") as mask:
        if np.count_nonzero(labels_for(mask)==1)<12:
            return
    import portrait_traits
    with Image.open(folder/task["output"]) as result:
        edited=portrait_traits.inspect(result)
    review=dict(edit=edited)
    report.setdefault("silhouette_checks",[]).append(review)
    issue=portrait_traits.conflict(traits,edited)
    if not issue:
        return
    review["conflict"]=issue
    guidance=(" Preserve both original animal ears at the crown with the same shape and fur."
              if issue=="missing" else
              " Keep the smooth human head silhouette. Only hair is visible on top of the head.")
    alternate=dict(task,output="alternate.png",prompt=task["prompt"]+guidance,
                   seed=(task["seed"]+51)%2147483647)
    print("Rechecking the original head silhouette:",issue,flush=True)
    try:
        edit(folder,[alternate],gpu)
        path=folder/alternate["output"]
        with Image.open(path) as image:
            proposed=portrait_traits.inspect(image)
            review["retry"]=proposed
            if not proposed.get("views") or proposed["retain_ears"]!=traits["retain_ears"]:
                raise ValueError("Head feature still differs")
            with Image.open(folder/task["source"]) as src,Image.open(folder/"labels.png") as mask:
                rgb=np.asarray(src.convert("RGB").resize(mask.size,Image.Resampling.LANCZOS))
                _,review["matches"]=align_clean(rgb,np.asarray(image.convert("RGB")),
                                                (labels_for(mask)==0).astype("uint8"))
        path.replace(folder/task["output"])
        review["accepted"]=True
    except (ValueError,OSError,cv2.error,subprocess.CalledProcessError) as exc:
        review.update(accepted=False,error=str(exc)[:160])
        report["warnings"].append("복원된 머리 윤곽이 원화와 다를 수 있습니다. 귀와 머리 장식을 확인하세요.")


class UnmatchedAccessories(ValueError):
    def __init__(self, evidence):
        super().__init__("No accessory could be matched to the source")
        self.evidence=evidence


def unconfirmed_only(report):
    """Keep the original when both maps proposed unsupported objects.

    Never waive the match test for a proposed cut. Keep genuine model
    errors, conflicting source tags, and lost fitted candidates actionable.
    """
    from portrait_traits import low_accessory_evidence
    failed=report.get("unmatched_masks",[])
    return (len(failed)==2 and low_accessory_evidence(report.get("traits",{}))
            and all(e["fitted"]==0 for e in failed)
            and any(e["nonblack_background"]>.5 for e in failed))


def isolate(dressed,mask,clean,folder,*,peaks=False,traits=None):
    """Cut the source pixels and reveal Qwen paint only under those cuts."""
    W,H=dressed.size
    w,h=mask.size
    size=min(w,h)
    raw=np.array(dressed.resize((w,h),Image.Resampling.LANCZOS))
    rgb=np.asarray(solid(dressed).resize((w,h),Image.Resampling.LANCZOS))
    foreground=raw[:,:,3]>65
    labels=labels_for(mask)
    if not np.any(labels):
        return [],{}
    if (labels>0).sum()>.52*foreground.sum():
        raise ValueError("Implausible accessory area")
    proposed=np.bincount(labels.ravel(),minlength=4)[1:].tolist()
    mat,matched=align_clean(rgb,np.asarray(clean.convert("RGB")),(labels==0).astype("uint8"))
    bare=PREPARE(clean,"auto")[0]
    plate=cv2.warpAffine(np.asarray(bare),mat,(w,h))
    ref=cv2.warpAffine(np.asarray(clean.convert("RGB")),mat,(w,h),borderValue=(255,255,255))
    difference=np.max(cv2.absdiff(rgb,ref),axis=2)
    from portrait_marker import reconcile
    band,semantics=reconcile(labels,raw,rgb,difference,traits or {})
    linked=None
    if traits and np.any(labels==2) and np.any(labels==3):
        import portrait_segment as sam
        from portrait_marker import complete_handle
        try:
            grip=complete_handle(labels,raw,rgb,difference,sam.segments) if sam.installed() else None
            if grip is not None:
                linked,semantics["joined_prop"]=grip
                labels[cv2.dilate(linked,ellipse(max(2,round(.007*size))))>0]=0
        except (ValueError,RuntimeError,ImportError,cv2.error,OSError) as exc:
            semantics["grip_check_error"]=type(exc).__name__
    change=difference>34
    edges=cv2.Canny(rgb,45,100)
    distance=cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
    edges=np.exp(-.5*(distance/max(1.,size*.0025))**2).astype(np.float32)
    parts=[]
    taken=np.zeros((h,w),np.uint8)
    source=np.asarray(dressed)
    candidates=[]
    for joined in (linked,band):
        if joined is not None:
            taken|=joined
    for label,role in enumerate(("head","held","wear"),1):
        extract=head_components if role=="head" else components
        for candidate in extract((labels==label).astype(np.uint8),size):
            piece=fit_region(candidate,edges,rgb,foreground,change,size,traced=role=="head")
            if piece is None:
                continue
            piece[taken>0]=0
            if piece.sum()<size*size*.00008:
                continue
            taken|=piece
            candidates.append((role,piece))
    from portrait_mask_fit import complete
    from portrait_marker import preserve_trim
    fitted=len(candidates)
    candidates,bound=preserve_trim(candidates,size)
    candidates,mask_review=complete(candidates,raw,rgb,difference)
    if bound:
        mask_review["trim_on_fabric"]=bound
    from portrait_pins import restore as recover_pins
    candidates,details,pin_notes=recover_pins(candidates,source,labels,difference,traits=traits)
    if pin_notes.get("crops"):
        mask_review["detail"]=pin_notes
    mask_review.update(semantics)
    if linked is not None:
        candidates.append(("held",linked))
    if band is not None:
        # Keep the band and both earpieces on a common head anchor.
        # Inserting after the detail passes prevents pins from re-splitting it.
        for _,piece in candidates:
            piece[band>0]=0
        candidates.append(("head",band))
    taken.fill(0)
    owned=np.zeros((H,W),np.uint8)
    free_shape=None
    held=None
    head=None
    for index,(role,piece) in enumerate(candidates):
        taken|=piece
        name="Auto"+role.title()+str(len(parts)+1).zfill(2)
        rgba=source.copy()
        if index in details:
            cut,alpha=details[index]
            rgba[:,:,3]=0
            rgba[cut][:,:,3]=np.rint(source[cut][:,:,3]*alpha)
        else:
            alpha=cv2.resize(piece.astype(np.float32),(W,H))
            rgba[:,:,3]=np.rint(source[:,:,3]*np.clip(alpha,0,1))
        np.maximum(owned,rgba[:,:,3],out=owned)
        # A large headpiece can conceal ears and change the outline.
        # A small hair clip must not cause a different head to be painted.
        if role=="head":
            if head is None:
                head=rgba[:,:,3].copy()
            else:
                np.maximum(head,rgba[:,:,3],out=head)
        if role=="held":
            if held is None:
                held=rgba[:,:,3].copy()
            else:
                np.maximum(held,rgba[:,:,3],out=held)
        if role=="held" or (role=="head" and piece.sum()>.016*size*size):
            if free_shape is None:
                free_shape=rgba[:,:,3].copy()
            else:
                np.maximum(free_shape,rgba[:,:,3],out=free_shape)
        Image.fromarray(rgba).save(folder/(name+".png"))
        item=dict(name=name,role=role,area=int(piece.sum()))
        if index in details or piece is band:
            item.update(detail_cut=True,rim_pixels=0,trimmed_px=0)
        if piece is band:
            item["kind"]="headphones"
        if piece is linked:
            item["kind"]="joined_prop"
        parts.append(item)
    if not parts:
        if np.count_nonzero(labels)>.008*foreground.sum():
            outside=raw[:,:,3]<16
            nonblack=np.asarray(mask.convert("RGB"))[outside].max(axis=1)>48
            raise UnmatchedAccessories(dict(
                labeled_pixels=dict(zip(("head","held","wear"),proposed)),fitted=fitted,
                nonblack_background=round(float(nonblack.mean()),4)
                if nonblack.size>.05*w*h else 0.))
        return [],dict(matches=matched,coverage=0.)
    # Extend the repair beyond the antialiased edge to prevent a second
    # outline. Feather the outer edge, preserving unoccluded source pixels.
    restore=np.asarray(Image.fromarray(plate).resize((W,H),Image.Resampling.LANCZOS))
    out=np.array(dressed)
    distance=cv2.distanceTransform(1-taken,cv2.DIST_L2,5)
    amount=np.clip((.024*size-distance)/(.013*size),0,1)
    # Removing a hat can expose an entire ear outside its outline. A held
    # prop can hide fingers that extend past its edge. Propagate the new
    # silhouette through connected changes without repainting the face.
    silhouette=(plate[:,:,3]>95) ^ (raw[:,:,3]>95)
    moved=(distance<.090*size)&silhouette
    _,regions=cv2.connectedComponents(moved.astype("uint8"))
    adjacent=np.unique(regions[moved & (distance<.012*size)])
    if len(adjacent):
        region=np.isin(regions,adjacent).astype("uint8")
        margin=cv2.distanceTransform(1-region,cv2.DIST_L2,5)
        amount=np.maximum(amount,np.clip((.018*size-margin)/(.010*size),0,1))
    weight=cv2.resize(amount,(W,H))[:,:,None]
    coverage=(1-weight)*out[:,:,3:4]+weight*restore[:,:,3:4]
    ratio=weight*restore[:,:,3:4]/np.maximum(1.,coverage)
    out[:,:,:3]=np.rint((1-ratio)*out[:,:,:3]+ratio*restore[:,:,:3])
    out[:,:,3:4]=np.rint(coverage)
    from portrait_cutline import restored_parts,protect_uncovered,preserve_silhouette,seal_interior
    for name,layer in restored_parts(folder,parts,source,out,owned):
        np.maximum(owned,layer[:,:,3],out=owned)
        Image.fromarray(layer).save(folder/(name+".png"))
    guard=protect_uncovered(source,out,owned)
    guard.update(preserve_silhouette(source,out,owned,free_shape))
    # A confirmed bridge surrounds a genuine air gap. Plugging holes
    # between its ear pads and the clean silhouette creates little hooks.
    clips=head
    if band is not None and head is not None:
        clips=head.copy()
        clips[cv2.resize(band.astype("float32"),(W,H))>.04]=0
    guard['interior_px']=seal_interior(source,out,owned,clips)
    from portrait_cutline import constrain_head,seal_dropped_paint
    guard.update(constrain_head(source,out,owned,head,held,peaks=peaks))
    guard["enclosed_px"]=seal_dropped_paint(source,out)
    Image.fromarray(out).save(folder/"underpaint.png")
    return parts,dict(matches=matched,coverage=round(float(taken.sum()/foreground.sum()),4),
                      accessories=mask_review,underpaint=guard)


def isolate_closeup(original,dressed,report,mask,clean,folder):
    """Keep pins at portrait resolution when outpainting a much larger body."""
    traits=report.get("traits",{})
    parts,qa=isolate(original,mask,clean,folder,
                     peaks=traits.get("retain_ears",False),traits=traits)
    if not parts or "extension" not in report:
        return parts,qa
    x,y,w,h=report["extension"]["original_box"]
    for part in parts:
        path=folder/(part["name"]+".png")
        layer=Image.new("RGBA",dressed.size)
        with Image.open(path) as src:
            layer.paste(src,(x,y))
        layer.save(path)
    path=folder/"underpaint.png"
    expanded=dressed.copy()
    with Image.open(path) as plate:
        # Only update pixels changed by the accessory pass, retaining the
        # antialiased seam where the extended silhouette joins the torso.
        changed=np.any(np.asarray(original)!=np.asarray(plate),axis=2)
        expanded.paste(plate,(x,y),Image.fromarray(changed))
    expanded.save(path)
    return parts,qa


def prepare_local(source,run,gpu,seed,*,structured=False):
    """Make a fresh plate and per-object source overlays for this input."""
    folder=run/"repair"
    folder.mkdir()
    with Image.open(source) as image:
        original=PREPARE(image,"auto")[0] if image.mode!="RGBA" else image.convert("RGBA")
    edges=cut_edges(original)
    if structured:
        import portrait_feedback as feedback
        edges=feedback.subject_edges(original)
    report=dict(engine="Qwen-Image-2.1-Turbo",edges=edges,attempts=[],warnings=[],parts=[])
    if structured:
        import portrait_traits
        print("Checking original head silhouette",flush=True)
        report["traits"]=portrait_traits.inspect(original)
        if not report["traits"].get("views"):
            report["warnings"].append("로컬 머리 윤곽 분류기를 사용할 수 없어 원본 기준으로 복원합니다.")
    dressed=original
    closeup=False
    body=None
    if "bottom" in edges:
        print("Measuring source anatomy",flush=True)
        body=body_scale(original,folder,gpu,seed)
        report.update(body_scale=body,proportions=[])
        if structured:
            import portrait_feedback as feedback
            if feedback.st.available():
                try:
                    detect=feedback.detector()
                    with feedback.LocalEditor(gpu) as render:
                        dressed=feedback.outpaint(original,folder,body,detect(original),detect,render,seed,report)
                    if not report.get("extended"):
                        reason=report.get("extension_error","")
                        report["warnings"].append("하체 확장을 보류하고 원래 구도를 유지했습니다. "+reason)
                    edges=[]
                    del detect
                except (OSError,RuntimeError,ValueError,cv2.error) as exc:
                    report["extension_error"]=str(exc)[:250]
                    report["warnings"].append("골격 기반 확장 중 오류가 발생해 원래 구도를 유지했습니다.")
                    edges=[]
        if edges and not body:
            report["warnings"].append("머리와 몸통의 비율을 추정할 수 없어 원래 구도를 유지했습니다.")
            edges=[]
    if edges:
        box=canvas(original,edges,folder,body)
        with Image.open(folder/"padded.png") as background:
            closeup=box[3]<.4*background.height
        if closeup:
            scale=min(1536/max(original.size),(1_600_000/(original.width*original.height))**.5)
            size=tuple(max(256,round(n*scale/32)*32) for n in original.size)
            solid(original).resize(size,Image.Resampling.LANCZOS).save(folder/"detail.png")
    else:
        w,h=dressed.size
        scale=min(1792/max(w,h),(1_850_000/(w*h))**.5)
        size=tuple(max(256,round(n*scale/32)*32) for n in (w,h))
        solid(dressed).resize(size,Image.Resampling.LANCZOS).save(folder/"extended.png")
        if report.get("extended") and report["extension"]["original_box"][3]<.4*h:
            closeup=True
            w,h=original.size
            scale=min(1536/max(w,h),(1_600_000/(w*h))**.5)
            size=tuple(max(256,round(n*scale/32)*32) for n in (w,h))
            solid(original).resize(size,Image.Resampling.LANCZOS).save(folder/"detail.png")
    for attempt in range(2):
        tasks=[]
        key=seed+attempt
        if edges and "extension" not in report:
            task=extension_task(key,box,edges)
            if body:
                task["prompt"]=proportions.FLARED if body["wide_hem"] else proportions.STANDING
            tasks.append(task)
        tasks.extend([dict(source="detail.png" if closeup else "extended.png",
                           prompt=prompt,seed=key,output=name+".png")
                      for prompt,name in ((DETAILS if closeup or attempt else SEGMENT,"labels"),(underpaint_prompt(report.get("traits",{})),"clean"))])
        print("Local repair pass",attempt+1,flush=True)
        try:
            edit(folder,tasks,gpu)
            check_silhouette(folder,tasks[-1],report,gpu)
            crop=None
            if edges and "extension" not in report:
                try:
                    with Image.open(folder/"extended.png") as expanded:
                        dressed,report["extension"]=join_extension(original,expanded,box,edges,body,
                                                                   report.get("proportions"))
                except ValueError as exc:
                    if not attempt:
                        raise
                    # The generated perimeter failed twice. Reuse only the
                    # protected input rectangle, still checking alignment.
                    x,y,w,h=box
                    crop=(x,y,x+w,y+h)
                    report["extension_error"]=str(exc)
                    report["warnings"].append("확장한 그림의 비율이나 경계 검사에 실패해 원래 구도에서 장식만 복원했습니다.")
                inspection=folder/"edges.json"
                if not crop and inspection.is_file():
                    report["edge_review"]=json.loads(inspection.read_text(encoding="utf8"))
                    if report["edge_review"]["remaining"]:
                        report["warnings"].append("확장한 외곽선에 잘린 자국이 남을 수 있습니다.")
            dressed.save(folder/"dressed.png")
            with Image.open(folder/"labels.png") as mask, Image.open(folder/"clean.png") as clean:
                if closeup:
                    parts,qa=isolate_closeup(original,dressed,report,mask,clean,folder)
                else:
                    traits=report.get("traits",{})
                    parts,qa=isolate(original if crop else dressed,mask.crop(crop) if crop else mask,
                                     clean.crop(crop) if crop else clean,folder,
                                     peaks=traits.get("retain_ears",False),traits=traits)
            if structured and any(p.get("role") in ("held","head") for p in parts):
                import portrait_hold
                import portrait_fingertips
                def repaint(work,tasks):
                    edit(work,tasks,gpu)
                keypoints=None
                try:
                    keypoints=feedback.detector()(dressed)
                    if closeup and report.get("extension"):
                        import portrait_continuation
                        stems=portrait_continuation.recover(folder,dressed,parts,keypoints,
                                                            report["extension"],repaint,key,solid)
                        if stems:
                            qa["continuations"]=stems
                            if not all("selected_seed" in item for item in stems):
                                report["warnings"].append("사진 밖으로 이어진 손잡이와 옷의 경계를 확인하세요.")
                    support=portrait_hold.recover(folder,dressed,parts,keypoints,repaint,
                                                  key,PREPARE,solid)
                    if support:
                        qa["supports"]=support
                        if not all("selected_seed" in item for item in support):
                            report["warnings"].append("소품 아래 손 복원 후보가 접촉 검사에서 제외됐습니다.")
                except (OSError,ValueError,RuntimeError,ImportError,cv2.error,
                        subprocess.CalledProcessError) as exc:
                    qa["support_error"]=type(exc).__name__
                    print("Hand completion skipped:",str(exc)[:190],flush=True)
                    report["warnings"].append("손과 소품의 접점을 추가로 확인하지 못했습니다.")
                try:
                    fingers=portrait_fingertips.repair(folder,dressed,parts,keypoints,repaint,
                                                       key,PREPARE,solid,align_clean)
                    if fingers:
                        qa["fingertips"]=fingers
                        if not all("selected_seed" in item for item in fingers):
                            report["warnings"].append("손이 머리 장식과 겹치는 부분을 확인하세요.")
                except (OSError,ValueError,RuntimeError,ImportError,cv2.error,
                        subprocess.CalledProcessError) as exc:
                    qa["fingertip_error"]=type(exc).__name__
                    print("Hand boundary skipped:",str(exc)[:190],flush=True)
                    report["warnings"].append("손과 머리 장식 사이의 경계를 보완하지 못했습니다.")
            if any(p.get("role")=="head" for p in parts):
                from portrait_ornament import finish_headwear
                restored=finish_headwear(folder,parts,np.asarray(dressed))
                if restored:
                    qa["headwear_contacts"]=restored
                if structured:
                    import portrait_cords
                    try:
                        attached=portrait_cords.recover(folder,dressed,parts)
                        if attached:
                            qa["cords"]=attached
                    except (ValueError,cv2.error) as exc:
                        qa["cord_error"]=type(exc).__name__
                        print("Could not trace clothing lead:",str(exc)[:160],flush=True)
            if (structured and report["traits"].get("views")
                    and any(p.get("role")=="head" for p in parts)):
                # Check the actual registered plate. Most of the diffusion
                # output is discarded, so the clean proposal alone can mislead.
                with Image.open(folder/"underpaint.png") as bare:
                    profile=portrait_traits.inspect(bare)
                issue=portrait_traits.conflict(report["traits"],profile)
                if profile.get("views"):
                    report["registered_profile"]=dict(scores=profile,conflict=issue)
                if issue:
                    report["warnings"].append("장식을 뗀 밑그림에서 귀 모양이 달라 보입니다. 원화와 비교하세요.")
            report.update(parts=parts,registration=qa)
            report["accessory_status"]="separated" if parts else "not_detected"
            report["attempts"].append("accepted")
            break
        except (ValueError,OSError,subprocess.CalledProcessError,cv2.error) as exc:
            if isinstance(exc,UnmatchedAccessories):
                report.setdefault("unmatched_masks",[]).append(exc.evidence)
                if unconfirmed_only(report):
                    # The proposal is still rejected. Deliberately use the
                    # unedited source, never its clean or recoloured variant.
                    report.update(accessory_status="not_detected",
                                  registration=dict(coverage=0.,source_preserved=True))
                    report["attempts"].append("unsupported masks; source retained")
                    print("No source-supported accessories in either pass",flush=True)
                    break
            print("Local repair rejected:",str(exc)[:250],flush=True)
            report["attempts"].append(str(exc)[:250])
            if attempt:
                report["accessory_status"]="needs_review"
                report["warnings"].append("자동 복원 검수에서 제외된 부분은 기존 분리 방식을 사용했습니다.")
    dressed.save(folder/"dressed.png")
    (folder/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    return folder/("underpaint.png" if report["parts"] else "dressed.png"),report


def guide(run,report):
    """Pose assets have the same dimensions as the plate; no character IDs."""
    import hashlib
    import shutil
    folder=run/"repair"
    dest=run/"pose"
    dest.mkdir()
    parts=[]
    for item in report["parts"]:
        name=item["name"]
        entry=dict(name=name,anchor="auto"+item["role"],group="Auto")
        for key in ("rim_pixels","trimmed_px","detail_cut","completed_support","kind","grip"):
            if key in item:
                entry[key]=item[key]
        parts.append(entry)
        shutil.copyfile(folder/(name+".png"),dest/(name+".png"))
    for name in ("dressed.png","underpaint.png"):
        shutil.copyfile(folder/name,dest/name)
    with Image.open(folder/"dressed.png") as dressed:
        size=list(dressed.size)
    manifest=dict(size=size,joints={},parts=parts,automatic=True,
                  dressed_sha256=hashlib.sha256((dest/"dressed.png").read_bytes()).hexdigest(),
                  underpaint_sha256=hashlib.sha256((dest/"underpaint.png").read_bytes()).hexdigest())
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
