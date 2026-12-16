"""Source-conditioned continuation of a single portrait, with independent pose checks."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image

import portrait_structure as st
import portrait_proportions as proportions

SUBJECT="Produce a precise binary foreground mask of this exact drawing, at the original placement and scale. Entire character silhouette including every hair, body, outfit, hands, fingers, legs and shoes solid pure white. Everything else including the entire horizontal table, bench, wooden rail, background, gaps between arms and body solid black. No grey, internal lines or details."


class LocalEditor:
    """Load Qwen once for a correction sequence, and always release the process."""
    def __init__(self,gpu):
        if int(gpu)!=0:
            raise ValueError("Only GPU 0 is available for avatar creation")

    def __enter__(self):
        python=Path(os.environ.get("YEOUL_IMAGE_PYTHON",st.ROOT/".local/image-venv/Scripts/python.exe"))
        self.proc=subprocess.Popen([python,"-X","utf8","-B","-u",Path(__file__).with_name("restore-portrait.py"),"-"],
                                   cwd=st.ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf8")
        return self

    def __call__(self,folder,tasks):
        self.proc.stdin.write(json.dumps(dict(folder=str(folder.resolve()),tasks=tasks))+"\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.strip()=="DONE":
                return
            if line.strip()=="FAILED":
                break
            print(line.rstrip(),flush=True)
        raise RuntimeError("Outpaint worker failed")

    def __exit__(self,*exc):
        self.proc.stdin.close()
        self.proc.stdout.read()
        self.proc.stdout.close()
        self.proc.wait()


def shoulder_consensus(initial, views, alpha):
    """Recover uncertain shoulders only when two new views agree in source space."""
    height,width=alpha.shape
    shoulder=initial[5:7]
    if shoulder.shape[0]!=2 or min(shoulder[:,2])>=.30:
        return initial
    valid=[]
    for view in views:
        pair=view[5:7]
        if not np.isfinite(pair).all() or min(pair[:,2])<.36:
            continue
        span=np.linalg.norm(pair[1,:2]-pair[0,:2])
        if not .07*width<span<.98*width:
            continue
        ix,iy=np.rint(pair[:,:2]).astype(int).T
        if min(ix)<0 or max(ix)>=width or min(iy)<0 or max(iy)>=height:
            continue
        if min(alpha[iy,ix])<110:
            continue
        # TTA from a clipped illustration occasionally swaps or duplicates
        # left and right. Check their order and relation to the measured face.
        eyes=mid(initial,1)
        if eyes is not None:
            if (pair[:,1].mean()<=eyes[1] or
                    abs(pair[:,0].mean()-eyes[0])>.82*span):
                continue
        valid.append((pair,span))
    best=None
    for i,(a,span) in enumerate(valid):
        for b,other in valid[:i]:
            delta=np.linalg.norm(a[:,:2]-b[:,:2],axis=1)
            if max(delta)>.115*min(span,other):
                continue
            strength=min(a[:,2].min(),b[:,2].min()) - delta.mean()/min(span,other)
            if best is None or strength>best[0]:
                best=(strength,(a+b)*.5)
    if best is None:
        return initial
    result=initial.copy()
    for side,pair in enumerate(best[1],5):
        if initial[side,2]>=.30:
            if np.linalg.norm(initial[side,:2]-pair[:2])>.07*height:
                return initial
            continue
        result[side]=pair
    return result


def detector():
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="0")
    session=st.load_pose()
    def detect(image):
        rgba=np.asarray(image.convert("RGBA"))
        alpha=rgba[:,:,3]
        a=rgba[:,:,3:]/255.
        def observe(background,padding=None):
            rgb=np.rint(rgba[:,:,:3]*a+background*(1.-a)).astype(np.uint8)
            if padding is None:
                return st.infer_pose(session,rgb,alpha)
            return st.infer_pose(session,rgb,alpha,padding)
        result=observe(247)
        if mid(result,5) is None and "bottom" in subject_edges(image):
            # A white hoodie can merge with the white estimation canvas.
            # Never change the actual source matte or promote latent hips.
            retry=shoulder_consensus(result,[observe(161),observe(209,(1.31,1.44)),
                                           observe(247,(1.38,1.52))],alpha)
            if retry is not result:
                print("Confirmed clipped shoulders across multiple views",flush=True)
            return retry
        return result
    return detect


def mid(k,i,minimum=.3):
    pair=k[i:i+2]
    return None if min(pair[:,2])<minimum else pair[:,:2].mean(0)


def subject_edges(im):
    """Ignore independent decorations and border noise, retaining large props."""
    mask=(np.asarray(im)[:,:,3]>127).astype("uint8")
    if mask.all() or not mask.any():
        return []
    _,ids,stats,_=cv2.connectedComponentsWithStats(mask)
    area=stats[1:,cv2.CC_STAT_AREA]
    keep=np.r_[False,area>=.025*area.max()][ids]
    return [edge for edge,v in zip(("left","right","top","bottom"),
            (keep[:,0],keep[:,-1],keep[0],keep[-1])) if v.sum()>=max(3,.003*v.size)]


def localize(original,box,size,edges,folder,body,attempt):
    # Only open areas reachable from the actual interrupted contours. Leave
    # a locked background rim and avoid sampling another head above the crown.
    x,y,w,h=box
    W,H=size
    alpha=np.asarray(original.getchannel("A").resize((w,h)))>70
    free=np.zeros((H,W),np.uint8)
    r=max(32,round(body["head_px"]*h/original.height*(.43+.06*(attempt%3))))
    for edge in edges:
        if edge=="bottom" and not body["pose"]["known_ankles"]:
            free[y+h-21:]=255
            continue
        vertical=edge in ("left","right")
        axis=alpha.T if vertical else alpha
        trace=axis[:3] if edge in ("left","top") else axis[-3:]
        open_band=cv2.dilate(trace.any(0).astype("uint8")[None,:],np.ones((1,2*r+1),np.uint8))[0]
        idx=np.flatnonzero(open_band)
        if edge=="left":
            free[y+idx,:x+20]=255
        elif edge=="right":
            free[y+idx,x+w-20:]=255
        elif edge=="top":
            free[:y+20,x+idx]=255
        else:
            free[y+h-22:,x+idx]=255
    rim=max(9,min(24,round(.018*max(w,h))))
    free[:rim]=free[-rim:]=0
    free[:,:rim]=free[:,-rim:]=0
    Image.fromarray(free).save(folder/"extend-mask.png")


def rail(im):
    # A wide horizontal occluder meets both side borders starting at the
    # same row. Never simply drop both edge tests for an outpaint.
    a=np.asarray(im)[:,:,3]>127
    left,right=(np.flatnonzero(v) for v in (a[:,0],a[:,-1]))
    if not (left.size and right.size and min(left[0],right[0])>.60*im.height
            and abs(int(left[0])-int(right[0]))<.035*im.height and a[-1].mean()>.80):
        return False
    # A flared skirt or a pair of sleeves can reach both edges at the
    # same height. A rail must have a continuous top edge on both sides,
    # with empty space above it and material immediately below it.
    h,w=a.shape
    if min(w,h)<20:
        return False
    depth=max(2,round(.009*h))
    x=np.arange(max(4,round(.092*w)))
    for columns in (x,w-1-x):
        rows=np.rint(left[0]+(int(right[0])-int(left[0]))*columns/(w-1)).astype(int)
        if rows.max()+depth>=h:
            return False
        aligned=(~a[rows-depth,columns]) & a[rows+depth,columns]
        if aligned.mean()<.65:
            return False
    return True


def subject(im,mask):
    a=np.asarray(im)
    raw=np.asarray(mask.convert("L").resize(im.size,Image.Resampling.LANCZOS))
    low=np.where(((a[:,0,3]>127)|(a[:,-1,3]>127)))[0].min()
    y=max(0,int(low)-round(.04*im.height))
    # Some editors return a colour matte instead of binary labels. Use their
    # confident foreground as seeds, then snap the border to the original RGB.
    if np.mean((raw<15)|(raw>240))<.75:
        rgb=a[y:,:,:3].copy()
        w=im.width
        strip=max(4,w//10)
        left=np.median(rgb[:,:strip],axis=1)
        right=np.median(rgb[:,-strip:],axis=1)
        dist=np.minimum(*(np.max(abs(rgb-base[:,None]),axis=2) for base in (left,right)))
        seed=np.where(dist<49,cv2.GC_PR_BGD,cv2.GC_PR_FGD).astype("uint8")
        seed[:low-y]=np.where(a[y:low,:,3]>175,cv2.GC_FGD,cv2.GC_BGD)
        seed[(dist>86)&(raw[y:]>150)]=cv2.GC_FGD
        seed[:,0]=seed[:,-1]=cv2.GC_BGD
        seed[low-y:,:strip]=cv2.GC_BGD
        seed[low-y:,-strip:]=cv2.GC_BGD
        cv2.grabCut(rgb,seed,None,None,None,5,cv2.GC_INIT_WITH_MASK)
        raw=np.full_like(raw,255)
        raw[y:]=cv2.GaussianBlur((seed%2)*255,(3,3),.51)
    keep=raw>127
    retained=(keep[y:]&(a[y:,:,3]>127)).mean()
    if not .12<retained<.85 or keep[-1].mean()>.8:
        raise ValueError("Could not isolate horizontal background")
    # Only the lower strip can lose pixels. Leave the rest of the source untouched.
    out=a.copy()
    out[y:,:,3]=np.minimum(out[y:,:,3],raw[y:])
    return Image.fromarray(out)


def prior(image,k,body):
    top=np.flatnonzero((np.asarray(image)[:,:,3]>127).any(1))
    if not len(top):
        return None
    shoulders,hips,knees,ankles=[mid(k,i) for i in (5,11,13,15)]
    if shoulders is None:
        return None
    upper=float(shoulders[1]-top[0])
    span=float(np.linalg.norm(k[5,:2]-k[6,:2]))
    if upper<.085*image.height or span<.07*image.width:
        return None
    head=float(body["head_px"]) if body else .90*upper
    torso=float(hips[1]-shoulders[1]) if hips is not None else None
    if torso and 0.7<torso/head<2.45:
        # Blend the painted contour with two independent skeletal lengths.
        anchor=float(np.median([.9*upper,torso/1.48,span/1.08]))
        head=float(np.clip(.55*head+.45*anchor,.8*head,1.16*head))
    else:
        hips=None
    if head<.075*image.height:
        return None
    info=dict(body or {},head_px=round(head,3),method="DWPose + "+(body or {}).get("method","shoulder span"),
              top_px=int(top[0]),visible_heights=round((image.height-top[0])/head,3))
    info.setdefault("wide_hem",False)
    hip=float(hips[1]) if hips is not None else float(shoulders[1]+1.5*head)
    unit=np.clip((hip-shoulders[1])/1.36,.955*head,1.25*head)
    knee=hip+1.51*unit
    if knees is not None and hip+.8*unit<knees[1]<hip+2.15*unit:
        knee=float(knees[1])
    else:
        knees=None
    ankle=knee+.97*(knee-hip)
    if ankles is not None and knee+.6*unit<ankles[1]<knee+2.1*unit:
        ankle=float(ankles[1])
    else:
        ankles=None
    info["pose"]=dict(shoulder_y=float(shoulders[1]),shoulder_px=span,hip_y=hip,
                      knee_y=float(knee),ankle_y=float(ankle),known_hip=hips is not None,
                      known_knees=knees is not None,known_ankles=ankles is not None)
    info["target_px"]=float(max(image.height+.12*head,ankle+.50*unit))
    if hips is not None and info["visible_heights"]>3.65:
        info["wide_hem"]=False
    return info


def check_merged_calves(metrics,rgba,pose,body,unit):
    """Use a stable colour boundary between two tracked shins when alpha joins.
    Report projected widths only. A hidden contour cannot be measured exactly.
    """
    if metrics.get("calf_ratio") is not None or unit<12 or pose is None:
        return
    k=np.asarray(pose)[13:17]
    if len(k)!=4 or np.min(k[:,2])<.35:
        return
    knees=k[:2,:2]
    delta=k[2:,:2]-knees
    if delta[:,1].min()<.48*unit:
        return
    normal=delta[:,1]/np.linalg.norm(delta,axis=1)
    lo=max(1,int(max(knees[:,1]+delta[:,1]*.20)))
    hi=min(len(rgba)-1,int(min(knees[:,1]+delta[:,1]*.68)))
    samples=[]
    for y in range(lo,hi):
        axis=knees[:,0]+(y-knees[:,1])*delta[:,0]/delta[:,1]
        left,right=sorted(axis)
        if not .09*unit<right-left<.62*unit:
            continue
        spans=np.flatnonzero(np.diff(np.r_[0,rgba[y,:,3]>110,0])).reshape(-1,2)
        for a,z in spans:
            if not (a<left<right<z and .19*unit<z-a<.96*unit):
                continue
            x=np.arange(max(a+3,round(left)),min(z-2,round(right)+1))
            if len(x)<3:
                continue
            rgb=rgba[y,:,:3].astype(float)
            edge=np.linalg.norm(rgb[x+1]-rgb[x-1],axis=1)
            weight=1.-.7*abs((x-left)/(right-left)-.5)
            idx=int((edge*weight).argmax())
            if edge[idx]<10:
                continue
            split=x[idx]
            if min(split-a,z-split)<.075*unit:
                continue
            sides=np.array([split-a,z-split])*normal[np.argsort(axis)]/unit
            samples.append(sides)
    if len(samples)<max(7,.35*(hi-lo),.09*unit):
        return
    widths=np.median(samples,axis=0)
    if np.max(np.median(abs(samples-widths),axis=0))>.055:
        return
    calf=float(np.mean(widths))
    issues=metrics["issues"]
    if "uncertain leg scale" in issues:
        issues.remove("uncertain leg scale")
    if calf<max(.165,.82*(body.get("arm_px") or 0)/body["head_px"]):
        issues.append("thin legs")
    metrics.update(status="rejected" if issues else "estimated",calf_ratio=round(calf,3),
                   calf_estimate=dict(method="joint axes + visible crease",rows=len(samples),
                                      projected_ratios=widths.round(3).tolist()))


def joint_metrics(pose,body,box,source_h):
    x,y,w,h=box
    unit=body['head_px']*h/source_h
    at=body["pose"]
    result={}
    issues=[]
    hip,knee,ankle=[mid(pose,i,.29) for i in (11,13,15)]
    if any(v is None for v in (hip,knee,ankle)):
        return dict(status="uncertain",issues=["unconfirmed leg joints"])
    for name,pos in (("hip",hip),("knee",knee),("ankle",ankle)):
        result[name+"_y"]=round(float((pos[1]-y)*source_h/h),2)
    if at['known_hip'] and abs(at['hip_y']-result['hip_y'])>.52*body["head_px"]:
        issues.append("pelvis moved")
    for i in range(2):
        thigh,shin=np.linalg.norm(np.diff(pose[[11+i,13+i,15+i],:2],axis=0),axis=1)/unit
        result[("leg_a","leg_b")[i]]=[round(float(thigh),3),round(float(shin),3)]
        if not .62<thigh/max(shin,.001)<1.61 or not .68<min(thigh,shin) or max(thigh,shin)>2.55:
            issues.append("leg segments")
    if not hip[1]+.5*unit<knee[1]<ankle[1]-.5*unit:
        issues.append("joint order")
    if not at["known_ankles"] and abs(result["ankle_y"]-at["ankle_y"])>1.05*body["head_px"]:
        issues.append("leg length")
    return dict(result,status="rejected" if issues else "measured",issues=sorted(set(issues)))


def instruction(body,box,source_h,size,failed):
    _,top,_,height=box
    pose=body["pose"]
    ys=[round((top+height*pose[k+"_y"]/source_h)*100/size[1]) for k in ("hip","knee","ankle")]
    text=proportions.FLARED if body.get("wide_hem") else proportions.STANDING
    if pose["known_ankles"]:
        text=("Complete the clipped outlines of the existing shoes and hair on this white canvas. "
              "The legs are already present. Do not add a second pair or lengthen the legs. Preserve the original composition and scale.")
    else:
        text+=f" Maintain the upper body's perspective. Place pelvis, knees and ankle joints about {ys[0]}%, {ys[1]}%, and {ys[2]}% down the image respectively. Keep the same character scale."
    if "thin legs" in failed or "uncertain leg scale" in failed:
        text+=" Redraw both legs with fuller calves proportional to the original forearms. Leave a small visible gap between the shins and separate the feet."
    if any(t in failed for t in ("height","lower body","leg length","segments","joint order","unconfirmed")):
        text+=" Reconstruct the missing limbs at the specified positions, matching thigh and lower leg lengths. Show two knees, two shoes with toes and the complete soles."
    if "Contour mismatch" in failed:
        text+=" Match both edges of each interrupted shape at the join. Keep the background outside its contour clear and continue the existing line without a step."
        if body.get("tapering"):
            text+=" Continue the narrowing garment edge inward. Finish the existing hem, keeping one continuous band of trim."
    if "Repeated prop" in failed:
        text+=" Do not draw an extra copy of any item at the crop. Finish the single existing accessory and its support. Continue just the plain underlying cloth directly below it, without any new objects, badges or printed text."
    if "edge" in failed or "touches" in failed:
        text+=" Continue all cut shapes past the old borders and finish the contours fully inside a clear white margin."
    return text


def adjust(body,measurements,issue,attempt):
    if body["pose"]["known_ankles"]:
        return
    if "Repeated prop" in issue or ("Contour mismatch" in issue and "Body proportions:" not in issue):
        # A jump in the border is not evidence for shorter / longer legs.
        # Keep the inferred joint locations fixed for the next proposal.
        return
    goal=body["pose"]["ankle_y"]+.50*body['head_px']
    last=measurements[-1] if measurements else {}
    measured=last.get("joints",{}).get("ankle_y")
    if measured:
        error=body["pose"]["ankle_y"]-measured
    elif last.get("heights"):
        error=goal-(last["heights"]*body['head_px']+body.get("top_px",0))
    else:
        error=.22*body["head_px"] if attempt%2 else -.15*body["head_px"]
    if 'short lower' in issue or 'touches' in issue:
        error=max(error,.24*body["head_px"])
    body["target_px"]=float(np.clip(body["target_px"]+.78*error,.83*goal,1.24*goal))


def outpaint(original,folder,body,k,detect,render,seed,report,limit=5,side=1792):
    """Keep the protected input fixed. Every rejected pass feeds the next pass."""
    import portrait_repair as repair
    source=original
    if rail(original):
        repair.solid(original).save(folder/"reference.png")
        w,h=original.size
        if not (folder/"subject.png").is_file():
            factor=min(1.0,1280/max(w,h))
            size=[max(256,round(n*factor/32)*32) for n in (w,h)]
            render(folder,[dict(source="reference.png",output="subject.png",size=size,prompt=SUBJECT,seed=seed)])
        with Image.open(folder/"subject.png") as mask:
            original=subject(original,mask)
        report["background_removed"]=True
        body=dict(body,wide_hem=False,tapering=False) if body else None
    edges=subject_edges(original)
    info=prior(original,k,body)
    report.update(edges=edges,body_scale=info,proportions=[],corrections=[],extended=False)
    if not info or "bottom" not in edges:
        report["extension_error"]="No reliable source skeleton or no bottom crop after matting"
        return source
    info["canvas_side"]=side
    if "top" in edges:
        # Estimate the missing arc from the chord at the crop, not frame height.
        chord=float(np.count_nonzero(np.asarray(original)[0,:,3]>127))
        info["crown_margin"]=float(np.clip(.64*chord+.17*info["head_px"],.045*original.height,.23*original.height))
    failure=""
    stalled=0
    reframed=False
    for attempt in range(limit):
        # First change the context around a faulty seam, not the anatomy.
        # Vary the white frame below a predicted ankle once, reusing the
        # seed to keep the hands and hair that already passed as similar
        # as possible. All original joint and silhouette gates still apply.
        reframe=("Contour mismatch" in failure and "Body proportions:" not in failure
                 and not reframed and not info["pose"]["known_ankles"])
        crop=info
        if reframe:
            reframed=True
            foot=info["pose"]["ankle_y"]+.22*info["head_px"]
            crop=dict(info,target_px=max(original.height+.12*info["head_px"],
                                         float(np.clip(foot,.92*info["target_px"],1.06*info["target_px"]))))
        box=repair.canvas(original,edges,folder,crop)
        with Image.open(folder/"padded.png") as pad:
            size=pad.size
        task=repair.extension_task(seed+attempt-int(reframe),box,edges)
        task["prompt"]=instruction(info,box,original.height,size,"" if reframe else failure)
        if info["pose"]["known_ankles"] or "top" in edges or attempt>=2:
            localize(original,box,size,edges,folder,info,attempt)
            task["reference"]="padded.png"
            task["prompt"]+=" Complete only the clipped contours of this single figure. No duplicate head, shoes or limbs."
        record=dict(seed=task["seed"],target_px=round(crop["target_px"],2),size=size,box=box,
                    reframed=reframe,
                    prompt=task["prompt"],file=f"proposal-{attempt+1}.png")
        report["corrections"].append(record)
        print("Skeletal outpaint",attempt+1,"/",limit,size,flush=True)
        render(folder,[task])
        shutil.copyfile(folder/"extended.png",folder/record["file"])
        start=len(report["proportions"])
        try:
            with Image.open(folder/"extended.png") as candidate:
                dressed,placement=repair.join_extension(original,candidate,box,edges,info,
                                                        report["proportions"],detect=detect)
            from portrait_echo import duplicate
            echo=duplicate(dressed,placement,info["head_px"])
            if echo:
                record["duplicate"]=echo
                raise ValueError("Repeated prop across extension seam")
        except ValueError as exc:
            problem=str(exc)
            record["rejected"]=problem
            if len(report["proportions"])>start:
                measurements=report["proportions"][-1]
                record["bad_seams"]=[item for item in measurements.get("seams",[]) if item["broken"]]
            print("Outpaint rejected",problem,flush=True)
            stalled=stalled+1 if problem==failure else 0
            failure=problem
            adjust(info,report["proportions"][start:],failure,attempt)
            if stalled>=2:
                # Supply the in-frame source as spatial context on a repeated
                # failure. The next generation must pass the same full checks.
                info["canvas_side"]=min(1984,info["canvas_side"]+160)
            continue
        record["accepted"]=True
        report.update(extension=placement,extended=True)
        return dressed
    report["extension_error"]=failure
    return source
