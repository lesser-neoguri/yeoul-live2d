"""Local body-first fitting. The original artwork and the fitted base are immutable."""
from pathlib import Path
import argparse
import hashlib
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps
from scipy.interpolate import PchipInterpolator

from portrait_design import Design
from portrait_outfit_regions import edit_area, regions
from portrait_feedback import LocalEditor, detector
from portrait_repair import PREPARE, solid


SIZE=(1280,1792)
ROWS=("eyes","shoulders","elbows","wrists","hips","knees","ankles")
INDICES=(1,5,7,9,11,13,15)


def _save(path,info):
    path.write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf-8")


def _outline(image):
    cut,_=PREPARE(image,"auto")
    a=np.array(cut.getchannel("A"))
    # Ignore annotations or stray brush marks when measuring the sole and hair.
    n,cc,stats,_=cv2.connectedComponentsWithStats((a>128).astype(np.uint8))
    if n<2:
        raise ValueError("Missing subject")
    big=1+int(stats[1:,4].argmax())
    region=cc==big
    x,y,w,h=map(int,stats[big,:4])
    return cut,region,(x,y,w,h)


def measure(image,detect):
    cut,fg,box=_outline(image)
    k=np.asarray(detect(cut),dtype=np.float64)
    if (k.ndim!=2 or k.shape[0]<17 or k.shape[1]<3 or
            not np.isfinite(k[:17,:3]).all()):
        raise ValueError("show a single complete figure with readable landmarks")
    l,t,w,h=box
    pose=k[np.array(INDICES)[:,None]+np.arange(2)]
    centers=pose[:,:,:2].mean(1)
    spread=np.abs(pose[:,0,0]-pose[:,1,0])
    confidence=np.min(pose[:,:,2],1)
    eye,shoulder,elbow,wrist,hip,knee,ankle=(centers[:,1]-t)/h
    problems=[]
    if min(l,t,image.width-l-w,image.height-t-h)<.004*h:
        problems.append("leave a clear border around both shoes and all hair")
    if confidence[[0,1,4,5,6]].min()<.22 or confidence[[2,3]].min()<.16:
        problems.append("keep all joints and both feet clearly readable")
    if not (.02<eye<.20 and eye+.062<shoulder<.32 and shoulder+.14<hip<.60 and
            hip+.11<knee<.82 and knee+.12<ankle<.99 and .30<ankle-hip<.585):
        problems.append("draw natural full length legs in a straight standing pose")
    if not .092<spread[1]/h<.295 or not .043<spread[4]/h<.21:
        problems.append("both shoulders and hips should face forward")
    if max(np.abs(centers[[0,1,4],0]-centers[4,0]))>.085*h or abs(pose[1,0,1]-pose[1,1,1])>.05*h:
        problems.append("keep the head, chest and pelvis vertically aligned")
    # Median waist run that contains the torso axis. Reject joined arms or hair.
    waist=[]
    mid=round(.42*centers[1,0]+.58*centers[4,0])
    for f in np.linspace(.48,.68,15):
        y=round(centers[1,1]*(1-f)+centers[4,1]*f)
        if not 0<=y<len(fg):
            continue
        runs=np.flatnonzero(np.diff(np.r_[0,fg[y],0])).reshape(-1,2)
        waist.extend(b-a for a,b in runs if a<=mid<b and .064*h<b-a<.184*h)
    chin=k[31] if len(k)>31 else [0,0,0]
    fraction=(chin[1]-centers[0,1])/max(1.,centers[1,1]-centers[0,1])
    jaw=chin[1] if np.isfinite(chin[:3]).all() and chin[2]>.36 and .32<fraction<.79 else .49*centers[0,1]+.51*centers[1,1]
    report=dict(box=list(box),centers=centers.round(2).tolist(),chin=round(float(jaw),2),
                y=((centers[:,1]-t)/h).round(4).tolist(),span=(spread/h).round(4).tolist(),
                waist=round(float(np.median(waist)/h),4) if waist else None,
                confidence=confidence.round(3).tolist(),issues=problems)
    return cut,k,report


def reshape(cut,measurement,design,size=SIZE):
    """Inverse monotonic body warp, rigid head and softened joint transitions.

    Absolute cm are design metadata. Calibrate the visible height through
    head-to-body ratio and leg length, not by scaling the entire picture.
    """
    if measurement["issues"]:
        raise ValueError("Unreliable base pose")
    w,h=size
    _,top,_,height=measurement["box"]
    centers=np.array(measurement["centers"])
    raw=np.array(measurement["y"])
    shoulder,hip,knee,ankle=raw[[1,4,5,6]]
    # A level eye line and an unchanged neck-to-chin ratio are more important
    # than a fixed percentage of the canvas for the crown.
    stature=(design.height-165.)/45.
    shoulder2=np.clip(shoulder*6.65/design.heads,.181-.015*stature,.222-.023*stature)
    hip2=.465-.03*stature
    ankle2=np.clip(ankle,.903,.959)
    knee2=hip2+(ankle2-hip2)*np.clip((knee-hip)/(ankle-hip),.472,.534)
    source=np.array([0.,shoulder,hip,knee,ankle,1.])
    desired=np.array([0.,shoulder2,hip2,knee2,ankle2,1.])
    goal=.916*h
    start=.042*h
    y=(np.arange(h)-start)/goal
    # Anchor the head as a similarity transform. The interpolation begins
    # just above the shoulders and ends below the ankles.
    collar=shoulder2*.82
    f=PchipInterpolator(np.r_[0.,collar,desired[1:]],np.r_[0.,.82*shoulder,source[1:]])
    rows=f(np.clip(y,0.,1.))
    rows=np.where(y<=collar,y*shoulder/shoulder2,rows)
    rows=np.where(y>1,1.+(y-1)*(1.-ankle)/(1.-ankle2),rows)
    shoulders,pelvis,waist=design.widths
    top_gain=shoulder2/shoulder
    shoulder_gain=np.clip(shoulders/measurement["span"][1],.78,1.30)
    hip_gain=np.clip(pelvis/measurement["span"][4],.78,1.30)
    waist_gain=.5*(shoulder_gain+hip_gain)
    if measurement.get("waist"):
        fitted=np.clip(waist/measurement["waist"],.8,1.32)
        waist_gain=np.clip(fitted,waist_gain*.88,waist_gain*1.15)
    calf=.78+hip_gain*.22
    waist_y=.42*shoulder+.58*hip
    nodes=[0,shoulder*.77,shoulder*1.035,waist_y,hip,knee,ankle,1.]
    if not np.all(np.diff(nodes)>0):
        raise ValueError("Inconsistent fit nodes")
    gains=[top_gain,top_gain,shoulder_gain,waist_gain,hip_gain,
           .47+.53*hip_gain,calf,calf]
    sx=PchipInterpolator(nodes,gains)(np.clip(rows,0.,1.))
    # Carry arm and hanging hair pixels with the nearest side of the torso.
    # Limit the lateral stretch outside that side, especially at the hands.
    base_cx=np.median(centers[[0,1,4],0])
    x=(np.arange(w)[None,:]-.5*w)/goal
    inside=np.clip(x,-.112*sx[:,None],.112*sx[:,None])
    outer=np.maximum(.84,np.minimum(1.15,.55+.45*sx))
    outer[rows<=shoulder*.77]=sx[rows<=shoulder*.77]
    # Fit the entire head without changing its local aspect.
    blend=np.clip((shoulder-rows)/(.23*shoulder),0.,1.)
    outer=outer+(sx-outer)*blend
    xx=base_cx+height*(inside/sx[:,None]+(x-inside)/outer[:,None])
    yy=np.broadcast_to((top+height*rows)[:,None],xx.shape)
    result=cv2.remap(np.asarray(solid(cut)),xx.astype(np.float32),yy.astype(np.float32),
                     cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    return Image.fromarray(result),dict(height_cm=design.height,pixels_per_cm=round(goal/design.height,4),
                   shoulder_target=round(float(shoulder2),4),hip_target=round(float(hip2),4),
                   ratio=list(np.round(gains,4)),width_targets=design.widths)


def cloth_mask(base,pose,*,latent=False):
    """Leave identity and upper background locked while allowing a new hem."""
    h,w=base.height,base.width
    y,x=np.ogrid[:h,:w]
    eye,shoulder,_,_,hip,knee,ankle=np.asarray(pose["centers"])
    length=pose["box"][3]
    # The latent cells are wider than a shirt seam. Open the latent region
    # above the collar, then composite below the measured chin. Reusing the
    # same wide feather twice leaves a strip of the dark training garment.
    neck=pose["chin"]+length*(-.016 if latent else .002)
    # Draw the collar below the chin. A small apron beyond each shoulder
    # allows new sleeves, and a wider region lets a skirt or coat flare.
    cy=(y-neck)/length
    cx=hip[0]+np.clip((hip[1]-y)/(hip[1]-shoulder[1]),0,1)*(shoulder[0]-hip[0])
    width=np.interp(cy,[0,.08,.26,.54,.70,.92],[.165,.229,.243,.326,.324,.214])
    edge=(width-np.abs(x-cx)/length)/.04
    fade=np.minimum(np.clip(cy/(.015 if latent else .007),0,1),np.clip(edge,0,1))
    return Image.fromarray(np.rint(255.*fade*fade*(3.-2.*fade)).astype(np.uint8))


def joint_offsets(reference,dressed,height):
    """Keep detector left/right labels. Averaging the two wrists can conceal swapped limbs."""
    ids=np.array(INDICES)[:,None]+np.arange(2)
    pairs=[]
    for landmarks in (reference,dressed):
        a=np.asarray(landmarks,dtype=np.float64)
        if a.ndim!=2 or a.shape[0]<17 or a.shape[1]<3 or not np.isfinite(a[:17,:3]).all():
            raise ValueError("unreliable joint registration")
        pairs.append(a[ids,:2])
    return np.linalg.norm(pairs[0]-pairs[1],axis=2)/height


def compare(base,outfit,offsets=None):
    problems=list(outfit["issues"])
    h=base["box"][3]
    if abs(outfit["box"][3]-h)>.042*h:
        problems.append("preserve the height from hair to shoes")
    pa,pb=(np.array(q["centers"]) for q in (base,outfit))
    error=np.linalg.norm(pa-pb,axis=1)/h
    if offsets is not None:
        # Report the worse side per joint row in the Studio fit summary.
        # Retain the previous central test as a fallback for archived fits.
        error=np.maximum(error,offsets.max(axis=1))
    for i,tol in enumerate((.013,.035,.048,.043,.048,.057,.037)):
        if error[i]>tol:
            problems.append("keep the same "+ROWS[i]+" position")
    for i,limit in ((1,.045),(4,.05)):
        if abs(base["span"][i]-outfit["span"][i])>limit:
            problems.append("keep the same "+ROWS[i]+" width")
    return problems,{name:round(float(val),5) for name,val in zip(ROWS,error)}

def _step(seed,n):
    return (seed+7919*n)%(2**63)


def _fingerprint(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def reuse_body(input_path,record,design):
    data=json.loads(Path(record).read_text(encoding="utf8"))
    shape=data.get("design") or {}
    if (not data.get("accepted") or data["body"]["sha256"]!=_fingerprint(input_path) or
            design.height!=shape.get("height") or design.build!=shape.get("build") or
            data["body"]["pose"]["issues"]):
        raise ValueError("This body does not match the accepted fit")
    return data["body"]


def review_costume(render,folder,dressed,brief,index,items,areas):
    """Ask the existing editor process for a visual check, without a second model load."""
    if not isinstance(render,LocalEditor) or os.getenv("YEOUL_OUTFIT_REVIEW","1")=="0":
        return dict(items=[],votes={},status="disabled")
    art=f"dressed-{index}.png"
    report=f"review-{index}.json"
    dressed.save(folder/art)
    render(folder,[dict(source=art,output=report,garment_review=dict(brief=brief,items=items,regions=areas))])
    data=json.loads((folder/report).read_text(encoding="utf8"))
    data["regions"]=areas
    data["status"]="checked" if data["votes"] else "unavailable"
    return data


def costume_rank(votes,drift,checks=()):
    # A clear omission is worse than an ambiguous result. Break ties on
    # skeleton alignment. A missing review cannot beat a completed one.
    return (int(not votes),sum(3 if v==0 else 1 if v<0 else 0 for v in votes.values()),
            sum(c["vote"]==0 for c in checks),max(drift.values(),default=0.))


def fit(input_path,folder,design,seed,*,generated=False,attempts=3,detect=None,editor=LocalEditor,
        fitted_record=None):
    """Fit a plain clothing base and check the finished garment on the same skeleton."""
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"design.json").exists() or (folder/"outfit.png").exists():
        raise ValueError("Choose a new output directory for a fitted costume")
    report=dict(design=design.report(),input_sha256=_fingerprint(input_path),seed=seed,
                generated_base=generated,engine="Qwen-Image-2.1-Turbo",gpu=0,base_attempts=[],
                outfit_attempts=[],accepted=False)
    meta=folder/"design.json"
    _save(meta,report)
    with Image.open(input_path) as image:
        src=solid(ImageOps.exif_transpose(image).convert("RGBA"))
    src.save(folder/"reference.png")
    prior=reuse_body(input_path,fitted_record,design) if fitted_record else None
    detect=detect or detector()
    with editor(0) as render:
        reasons=[]
        for i in range(attempts):
            print("Fitting measured base",i+1,flush=True)
            if i==0 and prior:
                # An outfit change must not feed a previously warped body
                # back through segmentation/resampling, even after N edits.
                base=src
                pose=prior["pose"]
                transform=prior["transform"]
                k=np.asarray(prior["landmarks"])
                report["base_attempts"].append(dict(reused=True,measured=pose,issues=[]))
                break
            if i==0 and generated:
                candidate=src
            else:
                name=f"body-{i+1}.png"
                brief="as seen in the reference"
                instruction=design.base_prompt(brief,reference=True)
                if reasons:
                    instruction+=" Correct the following: "+", ".join(reasons)+"."
                render(folder,[dict(source="reference.png",output=name,seed=_step(seed,1+i),
                                    prompt=instruction,size=SIZE)])
                candidate=Image.open(folder/name).convert("RGB")
            try:
                cut,_,measurement=measure(candidate,detect)
                trial=dict(input=measurement)
                reasons=measurement["issues"].copy()
                if not reasons:
                    base,transform=reshape(cut,measurement,design)
                    body,k,pose=measure(base,detect)
                    trial.update(transform=transform,measured=pose)
                    reasons=pose["issues"].copy()
                    sh,hip,_=design.widths
                    if abs(pose["span"][1]-sh)>.035 or abs(pose["span"][4]-hip)>.031:
                        reasons.append("match the requested shoulder and pelvis width")
                    if abs(pose["y"][4]-transform["hip_target"])>.032:
                        reasons.append("match the requested torso length")
            except ValueError as error:
                reasons=[str(error)]
                trial={}
            trial["issues"]=reasons
            report["base_attempts"].append(trial)
            _save(meta,report)
            if not reasons:
                break
            print("Refitting base:",reasons,flush=True)
        else:
            raise ValueError("No stable full-body pose for the requested design: "+", ".join(reasons))
        if prior:
            from shutil import copyfile
            copyfile(input_path,folder/"body-base.png")
            with Image.open(input_path) as previous:
                body=previous.convert("RGBA")
        else:
            body.save(folder/"body-base.png")
        base.save(folder/"fitted.png")
        mask=cloth_mask(base,pose)
        mask.save(folder/"dress-mask.png")
        latent=cloth_mask(base,pose,latent=True)
        latent.save(folder/"latent-mask.png")
        report["body"]=dict(transform=transform,pose=pose,landmarks=k[:17].round(3).tolist(),
                            sha256=_fingerprint(folder/"body-base.png"))
        _save(meta,report)
        best=None
        checklist=[]
        for i in range(attempts):
            print("Fitting local outfit",i+1,flush=True)
            target=f"candidate-{i+1}.png"
            focus=None
            inpaint="latent-mask.png"
            if best is not None:
                # Only refine a costume whose pose and collar already passed.
                source=f"dressed-{best[1]}.png"
                check=report["outfit_attempts"][best[1]-1]["review"]
                prompt=design.refine_prompt(best[-1],check.get("suggestion"))
                focus=edit_area(base.size,best[4],check,best[-1])
                if focus is not None:
                    inpaint=f"local-mask-{i+1}.png"
                    wide=focus.filter(ImageFilter.MaxFilter(17))
                    ImageChops.multiply(wide,latent).save(folder/inpaint)
            else:
                source="fitted.png"
                prompt=design.dress_prompt(reasons)
            command=dict(source=source,mask=inpaint,output=target,
                         prompt=prompt,seed=_step(seed,10+i),size=base.size)
            render(folder,[command])
            current=Image.open(folder/target).convert("RGB")
            if current.size!=base.size:
                raise ValueError("Costume editor changed the canvas size")
            # Lock the entire face exactly, including pixels outside the VAE's
            # known region which can drift even when a latent mask is supplied.
            blend=mask if focus is None else ImageChops.multiply(focus,mask)
            dressed=Image.composite(current,base if focus is None else best[2],blend)
            try:
                cut,j,test=measure(dressed,detect)
                offsets=joint_offsets(k,j,pose["box"][3])
                reasons,distances=compare(pose,test,offsets)
                trial=dict(measured=test,displacement=distances,localized=focus is not None,
                           joint_offsets=dict(zip(ROWS,offsets.round(5).tolist())))
                error=np.max(np.abs(np.asarray(dressed,dtype=np.int16)-np.asarray(base)),axis=2)
                area=(np.asarray(body.getchannel("A"))>160)&(np.asarray(mask)>222)
                changed=float((error[area]>25).mean()) if area.any() else 0.
                if changed<.18:
                    reasons.append("visibly replace the plain training clothes")
                trial.update(changed=round(changed,4))
                # Confirm no compositing strip crosses the original collar.
                y,x=np.ogrid[:base.height,:base.width]
                neck=pose["centers"][1][0]
                extent=pose["box"][3]
                collar=(abs(x-neck)<.037*extent)&(y>pose["chin"]+.012*extent)&(y<pose["centers"][1][1])
                if focus is not None:
                    collar &= np.asarray(focus)>230
                raw=np.asarray(current,dtype=np.int16)
                blend_error=np.max(abs(np.asarray(dressed)-raw),axis=2)
                trial["collar_blend_pixels"]=int(np.sum(collar & (blend_error>4)))
                if trial["collar_blend_pixels"]>max(3,.002*collar.sum()):
                    reasons.append("replace all training clothing starting directly below the chin")
            except ValueError as error:
                reasons=[str(error)]
                trial={}
            trial["issues"]=reasons
            if not reasons:
                review=review_costume(render,folder,dressed,design.outfit,i+1,checklist,regions(cut,test))
                checklist=checklist or review["items"]
                trial["review"]=review
                missing=[key for key,value in review["votes"].items() if value==0]
                rank=costume_rank(review["votes"],distances,review.get("locations",[]))
                if best is None or rank<best[0]:
                    best=(rank,i+1,dressed,j,test,missing)
            report["outfit_attempts"].append(trial)
            _save(meta,report)
            if best is not None and (not best[-1] or i+1==attempts):
                break
            if i+1<attempts:
                print("Refitting garment:",reasons or best[-1],flush=True)
        if best is None:
            raise ValueError("Garment and body landmarks do not agree: "+", ".join(reasons))
        _,chosen,dressed,j,test,missing=best
        votes=report["outfit_attempts"][chosen-1]["review"]["votes"]
        report.update(chosen_attempt=chosen,review_items=missing,
                      uncertain_items=[key for key,value in votes.items() if value<0])
    dressed.save(folder/"outfit.png")
    report.update(accepted=True,outfit_sha256=_fingerprint(folder/"outfit.png"),
                  landmarks=j[:17].round(3).tolist(),pose=test)
    _save(meta,report)
    print("Accepted fitted outfit",folder/"outfit.png",flush=True)
    return report


def stage(folder,run):
    """Keep only accepted materials, so PSD rebuilds fit exactly the same body."""
    import shutil
    meta=json.loads((folder/"design.json").read_text(encoding="utf-8"))
    if (not meta.get("accepted") or meta["body"]["sha256"]!=_fingerprint(folder/"body-base.png")
            or meta["outfit_sha256"]!=_fingerprint(folder/"outfit.png")):
        raise ValueError("Mismatched or unapproved costume materials")
    Design(**meta["design"])
    target=run/"fitting"
    target.mkdir()
    for name in ("body-base.png","outfit.png","design.json"):
        shutil.copyfile(folder/name,target/name)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--body-spec",type=Path,required=True)
    cli.add_argument("--seed",type=int,required=True)
    cli.add_argument("--generated-base",action="store_true")
    cli.add_argument("--fitted-record",type=Path)
    cli.add_argument("--gpu",type=int,choices=[0],default=0)
    args=cli.parse_args()
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="0",
                      HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
    fit(args.input,args.output,Design.read(args.body_spec),args.seed,generated=args.generated_base,
        fitted_record=args.fitted_record)


if __name__=="__main__":
    main()
