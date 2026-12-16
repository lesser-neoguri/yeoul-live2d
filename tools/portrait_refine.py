"""Selective local texture edits with a verified, recoverable baseline."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image

import portrait_h3_edit as h3
import portrait_part_redraw as parts
import portrait_repair
from portrait_feedback import LocalEditor
from portrait_review import metrics, read
import regenerate_hair as hair

# A second pass should correct the failed area, not reroll the whole drawing.
RETRY = (" Make only very small local corrections to existing strokes. Preserve "
         "exact canvas placement, edge pixels, blank space and original colours.")
ERRORS = (OSError, ValueError, RuntimeError, subprocess.SubprocessError, cv2.error)


def write(path,data):
    draft=path.with_suffix(".tmp")
    draft.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    os.replace(draft,path)


def _hair(folder,approved,name,desc,task,engine):
    restored,stats=hair.recover_file(folder,name,task["output"],desc)
    with Image.open(folder/(name+"-plate.png")) as ref:
        # A solid blob can have high IoU. Check loss of the original interior
        # linework away from both mattes independently of silhouette overlap.
        original=np.asarray(ref)
        candidate=np.asarray(restored)
        core=cv2.erode(((original[:,:,3]>210)&(candidate[:,:,3]>210)).astype("uint8"),
                       np.ones((7,7),np.uint8))>0
        if core.sum()<64:
            raise ValueError("Insufficient common opaque hair")
        def strength(layer):
            gray=cv2.cvtColor(layer,cv2.COLOR_RGBA2GRAY)
            gray=cv2.GaussianBlur(gray,(3,3),.75)
            return cv2.magnitude(*(cv2.Sobel(gray,cv2.CV_32F,i,1-i,scale=.125) for i in (0,1)))
        a,b=strength(original),strength(candidate)
        detail=float(np.percentile(b[core],95)/max(1.,np.percentile(a[core],95)))
        if np.percentile(a[core],95)>4. and not .47<=detail<=2.6:
            raise ValueError(f"Hair detail changed ({detail:.2f})")
        if stats["iou"]<.88:
            raise ValueError("Hair contour moved")
        restored.save(approved/(name+".png"))
        return dict(desc,engine=engine,seed=task["seed"],line_ratio=round(detail,4),**stats)


def generate(run,work,trace):
    """Hair shares roots and underlaps. Other materials have isolated, locked alpha."""
    art=run/"portrait-artwork"
    rig=run/"portrait-rig"/"rig.json"
    inputs=work/"input"
    approved=work/"approved"
    approved.mkdir()
    seed=(2033414+int(trace["seed"]))%(2**31)
    qwen=portrait_repair.available()
    use_h3=h3.available()
    groups=["FrontHair","BackHair"] if qwen else ["FrontHair"]
    if not (qwen or use_h3):
        trace["warnings"].append("로컬 H3와 Qwen 모델을 찾지 못해 파츠 재생성을 건너뛰었습니다.")
        return None
    baseline=hair.plates(art,rig,inputs,groups)
    picked={"source_sha256":baseline["source_sha256"],"groups":{},"parts":{}}
    pending=dict(baseline["groups"])
    rejected={}
    def accept_hair(folder,name,task,engine):
        try:
            desc=_hair(folder,approved,name,pending[name],task,engine)
        except ERRORS as exc:
            rejected[name]=str(exc)
        else:
            picked["groups"][name]=desc
            del pending[name]
            rejected.pop(name,None)

    if use_h3 and "FrontHair" in pending:
        print("Redraw pass 1: H3 FrontHair",flush=True)
        task=dict(source="FrontHair.png",output="FrontHair-h3.png",prompt=hair.FRONT,seed=seed)
        try:
            h3.edit(inputs,[task],0)
            accept_hair(inputs,"FrontHair",task,"H3")
        except ERRORS as exc:
            rejected["FrontHair"]=str(exc)
        trace["h3"]=dict(accepted="FrontHair" not in pending,reason=rejected.get("FrontHair"))
        write(work/"report.json",trace)

    # Release H3 before loading Qwen. Keep Qwen warm across selective retries.
    retry_parts=None
    if not qwen:
        trace["warnings"].append("Qwen 모델이 없어 앞머리만 검사했습니다.")
    with (LocalEditor(0) if qwen else nullcontext()) as editor:
        for attempt in (1,2):
            if not pending and (retry_parts==[] or not qwen):
                break
            folder=work/("pass-"+str(attempt))
            folder.mkdir()
            key=seed+(attempt-1)*1009
            tasks=parts.prepare(art,rig,folder,key,retry_parts) if qwen else []
            if qwen and attempt==1:
                trace["excluded"]=read(folder/parts.LAYOUT)["excluded"]
            hair_jobs={}
            for name,desc in pending.items():
                files=[".png","-plate.png"]
                if desc.get("guided_edge"):
                    files.extend(("-guide.png","-covered.png"))
                for ext in files:
                    shutil.copyfile(inputs/(name+ext),folder/(name+ext))
                prompt,offset=(hair.BACK,1) if name=="BackHair" else (hair.FRONT,7)
                hair_jobs[name]=dict(source=name+".png",output=name+"-edit.png",
                                     prompt=prompt,seed=key+offset)
                if desc.get("guided_edge"):
                    hair_jobs[name]["mask"]=name+"-guide.png"
            tasks=list(hair_jobs.values())+tasks
            if not tasks:
                break
            if attempt==2:
                for task in tasks:
                    task["prompt"]+=RETRY
            engine="Qwen-Image-2.1-Turbo" if qwen else "H3"
            print(f"Redraw pass {attempt}: {engine}, {len(tasks)} plates",flush=True)
            write(folder/"requests.json",tasks)
            try:
                if qwen:
                    editor(folder,tasks)
                else:
                    h3.edit(folder,tasks,0)
            except ERRORS as exc:
                # Parts saved before an editor failure still go through their gates.
                trace["warnings"].append("일부 재생성이 중단되어 완료된 파츠만 검사했습니다.")
                trace["worker_error"]=str(exc)[:360]
            for name,task in hair_jobs.items():
                accept_hair(folder,name,task,engine)
            if qwen:
                passed,failed=parts.accept(art,rig,folder,approved)
                picked["parts"].update(passed)
                for name in passed:
                    rejected.pop(name,None)
                rejected.update(failed)
                retry_parts=list(failed)
            trace["passes"].append(dict(attempt=attempt,groups=list(picked["groups"]),
                                        parts=list(picked["parts"]),rejected=rejected.copy()))
            write(work/"report.json",trace)
            print(f"Redraw QA: {len(picked['groups'])} hair groups, "
                  f"{len(picked['parts'])} parts, {len(rejected)} rejected",flush=True)
            if trace.get("worker_error"):
                break
    trace["rejected"]=rejected
    write(approved/"redraw.json",picked)
    return picked


def promote(run,stage,previous):
    from portrait_publish import install
    names=[n for n in ("portrait-artwork","portrait-rig","structure") if (stage/n).is_dir()]
    install(run,stage,previous,names)


def validate(run,stage,before):
    qa=metrics(stage)
    if not qa["verified"] or qa["issues"]:
        raise ValueError("Runtime checks failed: "+str(qa["issues"]))
    if before.get("profile_motion") and not qa.get("profile_motion"):
        raise ValueError("Missing forehead and chin motion check after redraw")
    for name in ("motion-checks.json","hair-checks.json","expressions.json"):
        if (run/"portrait-rig"/name).is_file() and not (stage/"portrait-rig"/name).is_file():
            raise ValueError("Missing candidate check "+name)
    if before.get("hole_poses") is not None and (qa.get("hole_poses") or 0)>before["hole_poses"]:
        raise ValueError("New openings between locks")
    # The face behind the crown is opaque. A bald spot leaves no alpha
    # hole and can be well below the absolute limit for rejecting a model.
    # Compare with this same portrait before repainting the individual parts.
    for field in ("scalp_skin_poses","scalp_skin_peak_fraction"):
        baseline=before.get(field)
        if baseline is not None:
            candidate=qa.get(field)
            if candidate is None:
                raise ValueError("Missing scalp coverage check")
            if candidate>baseline:
                raise ValueError("New scalp skin exposure after redraw")
    return qa


def refine(run,report,rebuild):
    work=run/"redraw"
    work.mkdir()
    trace=dict(seed=report.get("seed",42),passes=[],validations=[],warnings=[],
               rejected={},baseline=metrics(run))
    summary=dict(status="fallback",groups=[],parts=0,attempts=0,rejected=0,warnings=trace["warnings"])
    if not trace["baseline"]["verified"]:
        summary["status"]="skipped"
        trace["warnings"].append("기본 모델의 동작 검사가 없어 파츠 재생성을 건너뛰었습니다.")
    else:
        try:
            picked=generate(run,work,trace)
        except ERRORS as exc:
            trace["failure"]=str(exc)[:360]
            print("Redraw QA:",trace["failure"],flush=True)
        else:
            # A failed fringe must not cost the approved rear underpainting.
            # Rebuild with independent hair groups before discarding both.
            if picked is None:
                summary["status"]="skipped"
            choices=[picked] if picked else []
            if picked and len(picked["groups"])>1:
                for name in ("BackHair","FrontHair"):
                    if name in picked["groups"]:
                        choices.append(dict(picked,groups={name:picked["groups"][name]}))
            if picked and picked["groups"] and picked["parts"]:
                choices.append(dict(picked,groups={}))
            for i,selection in enumerate(choices):
                if not (selection["groups"] or selection["parts"]):
                    break
                stage=work/("candidate-"+str(i+1))
                stage.mkdir()
                plates=work/"approved"
                if i:
                    plates=stage/"approved"
                    plates.mkdir()
                    for name in (*selection["groups"],*selection["parts"]):
                        shutil.copyfile(work/"approved"/(name+".png"),plates/(name+".png"))
                    write(plates/"redraw.json",selection)
                info={}
                check=dict(groups=list(selection["groups"]),parts=len(selection["parts"]))
                trace["validations"].append(check)
                print("Redraw validation: Rebuilding rig",i+1,flush=True)
                try:
                    rebuild(stage,plates,info)
                    check["qa"]=validate(run,stage,trace["baseline"])
                    detail=info["head_detail"]
                    material=detail.get("part_redraw",{})
                    edits=material.get("applied",{})
                    groups=detail.get("redraw",{})
                    if not edits and not groups:
                        raise ValueError("No registered edits survived")
                except ERRORS as exc:
                    check["error"]=str(exc)[:360]
                    write(work/"report.json",trace)
                    print("Redraw validation:",check["error"],flush=True)
                    continue
                promote(run,stage,work/"baseline")
                report.update(info)
                trace["rejected"].update(material.get("rejected",{}))
                for key in picked["groups"].keys()-groups.keys():
                    trace["rejected"][key]="Rejected at runtime validation"
                trace["selected"]=i+1
                summary.update(status="applied",groups=list(groups),parts=len(edits))
                break
        if summary["status"]=="fallback":
            trace["warnings"].append("재생성 결과가 검사를 통과하지 못해 기본 리깅을 유지했습니다.")
    summary.update(attempts=max(len(trace["passes"]),int("h3" in trace)),rejected=len(trace["rejected"]))
    report["redraw"]=summary
    trace["result"]=summary
    write(work/"report.json",trace)
    print("Redraw QA:",summary,flush=True)
