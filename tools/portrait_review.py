"""Review a native export. Retry separation at most once and retain both attempts."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

TOOLS=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(run):
    rig=run/"portrait-rig"
    if not (rig/"geometry-checks.json").exists():
        return dict(verified=False,issues=[])
    info=read(rig/"rig.json")
    geo=read(rig/"geometry-checks.json")
    width=max(1,info["face"][2]-info["face"][0])
    drift=max(geo["face_anchor_peak_px"].values(),default=0.)/width
    holes=None
    summary={}
    if (rig/"hair-checks.json").exists():
        summary=read(rig/"hair-checks.json")["summary"]
        holes=summary.get("new_scalp_hole_poses",summary.get("scalp_hole_poses",summary.get("head_hole_poses")))
    issues=[]
    if (rig/"motion-checks.json").exists():
        issues.extend(read(rig/"motion-checks.json")["issues"])
    # These are soft diagnostics. A valid first rig can still be preferable.
    shape=geo.get("face_shape") or {}
    if shape.get("jaw_rms_face_fraction",0)>.02:
        issues.append("jaw distortion")
    if max(shape.get("iris_stretch_peak",{}).values(),default=1.)>1.35:
        issues.append("iris stretch")
    profile=summary.get("profile_motion")
    if profile and (profile["forehead"]<=0. or profile["chin"]>=profile["forehead"]):
        issues.append("chin projection")
    # Check local contour travel separately from whole-mandible RMS.
    # These are changes in interocular units after cancelling head roll.
    # Flag a local change greater than half a standard 30-degree turn,
    # even when the displaced cheek covers too few pixels to affect RMS.
    if ((summary.get("cheek_bend_deg") or 0)>15. or
            (summary.get("cheek_sag_max") or 0)>.095 or
            (summary.get("cheek_recess_max") or 0)>.205 or
            (summary.get("socket_recess_max") or 0)>.16):
        issues.append("cheek distortion")
    if drift>.035:
        issues.append("face drift")
    if (summary.get("headwear_gap_max_px") or 0)>max(2.,.006*width):
        issues.append("headwear seam")
    if (summary.get("temple_peak_exposed") or 0)>max(2,summary.get("temple_samples",0)*.1):
        issues.append("temple exposure")
    if holes is not None and holes>=12:
        issues.append("repeated scalp gaps")
    # Opaque skin through the hair is distinct from a transparent hole. Keep
    # small exposures in the report, but reject a large or repeated breach.
    exposure=summary.get("scalp_skin_peak_fraction")
    if (exposure or 0)>=.01 or summary.get("scalp_skin_large_poses",0)>=3:
        issues.append("scalp skin exposure")
    coverage={}
    if (rig/"coverage-checks.json").is_file():
        stats=read(rig/"coverage-checks.json")
        coverage={k:v for k,v in stats.items() if k!="worst"}
        if (stats.get("status")=="measured" and stats.get("poses",0)>=6
                and stats.get("large_poses",0)*4>=stats["poses"]
                and (stats["at_rest"]>.002 or stats["max_fraction"]>.009)):
            issues.append("open neckline")
    inventory=run/"portrait.psd.json"
    plates=(read(inventory).get("plate_check") if inventory.is_file() else None)
    return dict(verified=True,issues=issues,drift_fraction=round(drift,5),hole_poses=holes,
                plate_repairs=plates or info.get("plate_check"),collar_coverage=coverage,
                hair_poses=summary.get("poses"), face_poses=shape.get("poses"),
                jaw_rms_fraction=shape.get("jaw_rms_face_fraction"),
                profile_motion=profile,
                iris_stretch_peak=shape.get("iris_stretch_peak"),
                cheek_bend_deg=summary.get("cheek_bend_deg"),
                cheek_bend_pose=summary.get("cheek_bend_pose"),
                cheek_sag_max=summary.get("cheek_sag_max"),
                cheek_recess_max=summary.get("cheek_recess_max"),
                socket_recess_max=summary.get("socket_recess_max"),
                scalp_skin_peak_fraction=exposure,scalp_skin_poses=summary.get("scalp_skin_poses"))


def review_message(issues, *, retried=False):
    if "chin projection" in issues:
        return "회전 검사에서 턱이 이마보다 앞으로 보일 수 있어요. 얼굴 보기에서 좌우로 돌려 확인해 주세요."
    if "cheek distortion" in issues or "jaw distortion" in issues:
        detail="고개를 좌우로 돌렸을 때 눈 밑이 꺾이거나 턱이 한쪽으로 쏠리는지 확인해 주세요."
        return "두 차례 검사 후에도 얼굴 위치가 불안정합니다. "+detail if retried else detail
    prefix="두 차례 검사 후에도 " if retried else ""
    return prefix+"얼굴 위치, 머리 틈새 또는 움직임에 확인할 부분이 있습니다."


def clear_rig_warnings(report):
    """A replacement rig has its own checks. Keep the original artwork warnings."""
    report.pop("rebuild_warning",None)
    repair=report.get("repair")
    if repair and repair.get("warnings"):
        chin=review_message(["chin projection"],retried=True)
        repair["warnings"]=[w for w in repair["warnings"]
                            if w!=chin and not w.startswith("두 차례 검사 후에도 얼굴 위치")]


def score(record):
    return (len(record["issues"]),record.get("hole_poses") or 0,
            record.get("scalp_skin_peak_fraction") or 0,record.get("drift_fraction",0))


def promote(run,retry):
    # The retry reuses the original verified pose package verbatim. Do not
    # swap that directory while a layer preview might still be reading it.
    from portrait_publish import install
    install(run,retry,run/"rejected",
            ("portrait","portrait.png","portrait.wisps.json","portrait.psd","portrait.psd.json",
             "portrait_depth.psd","portrait-rig","portrait-artwork","structure","shoulder-locks","paint-check"))


def build_checked(build,python,env,psd,run,report,seed,*,check_locks=None):
    repair=report.get("repair") or {}
    checks=repair["review"]=dict(attempts=[],selected=1)
    report["separation_review"]=checks
    if repair.get("shoulder_locks"):
        checks["shoulder_locks"]=repair["shoulder_locks"]
    registration=repair.get("registration") or {}
    accessories=registration.get("accessories") or {}
    if accessories.get("accepted"):
        repaired=accessories["accepted"]
        checks["accessories"]=dict(corrected=len(repaired),
                                   merged=sum(item["fragments"]>1 for item in repaired))
    detail=accessories.get("detail") or {}
    if detail.get("crops"):
        checks["pin_crops"]=dict(checked=detail["crops"],accepted=len(detail.get("accepted",[])))
    profile=repair.get("registered_profile")
    if profile:
        checks["head_profile"]=dict(conflict=profile["conflict"],
                                    model=profile["scores"]["model"],
                                    retried=any("retry" in p for p in repair.get("silhouette_checks",[])))
    if registration.get("cords"):
        checks["cords"]=len(registration["cords"])
    support=registration.get("supports") or []
    if support:
        checks["supports"]=dict(checked=len(support),
                                completed=sum("selected_seed" in entry for entry in support))
    fingers=registration.get("fingertips") or []
    if fingers:
        checks["fingertips"]=dict(checked=len(fingers),
                                  completed=sum("selected_seed" in item for item in fingers))
    if accessories.get("status")=="unavailable":
        repair.setdefault("warnings",[]).append("장식 영역을 추가로 확인할 수 없어 원래 분리 결과를 유지했습니다.")
    if "bottom" in repair.get("edges",[]):
        corrections=repair.get("corrections",[])
        checks["generations"]=len(corrections)
        checks["seam_retries"]=sum("Contour mismatch" in c.get("rejected","") for c in corrections[:-1])
        checks["extension_error"]=repair.get("extension_error")
        measurements=repair.get("proportions",[])
        if repair.get("extension") and measurements:
            checks["body"]=measurements[-1]
            if checks["body"].get("calf_estimate"):
                repair["warnings"].append("다리가 겹쳐 관절과 옷·다리 경계선으로 종아리 폭을 추정했습니다.")
            if checks["body"]["status"]=="height_only":
                joints=checks["body"].get("joints",{}).get("status")=="measured"
                repair["warnings"].append(("전신 높이와 다리 관절을 측정했습니다. " if joints else
                                           "전신 높이만 측정했습니다. ")+"종아리 폭은 확인하지 못했습니다.")
        else:
            checks["body"]=dict(status="original")
    error=None
    first=dict(report)
    try:
        build(python,env,psd,run,first)
        qa=metrics(run)
        checks["attempts"].append(qa)
        if not qa["issues"]:
            report.update(first)
            return
    except subprocess.CalledProcessError as exc:
        error=exc
        checks["attempts"].append(dict(failed=True,code=exc.returncode))
    print("Repair review: retrying local layer separation",flush=True)
    retry=run/"retry"
    try:
        original=next((run/("portrait"+ext) for ext in (".png",".jpg",".jpeg",".webp")
                       if (run/("portrait"+ext)).is_file()),run/"portrait.png")
        subprocess.run([python,"-B",TOOLS/"auto-avatar.py",original,
                        "--output",retry,"--layers-only","--no-repair","--seed",str(seed+1),
                        "--models",env.get("SEETHROUGH_MODELS","I:/models/see-through"),
                        "--resolution",str(report["resolution"])],env=env,check=True)
        if (run/"pose").is_dir():
            shutil.copytree(run/"pose",retry/"pose")
        candidate=dict(report)
        second=read(retry/"run.json")
        for key in ("seed","inference_seconds","layers","sha256"):
            candidate[key]=second[key]
        if check_locks:
            new_locks=check_locks(retry)
            second["psd_sha256"]=hashlib.sha256((retry/"portrait.psd").read_bytes()).hexdigest()
            second["shoulder_locks"]=new_locks
            (retry/"run.json").write_text(json.dumps(second,ensure_ascii=False,indent=2),encoding="utf8")
        if "psd_sha256" in second:
            candidate["psd_sha256"]=second["psd_sha256"]
        build(python,env,retry/"portrait.psd",retry,candidate)
        other=metrics(retry)
        checks["attempts"].append(other)
        if error or (other["verified"] and score(other)<score(qa)):
            promote(run,retry)
            if check_locks:
                checks["shoulder_locks"]=repair["shoulder_locks"]=new_locks
            checks["selected"]=2
            first=candidate
            qa=other
    except (subprocess.CalledProcessError,OSError,ValueError) as exc:
        checks["attempts"].append(dict(failed=True,reason=type(exc).__name__))
        print("Separation retry failed:",str(exc)[:260],flush=True)
        if error:
            checks["selected"]=None
            raise error from exc
    if qa["issues"]:
        message=review_message(qa["issues"],retried=True)
        if "repair" in report:
            repair.setdefault("warnings",[]).append(message)
        else:
            first["rebuild_warning"]=message
    report.update(first)
