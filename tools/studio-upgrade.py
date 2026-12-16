"""Rebuild a previous job's native model from its own registered, local PSD."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import time

from portrait_review import clear_rig_warnings, metrics, read, review_message
from portrait_outfit import prepare_plates

TOOLS = Path(__file__).resolve().parent


def checked_retry(previous,report):
    """Resume a verified second split stranded during an interrupted swap."""
    retry=previous/"retry"
    if not report.get("portrait_error") or not (retry/"portrait-rig/rig.json").is_file():
        return previous
    review=report.get("separation_review") or {}
    attempts=review.get("attempts") or []
    if not (len(attempts)>=2 and attempts[0].get("failed") and attempts[1].get("verified")):
        return previous
    if retry.resolve().parent!=previous.resolve():
        raise ValueError("Retry must belong to this job")
    info=read(retry/"run.json")
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if (info.get("sha256")!=report["sha256"] or
            digest(previous.parent/"portrait.png")!=report.get("input_sha256",report["sha256"]) or
            digest(previous/"portrait.png")!=report["sha256"] or
            digest(retry/"portrait.png")!=report["sha256"] or
            digest(retry/"portrait.psd")!=info.get("psd_sha256")):
        raise ValueError("The saved retry does not match the source and PSD")
    if report.get("pose_guide"):
        if (digest(previous/"pose/manifest.json")!=digest(retry/"pose/manifest.json") or
                digest(previous/"pose/dressed.png")!=report.get("dressed_sha256")):
            raise ValueError("The saved retry has different registration")
    qa=metrics(retry)
    if (not qa.get("verified") or qa["issues"] or not qa.get("hair_poses")
            or not qa.get("face_poses") or not (retry/"portrait-rig/motion-checks.json").is_file()):
        raise ValueError("The saved retry did not pass the final checks")
    report.update(seed=info["seed"],layers=info["layers"],recovered_retry=True)
    print("Resuming verified retry without redoing layer separation",flush=True)
    return retry


def prepare(previous, run):
    # Only bring forward artwork and its registration. Do not repackage a
    # previous model, acceptance report, editor draft or runtime presets.
    report = read(previous/"run.json")
    artwork = checked_retry(previous,report)
    psd = artwork/"portrait.psd"
    detail = artwork/"portrait-rig/rig.json"
    if detail.is_file():
        if hashlib.sha256(psd.read_bytes()).hexdigest() != read(detail)["source_sha256"]:
            raise ValueError("The saved PSD does not match the previous export")
    else:
        # A failed first export has no rig manifest. Verify both the input
        # and the registered plate before resuming from the split checkpoint.
        job=read(previous.parent/"job.json")
        registered=previous/"portrait.png"
        original=previous.parent/"portrait.png"
        if (job["state"] not in ("error","cancelled") or
            hashlib.sha256(registered.read_bytes()).hexdigest()!=report["sha256"] or
            hashlib.sha256(original.read_bytes()).hexdigest()!=report.get("input_sha256",report["sha256"])):
            raise ValueError("The saved separation does not match this job")
        if report.get("psd_sha256") and hashlib.sha256(psd.read_bytes()).hexdigest()!=report["psd_sha256"]:
            raise ValueError("The saved PSD has changed since separation")
        print("Resuming saved separation without inference",flush=True)
    if report.get("pose_guide") and not (previous/"pose/manifest.json").is_file():
        raise ValueError("Missing original pose guide")
    run.mkdir(parents=True)
    for name in ("portrait.psd","portrait.psd.json","portrait_depth.psd","portrait.png","portrait.wisps.json"):
        if (artwork/name).is_file():
            shutil.copyfile(artwork/name,run/name)
    for name in ("portrait","pose","repair","fitting"):
        origin=artwork if name=="portrait" else previous
        if (origin/name).is_dir():
            shutil.copytree(origin/name,run/name)
    fields = ("source","sha256","resolution","seed","layers","gpu","layer_model","depth_model",
              "repair","input_sha256","pose_guide","dressed_sha256","hidden_rgb_cleaned","recovered_retry")
    return {k:report[k] for k in fields if k in report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="0",HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1",PYTHONUTF8="1")
    start = time.monotonic()
    run = args.output.resolve()
    previous = args.previous.resolve()
    report = prepare(previous,run)
    prepare_plates(run)
    report["layers"] = list(read(run/"portrait.psd.json")["parts"])
    report["psd_sha256"]=hashlib.sha256((run/"portrait.psd").read_bytes()).hexdigest()
    report["reused_layers_from"] = previous.parent.name
    (run/"run.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    module = runpy.run_path(str(TOOLS/"auto-avatar.py"))
    module["build_portrait"](sys.executable,dict(os.environ),run/"portrait.psd",run,report)
    module["refine_portrait"](sys.executable,dict(os.environ),run,report)
    qa = metrics(run)
    report["rebuild_checks"] = qa
    if qa["verified"] and report.get("repair"):
        repair=report["repair"]
        clear_rig_warnings(report)
        repair.setdefault("review",{})["rebuild"]=qa
    if qa["issues"]:
        report["rebuild_warning"] = review_message(qa["issues"])
    report["total_seconds"] = round(time.monotonic()-start,2)
    (run/"run.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
