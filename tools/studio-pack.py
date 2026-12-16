"""Package only verified runtime assets, keeping editable and executable files distinct."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

job = Path(sys.argv[1]).resolve()
run = job / "run"
native = sys.argv[2] == "portrait"
rig = run / ("portrait-rig" if native else "rig")
name = "AutoAvatar" if native else "portrait"
# Each export should be safe to extract beside the previous model.
folder = name + "-" + job.name[:8]
descriptor = rig / (name + ".model3.json")
refs = json.loads(descriptor.read_text(encoding="utf-8"))["FileReferences"]
files = [descriptor.name, refs["Moc"], *refs["Textures"]]
if native and (rig / (name + ".vtube.json")).is_file():
    files.append(name + ".vtube.json")
files += [refs[key] for key in ("Physics", "DisplayInfo", "Pose", "UserData") if key in refs]
files += [item["File"] for item in refs.get("Expressions", [])]
files += [item["File"] for group in refs.get("Motions", {}).values() for item in group]
with ZipFile(job / "model.zip", "w", ZIP_DEFLATED) as archive:
    for relative in sorted(set(files)):
        path = (rig / relative).resolve()
        if not path.is_relative_to(rig) or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing model resource: {relative}")
        archive.write(path, folder + "/" + path.relative_to(rig).as_posix())

art = run / "portrait-artwork"
with ZipFile(job / "artwork.zip", "w", ZIP_DEFLATED) as archive:
    for name in ("body-base.png","outfit.png","design.json"):
        source=run/"fitting"/name
        if source.is_file():
            archive.write(source,"fitting/"+name)
    for file in ("portrait.psd", "portrait.psd.json", "portrait_depth.psd", "run.json"):
        archive.write(run / file, file)
    for name in ("report.json","anatomy.png","labels.png","clean.png","dressed.png"):
        source=run/"repair"/name
        if source.is_file() and not (name=="dressed.png" and native and (run/"pose"/name).is_file()):
            archive.write(source,"repair/"+name)
    if native:
        review=run/"redraw"/"report.json"
        if review.is_file():
            archive.write(review,"redraw/report.json")
            result=json.loads(review.read_text(encoding="utf8"))["result"]
            if result["status"]=="applied":
                # Ship the final selection only. Failed image candidates never
                # replace PSD art and do not belong to the rebuild inputs.
                info=json.loads((rig/"rig.json").read_text(encoding="utf8"))
                detail=info["head_detail"]
                approved=dict(source_sha256=info["source_sha256"],groups=detail.get("redraw",{}),
                              parts=detail.get("part_redraw",{}).get("applied",{}))
                archive.writestr("redraw/approved/redraw.json",json.dumps(approved,ensure_ascii=False,indent=2))
                for layer in (*approved["groups"],*approved["parts"]):
                    if Path(layer).name!=layer:
                        raise ValueError("Invalid registered layer")
                    file=review.parent/"approved"/(layer+".png")
                    archive.write(file,"redraw/approved/"+file.name)
        guide=run/"pose"
        if (run/"structure/fit.json").is_file():
            for file in sorted((run/"structure").iterdir()):
                if file.suffix in (".json",".png",".npz",".npy"):
                    archive.write(file,"structure/"+file.name)
            for file in sorted((run/"portrait").glob("*_depth.png")):
                archive.write(file,"portrait/"+file.name)
        if (guide/"manifest.json").is_file():
            for part in sorted(guide.iterdir()):
                if part.is_file() and part.suffix in (".png",".json"):
                    archive.write(part,"pose/"+part.name)
        # The exporter uses the aligned original for texture recovery and
        # edge detection. Keep PSD rebuilds from silently changing the cuts.
        for file in ("eyebrow.png","handwear.png"):
            raw=run/"portrait"/file
            if raw.is_file():
                archive.write(raw,"portrait/"+file)
        if (run/"portrait.png").is_file():
            archive.write(run/"portrait.png","portrait.png")
        if (run/"portrait.wisps.json").is_file():
            archive.write(run/"portrait.wisps.json","portrait.wisps.json")
        for stamp in ("FrontHair.png","BackHair.png","FrontHair-detail.png"):
            file=run/"portrait"/"retouch"/stamp
            if file.is_file():
                archive.write(file,"portrait/retouch/"+stamp)
        reference = run / "portrait/src_img.png"
        if reference.is_file():
            archive.write(reference, "portrait/src_img.png")
        for path in sorted(art.iterdir()):
            if path.is_file() and path.suffix in (".psd", ".png", ".json"):
                archive.write(path, "parts/" + path.name)
        for file in ("geometry-checks.json", "hair-checks.json", "motion-checks.json", "chest-motion.json", "rig.json", "expressions.json", "expressions.png"):
            if (rig / file).is_file():
                archive.write(rig / file, "parts/" + file)
