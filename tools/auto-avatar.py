"""Run the local See-through models and optionally rig the resulting draft PSD."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
LAYER_MODEL = "seethroughv0.0.2_layerdiff3d"
DEPTH_MODEL = "seethroughv0.0.1_marigold"


def stage_pose(source,run,guide=None):
    """Use the matching clean plate for inference. Keep the clothed artwork for display."""
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if guide is None:
        guide=LOCAL/"pose-guides"/digest
        if not (guide/"manifest.json").is_file():
            return source
    info=json.loads((guide/"manifest.json").read_text(encoding="utf-8"))
    if info.get("dressed_sha256",digest)!=digest:
        raise ValueError("Pose guide is registered to a different portrait")
    underpaint=guide/"underpaint.png"
    if ("underpaint_sha256" in info and
            hashlib.sha256(underpaint.read_bytes()).hexdigest()!=info["underpaint_sha256"]):
        raise ValueError("The clean plate no longer matches the registered pose")
    target=run/"pose"
    target.mkdir()
    for m in info["parts"]:
        if not m["name"].isalnum():
            raise ValueError("Expected a simple mesh name")
        path=guide/(m["name"]+".png")
        shutil.copyfile(path,target/path.name)
    for name in ("manifest.json","underpaint.png"):
        shutil.copyfile(guide/name,target/name)
    if source.suffix.lower()==".png":
        shutil.copyfile(source,target/"dressed.png")
    return target/"underpaint.png"


def build_portrait(python, env, psd, run, report):
    image = psd.with_suffix("")/"src_img.png"
    from portrait_structure import available
    structure = []
    if available() and image.is_file() and psd.with_suffix(".psd.json").is_file():
        print("Measuring face, skeleton and relative depth on GPU 0",flush=True)
        subprocess.run([python, "-B", "-u", ROOT/"tools/portrait_structure.py", image, run/"structure"],
                       env=env,cwd=ROOT,check=True)
        structure = ["--structure", run/"structure"]
    else:
        report["structure_warning"]="Missing structure models or registered portrait. Using layer measurements."
        print(report["structure_warning"],flush=True)
    export_checked(python,env,psd,run,report,structure)


def export_checked(python,env,psd,run,report,structure,redraw=None):
    """Use identical motion, expression and geometry checks on both candidates."""
    directory = run / "portrait-rig"
    subprocess.run([python, "-B", ROOT / "native/auto_export.py", psd, directory,
                    "--artwork", run / "portrait-artwork", "--hair-power",env.get("YEOUL_HAIR_POWER","60"),
                    *structure,*(["--redraw",redraw] if redraw else [])],
                   env=env,cwd=ROOT,check=True)
    model = directory / "AutoAvatar.model3.json"
    info = json.loads((directory / "rig.json").read_text(encoding="utf-8"))
    report["portrait_model"] = model.relative_to(run).as_posix()
    report["recovered_eye"] = info.get("recovered_eye")
    report["face_surface"] = info["face_surface"]
    report["discarded_overlays"] = info.get("discarded_overlays",[])
    report["rest_roll"] = info["rest_roll"]
    report["body_motion"] = info["body_motion"]
    report["moving_strands"] = info["moving_strands"]
    report["hair_rig_version"] = info["hair_rig_version"]
    report["creation"]=info.get("creation")
    guide=info.get("pose_spec") or {}
    report["registered_parts"]=len(guide.get("parts",[]))
    report["excluded_duplicates"]=guide.get("duplicates",{})
    report["body_design"]=info.get("body_design")
    report["hair_joints"] = info.get("hair_joints")
    report["hair_stems"] = info.get("hair_stems")
    report["head_detail"] = info.get("head_detail")
    report["hair_bands"] = info.get("hair_bands")
    report["temple_recovery"] = info.get("temple_recovery")
    report["hair_power"] = info["hair_power"]
    report["meshes"] = info["meshes"]
    refs = json.loads(model.read_text(encoding="utf-8"))["FileReferences"]
    report["expressions"] = len(refs.get("Expressions", []))
    for side in ("Front", "Back"):
        report[side.lower()+"_strands"] = sum(
            not strand["fixed"] and strand["name"].startswith(side+"Hair")
            for strand in info["hair"])
    if (ROOT / ".venv/psm.dll").is_file():
        subprocess.run([python, "-B", ROOT/"native/calibrate_motion.py",model],
                       cwd=ROOT,env=env,check=True)
        audit=json.loads((directory/"motion-checks.json").read_text(encoding="utf-8"))
        report["motion_checks"]=dict(channels=len(audit["channels"]),after=audit["after"],issues=audit["issues"])
        if audit.get("response"):
            report["body_motion"]["response"] = audit["response"]
        report["headwear_pairs"]=info.get("depth_pairs",[])
        # Fit before validation so checks, previews and the ZIP all use the
        # same expression parameters, including after a separation retry.
        if (ROOT/"node_modules/@napi-rs/canvas").is_dir() and (ROOT/"node_modules/pngjs").is_dir():
            subprocess.run([python, "-B", ROOT/"tools/portrait_expressions_fit.py", model],
                           cwd=ROOT, env=env, check=True)
            report["expression_fit"] = json.loads((directory/"expressions.json").read_text(encoding="utf-8"))
        subprocess.run([python, "-B", ROOT / "native/validate_auto.py", model,
                        "--report", directory / "geometry-checks.json"], cwd=ROOT, env=env, check=True)
        # A gap between two loose locks can be intentional. Keep these
        # measurements available for review independently of geometry checks.
        diagnostic = directory / "hair-checks.json"
        print("Checking forehead and chin travel, cheek contours and hair",flush=True)
        result = subprocess.run([python, "-B", ROOT / "native/validate_hair.py", model,
                                 "--report", diagnostic], cwd=ROOT, env=env)
        if result.returncode == 0:
            report["hair_checks"] = diagnostic.relative_to(run).as_posix()
        else:
            print("WARNING: Hair diagnostics unavailable. Review the preview.", flush=True)
        # Measure the shirt and neck without the moving hair or props. A
        # transparent tear can otherwise look correct throughout the preview.
        test=subprocess.run([python,"-B",ROOT/"tools/portrait_coverage.py",model],
                            cwd=ROOT,env=env)
        if test.returncode:
            print("WARNING: Collar coverage check failed to run.",flush=True)
        from portrait_review import metrics
        report["body_motion"]["inspection"] = metrics(run)
        if (ROOT / "node_modules/pngjs").is_dir():
            x,y,x1,y1 = info["face"]
            w,h = info["size"]
            size = min(w,h,max(round(2.25*(x1-x)),round(1.8*(y1-y))))
            left = max(0,min(w-size,(x+x1-size)//2))
            top = max(0,min(h-size,(y+y1-size)//2))
            tool_env = dict(env, PATH=str(LOCAL/"node22")+os.pathsep+env["PATH"])
            subprocess.run([python, "-B", ROOT / "native/preview_draft.py", model,
                            directory / "preview.png", "--crop", str(left), str(top), str(size)],
                           cwd=ROOT, env=tool_env, check=True)
            report["portrait_preview"] = "portrait-rig/preview.png"


def refine_portrait(python,env,run,report):
    # Only regenerate the winner of a separation retry. The original PSD is
    # the coordinate reference even when output goes to a staging directory.
    if env.get("YEOUL_PART_REDRAW","1")=="0":
        report["redraw"]={"status":"disabled","groups":[],"parts":0,"rejected":0,"attempts":0,"warnings":[]}
        return
    import portrait_refine
    def rebuild(stage,plates,candidate):
        structure=[]
        if (run/"structure"/"fit.json").is_file():
            shutil.copytree(run/"structure",stage/"structure")
            structure=["--structure",stage/"structure"]
        # Check painted openings against the same source on every attempt.
        # A staging directory has its own rig but no source portrait folder.
        source=run/"portrait"/"src_img.png"
        if source.is_file():
            (stage/"portrait").mkdir(exist_ok=True)
            shutil.copyfile(source,stage/"portrait"/source.name)
        export_checked(python,env,run/"portrait.psd",stage,candidate,structure,plates)
    portrait_refine.refine(run,report,rebuild)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="One character, preferably a transparent PNG")
    parser.add_argument("--output", type=Path, help="A new directory, defaults to a timestamped run")
    parser.add_argument("--models", type=Path, default=Path(os.getenv("SEETHROUGH_MODELS", "I:/models/see-through")))
    parser.add_argument("--resolution", type=int, choices=[1024, 1280, 1536], default=1536)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, choices=[0], default=0, help="This workstation reserves GPU 0 for avatar creation")
    parser.add_argument("--layers-only", action="store_true", help="Stop after PSD and depth export")
    parser.add_argument("--low-vram", action="store_true", default=os.getenv("YEOUL_LOW_VRAM")=="1",
                        help="Run layer and depth inference in separate CUDA processes")
    parser.add_argument("--fitted-body",type=Path,default=os.environ.get("YEOUL_FITTED_BODY") or None,
                        help="Accepted body and garment registration from portrait_tailor.py")
    parser.add_argument("--no-repair",action="store_true",help="Skip local outpainting and accessory reconstruction")
    parser.add_argument("--no-redraw",action="store_true",help="Keep original separated textures without local image editing")
    parser.add_argument("--prepare-background",action="store_true",help="Run Studio's automatic matte on opaque input")
    parser.add_argument("--pose",type=Path,help="Registered pose directory with manifest, underpaint and overlay PNGs")
    parser.add_argument("--rig", choices=["portrait", "psd2live", "both"],
                        help="Native strand rig, editable PSD2Live draft, or both (default)")
    parser.add_argument("--keep-expressions", action="store_true", help="Skip procedural blink and mouth layers")
    args = parser.parse_args()
    mode = args.rig or ("psd2live" if args.keep_expressions else "both")
    if args.keep_expressions and mode != "psd2live":
        parser.error("--keep-expressions is only available with --rig psd2live")

    # Always mask other adapters before importing any model or background runtime.
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="0")
    source = args.image.resolve()
    if not source.is_file() or source.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        parser.error(f"Expected an existing PNG, JPG or WebP image: {source}")
    checkout = LOCAL / "see-through"
    infer = checkout / "inference/scripts/inference_psd.py"
    venv = LOCAL / "seethrough-venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    layer = args.models.resolve() / LAYER_MODEL
    depth = args.models.resolve() / DEPTH_MODEL
    required = [python, infer, layer / "model_index.json", depth / "model_index.json"]
    if not args.layers_only and mode != "portrait":
        required.append(LOCAL / "psd2live/runtime/bin/java.exe")
    for dependency in required:
        if not dependency.is_file():
            parser.error(f"Missing {dependency}. See docs/LOCAL-AUTOMATION.md")
    run = args.output or LOCAL / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = run.resolve()
    if run.exists():
        parser.error(f"Choose a new output path to preserve earlier results: {run}")
    run.mkdir(parents=True)
    if args.prepare_background and not args.pose:
        from PIL import Image
        with Image.open(source) as original:
            opaque = original.convert("RGBA").getchannel("A").getextrema()[0] == 255
        if opaque:
            prepared = run/"prepared.png"
            subprocess.run([python,"-B",ROOT/"tools/prepare-portrait.py",source,prepared,
                            "--background","auto"],check=True,cwd=ROOT)
            source = prepared
    # Use a simple stem for programs that cannot read international paths.
    # Copy only the input bytes; all original and tuned assets remain untouched.
    start = time.monotonic()
    if args.fitted_body:
        from portrait_tailor import stage
        stage(args.fitted_body,run)
    plate=stage_pose(source,run,args.pose)
    registered=plate!=source
    repair=None
    if not registered and not args.no_repair and not args.layers_only and mode!="psd2live":
        import portrait_repair
        if portrait_repair.available():
            plate,repair=portrait_repair.prepare_local(source,run,args.gpu,args.seed,structured=True)
        else:
            repair=dict(parts=[],warnings=["로컬 편집 모델을 찾지 못해 기본 분리로 진행했습니다."])
    image = run / ("portrait" + plate.suffix.lower())
    image.write_bytes(plate.read_bytes())
    cleaned=0
    if image.suffix==".png":
        from portrait_cutline import condition_image
        cleaned=condition_image(image)
    if not registered and image.suffix == ".png":
        from portrait_wisps import register
        register(source, run, repair,conditioned_copy=bool(cleaned and source==plate))
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               PYTHONUTF8="1", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
    env["SEETHROUGH_MODELS"]=str(args.models.resolve())
    if args.no_redraw:
        env["YEOUL_PART_REDRAW"]="0"
    inference_start = time.monotonic()
    print(f"Working in {run}", flush=True)
    if args.low_vram:
        # Inherit this choice on the quality checker's second separation.
        env["YEOUL_LOW_VRAM"]="1"
        for stage,weights,size in (("layers",layer,args.resolution),("depth",depth,768)):
            subprocess.run([python, "-B", "-u", ROOT/"tools/portrait_split.py",
                            stage, image, weights, str(size), str(args.seed)],
                           env=env, cwd=checkout, check=True)
    else:
        subprocess.run([
            python, "-B", "-u", infer, "--srcp", image, "--save_dir", run,
            "--repo_id_layerdiff", layer, "--repo_id_depth", depth,
            "--seed", str(args.seed), "--resolution", str(args.resolution),
            "--inference_steps", "30", "--save_to_psd", "--tblr_split"
        ], env=env, cwd=checkout, check=True)
    psd = run / "portrait.psd"
    for path in (psd, run / "portrait_depth.psd", run / "portrait/reconstruction.png"):
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Missing inference output: {path}")
    # Both native and editor exports must see the same recovered costume.
    subprocess.run([python, "-B", ROOT/"tools/portrait_outfit.py", run], env=env, check=True)
    check_locks=None
    # The Qwen pass needs the post-separation shirt AND the clean source.
    # Run it before hashing the PSD, so the editor and native rig agree.
    if repair is not None and not args.no_redraw and portrait_repair.available():
        import portrait_ends
        check_locks=portrait_ends.review
        repair["shoulder_locks"]=check_locks(run)
    metadata = json.loads((run / "portrait.psd.json").read_text(encoding="utf-8"))
    parts = list(metadata["parts"])
    if not parts:
        raise RuntimeError("No visible layers were extracted")
    report = dict(source=source.name, sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                  resolution=args.resolution, seed=args.seed, layers=parts, gpu=0,
                  layer_model=layer.name, depth_model=depth.name, low_vram=args.low_vram,
                  inference_seconds=round(time.monotonic()-inference_start, 2))
    report["psd_sha256"]=hashlib.sha256(psd.read_bytes()).hexdigest()
    if cleaned:
        report.update(hidden_rgb_cleaned=cleaned,input_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    manifest = run / "run.json"
    if repair:
        report.update(repair=repair,input_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        if repair["parts"]:
            portrait_repair.guide(run,repair)
            report.update(pose_guide="pose/manifest.json",
                          dressed_sha256=hashlib.sha256((run/"pose/dressed.png").read_bytes()).hexdigest())
    if registered:
        report.update(pose_guide="pose/manifest.json",dressed_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(parts)} layers: {psd}", flush=True)
    if not args.layers_only and mode != "psd2live":
        try:
            from portrait_review import build_checked
            build_checked(build_portrait,python,env,psd,run,report,args.seed,
                          check_locks=check_locks)
            refine_portrait(python,env,run,report)
            if report["redraw"]["status"]=="applied":
                from portrait_review import clear_rig_warnings
                clear_rig_warnings(report)
        except subprocess.CalledProcessError as exc:
            if mode == "portrait":
                raise
            report["portrait_error"] = f"{Path(exc.cmd[2]).name} failed, see console"
            print("WARNING: Portrait rig or validation failed. Continuing with PSD2Live.", flush=True)
        report["total_seconds"] = round(time.monotonic()-start, 2)
        manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.layers_only and mode != "portrait":
        command = [python, "-B", ROOT / "tools/auto-rig.py", "--input", psd, "--output", run / "rig"]
        if args.keep_expressions:
            command.append("--keep-expressions")
        subprocess.run(command, env=env, cwd=ROOT, check=True)
        (model,) = (run / "rig").rglob("*.model3.json")
        report["draft_model"] = model.relative_to(run).as_posix()
        for filename, field in [("layer-order.json", "layer_order"), ("generated-layers.json", "generated"),
                                ("blink-check.json", "blink_check")]:
            patch = run / "rig" / filename
            if patch.is_file():
                report[field] = json.loads(patch.read_text(encoding="utf-8"))
        if (run / "rig/preview.png").is_file():
            report["preview"] = "rig/preview.png"
        report["total_seconds"] = round(time.monotonic()-start, 2)
        manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Review output: {manifest}")


if __name__ == "__main__":
    main()
