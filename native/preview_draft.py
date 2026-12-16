"""Read a locally generated .moc3 and compare six actual poses."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from validate import ROOT, Runtime


def check_blink(runtime, path):
    """Compare triangle winding against the open pose, ignoring hidden variants."""
    def winding(i):
        points = runtime.xy[i][runtime.idx[i]]
        ab = points[:, 1] - points[:, 0]
        ac = points[:, 2] - points[:, 0]
        return ab[:, 0]*ac[:, 1] - ab[:, 1]*ac[:, 0]

    lashes = [i for i, name in enumerate(runtime.names)
              if name.startswith(("ArtMeshEyelash", "ArtMeshEyeClose"))
              and not name.endswith("_SeeThrough")]
    if not lashes:
        print("No PSD2Live eyelash meshes found, skipping blink check.")
        return
    runtime.pose({})
    baseline = {i: winding(i) for i in lashes}
    checks = []
    for value in (1, .75, .5, .35, .2, .1, 0):
        runtime.pose({"ParamEyeLOpen": value, "ParamEyeROpen": value})
        visible = [i for i in lashes if runtime.opacity[i] > .01]
        n = sum(len(runtime.idx[i]) for i in visible)
        count = sum(int(np.count_nonzero(winding(i)*baseline[i] < 0)) for i in visible)
        checks.append(dict(eye_open=value, triangles=n, flipped=count))
        if count or not n:
            print(f"WARNING: Eye opening {value:g}, {count}/{n} eyelash triangles flipped."
                  if n else f"WARNING: No visible lash mesh at eye opening {value:g}.")
    path.write_text(json.dumps(checks, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Generated .model3.json")
    parser.add_argument("output", type=Path, help="PNG sheet to write")
    parser.add_argument("--lib", type=Path, default=ROOT/".venv/psm.dll")
    parser.add_argument("--crop", nargs=3, type=int, metavar=("LEFT", "TOP", "SIZE"))
    parser.add_argument("--blink-check", type=Path, help="Optional PSD2Live eyelash geometry report")
    args = parser.parse_args()
    runtime = Runtime(args.lib, args.model)
    if np.any(runtime.flags & 3):
        parser.error("The preview supports normal blending only")
    w, h = map(int, runtime.w)
    size = min(w, h)
    crop = args.crop or [(w-size)//2, (h-size)//2, size]
    if min(crop) < 0 or not crop[2] or crop[0]+crop[2] > w or crop[1]+crop[2] > h:
        parser.error(f"Crop outside {w} x {h} texture canvas")
    textures=[str((args.model.parent/f).resolve()) for f in runtime.refs["Textures"]]
    meta = dict(draft=True, size=[w,h], origin=list(runtime.origin), ppu=runtime.ppu.value,
                crop=crop, textures=textures, meshes=[], poses=[])
    for i, name in enumerate(runtime.names):
        meta["meshes"].append(dict(texture=int(runtime.texture_indices[i]),
                                   uv=runtime.uv[i].tolist(), tri=runtime.idx[i].tolist(),
                                   masks=runtime.masks[i], inverted=bool(runtime.flags[i] & 8)))
    neutral = runtime.pose({})
    poses = [{}, {"ParamAngleX": -30}, {"ParamAngleX": 30},
             {"ParamEyeLOpen": 0, "ParamEyeROpen": 0},
             {"ParamMouthOpenY": 1}, {"ParamEyeLOpen": 0, "ParamMouthForm": 1}]
    if any(k in runtime.index and runtime.base[runtime.index[k]]==0 for k in ("ParamEyeLOpen","ParamEyeROpen")):
        opened=dict(ParamEyeLOpen=1,ParamEyeROpen=1,ParamMouthOpenY=0)
        poses=[{}, dict(opened,ParamAngleX=-30), dict(opened,ParamAngleX=30),
               dict(poses[3],ParamMouthOpenY=0), opened, dict(opened,ParamMouthOpenY=1)]
    for pose in poses:
        frame = runtime.pose(pose)
        if not np.isfinite(frame).all() or (pose and np.allclose(frame, neutral)):
            raise ValueError(f"Invalid or unresponsive pose: {pose}")
        meta["poses"].append(dict(xy=[p.tolist() for p in runtime.xy],
                                  opacity=runtime.opacity.tolist(),
                                  order=runtime.order.argsort().tolist()))
    subprocess.run(["node", str(ROOT/"native/render.cjs"), str(args.output)],
                   input=json.dumps(meta).encode(), check=True)
    if args.blink_check:
        check_blink(runtime, args.blink_check)
    print(f"{len(runtime.names)} meshes, {len(runtime.ids)} parameters, "
          f"{len(meta['poses'])} poses rendered to {args.output}")


if __name__ == "__main__":
    main()
