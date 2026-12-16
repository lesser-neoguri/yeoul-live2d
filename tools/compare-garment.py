"""Render two compiled avatars on one camera with their own physics enabled."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from live2d_video import ROOT,capture,default_ffmpeg,node_exe
from calibrate_motion import exercise,simulate
from validate_hair import Runtime,read
from portrait_chest import measure


def compare(before,after,output,label,lib):
    low=np.array([np.inf,np.inf])
    high=-low
    # 5.4 seconds at real speed, then replay 3.15..4.95 at half speed.
    ticks=[*range(0,324,2),*range(189,297)]
    def observe(model):
        nonlocal low,high
        vertices=np.concatenate(model.xy)*[model.ppu.value,-model.ppu.value]+model.origin[:]
        low=np.minimum(low,vertices.min(0))
        high=np.maximum(high,vertices.max(0))
    output.parent.mkdir(exist_ok=True,parents=True)
    rows=[]
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        path=Path(folder)
        for i,manifest in enumerate((before,after)):
            rig=read(manifest.parent/"rig.json")
            if i==0:
                reference=rig
            if rig["size"]!=reference["size"]:
                raise ValueError("A shared camera requires registered artwork")
            capture(lib,manifest,path/str(i),ticks,exercise,observe)
            model=Runtime(lib,manifest)
            limits={k:tuple(map(float,row)) for k,row in zip(model.ids,zip(model.low,model.base,model.high))}
            groups=read(manifest.parent/model.refs["Physics"])["PhysicsSettings"]
            groups=[g for g in groups if any(d["Destination"]["Id"].startswith(("ParamBody","ParamCloth")) for d in g["Output"])]
            frames,raw=simulate(groups,limits)
            metric=measure(model,rig,frames,60,4.2)
            if metric.get("status")!="measured" or metric["issues"]:
                raise ValueError(metric)
            keys=[k for k in raw if k.startswith("ParamBodyChest") and k.endswith("Y")]
            rows.append(dict(stats=metric,signals=[raw[k].round(6).tolist() for k in sorted(keys)]))
        span=high-low
        full=[min(900/span[0],809/span[1]),*((low+high)/2)]
        body=rig["body_motion"]
        end=min(high[1],body["waist"]+.88*body["unit"])
        zoom=[min(809/(end-low[1]),900/(8.7*body["unit"])),body["chest"]["x"],(end+low[1])/2]
        info=dict(ticks=ticks,rows=rows,label=label,cameras=[full,zoom])
        (path/"info.json").write_text(json.dumps(info,ensure_ascii=False),encoding="utf8")
        video=path/"output.mp4"
        subprocess.run([node_exe(),str(Path(__file__).with_suffix(".cjs")),str(path),default_ffmpeg()],check=True)
        video.replace(output)
        output.with_suffix(".json").write_text(json.dumps(info,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("before","after","output"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--label",default="Live2D")
    ap.add_argument("--lib",type=Path,default=ROOT/".venv/psm.dll")
    args=ap.parse_args()
    compare(args.before.resolve(),args.after.resolve(),args.output.resolve(),args.label,args.lib)
