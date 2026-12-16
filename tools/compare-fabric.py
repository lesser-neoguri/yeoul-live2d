"""Evaluate paired full-body portraits with a shared camera and a mesh view."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from math import sin,cos,pi

import numpy as np
from live2d_video import ROOT,Runtime,Pendulum,capture,default_ffmpeg,envelope,node_exe

TICKS=range(0,360,2)


def motion(t):
    env=envelope(t,[(0,0),(.55,1),(3.84,1),(4.56,0)])
    phase=2*pi*t/1.43
    wave=sin(phase)*env
    hips=sin(phase-.82)*env
    bounce=cos(phase*2-.42)*env
    lid=envelope(t,[(0,1),(.8,1),(.88,0),(.94,0),(1.12,1),(2.9,1),(3.05,0),(3.27,0),(3.44,1)])
    return dict(ParamAngleX=16*wave,ParamAngleY=6*bounce,ParamAngleZ=-13*hips,
                ParamBodyShift=.61*wave,ParamBodySway=.70*hips,ParamBodyAngleX=5.5*wave,
                ParamBodyAngleY=3.4*bounce,ParamBodyAngleZ=3.6*wave,ParamBreath=.27*(1-cos(pi*t)),
                ParamEyeLOpen=lid,ParamEyeROpen=lid,ParamMouthForm=.65*env,
                ParamEyeBallX=.38*wave,ParamMouthOpenY=.33*(1-bounce)*env)


def palette(name,body,hair):
    if name in body["fabric"]["meshes"]:
        return 1
    if name in hair or name.startswith(("FrontHair","BackHair")):
        return 2
    return 0


def guides(model,info):
    body=info["body_motion"]
    hair={p["name"] for p in info["hair"]}
    names=[n.removeprefix("Mesh_") for n in model.names]
    groups=[palette(n,body,hair) for n in names]
    joints={}
    model.pose({})
    verts=[p*[model.ppu.value,-model.ppu.value]+model.origin[:] for p in model.xy]
    for side in "LR":
        arm=body["arms"].get(side,{})
        hand=arm.get("linked") or ("handwear-r" if side=="L" else "handwear-l")
        points=body.get("structure",{}).get("joints",{}).get(side,{}).copy()
        for label in ("shoulder","elbow","wrist"):
            if label in arm:
                points[label]=arm[label]
        for key,point in points.items():
            eligible=[hand,"ClothSleeve"+side] if key in ("wrist","elbow","shoulder") else ["legwear","footwear"]
            possible=[i for i,n in enumerate(names) if n in eligible]
            if not possible:
                continue
            ds,i,j=min((float(v.min()),i,int(v.argmin())) for i in possible
                       for v in [np.linalg.norm(verts[i]-point,axis=1)])
            if ds<=body["unit"]*.95:
                joints[side+key]=[i,j]
    return dict(groups=groups,joints=joints)


def audit(model,manifest,info):
    # Evaluate the same input twice at each tick. Cancelling the shared pose
    # isolates motion caused by cloth and hair, including the legacy hem.
    limits={k:tuple(map(float,q)) for k,q in zip(model.ids,zip(model.low,model.base,model.high))}
    physics=json.loads((manifest.parent/model.refs["Physics"]).read_text(encoding="utf8"))
    chains=[Pendulum(g,limits) for g in physics["PhysicsSettings"]]
    body=info["body_motion"]
    hair={p["name"] for p in info["hair"] if not p["fixed"]}
    zones=body.get("fabric",{}).get("meshes",{})
    ids={"hair":[],"fabric":[],"body":[]}
    for i,raw in enumerate(model.names):
        name=raw.removeprefix("Mesh_")
        if name in hair:
            ids["hair"].append(i)
        elif name in zones or name.startswith(("topwear","bottomwear")):
            ids["fabric"].append(i)
        elif name in ("neck","jaw","legwear","footwear"):
            ids["body"].append(i)
    outputs={o["Destination"]["Id"] for g in physics["PhysicsSettings"] for o in g["Output"]}
    channels={k:0. for k in outputs if k.startswith(("ParamCloth","ParamHair","ParamLock","ParamTrail","ParamRear","ParamSide","ParamFringe"))}
    peaks={k:0. for k in ids}
    for tick in range(360):
        frame=motion(tick/60)
        for spring in chains:
            spring.step(frame)
        if tick%4:
            continue
        model.pose(frame)
        normal=[xy.copy() for xy in model.xy]
        model.pose({**frame,**channels})
        for key,items in ids.items():
            delta=max((float(np.linalg.norm(normal[i]-model.xy[i],axis=1).max()) for i in items),default=0.)
            peaks[key]=max(peaks[key],delta*model.ppu.value)
    if peaks["body"]>.01:
        raise ValueError("Secondary physics displaced the body")
    return {k:round(v,4) for k,v in peaks.items()}


def compare(before,after,out,label,lib):
    out.parent.mkdir(parents=True,exist_ok=True)
    low=np.array([np.inf,np.inf])
    high=-low
    def observe(m):
        nonlocal low,high
        p=np.concatenate(m.xy)*[m.ppu.value,-m.ppu.value]+m.origin[:]
        low=np.minimum(low,p.min(0))
        high=np.maximum(high,p.max(0))
    stats=[]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path=Path(tmp)
        for i,manifest in enumerate((before,after)):
            info=json.loads((manifest.parent/"rig.json").read_text(encoding="utf8"))
            if not i:
                source=info["source_sha256"]
            elif info["source_sha256"]!=source:
                raise ValueError("Expected the same source PSD")
            capture(lib,manifest,path/str(i),TICKS,motion,observe)
            model=Runtime(lib,manifest)
            stats.append(audit(model,manifest,info))
        guide=guides(model,info)
        scale=min(585/(high[0]-low[0]),856/(high[1]-low[1]))
        meta=dict(stats=stats,camera=[scale,*((low+high)/2)],label=label,frames=len(TICKS),**guide)
        (path/"info.json").write_text(json.dumps(meta,ensure_ascii=False),encoding="utf8")
        subprocess.run([node_exe(),str(Path(__file__).with_suffix(".cjs")),tmp,default_ffmpeg()],check=True)
        (path/"output.mp4").replace(out)
        out.with_suffix(".json").write_text(json.dumps(stats,indent=2),encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("before","after","output"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--label",default="Live2D")
    ap.add_argument("--lib",type=Path,default=ROOT/".venv/psm.dll")
    args=ap.parse_args()
    compare(args.before.resolve(),args.after.resolve(),args.output.resolve(),args.label,args.lib)
