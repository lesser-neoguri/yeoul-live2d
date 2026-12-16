"""Measure local inertia on the compiled garment, cancelling the shared pose."""
import argparse
import json
from pathlib import Path

import numpy as np

from validate_hair import ROOT, Runtime, read

KEYS=("ParamBodyChestX","ParamBodyChestY")


def transfer(xy,movement,fit):
    """Check the actual compiled front, including stationary parts of that mesh."""
    from portrait_thorax import coordinates
    u,v,_=coordinates(*xy.T,fit)
    peak=float(movement.max(initial=0.))
    active=movement>=max(.001,.8*peak)
    # Allow a short filter footprint where the Live2D warp resamples the grid.
    outside=(abs(u)>1.07)|(abs(v)>1.07)
    leak=float(movement[outside].max(initial=0.))
    aligned=bool(active.any() and np.median(abs(v[active]))<.48 and
                 np.median(abs(u[active]))<.78)
    return dict(outside_px=round(leak,4),aligned=aligned,
                contained=bool(leak<max(.025,.08*peak)))


def measure(model,info,frames,fps,stop):
    stance=info["body_motion"]
    fit=stance.get("chest")
    names={n:i for i,n in enumerate(model.names)}
    ids=[names["Mesh_"+p["name"]] for p in info["layers"]
         if p.get("body_grid")=="Chest" and p["name"].startswith("topwear")]
    keys=(fit or {}).get("channels",KEYS)
    if not fit or not ids or not all(k in model.index for k in keys):
        return dict(status="unavailable",reason="No independent upper garment surface")
    ppu=model.ppu.value
    model.pose({})
    # Hidden returns have no neutral pixels and may contain padded vertices.
    ids=[i for i in ids if model.opacity[i]>.01]
    if not ids:
        return dict(status="unavailable",reason="No visible garment in neutral pose")
    def garment():
        return np.concatenate([model.xy[i] for i in ids])
    xy=garment()*[ppu,-ppu]+model.origin[:]
    probe=((xy[:,1]>=fit["top"]) & (xy[:,1]<=fit["bottom"]) &
           (np.abs(xy[:,0]-fit["x"])<fit["radius"]))
    if fit.get("region"):
        from portrait_thorax import coordinates
        local,height,_=coordinates(*xy.T,fit)
        probe=(abs(local)<1.)&(abs(height)<1.)
    if not probe.any():
        return dict(status="unavailable",reason="No garment vertices in fitted region")
    guards=[i for n,i in names.items() if n in ("Mesh_jaw","Mesh_footwear","Mesh_neck","Mesh_legwear")]
    if fit.get("surface"):
        guards.append(names["Mesh_topwear"])
        if "backing" in fit["surface"]:
            guards.append(names["Mesh_"+fit["surface"]["backing"]])
    def protected():
        return np.concatenate([model.xy[i] for i in guards]) if guards else np.zeros((1,2))
    peak_guard=0.
    probes={}
    issues=[]
    if len(keys)==4:
        # Exercise each isolated control on compiled vertices, away from the seam.
        t=(xy[:,1]-fit["top"])/(fit["bottom"]-fit["top"])
        u=(xy[:,0]-fit["x"]-fit["offset"]*(t-.5))/fit["radius"]
        neutral=garment()
        for key in keys:
            model.pose({key:1.})
            movement=np.linalg.norm(garment()-neutral,axis=1)*ppu
            v=(local if fit.get("region") else u)*(-1 if key[-2]=="L" else 1)
            own=float(movement[probe&(v>.27)].max(initial=0))
            far=float(movement[probe&(v<-.62)].max(initial=0))
            probes[key]=dict(own_px=round(own,4),opposite_px=round(far,4))
            if fit.get("region"):
                check=transfer(xy,movement,fit)
                probes[key].update(check)
                if not check["aligned"] or not check["contained"]:
                    issues.append("garment region "+key)
            if own<.01*fit["scale"] or far>.18*own:
                issues.append("side isolation "+key)
        model.pose({})
    values=[]
    for frame in frames:
        model.pose(frame)
        normal,other=garment()[probe],protected()
        model.pose({**frame,**dict.fromkeys(keys,0.)})
        delta=(normal-garment()[probe])*ppu
        peak_guard=max(peak_guard,float(np.max(np.linalg.norm(other-protected(),axis=1)))*ppu)
        values.append([*np.max(np.abs(delta),axis=0),np.max(np.linalg.norm(delta,axis=1))])
    model.pose({})
    values=np.asarray(values)
    unit=stance["unit"]
    peaks=values.max(axis=0)
    tail=values[round(fps*stop):,2]
    busy=np.flatnonzero(tail>.005*unit)
    settle=(int(busy[-1])+1 if len(busy) else 0)
    if peak_guard>.01:
        issues.append("chest transfer to protected meshes")
    if peaks[2]<.001*unit:
        issues.append("no visible independent motion")
    if settle>=len(tail):
        issues.append("residual at end")
    return dict(status="measured",issues=issues,frames=len(frames),fps=fps,stop_s=stop,
                isolated=probes,probe_vertices=int(probe.sum()),guard_meshes=[model.names[i] for i in guards],
                peak_x_px=round(float(peaks[0]),4),peak_y_px=round(float(peaks[1]),4),
                peak_px=round(float(peaks[2]),4),peak_unit_pct=round(100*float(peaks[2])/unit,3),
                peak_time_s=round(int(values[:,2].argmax())/fps,3),
                guard_px=round(peak_guard,5),stop_peak_px=round(float(tail.max()),5),
                threshold_px=round(.005*unit,4),settle_ms=round(settle*1000/fps) if settle<len(tail) else None,
                residual_px=round(float(tail[-1]),6))


def save(folder,data):
    (folder/"chest-motion.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


def audit(manifest,lib):
    from calibrate_motion import FPS,STOP,simulate
    folder=manifest.parent
    model=Runtime(lib,manifest)
    limits={k:tuple(map(float,row)) for k,row in zip(model.ids,zip(model.low,model.base,model.high))}
    groups=read(folder/model.refs["Physics"])["PhysicsSettings"]
    groups=[g for g in groups if any(item["Destination"]["Id"].startswith(("ParamBody","ParamCloth"))
                                    for item in g["Output"])]
    frames,_=simulate(groups,limits)
    result=measure(model,read(folder/"rig.json"),frames,FPS,STOP)
    save(folder,result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path,nargs="+")
    parser.add_argument("--lib",type=Path,default=ROOT/".venv/psm.dll")
    args=parser.parse_args()
    for m in args.manifest:
        print(m,audit(m,args.lib))
