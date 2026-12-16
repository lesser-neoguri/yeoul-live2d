"""Fit per-output gains on the compiled portrait using the local preview solver."""
import argparse
import json
from pathlib import Path

import numpy as np

from validate_hair import ROOT, Runtime, Pendulum, binding, canvas_point, envelope, read
from hair_dynamics import POWER, own_channels


FPS=60
STOP=4.2


def exercise(t):
    # Slow turn, reversal with a hard stop, diagonal bow, blink and recovery.
    yaw=envelope(t,[(0,0),(.85,25),(1.16,25),(1.54,-27),(2.17,-27),(2.8,18),(3.37,18),(STOP,0)])
    pitch=envelope(t,[(0,0),(.82,8),(1.6,-7),(2.17,0),(2.77,-26),(3.32,-26),(3.8,9),(STOP,0)])
    lid=envelope(t,[(0,1),(.96,1),(1.04,0),(1.10,0),(1.23,1)])
    return dict(ParamAngleX=yaw,ParamAngleY=pitch,ParamAngleZ=-.57*yaw,
                ParamBodyAngleX=.23*yaw,ParamBodyAngleY=.24*pitch,ParamBodyAngleZ=-.18*yaw,
                ParamBodyShift=.022*yaw,ParamBodySway=.013*yaw,ParamEyeLOpen=lid,ParamEyeROpen=lid)


def simulate(settings,limits):
    chains=[Pendulum(g,limits) for g in settings]
    frames,rows=[],[]
    for i in range(6*FPS+1):
        v={k:x for k,x in exercise(i/FPS).items() if k in limits}
        raw={}
        for chain in chains:
            chain.step(v,raw)
        frames.append(v)
        rows.append(raw)
    return frames,{key:np.array([r[key] for r in rows]) for key in rows[0]}


def profile(raw,keys):
    if not keys:
        return {}
    values=np.column_stack([raw[k] for k in keys])
    peaks=np.abs(values).max(axis=0)
    stop=round(STOP*FPS)
    rest=values[stop:]
    unsettled=np.flatnonzero(np.abs(rest).max(axis=1)>.02)
    vel=np.diff(values,axis=0)*FPS
    return dict(outputs=len(keys),median_peak=round(float(np.median(peaks)),5),
                maximum=round(float(peaks.max()),5),clipped_samples=int((np.abs(values)>=1.).sum()),
                peak_speed_per_s=round(float(abs(vel).max()),3),
                peak_accel_per_s2=round(float(abs(np.diff(vel,axis=0)).max()*FPS),3),
                rebound_peak=round(float(np.abs(rest[1:]).max()),5),
                settle_ms=round(1000*(1+int(unsettled[-1]))/FPS) if len(unsettled) else 0,
                residual=round(float(abs(rest[-1]).max()),6))


def gain(raw,target):
    peak=float(abs(raw).max())
    if peak<1e-5:
        return 1.
    # Bound normal boosts, but always leave margin for unseen tracking inputs.
    return float(min(.88/peak,np.clip(target/peak,.68,1.55)))


def sampler(model,info,locks):
    """Bind the authored guides once in the actual neutral mesh, including roll."""
    names={n.removeprefix("Mesh_"):i for i,n in enumerate(model.names)}
    model.pose({})
    ppu=model.ppu.value
    ids,weights=[],[]
    offsets=np.cumsum([0]+[len(x) for x in model.xy])
    fallback=0
    for lock in locks:
        i=names[lock["name"]]
        xy=model.xy[i]*[ppu,-ppu]+list(model.origin)
        for point in lock["guide"]:
            target=canvas_point(info,point)
            hit=binding(xy,model.idx[i],target)
            if hit is None:
                # Portions of a traced centreline can pass through empty space.
                # Report these nearest-vertex measurements explicitly.
                hit=np.repeat(np.linalg.norm(xy-target,axis=1).argmin(),3),[1.,0.,0.]
                fallback+=1
            ids.append(offsets[i]+hit[0])
            weights.append(hit[1])
    ids,weights=np.asarray(ids),np.asarray(weights)
    def samples(frame):
        model.pose(frame)
        pts=np.concatenate(model.xy)[ids]
        return np.einsum("ij,ijk->ik",weights,pts).reshape(len(locks),-1,2)*ppu
    return samples,fallback


def branch_levels(locks,branches):
    parent = {p["name"]:p.get("branch_of") for p in locks}
    groups = {}
    for i in branches:
        seen = set()
        name = locks[i]["name"]
        while name in parent:
            if name in seen:
                raise ValueError("Cyclic strand attachment: "+name)
            seen.add(name)
            name = parent[name]
        groups.setdefault(len(seen),[]).append(i)
    return groups.values()


def geometry(sample,frames,locks):
    # Hold projection and the whole depth group constant to isolate strand flex.
    channels={k for l in locks for k in own_channels(l)}
    moving,still=[],[]
    for frame in frames[::3]:
        moving.append(sample(frame))
        still.append(sample({k:v for k,v in frame.items() if k not in channels}))
    moving,still=np.asarray(moving),np.asarray(still)
    delta=moving-still
    # Inherited motion translates the root of a branch. Compare that root to
    # the same pose driven by its parent alone.
    branches=[i for i,l in enumerate(locks) if l.get("branch_of")]
    if branches:
        # A deep child can have the same number of bindings as its parent
        # once attachments reach the key budget. Never mute a parent and
        # its child in the same reference frame.
        for group in branch_levels(locks,branches):
            own={k for i in group for k in own_channels(locks[i])}
            for j,frame in enumerate(frames[::3]):
                ref=sample({k:v for k,v in frame.items() if k not in own})
                delta[j,group,0]=moving[j,group,0]-ref[group,0]
    def length(x):
        return np.linalg.norm(np.diff(x,axis=2),axis=-1).sum(axis=2)
    strain=np.abs(length(moving)/np.maximum(length(still),1e-6)-1)
    root=np.linalg.norm(delta[:,:,0],axis=-1)
    tips=delta[:,:,-1]
    travel=np.linalg.norm(tips,axis=-1)
    velocity=np.diff(tips,axis=0)*(FPS/3)
    acceleration=np.diff(velocity,axis=0)*(FPS/3)
    bad=(strain.max(axis=0)>.055)|(root.max(axis=0)>.75)
    return dict(sample_hz=FPS//3,frames=len(moving),strands=len(locks),
                root_max_px=round(float(root.max()),4),arc_change_max=round(float(strain.max()),5),
                tip_median_peak_px=round(float(np.median(travel.max(axis=0))),3),
                tip_max_speed_px_s=round(float(np.linalg.norm(velocity,axis=-1).max()),2),
                tip_max_accel_px_s2=round(float(np.linalg.norm(acceleration,axis=-1).max()),2),
                residual_max_px=round(float(travel[-1].max()),4),
                outliers=[locks[i]["name"] for i in np.flatnonzero(bad)],
                violations={locks[i]["name"]:dict(strain=float(strain[:,i].max()),
                                                  root_px=float(root[:,i].max()))
                            for i in np.flatnonzero(bad)})


def limit_strands(locks,measurements,outputs):
    """Adjust each offending chain once, including its transmitted motion.

    The parent's translation is applied *before* the projection grid. Across
    cells this can stretch a short child even with its own pendulum at rest.
    Root drift, on the other hand, is measured with parent motion cancelled.
    """
    gains={}
    joints={k for p in locks for k in own_channels(p)}
    for result in measurements:
        for piece in locks:
            row=result["violations"].get(piece["name"])
            if not row:
                continue
            own=own_channels(piece)
            for key in set(piece.get("params",own)) & joints:
                ratio=max(row["strain"]/.055,row["root_px"]/.75 if key in own else 0.)
                if ratio>1.:
                    gains[key]=min(gains.get(key,1.),max(.30,.91/ratio))
    for key,factor in gains.items():
        outputs[key]["Scale"]=round(outputs[key]["Scale"]*factor,7)
    return gains


def calibrate(manifest,lib):
    folder=manifest.parent
    model=Runtime(lib,manifest)
    info=read(folder/"rig.json")
    path=folder/model.refs["Physics"]
    physics=read(path)
    groups=physics["PhysicsSettings"]
    limits={k:tuple(map(float,row)) for k,row in zip(model.ids,zip(model.low,model.base,model.high))}
    locks=[p for p in info["hair"] if not p["fixed"]]
    owner={k:p for p in locks for k in own_channels(p)}
    flow={k:g for g,pairs in info["flow"].items() for pair in pairs for k in pair}
    outputs={d["Destination"]["Id"]:d for g in groups for d in g["Output"]}
    report_path=folder/"motion-checks.json"
    if report_path.exists():
        for key,row in read(report_path)["channels"].items():
            outputs[key]["Scale"]=row["original"]
    before,raw=simulate(groups,limits)
    sets=dict(strands=list(owner),volume=list(flow),blink=["ParamEyeBounce"])
    if info.get("hair_rig_version",0)>=12:
        sets["bends"]=[k for k in outputs if k.startswith(("ParamLock","ParamTrail"))]
    if info.get("body_motion",{}).get("version",0)>=13:
        sets["body"]=[k for k in outputs if k.startswith("ParamBody") or k=="ParamClothHem"]
    fabric=info.get("body_motion",{}).get("fabric",{}).get("channels",{})
    fabric_keys=[k for pair in fabric.values() for k in pair]
    if fabric_keys:
        sets["fabric"]=fabric_keys
    def summary(data):
        return {k:profile(data,keys) for k,keys in sets.items()}
    report=dict(solver="local preview",fps=FPS,stop_s=STOP,before=summary(raw),channels={},issues=[])
    if locks:
        sample,fallback=sampler(model,info,locks)
        report["nearest_vertex_samples"]=fallback
        report["before"]["geometry"]=geometry(sample,before,locks)
    unit=info["body_motion"]["unit"]
    chest=(info.get("body_motion",{}).get("chest") or {}).get("channels",[])
    bends=[k for k in outputs if k.startswith(("ParamLock","ParamTrail"))]
    for k in [*owner,*flow,"ParamEyeBounce",*chest,*fabric_keys,*bends]:
        if k in fabric_keys:
            target=.72 if k.endswith("Drive") else .74
        elif k in bends:
            target=.69 if k.endswith("Drive") else .72
            if k.endswith("Tip") and info.get("hair_rig_version",0)>=13:
                target=.82
        elif k in chest:
            c=info["body_motion"]["chest"]["sides"][k[-2]]["compliance"]
            target=.52+.16*c
        elif k in owner:
            p=owner[k]
            visible=.65+.35*np.clip(p.get("exposure",1.),0,1)
            target=visible*(.29+.16*min(1.,p["arc_length"]/(2*unit)))
            if p.get("region")=="Fringe" and info.get("hair_rig_version",0)>=13:
                target*=1.37
            target*=1.+.56*p.get("free_end",0.)
            if p.get("branch_of") or p.get("interior"):
                target*=.78
        else:
            fringe=.62 if info.get("hair_rig_version",0)>=13 else .46
            target={"Rear":.68,"Side":.57,"Fringe":fringe}.get(flow.get(k),.67)
        channel=outputs[k]
        report["channels"][k]=dict(original=channel["Scale"],peak=round(float(abs(raw[k]).max()),6))
        channel["Scale"]=round(channel["Scale"]*gain(raw[k],target),7)
    report["attenuation"]=[]
    for attempt in range(5):
        frames,measured=simulate(groups,limits)
        after=report["after"]=summary(measured)
        if not locks:
            break
        result=after["geometry"]=geometry(sample,frames,locks)
        checks=[result]
        # Runtime sliders and VTS presets can enable full gain long after
        # export. Check that pose, including the same reversals and nods.
        if POWER in limits and info.get("hair_power")!=100:
            checks.append(geometry(sample,[{**f,POWER:100.} for f in frames],locks))
        after["maximum_power_geometry"]=checks[-1]
        if not any(g["outliers"] for g in checks) or attempt==4:
            break
        report["attenuation"].append(limit_strands(locks,checks,outputs))
    report["passes"]=attempt+1
    from portrait_response import measure
    report["response"] = measure(model, info, frames, FPS, STOP)
    if report["response"].get("jaw_peak_px", 0.) > .015:
        report["issues"].append("jaw moved with secondary controls")
    if info.get("body_motion",{}).get("chest"):
        import portrait_chest
        local=portrait_chest.measure(model,info,frames,FPS,STOP)
        portrait_chest.save(folder,local)
        report["chest_motion"]=local
        report["issues"].extend(local.get("issues",[]))
    if locks and any(g["outliers"] for g in checks):
        report["issues"].append("strand attachment or stretch")
    if any(after[k].get("clipped_samples") for k in sets):
        report["issues"].append("physics clipping")
    if any(after[k].get("residual",0)>.035 for k in sets):
        report["issues"].append("delayed settling")
    for k,row in report["channels"].items():
        row.update(scale=outputs[k]["Scale"],adjusted_peak=round(float(abs(measured[k]).max()),6))
    for dest,data in ((path,physics),(report_path,report)):
        dest.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    print("Calibrated",len(report["channels"]),"channels",report["after"],report["issues"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--lib",type=Path,default=ROOT/".venv/psm.dll")
    args=parser.parse_args()
    calibrate(args.manifest,args.lib)
