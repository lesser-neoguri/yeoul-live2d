"""Run pose, channel and clipping checks on an exported automatic portrait rig."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from validate import ROOT, Runtime


def expects_topwear(run):
    """Catch missing source layers too, including older exports without a flag."""
    sidecar = run/"portrait.psd.json"
    if not sidecar.is_file():
        return False
    parts = json.loads(sidecar.read_text(encoding="utf8"))["parts"]
    if "topwear" in parts:
        return True
    sys.path.insert(0, str(ROOT/"tools"))
    from portrait_outfit import find_missing
    return find_missing(run, parts) is not None


def face_parallax(screen, names):
    """Signed offsets along the eye chord, independent of painted roll/zoom."""
    if not {"whiteL","whiteR"} <= names.keys():
        return {}
    a,b = [screen(part).mean(axis=0) for part in ("whiteL","whiteR")]
    if b[0] < a[0]:
        a,b = b,a
    chord = b-a
    length2 = chord @ chord
    if length2 < 1.e-8:
        return {}
    offsets = {}
    for part in ("nose", "mouthOpen"):
        if part in names:
            delta = screen(part).mean(axis=0)-(a+b)*.5
            offsets[part] = round(float(delta @ chord/length2),5)
    return offsets


def shape_drift(model,names,info):
    """Measure shape independently of translation, scale and head rotation.

    Follow the same lower jaw triangles and full iris vertices in 65 views.
    RMS is the remaining jaw change after a least-squares similarity fit.
    The singular-value ratio reports directional stretching of each iris.
    """
    surface=info.get("face_surface")
    if not surface or not {"jaw","irisL","irisR"}<=names.keys():
        return None
    hold=dict(ParamMouthOpenY=0,ParamEyeLOpen=1.,ParamEyeROpen=1.)
    model.pose(hold)
    def screen(name):
        return model.xy[names[name]].astype(float)*[model.ppu.value,-model.ppu.value]+model.origin[:]
    jaw=screen("jaw")
    matrix=info.get("head_to_canvas")
    local=jaw if matrix is None else (jaw-np.array(matrix)[:,2])@np.linalg.inv(np.array(matrix)[:,:2]).T
    cx,cy=surface["center"]
    rx,ry=surface["radii"]
    # Use a common set of normalized probes even if mesh density changes.
    from validate_hair import binding
    anchors=[]
    for y,width in ((.56,.61),(.68,.49),(.80,.31),(.9,.16)):
        for x in np.linspace(-width,width,9):
            hit=binding(local,model.idx[names["jaw"]],np.array([cx+x*rx,cy+y*ry]))
            if hit is not None:
                anchors.append(hit)
    if len(anchors)<4:
        return None
    indices,weights=map(np.asarray,zip(*anchors))
    def sample(vertices):
        return np.einsum("ij,ijk->ik",weights,vertices[indices])
    def center(q):
        return q-q.mean(axis=0)
    base=center(sample(jaw))
    parallax={}
    eye={s:np.linalg.pinv(center(screen("iris"+s))) for s in "LR"}
    peak={"L":1.,"R":1.}
    worst=0.
    for ax,ay in product(range(-30,31,5),range(-30,31,15)):
        model.pose(dict(hold,ParamAngleX=ax,ParamAngleY=ay))
        if ay==0:
            parallax[str(ax)] = face_parallax(screen,names)
        current=center(sample(screen("jaw")))
        u,s,v=np.linalg.svd(base.T@current)
        rot=u@v
        residual=current-(base@rot)*(s.sum()/(base*base).sum())
        worst=max(worst,np.sqrt((residual**2).sum(axis=1).mean()))
        for side,basis in eye.items():
            singular=np.linalg.svd(basis@center(screen("iris"+side)),compute_uv=False)
            peak[side]=max(peak[side],float(singular[0]/max(singular[1],1.e-9)))
    model.pose({})
    return dict(poses=65,jaw_samples=len(anchors),jaw_rms_peak_px=round(float(worst),4),
                offsets_in_eye_spacings=parallax,
                jaw_rms_face_fraction=round(float(worst/(2*rx)),6),
                iris_stretch_peak={side:round(value,4) for side,value in peak.items()})


def face_anchor_drift(model, names):
    """Track the same skin triangle under each feature in the exported rig.

    Hold the expression fixed. Report the separation in source pixels as a
    diagnostic, not a hard rejection of a stylised asymmetric painting.
    """
    from validate_hair import binding
    expression = dict(ParamMouthOpenY=.65,ParamEyeLOpen=1.,ParamEyeROpen=1.)
    model.pose(expression)
    jaw = names["jaw"]
    anchors = {}
    for name in ("whiteL","whiteR","nose","mouthOpen"):
        if name not in names:
            continue
        center = model.xy[names[name]].mean(axis=0)
        point = binding(model.xy[jaw],model.idx[jaw],center)
        if point is not None:
            anchors[name] = point
    peak = {name:0. for name in anchors}
    for yaw,pitch in product(range(-30,31,5),[-30,-15,0,15,30]):
        model.pose(dict(expression,ParamAngleX=yaw,ParamAngleY=pitch))
        for name,(indices,weights) in anchors.items():
            center = model.xy[names[name]].mean(axis=0)
            delta = center-weights@model.xy[jaw][indices]
            peak[name] = max(peak[name],float(np.linalg.norm(delta)*model.ppu.value))
    model.pose({})
    return {k:round(d,3) for k,d in peak.items()}


def check_skeleton(moc, stance, layers, names):
    ids = moc["deformer_src.id"]
    for grid, expected in stance["grids"].items():
        index = ids.index(grid)
        binding = moc["deformer_src.binding_idx"][index]
        start = moc["binding_src.key_table_idx_off"][binding]
        count = moc["binding_src.key_table_idx_len"][binding]
        actual = [moc["param_src.id"][j] for j in moc["key_table_idx_src.idx"][start:start+count]]
        if actual != expected:
            raise ValueError(f"Missing controls on {grid}")
        parent = moc["deformer_src.parent_deformer_idx"][index]
        if grid == "BodyStance" or grid.startswith("Shoulder"):
            target = -1
        elif grid in ("Chest","ChestR") and "ChestL" in ids:
            target = ids.index("ChestR" if grid=="Chest" else "ChestL")
        elif grid in ("ChestL","Chest") and "CoatCarry" in stance["grids"]:
            target=ids.index("CoatCarry")
        elif grid == "BodySpine":
            target = ids.index("BodyStance")
        elif grid=="ClothDrape" and "ClothCarry" in stance["grids"]:
            target=ids.index("ClothCarry")
        elif grid=="ArmR" and stance["arms"].get("R",{}).get("linked"):
            target=ids.index("ArmL")
        elif grid.startswith("Arm") and "Shoulder"+grid[-1] in ids:
            target = ids.index("Shoulder"+grid[-1])
        else:
            target = ids.index("BodySpine")
        if parent != target:
            raise ValueError(f"Wrong parent on {grid}")
    for name, layer in layers.items():
        grid = layer.get("body_grid")
        if grid and moc["art_mesh_src.parent_deformer_idx"][names[name]] != ids.index(grid):
            raise ValueError(f"Detached body mesh {name}")


def body_follow(model, stance, physics):
    """Exercise the actual physics outputs through a turn, stop, bow and recovery."""
    from calibrate_motion import simulate
    limits = {k:tuple(map(float,r)) for k,r in zip(model.ids,zip(model.low,model.base,model.high))}
    required = {"ParamBodyRibLag","ParamBodyHipLag"}
    if stance.get("chest"):
        required.update(stance["chest"].get("channels",("ParamBodyChestX","ParamBodyChestY")))
    if stance["hem"]:
        required.add("ParamClothHem")
    for side in stance["arms"]:
        required.update(("ParamBodyArm"+side,"ParamBodyElbow"+side))
    for pair in stance.get("fabric",{}).get("channels",{}).values():
        required.update(pair)
    groups = [g for g in physics["PhysicsSettings"]
              if any(o["Destination"]["Id"] in required for o in g["Output"])]
    frames, raw = simulate(groups,limits)
    for key in required:
        if key not in raw or not np.isfinite(raw[key]).all() or max(abs(raw[key])) < .001:
            raise ValueError(f"Inactive body channel {key}")
    return frames[::3]


def grips(model, names, neutral, stance):
    from validate_hair import binding
    for side, arm in stance.get("arms",{}).items():
        if arm.get("behind_skirt"):
            # Check compiled draw order, including the mesh cut off the arm
            # by the cloth pass. A later palm promotion must not undo it.
            hand = "handwear-r" if side == "L" else "handwear-l"
            if arm.get("contact") or hand not in names or "bottomwear" not in names:
                raise ValueError("Invalid rear arm binding on "+side)
            panels = ["bottomwear", "legwear"] if arm.get("behind_legs") else ["bottomwear"]
            front = min(model.order[names[n]] for n in panels)
            for name in (hand, "ClothSleeve"+side, "ClothSleeveCap"+side, "ContactHand"+side):
                if name in names and model.order[names[name]] >= front:
                    raise ValueError("Hidden arm crosses the skirt on "+name)
            continue
        if not arm.get("contact"):
            continue
        xy = (arm["contact"]-np.array(model.origin))/[model.ppu.value,-model.ppu.value]
        pair = []
        palm="ContactHand"+side
        hand=palm if palm in names else ("handwear-r" if side=="L" else "handwear-l")
        for name in (hand, arm.get("contact_panel", "bottomwear")):
            # A forearm crossing the waist places the original cloth
            # under the sleeve. Its front mesh has no triangles at the cut.
            candidates=(name,"CoatUnderSleeve") if name=="topwear" else (name,)
            anchor=None
            for candidate in candidates:
                if candidate in names:
                    i=names[candidate]
                    anchor=binding(neutral[i],model.idx[i],xy)
                    if anchor is not None:
                        break
            if anchor is None:
                raise ValueError("Missing hand/garment contact on "+name)
            pair.append((i,*anchor))
        yield pair


def palm_check(model, names, neutral, stance):
    """Probe a registered knuckle in the actual mesh, including both gesture extremes."""
    from validate_hair import binding
    fabric = (stance or {}).get("fabric", {})
    records = fabric.get("palm_support", {})
    if not records:
        return {}
    result = {}
    scale = np.array([model.ppu.value, -model.ppu.value])
    clothing = [i for name,i in names.items()
                if name.startswith("topwear") or name in fabric.get("cords", ())]
    for side, record in records.items():
        name = record["mesh"]
        if name not in names or not clothing or record["observed"] < 12:
            raise ValueError("Missing front hand or garment for "+side)
        i = names[name]
        point = (record["probe"]-np.array(model.origin))/scale
        anchor = binding(neutral[i], model.idx[i], point)
        if anchor is None:
            raise ValueError("Unbound palm sample on "+name)
        triangle, weights = anchor
        travel = []
        for sign in (0, -1, 1):
            drive = {"ParamBodyArm"+side: sign, "ParamBodyElbow"+side: sign,
                     "ParamGesture"+side: sign, "ParamBodyAngleX": 10*sign,
                     "ParamBodySway": -sign}
            model.pose({k:v for k,v in drive.items() if k in model.index})
            if model.order[i] <= max(model.order[clothing]) or model.opacity[i] < .985:
                raise ValueError("Palm hidden by its garment on "+name)
            delta = (weights@model.xy[i][triangle]-point)*scale
            travel.append(float(np.linalg.norm(delta)))
        if not np.isfinite(travel).all() or travel[0] > .05:
            raise ValueError("Invalid palm transport on "+name)
        result[side] = dict(mesh=name, samples=len(travel), peak_px=round(max(travel), 4))
    model.pose({})
    return result


def linked_arm_check(model,names,neutral,stance):
    """Probe actual sleeve motion at the elbows and the shared wrist seam."""
    arms=(stance or {}).get("arms",{})
    if not arms.get("L",{}).get("linked"):
        return {}
    slots=[names[arms["L"]["linked"]]]
    slots.extend(names[k] for k in ("ClothSleeveL","ClothSleeveR") if k in names)
    ppu=model.ppu.value
    ref=np.concatenate([neutral[i] for i in slots])
    pos=ref*[ppu,-ppu]+model.origin[:]
    def sample(point):
        return np.argsort(np.linalg.norm(pos-point,axis=1))[:3]
    probes={k:sample(v["elbow"]) for k,v in arms.items()}
    wrists=np.concatenate([sample(a["wrist"]) for a in arms.values()])
    result={}
    for side,other in (("L","R"),("R","L")):
        for key in ("ParamBodyArm"+side,"ParamBodyElbow"+side):
            model.pose({key:1.})
            diff=np.linalg.norm(np.concatenate([model.xy[i] for i in slots])-ref,axis=1)*ppu
            own=float(diff[probes[side]].mean())
            far=float(diff[probes[other]].max())
            wrist=float(diff[wrists].max())
            result[key]=dict(own_px=round(own,4),opposite_px=round(far,4),wrist_px=round(wrist,4))
            if own<.008*stance["unit"] or far>.20*own or wrist>.25*own:
                raise ValueError(f"Linked sleeve control {key} failed: {result[key]}")
    model.pose({})
    return result


def cheek_check(model,names,neutral,stance):
    """Measure slip at the same barycentric point on the compiled hand and jaw."""
    from validate_hair import binding
    samples={}
    for side,arm in (stance or {}).get("arms",{}).items():
        if not arm.get("cheek"):
            continue
        uv=(arm["cheek"]-np.array(model.origin))/[model.ppu.value,-model.ppu.value]
        anchors=[]
        for name in ("jaw","handwear-"+("r" if side=="L" else "l")+"-touch"):
            i=names[name]
            anchor=binding(neutral[i],model.idx[i],uv)
            if anchor is None:
                raise ValueError("Invalid hand to cheek registration")
            anchors.append((i,*anchor))
        errors={}
        for key,limit in (("Angle",30),("BodyAngle",10)):
            gaps=[]
            for values in product((-limit,0,limit),repeat=3):
                model.pose({"Param"+key+axis:v for axis,v in zip("XYZ",values)})
                a,b=[w@model.xy[i][index] for i,index,w in anchors]
                gaps.append(float(np.linalg.norm(a-b)*model.ppu.value))
            errors[key]=dict(poses=len(gaps),max_px=max(gaps),mean_px=float(np.mean(gaps)))
            if max(gaps)>.055*stance["unit"]:
                raise ValueError(f"Cheek contact drift {max(gaps):.2f}px on {side}")
        samples[side]=errors
    model.pose({})
    return samples


def neckline_check(model,names,neutral,stance):
    """Measure jaw clearance normal to the moving shoulder line on the compiled rig."""
    if not stance or not stance.get("collar"):
        return None
    from portrait_body import NeckFit
    from validate_hair import binding
    fit=NeckFit(**stance["collar"])
    scale=np.array([model.ppu.value,-model.ppu.value])
    def locate(keys,point):
        uv=(point-np.array(model.origin))/scale
        for k in keys:
            i=names[k]
            b=binding(neutral[i],model.idx[i],uv)
            if b is not None:
                return i,*b
    jaw=locate(["jaw"],[fit.x,fit.chin])
    anchors=[jaw]
    tops=[n for n in names if n.startswith("topwear")]
    for x,y in fit.shoulders:
        y+=.03*fit.lower_face
        anchors.append(locate(tops,[x,y-fit.raise_collar(x,y,stance["waist"])]))
    if not all(anchors):
        return dict(measured=False)
    def gap(pose):
        model.pose(pose)
        c,l,r=[(w@model.xy[i][ids])*scale for i,ids,w in anchors]
        axis=r-l
        return float(np.dot((l+r)*.5-c,[-axis[1],axis[0]])/max(1.,np.linalg.norm(axis)))
    rest=gap({})
    checks=[gap(dict(ParamAngleX=x,ParamAngleY=y)) for x,y in product((-30,0,30),repeat=2)]
    model.pose({})
    extension=max(checks)-rest
    if extension>.16*fit.lower_face:
        raise ValueError(f"Head rotation extended the visible neck by {extension:.1f}px")
    return dict(measured=True,poses=len(checks),neutral_px=round(rest,2),
                minimum_px=round(min(checks),2),maximum_px=round(max(checks),2),
                extension_px=round(extension,2))


def fabric_check(model,names,neutral,stance,sweep):
    """Check actual cloth vertices against the body at rest and at both extremes."""
    fabric=(stance or {}).get("fabric")
    if not fabric or not fabric["meshes"]:
        return {}
    ppu=model.ppu.value
    protected=[i for n,i in names.items() if n in
               ("neck","jaw","legwear","footwear","handwear-r","handwear-l","handwear",
                "ContactHandL","ContactHandR","objects")]
    result={}
    for region,keys in fabric["channels"].items():
        active=[names[n] for n,layer in fabric["meshes"].items() if layer==region]
        peak=guard=0.
        for a,b in product((-1,1),repeat=2):
            values=dict(zip(keys,(a,b)))
            if "ParamClothPower" in model.index:
                # The exported default may be 0. Test both endpoint settings,
                # including the actual cloth vertices on the compiled model.
                values["ParamClothPower"]=0.
                sweep(values,active)
                if any(np.linalg.norm(model.xy[i]-neutral[i],axis=1).max()*ppu>.015 for i in active):
                    raise ValueError("Cloth power zero moved "+region)
                values["ParamClothPower"]=100.
            sweep(values,active)
            def distance(i):
                return float(np.linalg.norm(model.xy[i]-neutral[i],axis=1).max()*ppu)
            peak=max(peak,*map(distance,active))
            guard=max([guard,*map(distance,protected)])
        if peak<.001*stance["unit"] or guard>.01:
            raise ValueError(f"Invalid garment response on {region}: {peak:.4f}, body {guard:.4f} px")
        result[region]=dict(peak_px=round(peak,4),guard_px=round(guard,5),
                            vertices=sum(len(neutral[i]) for i in active))
    model.pose({})
    return result


def chest_check(model,stance,neutral,clothes,sweep):
    """Probe the mesh in canvas space, including the strip near the cut edge."""
    if not stance or not stance.get("chest"):
        return None
    fit=stance["chest"]
    ppu=model.ppu.value
    keys=fit.get("channels",["ParamBodyChestX","ParamBodyChestY"])
    spans=[]
    for key in keys:
        axis=int(key.endswith("Y"))
        ends=[]
        for sign in (-1,1):
            model.pose({key:sign})
            ends.append(np.concatenate([model.xy[i][:,axis] for i in clothes]))
        delta=float(abs(ends[1]-ends[0]).max()*ppu)
        if delta<.01*fit["scale"]:
            raise ValueError("Missing chest deformation on "+key)
        spans.append(round(delta,3))
    poses=0
    for values in product((-1,1),repeat=len(keys)):
        for turn,breath in product((-10,0,10),(0,1)):
            sweep(dict(zip(keys,values),ParamBodyAngleX=turn,ParamBreath=breath),clothes)
            poses+=1
    cut_span=None
    if stance.get("cropped"):
        xy=np.concatenate([neutral[i] for i in clothes])
        y=model.origin[1]-xy[:,1]*ppu
        bottom=y>y.max()-.09*stance["unit"]
        positions=[]
        for sign in (-1,1):
            model.pose({"ParamBodyShift":.55*sign,"ParamBodySway":.55*sign})
            positions.append(np.concatenate([model.xy[i][:,0] for i in clothes])[bottom])
        cut_span=round(float(np.median(abs(positions[0]-positions[1]))*ppu),3)
        if cut_span<.1*stance["unit"]:
            raise ValueError("Cropped shirt is pinned to the canvas")
    model.pose({})
    return dict(poses=poses,x_span_px=max(spans[::2]),y_span_px=max(spans[1::2]),
                channels=dict(zip(keys,spans)),cut_span_px=cut_span)


def check_recovered_pose(model,names,info):
    """Check actual paint visibility and binocular motion in the exported rig."""
    side=info.get("recovered_eye")
    if not side:
        return None
    model.pose({})
    for key in info.get("cheek_contacts",[]):
        index=names[key+"-touch"]
        if model.opacity[index]<.99 or model.order[index]<=max(
                model.order[i] for name,i in names.items() if name=="jaw" or name.startswith("FrontHair")):
            raise ValueError("Touching hand hidden by face or hair")
    shut,open_side=("R","L") if side=="l" else ("L","R")
    for k in ("white","iris","lash"):
        if model.opacity[names[k+shut]]>.01 or model.opacity[names[k+open_side]]<.99:
            raise ValueError("Source wink lost at rest")
    if model.opacity[names["blink"+shut]]<.99:
        raise ValueError("Missing painted eyelid at rest")
    offsets=[]
    for gaze in (-1,0,1):
        model.pose(dict(ParamEyeLOpen=1,ParamEyeROpen=1,ParamEyeBallX=gaze))
        if model.opacity[names["blink"+shut]]>.01 or model.opacity[names["iris"+shut]]<.99:
            raise ValueError("Recovered eye overlaps the painted wink")
        def span(name):
            pts=model.xy[names[name]]
            return (pts.min(0)+pts.max(0))*.5,np.ptp(pts,axis=0)
        a,b=[span("white"+s)[0] for s in "LR"]
        axis=(b-a)/max(1e-8,np.linalg.norm(b-a))
        row=[]
        for s in "LR":
            eye,size=span("white"+s)
            lens,_=span("iris"+s)
            row.append(float((lens-eye)@axis/max(1e-8,size[0])))
        offsets.append(row)
    model.pose({})
    divergence=max(abs(a-b) for a,b in offsets)
    if divergence>.14 or np.min(np.diff(offsets,axis=0))<=0:
        raise ValueError("Recovered eye moves out of alignment")
    return dict(painted_lid=side, samples=len(offsets), peak_gaze_difference=round(divergence,4))


def foundation_order(names,order,design):
    if not (design or {}).get("bound"):
        return
    if "fittedTorso" not in names:
        raise ValueError("Missing fitted torso")
    core=order[names["fittedTorso"]]
    for name,i in names.items():
        if name.startswith(("CoatUnder","ClothSleeve","topwear","bottomwear")) and order[i]<=core:
            raise ValueError(f"Garment {name} hidden by the fitted torso")


def bound_channels(moc,index):
    """Resolve an actual mesh or warp binding, independently of rig.json."""
    start=moc["binding_src.key_table_idx_off"][index]
    count=moc["binding_src.key_table_idx_len"][index]
    return [moc["param_src.id"][j] for j in moc["key_table_idx_src.idx"][start:start+count]]


def branch_bindings(moc, owner, piece, warp, stem):
    """Check the shared joint and return only the channels on the ArtMesh."""
    from hair_dynamics import POWER
    name=piece["name"]
    invalid="Broken branch attachment: "+name
    if (owner<0 or not piece.get("branch_of") or not name.startswith("BackHair")
            or moc["deformer_src.id"][owner]!="Joint_"+name or moc["deformer_src.type"][owner]!=0):
        raise ValueError(invalid)
    parent=moc["deformer_src.parent_deformer_idx"][owner]
    index=moc["deformer_src.local_idx"][owner]
    if (parent<0 or moc["deformer_src.id"][parent]!="Arc_"+stem or index<0
            or moc["warp_src.binding_idx"][index]!=moc["deformer_src.binding_idx"][owner]):
        raise ValueError(invalid)
    joint=bound_channels(moc,moc["warp_src.binding_idx"][index])
    dims=[moc["warp_src.col"][index],moc["warp_src.row"][index]]
    local=list(piece["own_params"])
    params=piece["params"]
    if POWER in params:
        local.append(POWER)
    inherited=[p for p in params if p not in local]
    if (not inherited or joint!=warp["params"] or dims!=warp["cells"]
            or any(n<1 or n>128 for n in dims)
            or joint not in (inherited,inherited+[POWER])
            or (POWER in joint and POWER not in local)
            or params!=piece["own_params"]+inherited+([POWER] if POWER in local else [])):
        raise ValueError(invalid)
    return local


def check(lib, manifest):
    model = Runtime(lib, manifest)
    info = json.loads((manifest.parent/"rig.json").read_text(encoding="utf-8"))
    physics = json.loads((manifest.parent/model.refs["Physics"]).read_text(encoding="utf-8"))
    names = {n[5:]:i for i,n in enumerate(model.names)}
    model.pose({})
    foundation_order(names,model.order,info.get("body_design"))
    clothes = [i for name,i in names.items() if name.startswith("topwear")]
    if not clothes and (info.get("topwear_expected") or expects_topwear(manifest.parent.parent)):
        raise ValueError("Missing upper garment in the runtime model")
    if clothes:
        rear = [i for name,i in names.items() if name.startswith("BackHair")]
        if min(model.order[clothes]) <= max(model.order[rear], default=-1):
            raise ValueError("Upper garment hidden behind back hair")
        fit=info.get("body_motion",{}).get("chest") or {}
        surface=fit.get("surface")
        hidden=set()
        if surface:
            rim=[names[n] for n in surface["returns"]]
            front=names[surface["front"]]
            hidden=set(rim)
            if (len(hidden)!=2 or max(model.opacity[rim])>.001 or
                    max(model.order[rim])>=model.order[front]):
                raise ValueError("The two returns must be hidden behind the neutral front")
            for yaw in (-10.,-5.,5.,10.):
                model.pose({"ParamBodyAngleX":yaw})
                expected=np.clip(np.array([yaw,-yaw])/1.15,0.,1.)
                if (not np.allclose(model.opacity[rim],expected,atol=.01) or
                        min(model.opacity[[front,names["topwear"]]])<.99):
                    raise ValueError(f"Incorrect side exposure at {yaw}")
            model.pose({})
        if min(model.opacity[i] for i in clothes if i not in hidden) < .99:
            raise ValueError("Upper garment invisible at rest")
    for obj,mask in [("irisL","whiteL"),("irisR","whiteR"),("teeth","mouthOpen"),("tongue","mouthOpen")]:
        if model.masks[names[obj]] != [names[mask]]:
            raise ValueError(f"Missing {mask} mask on {obj}")
    pieces = [s for s in info["hair"] if not s["fixed"]]
    from hair_dynamics import own_channels
    expected = [channel for piece in pieces for channel in own_channels(piece)]
    outputs = [dest["Destination"]["Id"] for g in physics["PhysicsSettings"] for dest in g["Output"]
               if dest["Destination"]["Id"].startswith("ParamHair")]
    if (len(set(expected))!=len(expected) or sorted(outputs)!=sorted(expected)
            or len(expected)!=info.get("hair_joints",len(pieces)*2)):
        raise ValueError("Expected a unique physics output for every hair joint")
    if info.get("hair_rig_version",0)>=14:
        paths = {tuple(o["Destination"]["Id"] for o in g["Output"]):g
                 for g in physics["PhysicsSettings"]}
        for piece in pieces:
            own=tuple(piece["own_params"])
            chain=paths.get(own)
            if (not 2<=len(own)<=5 or not chain or len(chain["Vertices"])!=len(own)+1
                    or [o["VertexIndex"] for o in chain["Output"]]!=list(range(1,len(own)+1))):
                raise ValueError("Invalid hair chain for "+piece["name"])
    neutral = [xy.copy() for xy in model.xy]
    casts = info.get("cast_shadows",{})
    if info.get("hair_rig_version",0) >= 7:
        from moc3.io import Moc3
        # Check the actual binding tables. A shadow covering only the fixed
        # root of a lock can have zero displacement on either tip channel.
        moc = Moc3.from_file(manifest.parent/model.refs["Moc"])
        parents = moc["art_mesh_src.parent_deformer_idx"]
        if list(moc["art_mesh_src.id"]) != list(model.names):
            raise ValueError("Unexpected runtime mesh order")
        def bindings(index):
            return bound_channels(moc,moc["art_mesh_src.binding_idx"][index])
        local_bindings={}
        if info.get("hair_rig_version",0)>=15:
            deformers=moc["deformer_src.id"]
            stems={p["name"] for p in pieces if not p.get("branch_of")}
            arcs=[key[4:] for key in deformers if key.startswith("Arc_")]
            if len(stems)!=info["hair_stems"] or sorted(stems)!=sorted(arcs):
                raise ValueError("A hair stem needs its own root deformer")
            warps=info.get("branch_warps",{})
            if (sorted(warps)!=sorted(k[6:] for k in deformers if k.startswith("Joint_"))
                    or not set(warps)<={p["name"] for p in pieces}):
                raise ValueError("Unregistered rear hair attachment")
            families={}
            for p in pieces:
                key=p["name"]
                stem=key if key in stems else families.get(p["branch_of"])
                owner=parents[names[key]]
                if not stem or stem!=p["family"] or owner<0:
                    raise ValueError("Missing hair stem: "+key)
                if key in warps:
                    local_bindings[key]=branch_bindings(moc,owner,p,warps[key],stem)
                elif deformers[owner]!="Arc_"+stem:
                    raise ValueError("Detached hair branch: "+key)
                if bindings(names[key])!=local_bindings.get(key,p["params"]):
                    raise ValueError("Hair stem binding mismatch: "+key)
                families[key]=stem
        if info.get("face_surface"):
            face_parent = moc["deformer_src.id"].index("Face")
            outline = info["face_surface"].get("outline")
            skin_parent = moc["deformer_src.id"].index("FaceContour") if outline else face_parent
            bridge_parent = (moc["deformer_src.id"].index("FaceBridge")
                             if info["face_surface"].get("model") in ("head_mesh_v2","head_mesh_v3") else face_parent)
            if outline:
                for parent in (skin_parent, face_parent, bridge_parent):
                    if (moc["deformer_src.parent_deformer_idx"][parent] != 0 or
                            moc["deformer_src.binding_idx"][parent] != moc["deformer_src.binding_idx"][face_parent]):
                        raise ValueError("Face and outline must share the neck and angle keys")
            for name, i in names.items():
                if name.startswith(("jaw","white","iris","lash","blink","brow","mouth","teeth",
                                    "tongue","lid","lip","pupil","eyeLight","tear","cheek","starEye","nose")):
                    anchor = skin_parent if name.startswith("jaw") else face_parent
                    if parents[i] != (bridge_parent if name=="nose" else anchor):
                        raise ValueError(f"Detached facial mesh: {name}")
                    if (outline or not name.startswith("jaw")) and set(bindings(i)) & {"ParamAngleX","ParamAngleY"}:
                        raise ValueError(f"Facial mesh applies the head angle twice: {name}")
        layers = {p["name"]:p for p in info["layers"]}
        if layers.keys() != names.keys():
            raise ValueError("Layer inventory differs from the runtime")
        if info.get("body_motion",{}).get("version",0)>=13:
            check_skeleton(moc,info["body_motion"],layers,names)
        if info.get("tail_knots"):
            cap = names["BackHairBase"]
            for side in "LR":
                prefix = "BackHair"+side
                root = names[prefix+"Base"]
                shade = names["capShade"+side]
                shafts = {idx for name,idx in names.items()
                          if name.startswith(prefix) and (name[len(prefix):].isdigit() or idx == root)}
                if len(shafts)<2 or set(model.masks[shade]) != shafts:
                    raise ValueError("Incorrect tail shadow receivers on "+side)
                if not max(model.order[list(shafts)]) < model.order[shade] < model.order[cap]:
                    raise ValueError("Tail shadow crosses the crown on "+side)
                if parents[shade] != parents[cap] or parents[cap] == parents[root]:
                    raise ValueError("Crown and tail need distinct rotation surfaces")
                for item in info["attachments"]:
                    if item["support"] != prefix+"Base":
                        continue
                    bow = names[item["name"]]
                    cast = names["bowShade"+side]
                    if not model.order[shade] < model.order[cast] < model.order[bow] < model.order[cap]:
                        raise ValueError("Bow cannot pass behind crown on "+side)
                    if (parents[bow] != parents[root] or parents[cast] != parents[root] or
                            set(model.masks[cast]) != shafts):
                        raise ValueError("Detached ribbon or shadow on "+side)
        for obj in names:
            if obj.startswith(("eyeLight","pupil","starEye")):
                if model.masks[names[obj]] != [names["white"+obj[-1]]]:
                    raise ValueError("Missing eye clip on "+obj)
        for shadow,owner in casts.items():
            is_face = shadow.startswith("fringeShadow")
            receiver = {names["jaw"]} if is_face else {j for k,j in names.items() if k.startswith("BackHair")}
            i = names[shadow]
            if set(model.masks[i]) != receiver or not 0 < model.opacity[i] < .30:
                raise ValueError("Incorrect shadow clipping or opacity on "+shadow)
            if not max(model.order[list(receiver)]) < model.order[i] < model.order[names[owner]]:
                raise ValueError("Shadow outside its caster/receiver pair on "+shadow)
            source = names[owner]
            if parents[i] != parents[source] or parents[i] < 0:
                raise ValueError("Detached shadow deformer on "+shadow)
            if (bindings(source) != local_bindings.get(owner,layers[owner]["params"]) or
                    bindings(i) != bindings(source)+["ParamAngleY"]):
                raise ValueError("Lost movement binding for "+shadow)
        del moc
        model.pose({"ParamAngleX":25})
        for shadow in casts:
            i = names[shadow]
            if np.allclose(model.xy[i],neutral[i],atol=1e-7):
                raise ValueError("Stationary shadow on head turn: "+shadow)
        model.pose({})
    fringe = info.get("fringe_params",[])
    flow = info.get("flow",{})
    layers = [pair for pairs in flow.values() for pair in pairs]
    if flow:
        all_channels = [c for pair in layers for c in pair]
        if len(set(all_channels)) != len(all_channels):
            raise ValueError("Duplicate group channel")
        for group,pairs in flow.items():
            for axis,channels in zip("XY", zip(*pairs)):
                groups = [g for g in physics["PhysicsSettings"] if
                          tuple(s["Destination"]["Id"] for s in g["Output"]) == channels]
                if len(groups)!=1 or not any(p["Source"]["Id"]=="ParamAngle"+axis and p["Type"]=="X"
                                             for p in groups[0]["Input"]):
                    raise ValueError(f"Missing transverse input on {group}/{axis}")
                for channel in channels:
                    model.pose({channel:1})
                    protected = ["jaw","whiteL","whiteR","FrontHairBase" if group=="Rear" else "BackHairBase"]
                    if any(not np.allclose(neutral[names[n]],model.xy[names[n]],atol=1e-6) for n in protected):
                        raise ValueError(f"{channel} moved unrelated geometry")
    if "fringeShadow" in names:
        shadow = names["fringeShadow"]
        if model.masks[shadow] != [names["jaw"]] or not 0 < model.opacity[shadow] < .30:
            raise ValueError("Fringe shadow is not translucent or not clipped to the face")
    if "hairShadow" in names:
        shadow = names["hairShadow"]
        backs = [i for k,i in names.items() if k.startswith("BackHair")]
        if not backs or set(model.masks[shadow]) != set(backs) or not 0 < model.opacity[shadow] < .30:
            raise ValueError("Hair shadow must be translucent and clipped to the rear locks")
        if not max(model.order[backs]) < model.order[shadow] < model.order[names["jaw"]]:
            raise ValueError("Hair shadow is not between the rear locks and head")
    for channel in fringe:
        targets = [dest for g in physics["PhysicsSettings"] for dest in g["Output"]
                   if dest["Destination"]["Id"] == channel]
        if len(targets) != 1:
            raise ValueError(f"Expected one physics output for {channel}")
        model.pose({channel:1})
        for fixed in ["jaw","whiteL","whiteR","BackHairBase"]:
            i = names[fixed]
            if not np.allclose(model.xy[i],neutral[i],atol=1e-6):
                raise ValueError(f"{channel} displaced {fixed}")
    for piece in pieces:
        i = names[piece["name"]]
        for channel in own_channels(piece):
            model.pose({channel:1})
            if np.allclose(model.xy[i],neutral[i],atol=1e-6):
                raise ValueError("No strand response for "+channel)
            if not np.allclose(model.xy[names["jaw"]],neutral[names["jaw"]],atol=1e-6):
                raise ValueError("Hair physics displaced the face")
    face = [i for name,i in names.items() if name.startswith(
        ("white","iris","lash","blink","brow","mouth","teeth","tongue","lid","lip",
         "pupil","eyeLight","tear","cheek","starEye","nose","jaw"))]
    def sweep(values, indices):
        state = model.pose(values)
        if not np.isfinite(state).all():
            raise ValueError("Invalid projected vertex")
        for i in indices:
            p = model.xy[i][model.idx[i]]
            ab, ac = p[:,1]-p[:,0],p[:,2]-p[:,0]
            if np.any(ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0] <= 0):
                raise ValueError(f"Collapsed or inverted triangle on {model.names[i]} at {values}")
    tests = [dict(ParamEyeLOpen=eye,ParamEyeROpen=eye,ParamEyeBallX=v,ParamEyeBallY=v)
             for eye,v in product([0,.045,.09,.12,.15,.22,.32,.52,.62,.85,1,1.2],[-1,0,1])]
    tests += [dict(ParamMouthOpenY=a,ParamMouthForm=b)
              for a,b in product([0,.055,.105,.15,.24,.35,.5,.65,.85,1],[-1,-.7,-.4,-.2,0,.45,1])]
    handoffs=0
    if info.get("hair_rig_version",0)>=10:
        mouth=[names[k] for k in ("mouth","mouthOpen","lipSmile") if k in names]
        for f in (-1,0,1):
            last=0.
            for a in (0,.055,.08,.09,.10,.11,.12,.13,.14,.16,.21,.25):
                model.pose(dict(ParamMouthForm=f,ParamMouthOpenY=a))
                opened=model.opacity[names["mouthOpen"]]
                if abs(float(model.opacity[mouth].sum())-1)>.002 or opened<last-.001:
                    raise ValueError("Discontinuous mouth handoff")
                last=opened
                handoffs+=1
        for s in "LR":
            iris=names["iris"+s]
            model.pose(dict(ParamEyeBounce=1.))
            if np.allclose(model.xy[iris],neutral[iris],atol=1.e-6):
                raise ValueError("Blink response missing on iris "+s)
        tests += [dict(ParamEyeLOpen=a,ParamEyeROpen=a,ParamEyeBounce=k)
                  for a,k in product((.09,.32,1.),(-1.,1.))]
    n = 0
    for x,y,pose in product(range(-30,31,5),[-30,-15,0,15,30],tests):
        sweep(dict(pose, ParamAngleX=x,ParamAngleY=y),face)
        n += 1
    rng = np.random.default_rng(51)
    all_meshes = range(len(model.names))
    poses = [dict(zip(model.ids,rng.uniform(model.low,model.high))) for _ in range(100)]
    expression_names = set()
    for expr in model.refs.get("Expressions",[]):
        preset = json.loads((manifest.parent/expr["File"]).read_text(encoding="utf-8-sig"))
        pose = {p["Id"]:p["Value"] for p in preset["Parameters"]}
        if expr["Name"] in expression_names or len(pose)!=len(preset["Parameters"]):
            raise ValueError("Duplicate expression or channel: "+expr["Name"])
        expression_names.add(expr["Name"])
        if not pose or set(pose)-model.index.keys():
            raise ValueError("Invalid expression "+expr["Name"])
        for key,value in pose.items():
            idx = model.index[key]
            if not model.low[idx]-1e-6 <= value <= model.high[idx]+1e-6:
                raise ValueError("Expression out of range: "+expr["Name"]+"/"+key)
        for yaw,pitch in ((0,0),(-30,25),(30,-25)):
            poses.append(dict(pose,ParamAngleX=yaw,ParamAngleY=pitch))
    if "ParamMouthPout" in model.index:
        from portrait_expressions import EXTRA, FACES, FITTED
        required_faces=FITTED if info.get("hair_rig_version",0)>=26 else EXTRA
        if (set(FACES)|set(required_faces))-expression_names:
            raise ValueError("Incomplete facial expression set")
        vts = json.loads(manifest.with_suffix("").with_suffix(".vtube.json").read_text(encoding="utf8"))
        chords = [tuple(item["Triggers"][f"Trigger{i}"] for i in (1,2,3)) for item in vts["Hotkeys"]]
        if len(set(chords)) != len(chords) or any(not t[0] for t in chords):
            raise ValueError("Duplicate or missing expression hotkeys")
        for expr in model.refs["Expressions"]:
            if not any(k["Name"]==expr["Name"] and k["File"]==Path(expr["File"]).name for k in vts["Hotkeys"]):
                raise ValueError("Unmapped expression: "+expr["Name"])
    for yaw,pitch,roll,sign in product([-30,0,30],[-30,0,30],[-30,30],[-1,1]):
        pose = dict(ParamAngleX=yaw,ParamAngleY=pitch,ParamAngleZ=roll,ParamMouthOpenY=1)
        poses.append(dict(pose,**{k:sign for k in expected}))
        poses.append(dict(pose,**{k:sign*(-1)**i for i,k in enumerate(expected)}))
    if fringe:
        for yaw,pitch,values in product([-30,0,30],[-30,0,30],product([-1,1],repeat=len(fringe))):
            pose = dict(ParamAngleX=yaw,ParamAngleY=pitch,**dict(zip(fringe,values)))
            poses.append(dict(pose,**{k:values[i%len(values)] for i,k in enumerate(expected)}))
    if layers:
        for yaw,pitch,dx,dy in product([-30,0,30],[-30,0,30],[-1,1],[-1,1]):
            pose = dict(ParamAngleX=yaw,ParamAngleY=pitch)
            for j,(x,y) in enumerate(layers):
                pose[x],pose[y] = dx,dy
            poses.append(dict(pose,**{k:dx for k in expected}))
            for j,(x,y) in enumerate(layers):
                pose[x],pose[y] = dx*(-1)**j,dy*(-1)**j
            poses.append(dict(pose,**{k:dy*(-1)**j for j,k in enumerate(expected)}))
    if "ParamHairPower" in model.index:
        bends = []
        if info.get("hair_rig_version",0) >= 12:
            from hair_dynamics import CHANNELS
            for rear, controls in CHANNELS.items():
                groups = [g for g in physics["PhysicsSettings"] if
                          tuple(out["Destination"]["Id"] for out in g["Output"]) == controls]
                if (len(groups)!=1 or len(groups[0]["Vertices"])!=4 or
                        [o["VertexIndex"] for o in groups[0]["Output"]] != [1,2,3]):
                    raise ValueError("Missing distributed bend on "+controls[0])
                bends.append(controls)
                protected = [i for n,i in names.items()
                             if n.startswith("FrontHair" if rear else "BackHair")]
                # Isolate a single bend. The power slider also interpolates
                # shared keyforms on the opposite side, even with zero drive.
                model.pose({"ParamHairPower":100.})
                rest = {i:model.xy[i].copy() for i in protected}
                for key in controls:
                    model.pose({key:1., "ParamHairPower":100.})
                    if any(not np.allclose(model.xy[i],rest[i],atol=1.e-6) for i in protected):
                        raise ValueError("Bend moved opposite hair layer: "+key)
            # Exercise aligned and opposite bends at maximum strength.
            for x,a,b,c in product([-30.,0.,30.],[-1.,1.],[-1.,1.],[-1.,1.]):
                pose = dict(ParamHairPower=100., ParamAngleX=x, ParamAngleY=-x)
                for controls,sign in zip(bends,(1,-1)):
                    pose.update(dict(zip(controls,(sign*a,sign*b,sign*c))))
                poses.append(pose)
        for power,x,drive,delay in product([0.,60.,100.],[-30.,0.,30.],[-1.,-.25,.25,1.],[-1.,1.]):
            pose=dict(ParamHairPower=power,ParamTrailDrive=drive,ParamTrailDelay=delay,
                      ParamAngleX=x,ParamAngleY=-x)
            poses.append(pose)
        hair=[i for n,i in names.items() if n.startswith(("FrontHair","BackHair"))]
        protected=[i for n,i in names.items() if n.startswith(("jaw","topwear","footwear","white"))]
        check=dict(ParamTrailDrive=.25,ParamTrailDelay=.12)
        for controls in bends:
            check.update(zip(controls,(.25,.12,.08)))
        distances=[]
        for power in (0.,60.,100.):
            model.pose(dict(check,ParamHairPower=power))
            if any(not np.allclose(model.xy[i],neutral[i],atol=1.e-6) for i in protected):
                raise ValueError("Hair intensity moved clothing, body or face")
            distances.append(max(float(np.linalg.norm(model.xy[i]-neutral[i],axis=1).max()*model.ppu.value)
                                 for i in hair))
        if distances[0]>.02 or not distances[0]<distances[1]<distances[2]:
            raise ValueError("Invalid hair intensity response")
    for pose in poses:
        sweep(pose,all_meshes)
    body_poses = 0
    foot_drift = grip_error = None
    follow = []
    stance = info.get("body_motion")
    if stance:
        controls = ["ParamBodyAngleX","ParamBodyAngleY","ParamBodyAngleZ","ParamBodySway","ParamBreath"]
        if "ParamBodyShift" in model.index:
            controls.append("ParamBodyShift")
            if stance["planted"]:
                controls.append("ParamAngleY")
        if stance.get("hem"):
            controls.append("ParamClothHem")
        limits = [(model.low[model.index[k]],model.high[model.index[k]]) for k in controls]
        if stance["planted"]:
            foot = names[stance.get("foot_layer") or "footwear"]
            fixed = model.origin[1]-neutral[foot][:,1]*model.ppu.value >= stance["ankle"]+.01
            if not fixed.any():
                raise ValueError("No footwear below the detected ankle")
            foot_drift = 0.
        if stance.get("version",0)>=13:
            follow = body_follow(model,stance,physics)
        contacts = list(grips(model,names,neutral,stance))
        if contacts:
            grip_error = 0.
        extremes = [dict(zip(controls,values)) for values in product(*limits)]
        body_poses = len(extremes)
        for pose in extremes+follow:
            sweep(pose,all_meshes)
            for pair in contacts:
                a,b = [w@model.xy[i][idx] for i,idx,w in pair]
                grip_error = max(grip_error,float(np.linalg.norm(a-b)*model.ppu.value))
            if clothes and min(model.opacity[i] for i in clothes if i not in hidden) < .99:
                raise ValueError("Upper garment disappeared during body motion")
            if stance["planted"]:
                delta = model.xy[foot][fixed]-neutral[foot][fixed]
                foot_drift = max(foot_drift,float(np.linalg.norm(delta,axis=1).max()*model.ppu.value))
        if grip_error is not None and grip_error>max(.5,.012*stance["unit"]):
            raise ValueError(f"Hand slipped off the garment by {grip_error:.3f}px")
        if foot_drift is not None and foot_drift > .01:
            raise ValueError(f"Planted foot moved by {foot_drift:.3f}px")
    return dict(meshes=len(model.names), parameters=len(model.ids), hair_channels=len(outputs),
                hair_stems=sum(not p.get("branch_of") for p in pieces),
                branch_warps=len(info.get("branch_warps",{})),
                recovered_pose=check_recovered_pose(model,names,info),
                cheek_contact=cheek_check(model,names,neutral,stance),
                linked_arms=linked_arm_check(model,names,neutral,stance),
                palm_visibility=palm_check(model,names,neutral,stance),
                neckline=neckline_check(model,names,neutral,stance),
                chest=chest_check(model,stance,neutral,clothes,sweep),
                fabric=fabric_check(model,names,neutral,stance,sweep),
                body_poses=body_poses,foot_drift_px=foot_drift,topwear_meshes=len(clothes),
                body_follow_poses=len(follow),grip_error_px=grip_error,mouth_handoffs=handoffs,
                power_test_px=distances if "ParamHairPower" in model.index else None,
                face_anchor_peak_px=face_anchor_drift(model, names),
                face_shape=shape_drift(model,names,info),
                local_shadows=len(casts),expressions=len(model.refs.get("Expressions",[])),
                moving_strands=len(pieces), face_meshes=len(face), face_poses=n,full_poses=len(poses),
                fringe_channels=len(fringe),flow_channels=2*len(layers),flipped_triangles=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--lib",type=Path,default=ROOT/".venv/psm.dll")
    parser.add_argument("--report",type=Path)
    args = parser.parse_args()
    report = check(args.lib,args.manifest)
    print(report)
    if args.report:
        args.report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
