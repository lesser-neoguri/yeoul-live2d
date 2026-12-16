"""Shared CPU video pipeline for the native Yeoul models."""
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))
from validate import Runtime

LOCAL = ROOT / ".local"


def envelope(t, points):
    for (a, x), (b, y) in zip(points, points[1:]):
        if t < b:
            u = max(0., (t-a)/(b-a))
            return x + (y-x)*u*u*(3-2*u)
    return points[-1][1]


class Pendulum:
    """Approximate the authored chain in its normalized local coordinates."""
    def __init__(self, group, limits):
        self.group = group
        self.limits = limits
        self.vertices = group["Vertices"]
        self.positions = [(v["Position"]["X"], v["Position"]["Y"]) for v in self.vertices]
        self.velocity = [(0., 0.) for v in self.vertices]

    def step(self, frame, raw_outputs=None):
        axes = dict(X=0., Y=0., Angle=0.)
        for src in self.group["Input"]:
            name, kind = src["Source"]["Id"], src["Type"]
            low, base, high = self.limits[name]
            norm = self.group["Normalization"]["Angle" if kind=="Angle" else "Position"]
            v = frame.get(name, base)-base
            span = high-base if v>0 else base-low
            scale = norm["Maximum"]-norm["Default"] if v>0 else norm["Default"]-norm["Minimum"]
            value = norm["Default"] + v*scale/max(span, 1e-6)
            axes[kind] += value * src["Weight"]*.01 * (1 if src["Reflect"] else -1)
        theta = math.radians(axes["Angle"])
        gx, gy = math.sin(theta), math.cos(theta)
        self.positions[0] = (axes["X"]*gy+axes["Y"]*gx, axes["Y"]*gy-axes["X"]*gx)
        segments = [(0., 1.)]
        for i, part in enumerate(self.vertices[1:], start=1):
            dt = max(.001, part["Delay"]*30/60)
            old_x, old_y = self.positions[i]
            px, py = self.positions[i-1]
            vx, vy = self.velocity[i]
            accel = part["Acceleration"]*dt*dt
            dx, dy = old_x-px + dt*vx + gx*accel, old_y-py + dt*vy + gy*accel
            k = part["Radius"]/max(math.hypot(dx,dy), 1e-7)
            x, y = px+dx*k, py+dy*k
            self.positions[i] = (x,y)
            self.velocity[i] = ((x-old_x)*part["Mobility"]/dt, (y-old_y)*part["Mobility"]/dt)
            segments.append((x-px, y-py))
        for dst in self.group["Output"]:
            i = dst["VertexIndex"]
            x, y = segments[i]
            px, py = segments[i-1]
            raw = {"X":x, "Y":y, "Angle":math.atan2(x*py-y*px, x*px+y*py)}[dst["Type"]]
            target = dst["Destination"]["Id"]
            lo, default, hi = self.limits[target]
            value = raw*dst["Scale"]*(-1 if dst["Reflect"] else 1)
            if raw_outputs is not None:
                raw_outputs[target] = value
            old = frame.get(target,default)
            frame[target] = old + (max(lo,min(hi,value))-old)*dst["Weight"]*.01


def scene(model, manifest):
    """Share the model's native geometry and physics with both preview paths."""
    limits = {name:tuple(map(float,r)) for name,r in zip(model.ids, zip(model.low,model.base,model.high))}
    chains = []
    if model.refs.get("Physics"):
        physics = json.loads((manifest.parent/model.refs["Physics"]).read_text(encoding="utf-8-sig"))
        chains = [Pendulum(group,limits) for group in physics["PhysicsSettings"]]
    body = dict(size=list(model.w),origin=list(model.origin),ppu=model.ppu.value,
                textures=[str((manifest.parent/x).resolve()) for x in model.refs["Textures"]],
                meshes=[dict(uv=uv.tolist(), tri=tri.flatten().tolist(), masks=masks,
                             inverted=bool(flags&8),texture=int(texture))
                        for uv,tri,masks,flags,texture in zip(model.uv,model.idx,model.masks,
                                                             model.flags,model.texture_indices)])
    if any(f&3 for f in model.flags):
        raise ValueError("Only normal alpha blending is supported")
    return body, limits, chains


def capture(lib, manifest, directory, ticks, inputs, observe=None):
    """Evaluate a 60 Hz timeline once, placing pose packets in output order."""
    model = Runtime(lib, manifest)
    body, limits, chains = scene(model, manifest)
    active = set()
    directory.mkdir()
    slots = defaultdict(list)
    for offset, tick in enumerate(ticks):
        slots[tick].append(offset)
    with (directory/"poses.bin").open("wb") as stream:
        for i in range(max(slots)+1):
            controls = inputs(i/60)
            pose = {k:max(limits[k][0],min(limits[k][2],v)) for k,v in controls.items() if k in limits}
            for chain in chains:
                chain.step(pose)
            active.update(k for k,v in pose.items() if abs(v)>1e-5 and k.startswith("ParamHair") and k!="ParamHairPower")
            if i in slots:
                values = model.pose(pose)
                if not np.isfinite(values).all():
                    raise ValueError(f"Invalid vertex at tick {i}")
                if observe is not None:
                    observe(model)
                data = (np.argsort(model.order).astype("<i4").tobytes()
                        + values.astype("<f4",copy=False).tobytes())
                for offset in slots[i]:
                    stream.seek(offset*len(data))
                    stream.write(data)
    (directory/"stage.json").write_text(json.dumps(body),encoding="utf-8")
    print(manifest.name, len(model.names), "meshes,",len(chains),"physics groups,",
          len(active),"moving hair channels",flush=True)


def default_ffmpeg():
    path = os.getenv("FFMPEG") or shutil.which("ffmpeg")
    if path:
        return path
    local_exe = next((LOCAL/"media-packages/imageio_ffmpeg/binaries").glob("ffmpeg*.exe"), None)
    if local_exe:
        return str(local_exe)
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError:
        return None
    return get_ffmpeg_exe()


def node_exe():
    local = LOCAL/"node22/node.exe"
    return str(local) if local.is_file() else "node"
