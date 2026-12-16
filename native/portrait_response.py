"""Check motion on exported vertices, independently of the deformer formulas."""
import numpy as np


def _travel(change, rate, stop, eps):
    # Each visible part counts once. A dense mesh should not overshadow the
    # response of a neighbouring lock with a coarser triangulation.
    moving = np.asarray(change, dtype=np.float64)
    peak = moving.max(axis=0)
    ends = moving[round(stop*rate):].max(axis=1)
    active = np.flatnonzero(ends > eps)
    return dict(parts=len(peak), peak_px=round(float(peak.max()), 3),
                median_peak_px=round(float(np.median(peak)), 3),
                rebound_px=round(float(ends.max()), 3),
                residual_px=round(float(ends[-1]), 4),
                settle_ms=int(round(1000*(1+active[-1])/rate)) if active.size else 0)


def measure(model, info, frames, fps, stop):
    """Replay the same poses with secondary controls on and off.

    The whole jaw outline, not just its centroid, must be invariant when
    the hair and clothing sliders change. Check both nonzero end stops and
    the user's own defaults. No motion is added to the exported performance.
    """
    names = {name.removeprefix("Mesh_"): i for i, name in enumerate(model.names)}
    knobs = [k for k in ("ParamHairPower", "ParamClothPower") if k in model.index]
    if "jaw" not in names or not knobs:
        return {}
    unit = float(info["body_motion"]["unit"])
    ppu = float(model.ppu.value)
    hair = {p["name"] for p in info.get("hair", []) if not p["fixed"]}
    group = {}
    if "ParamHairPower" in knobs:
        for key in ("FrontHair", "BackHair"):
            ids = [i for n, i in names.items() if n.startswith(key) and n in hair]
            if ids:
                group[key] = ids
    if "ParamClothPower" in knobs:
        fabric = info["body_motion"].get("fabric", {})
        for part, region in fabric.get("meshes", {}).items():
            if part in names:
                group.setdefault(region, []).append(names[part])
    jaw = names["jaw"]
    streams = {k: [] for k in group}
    sampled = {jaw, *(i for ids in group.values() for i in ids)}
    worst = 0.
    stride = 2 if fps >= 60 else 1
    for pose in frames[::stride]:
        model.pose({**pose, **dict.fromkeys(knobs, 0.)})
        ref = {i: model.xy[i].copy() for i in sampled}
        model.pose(pose)
        def peak(i):
            delta = model.xy[i]-ref[i]
            return float(np.sqrt((delta*delta).sum(1).max())*ppu)
        for key, ids in group.items():
            streams[key].append([peak(i) for i in ids])
        worst = max(worst, peak(jaw))
        for knob in knobs:
            model.pose({**pose, **dict.fromkeys(knobs, 0.), knob: 100.})
            worst = max(worst, peak(jaw))
    model.pose({})
    hz = fps/stride
    tolerance = max(.20, .004*unit)
    return dict(sample_hz=hz, frames=len(frames[::stride]), stop_s=stop,
                threshold_px=round(tolerance, 4), jaw_peak_px=round(worst, 5),
                regions={k: _travel(v, hz, stop, tolerance) for k, v in streams.items()})
