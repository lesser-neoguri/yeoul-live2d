"""Compare crown and back-hair motion in actual Live2D rigs.

Pass --before v4.model3.json --after v5.model3.json --title NAME --output NAME.mp4.
Add --stills for an eight-pose PNG proof. Both outputs use the same fixed camera.
Use --versions v5 v6 to change badges, --performance for Yeoul's 10s talking pose.
Purism Core evaluates each model with a 60 Hz approximation of its physics3 file.
"""
import argparse
import json
import math
from pathlib import Path
import re
import runpy
import subprocess
import tempfile

from live2d_video import ROOT, LOCAL, capture, default_ffmpeg, envelope, node_exe

Portrait = runpy.run_path(str(Path(__file__).with_name("preview-live2d.py")))["Portrait"]
FPS, SECONDS = 30, 12
WIDTH, HEIGHT = 816, 852

# The first two holds are pure yaw. Pitch then changes in isolation. Finally,
# offset the X/Y/Z peaks to move the head on an arc through the two diagonals.
YAW = [(0,0), (.55,0), (1.34,-27), (2.3,-27), (3.52,27), (4.46,27), (5.16,0),
       (7.98,0), (8.9,-27), (9.14,-27), (10.42,27), (10.72,27), (11.68,0)]
PITCH = [(0,0), (5.16,0), (5.9,-24), (6.4,-24), (7.42,24), (7.94,24),
         (8.77,-17), (9.0,-17), (10.16,18), (10.5,18), (11.23,-5), (11.74,0)]
ROLL = [(0,0), (8.23,0), (9.15,-6), (10.59,7), (11.72,0)]


def motion(t):
    yaw, pitch, roll = (envelope(t, points) for points in (YAW, PITCH, ROLL))
    # Leave the torso and expression neutral so the silhouettes are comparable.
    return dict(ParamAngleX=yaw, ParamAngleY=pitch, ParamAngleZ=roll,
                ParamEyeBallX=yaw/90, ParamEyeBallY=pitch/80)


def layer_motion(t):
    if t < 7.94:
        return motion(t)
    return dict(ParamAngleX=0,ParamAngleY=envelope(t,[(7.94,24),(8.69,0)]))


class LayerTrack:
    """Measure the eye band in the same posed runtime used for drawing."""
    def __init__(self):
        self.centers = None
        self.frames = []

    def observe(self, model):
        if self.centers is None:
            from validate_hair import eye_band
            names = {name.removeprefix("Mesh_"):i for i,name in enumerate(model.names)}
            self.centers = eye_band(model,names)
            if self.centers is None:
                raise ValueError("Expected a portrait with jaw and back hair at eye level")
            self.base = self.centers()
            self.colors = ["face" if k=="jaw" else "rear" if k.startswith("BackHair") else None
                           for k in names]
        self.frames.append((self.centers()-self.base).tolist())


# An original, silent Yeoul speaking motion. The eyes lead the turn, and
# the shoulders arrive slightly later. Short pauses separate the phrases.
TURN = [(0,0), (.22,0), (.97,-13), (1.18,-13), (2.15,17), (2.49,17),
        (3.36,2), (3.70,3), (4.63,-21), (5.02,-21), (6.24,19), (6.58,19),
        (7.34,5), (8.26,-12), (8.62,-12), (9.34,3), (9.94,0)]
NOD = [(0,0), (.47,2), (1.08,-4), (1.93,3), (2.58,1), (3.18,-13), (3.7,1),
       (4.79,-6), (5.07,-6), (5.89,2), (6.55,-2), (7.06,-11), (7.56,-1),
       (8.44,3), (8.98,-4), (9.58,1), (9.96,0)]
TILT = [(0,0), (1.12,-3), (2.31,4), (3.4,1), (4.95,-4), (6.41,3),
        (7.25,1), (8.46,-4), (9.67,0)]
# Opening and mouth shape share the same timeline. Alternate the vowels
# and vary the gaps between words without forcing closure on every syllable.
SPEECH = [(0,0,0), (.32,0,.3), (.48,.46,.48), (.65,.13,.64), (.82,.58,.16),
          (1.03,0,.38), (1.34,0,.25), (1.55,.28,-.61), (1.72,.12,-.2),
          (1.89,.56,.38), (2.09,.2,.68), (2.26,.39,.56), (2.48,0,.45),
          (2.97,0,.13), (3.22,.32,-.44), (3.51,0,.21), (3.88,0,.14),
          (4.05,.48,.2), (4.21,.09,.35), (4.36,.23,.73), (4.59,.04,.54),
          (4.76,.51,-.64), (5.03,0,.09), (5.35,0,.13), (5.52,.58,.34),
          (5.72,.17,.59), (5.94,.43,.71), (6.14,.09,.21), (6.29,.27,-.57),
          (6.57,0,.04), (7.25,0,.16), (7.45,.34,.58), (7.61,.08,.71),
          (7.79,.51,.76), (8.02,.1,.67), (8.25,.29,.91), (8.53,0,.79),
          (8.86,.37,.83), (9.11,0,.76), (9.75,0,0)]
OPENING, FORM = [[(p[0],p[col]) for p in SPEECH] for col in (1,2)]


def performance(t):
    yaw, pitch, tilt = (envelope(t, track) for track in (TURN,NOD,TILT))
    smile = envelope(t, [(0,0), (7.38,0), (8.32,1), (8.91,1), (9.65,0)])
    brow = envelope(t, [(0,0), (.67,.25), (1.2,.06), (2.1,.4), (3.13,-.21),
                        (3.74,.09), (4.8,.26), (5.45,.07), (6.18,.32), (7.02,-.09),
                        (7.71,.16), (8.72,.38), (9.69,0)])

    def eyes(s):
        openness = 1-.18*smile
        for start, duration in ((.51,.22), (3.01,.26), (6.75,.21), (8.51,.32)):
            openness *= envelope((s-start)/duration, [(0,1), (.37,0), (.51,0), (1,1)])
        return openness

    return dict(ParamAngleX=yaw, ParamAngleY=pitch, ParamAngleZ=tilt,
                ParamBodyAngleX=envelope(t-.14,TURN)/5.4, ParamBodyAngleZ=envelope(t-.12,TILT)*.27,
                ParamBreath=.32*(1-math.cos(t*math.tau/5)),
                ParamEyeBallX=(envelope(t+.18,TURN)-.71*yaw)/22,
                ParamEyeBallY=envelope(t+.09,NOD)/37,
                ParamEyeLOpen=eyes(t), ParamEyeROpen=eyes(t-.012),
                ParamBrowLY=brow+.11*smile, ParamBrowRY=brow,
                ParamMouthOpenY=envelope(t,OPENING), ParamMouthForm=envelope(t,FORM))


def version(value):
    if not re.fullmatch(r"[vV]?[0-9]{1,2}",value):
        raise argparse.ArgumentTypeError("Use a version badge such as v5")
    return "v"+value.lstrip("vV")


def head_bounds(portrait):
    low, high = portrait.box
    body = ("body", "neck", "topwear", "bottomwear", "arms", "shadow")
    head = [not name.startswith(body) for name in portrait.names]
    return (*low[head].min(axis=0), *high[head].max(axis=0))


def camera(bounds):
    # Use the union over all frames in both versions, including loose wisps
    # and ears. No tracking, compensating for a turn, or per-model scaling.
    left, top, right, bottom = zip(*bounds)
    x0, y0, x1, y1 = min(left), min(top), max(right), max(bottom)
    scale = min(WIDTH*.925/(x1-x0), HEIGHT*.855/(y1-y0))
    return [scale, (x0+x1)/2, y0+HEIGHT*.445/scale]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("before", "after", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--versions",nargs=2,type=version,metavar=("BEFORE","AFTER"),default=("v4","v5"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--performance", action="store_true", help="Play a scripted 10s conversation")
    mode.add_argument("--layers", action="store_true", help="Isolate the face and rear hair, with displacement in source pixels")
    parser.add_argument("--lib", type=Path, default=ROOT/".venv/psm.dll")
    parser.add_argument("--ffmpeg", default=default_ffmpeg())
    parser.add_argument("--stills", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stills:
        output = output.with_suffix(".png")
    elif output.suffix.lower() != ".mp4" or not args.ffmpeg:
        parser.error("Provide an .mp4 output and install FFmpeg")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = LOCAL/"hair-v6/compare"
    scratch.mkdir(parents=True, exist_ok=True)
    controls = performance if args.performance else layer_motion if args.layers else motion
    count = FPS*(10 if args.performance else 9 if args.layers else SECONDS)
    proof = ([0,25,66,95,143,189,233,260] if args.performance else [0,56,119,185,231,269,315,334])
    if args.layers:
        proof = [0,56,89,119,185,211,231,269]
    frames = proof if args.stills else list(range(count))
    # The proof needs the same full-timeline bounds as the video. Put its
    # selected packets first so the CPU renderer need only rasterize those.
    sample_order = frames + (list(range(count)) if args.stills else [])
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        temp = Path(folder)
        bounds, layers = [], []
        for tag, manifest in (("before",args.before), ("after",args.after)):
            portrait = Portrait()
            track = LayerTrack()
            def observe(model):
                portrait.observe(model)
                if args.layers:
                    track.observe(model)
            capture(args.lib, manifest.resolve(), temp/tag, [i*2 for i in sample_order],
                    controls, observe)
            if args.layers:
                layers.append(dict(colors=track.colors,frames=track.frames))
            bounds.append(head_bounds(portrait))
        poses = [controls(i/FPS) for i in frames]
        info = dict(fps=FPS, count=count, width=WIDTH, height=HEIGHT, frames=frames,
                    camera=camera(bounds), title=args.title, poses=poses, output=str(output),
                    ffmpeg=args.ffmpeg, stills=args.stills, versions=args.versions, performance=args.performance,
                    layers=layers)
        (temp/"info.json").write_text(json.dumps(info), encoding="utf-8")
        subprocess.run([node_exe(),str(Path(__file__).with_suffix(".cjs")),str(temp)],check=True)


if __name__ == "__main__":
    main()
