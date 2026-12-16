"""Render a short, silent, looping portrait from a generated Live2D model.

Usage: python tools/preview-live2d.py --model Avatar.model3.json --output preview.mp4
Purism Core evaluates the model. Hair motion uses the same 60 Hz approximation
of the physics3 chains as compare-live2d.py. Rasterize on local CUDA 0 if available.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from live2d_video import ROOT, capture, default_ffmpeg, envelope, node_exe

FPS, SECONDS = 30, 7
WIDTH, HEIGHT = 720, 800


def motion(t, source_eye=None, source_mouth=0):
    # Warm up the hair over the previous cycle so looping doesn't reset it.
    t %= SECONDS

    def pulse(a, b, c, d):
        return envelope(t, [(a, 0), (b, 1), (c, 1), (d, 0)])

    def wave(points, lead=0):
        return envelope((t+lead) % SECONDS, points)

    turn = [(0, 0), (.32, 0), (1.11, -21), (1.44, -21), (2.48, 24), (2.9, 24),
            (3.54, 0), (4.17, -5), (4.7, 3), (5.33, 8), (6.17, -6), (6.84, 0)]
    yaw = wave(turn)
    pitch = wave([(0, 0), (.7, 4), (1.3, -7), (2.35, 8), (3.15, 4), (3.57, -13),
                  (4.05, 5), (4.67, -3), (5.41, 6), (6.2, -2), (6.9, 0)])
    tilt = wave([(0, 0), (1.26, -7), (1.51, -7), (2.58, 8), (3.56, -3),
                 (4.78, 0), (5.27, 10), (5.71, 10), (6.26, -3), (6.9, 0)])
    gaze = (wave(turn, .18) - .58*yaw)/22
    blink = max(pulse(.49, .59, .63, .76), pulse(3.32, 3.44, 3.5, 3.67))
    wink = pulse(5.04, 5.24, 5.62, 5.88)
    brow = .47*pulse(1.94, 2.27, 2.85, 3.39)
    mouth, form = .4*wink, wink
    for start, opening, shape in [(1.31, .64, .6), (1.78, .35, -.94), (2.22, .72, .46),
                                  (3.86, .74, .1), (4.28, .29, .91)]:
        weight = pulse(start, start+.13, start+.22, start+.41)
        mouth += opening * weight
        form += shape * weight
    # Shift weight after the eyes lead. Dip before each push across the
    # stance, then let the shoulders settle after the supporting leg.
    shift=wave([(0,0),(.28,1.25),(1.17,-7.5),(1.54,-6.9),(2.62,8.3),(2.94,7.5),
                (3.75,-3.9),(4.48,2.5),(4.91,-1.4),(5.56,6.5),(6.31,-4.1),(6.92,0)])
    rise=wave([(0,0),(.42,-4.2),(1.14,4.4),(1.82,-5.8),(2.52,5.2),(2.97,3.2),
               (3.63,-7.4),(4.16,2.9),(4.88,-3.8),(5.33,6.7),(6.08,-4.5),(6.63,1.2),(6.94,0)])
    lean=wave([(0,0),(.4,0),(1.36,-5.7),(1.58,-5.2),(2.76,6.1),(3.72,-3.3),
               (4.64,1.5),(5.39,6.8),(5.68,5.9),(6.36,-3.4),(6.92,0)])
    values = dict(AngleX=yaw, AngleY=pitch, AngleZ=tilt, BodyAngleX=shift, BodyAngleY=rise,
                  GestureL=.85*wink-.25*pulse(1.9,2.33,2.8,3.51)+.62*pulse(.3,1.04,1.38,1.85),
                  GestureR=.84*pulse(1.61,2.44,2.93,3.7)-.32*pulse(3.76,4.29,4.77,5.4),
                  BodyAngleZ=lean, Breath=.38-.38*math.cos(4*math.pi*t/SECONDS),
                  BodyShift=wave([(0,0),(1.23,-.47),(2.51,.54),(3.79,-.31),(4.52,.18),(5.44,.49),(6.14,-.31),(6.8,0)]),
                  BodySway=wave([(0,0),(1.55,-.55),(2.84,.57),(4.12,-.71),(5.73,.66),(6.94,0)]),
                  EyeBallX=gaze, EyeBallY=pitch/35, EyeLOpen=1-blink-wink, EyeROpen=1-blink,
                  BrowLY=brow+.5*wink, BrowRY=brow, MouthOpenY=mouth, MouthForm=form,
                  EarTwitch=.72*wink, Cheek=.45*wink)
    if source_eye in ("l","r"):
        # Enter and leave the loop in the artist's own pose. Open the
        # reconstructed eye as the other lid rises after the first blink.
        hold=wave([(0,1),(.62,1),(.77,0),(6.42,0),(6.75,1),(SECONDS,1)])
        if source_eye=="r":
            for l,r in (("EyeLOpen","EyeROpen"),("BrowLY","BrowRY")):
                values[l],values[r]=values[r],values[l]
        key="Eye"+source_eye.upper()+"Open"
        values[key]=min(values[key],1-hold)
        values["MouthOpenY"]=max(mouth,source_mouth*hold)
    return {"Param"+k: v for k, v in values.items()}


class Portrait:
    """Fit the moving head once across the entire loop, independent of PSD padding."""
    def __init__(self):
        self.box = None
        self.crop_unit = None
        self.cut_y = float("inf")

    def observe(self, model):
        if self.box is None:
            self.names = [s.lower().removeprefix("artmesh").removeprefix("mesh_") for s in model.names]
            self.origin = np.array(model.origin)
            self.scale = np.array([model.ppu.value, -model.ppu.value])
            self.starts = np.cumsum([0] + [len(x) for x in model.xy[:-1]])
        points = np.concatenate(model.xy)*self.scale + self.origin
        if self.crop_unit:
            if self.box is None:
                # One fixed view covers the edge of the garment through the entire motion.
                clothing=np.repeat([name.startswith(("topwear","handwear","autowear")) for name in self.names],
                                   [len(x) for x in model.xy])
                self.cut=np.flatnonzero(clothing & (points[:,1]>=float(model.w[1])-.27*self.crop_unit))
            if self.cut.size:
                self.cut_y=min(self.cut_y,float(points[self.cut,1].min()))
        low = np.minimum.reduceat(points, self.starts)
        high = np.maximum.reduceat(points, self.starts)
        if self.box is None:
            self.box = low, high
            self.neutral = dict(zip(self.names, zip(low, high)))
        else:
            self.box = np.minimum(low, self.box[0]), np.maximum(high, self.box[1])

    def camera(self,full_body=False):
        low, high = self.box
        if full_body:
            left,top=low.min(axis=0)
            right,bottom=high.max(axis=0)
            scale=min(WIDTH*.94/(right-left),HEIGHT*.94/(bottom-top))
            return [scale,(left+right)/2,(top+bottom)/2]
        # The neck and shoulders may span the full source canvas. Exclude
        # them from the head fit and limit zoom-out for long flowing hair.
        skip = ("neck", "body", "topwear", "bottomwear", "arms", "shadow")
        head = [not name.startswith(skip) for name in self.names]
        if not any(head):
            head = [True]*len(self.names)
        left, top = low[head].min(axis=0)
        right, bottom = high[head].max(axis=0)
        jaw = self.neutral.get("jaw", self.neutral.get("face"))
        if self.crop_unit and jaw and np.isfinite(self.cut_y):
            (x0,_),(x1,chin)=jaw
            # Preserve headroom. Allow sleeves and waist to continue
            # past the frame rather than showing a moving straight cut.
            bottom=max(self.cut_y-.09*self.crop_unit,chin+.48*(x1-x0))
            scale=min(HEIGHT*.958/(bottom-top),.59*WIDTH/(x1-x0))
            return [scale,(x0+x1)/2,top+HEIGHT*.458/scale]
        if getattr(self,"gestures",False):
            raised=[i for i,n in enumerate(self.names) if n.startswith(("forearm","handwear","objects","autoheld","omelette","fingerheart"))]
            if raised:
                # A portrait crop centered on the jaw can lose a raised hand or a tray.
                cols=raised+[i for i,n in enumerate(self.names) if n.startswith(("jaw","headwear","fronthair"))]
                x0,x1=low[cols,0].min(),high[cols,0].max()
                scale=min(WIDTH*.94/(x1-x0),HEIGHT*.80/(high[raised,1].max()-top))
                return [scale,(x0+x1)/2,top+HEIGHT*.44/scale]
        if jaw:
            (x0, _), (x1, chin) = jaw
            center = .7*(x0+x1)/2 + .3*(left+right)/2
            span = min(max(right-center, center-left)*2, (x1-x0)*2.65)
            scale = min(WIDTH*.96/span, HEIGHT*.71/(chin-top), WIDTH*.53/(x1-x0))
        else:
            center = (left+right)/2
            scale = min(WIDTH*.93/(right-left), HEIGHT*.92/(bottom-top))
        return [scale, center, top + HEIGHT*.45/scale]


def restored_body(model):
    """Show the full standing pose even if the feet share a layer with the legs."""
    info=model.parent/"rig.json"
    if info.is_file() and (json.loads(info.read_text(encoding="utf-8")).get("body_motion") or {}).get("planted"):
        return True
    manifest=model.parent.parent/"run.json"
    if model.parent.name not in ("portrait-rig","rig") or not manifest.is_file():
        return False
    repair=json.loads(manifest.read_text(encoding="utf-8")).get("repair") or {}
    return bool(repair.get("extension") and "bottom" in repair.get("edges",[]))


def expression_demo(model):
    """Fade each exported preset from neutral without hiding the clothing."""
    from portrait_faces import catalogue
    specs, items = catalogue(model)
    poses = [{p["Id"]:p["Value"] for p in specs[i["name"]]} for i in items]
    length = 2. if len(items)%2 else 1.5
    def controls(t):
        k = (t/length)%len(poses)
        weight = envelope(k%1,[(0,0),(.16,1),(.82,1),(1,0)])
        angle = 2*math.pi*k/len(poses)
        values = dict(ParamAngleX=6*math.sin(2*angle),ParamAngleY=3*math.sin(3*angle),
                      ParamAngleZ=3*math.sin(angle),ParamBodySway=.27*math.sin(2*angle))
        for key,v in poses[int(k)].items():
            base = 1 if key in ("ParamEyeLOpen","ParamEyeROpen","ParamEyeLight") else 0
            values[key] = base+(v-base)*weight
        return values
    return int(length*len(items)),controls,items


def performance(model, lean=False):
    """Play sampled linear keys and restricted zero-tangent cubic keys."""
    groups = json.loads(model.read_text(encoding="utf8"))["FileReferences"]["Motions"]
    entry = (groups["Lean"] if lean else groups.get("Gesture") or groups["Turn"])[0]
    clip = json.loads((model.parent/entry["File"]).read_text(encoding="utf8"))
    duration = clip["Meta"]["Duration"]
    curves = {}
    for curve in clip["Curves"]:
        data = curve["Segments"]
        keys = [data[:2]]
        if data[2]==0 and all(code==0 for code in data[2::3]):
            curves[curve["Id"]]=keys+[data[i+1:i+3] for i in range(2,len(data),3)]
            continue
        for i in range(2,len(data),7):
            code,x1,y1,x2,y2,t,v = data[i:i+7]
            a,b = keys[-1]
            if (code!=1 or y1!=b or y2!=v or abs(x1-(2*a+t)/3)>1e-5 or abs(x2-(a+2*t)/3)>1e-5):
                raise ValueError("Expected generated turn or gesture keys")
            keys.append((t,v))
        curves[curve["Id"]] = keys
    def controls(t):
        return {k:envelope(t%duration,points) for k,points in curves.items()}
    if lean or "Lean" not in groups:
        return duration,controls
    # A gesture character retains the arm/prop demo. The lean clip closes at
    # neutral, so both the following action and the warm-up loop start at rest.
    length,first=performance(model,True)
    if "Gesture" not in groups:
        return length,first
    def sequence(t):
        u=t%(duration+length)
        return first(u) if u<length else controls(u-length)
    return duration+length,sequence


def render_preview(temp,info):
    """Stream CUDA 0 RGBA to the common encoder, or fall back to JS."""
    renderer=os.environ.get("YEOUL_RENDERER","auto").lower()
    command=[node_exe(),str(Path(__file__).with_suffix(".cjs"))]
    if renderer!="cpu":
        try:
            # Leave the fallback output name free on any partial failure.
            from portrait_cuda import Renderer
            folder=temp/"accelerated"
            folder.mkdir()
            clip=folder/"preview.mp4"
            ratio=float(os.environ.get("YEOUL_RENDER_SCALE","1.5"))
            if ratio not in (1.,1.5,2.):
                raise ValueError("YEOUL_RENDER_SCALE must be 1, 1.5 or 2")
            scale,x,y=info["camera"]
            hd=dict(info,output=str(clip),width=round(info["width"]*ratio),height=round(info["height"]*ratio),
                    camera=[scale*ratio,x,y],ratio=ratio)
            (folder/"info.json").write_text(json.dumps(hd),encoding="utf8")
            with Renderer(temp/"model",hd["width"],hd["height"],ss=2) as gpu:
                print("Preview renderer: CUDA 0, 2x2 samples",flush=True)
                with subprocess.Popen([*command,str(folder),"--rgba"],stdin=subprocess.PIPE) as node:
                    try:
                        for frame in range(info["frames"]):
                            node.stdin.write(gpu.draw(frame,*hd["camera"]).data)
                    finally:
                        node.stdin.close()
                    if node.wait():
                        raise RuntimeError("RGBA preview encoding failed")
            clip.replace(info["output"])
            return
        except (ImportError,OSError,ValueError,RuntimeError) as exc:
            if renderer=="cuda":
                raise
            print("Preview renderer: CPU fallback:",str(exc)[:300],flush=True)
    subprocess.run([*command,str(temp)],check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean-from",type=Path,metavar="MODEL",
                        help="Replay another export's Lean on this model for A/B comparison")
    parser.add_argument("--lib", type=Path, default=ROOT/".venv/psm.dll")
    parser.add_argument("--ffmpeg", default=default_ffmpeg())
    view=parser.add_mutually_exclusive_group()
    view.add_argument("--full-body",action="store_true",help="Keep the entire animated silhouette in frame")
    view.add_argument("--portrait",action="store_true",help="Zoom in even when the lower body was generated")
    clip=parser.add_mutually_exclusive_group()
    clip.add_argument("--lean",action="store_true",help="Play the calibrated side lean and bow at 60 fps")
    clip.add_argument("--expressions",action="store_true",help="Show all available facial expressions")
    clip.add_argument("--performance",action="store_true",help="Play Lean and any arm gestures, or the legacy turn")
    args = parser.parse_args()
    if args.lean_from and (args.expressions or args.performance):
        parser.error("--lean-from requires the lean demo")
    model, output = args.model.resolve(), args.output.resolve()
    if not model.is_file() or not model.name.lower().endswith(".model3.json"):
        parser.error("Expected an existing .model3.json file")
    if output.suffix.lower() != ".mp4":
        parser.error("Expected an .mp4 output path")
    if not args.lib.is_file():
        parser.error(f"Purism Core library missing: {args.lib}")
    if not args.ffmpeg:
        parser.error("Install FFmpeg or imageio-ffmpeg, or pass --ffmpeg")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder)
        exported = temp/"preview.mp4"
        portrait = Portrait()
        sidecar=model.parent/"rig.json"
        toggles=set()
        metadata={}
        if sidecar.is_file():
            metadata=json.loads(sidecar.read_text(encoding="utf-8"))
            stance=metadata.get("body_motion") or {}
            if stance.get("cropped") and not metadata.get("raised_arms"):
                portrait.crop_unit=stance["unit"]
            spec=metadata.get("pose_spec") or {}
            if spec.get("automatic"):
                toggles={"ParamShow"+item["group"] for item in spec["parts"]}
            portrait.gestures=bool(metadata.get("raised_arms") or "ParamShowProp" in toggles)
        def demonstration(t):
            values=motion(t,metadata.get("recovered_eye"),metadata.get("source_mouth",0))
            # Keep the complete outfit and jewellery visible in the default
            # preview. Their visibility is user-controlled in the VTS presets.
            if toggles:
                values.update(dict.fromkeys(toggles,1.))
            return values
        seconds,controls,labels,fps = SECONDS,demonstration,[],FPS
        if args.expressions:
            seconds,controls,labels = expression_demo(model)
        if args.performance or args.lean or args.lean_from:
            seconds,controls = performance(args.lean_from or model,bool(args.lean or args.lean_from))
            fps = FPS if args.lean_from else 60
        frames = round(fps*seconds)
        ticks = range(round(60*seconds), round(120*seconds), 60//fps)
        capture(args.lib, model, temp/"model", ticks, controls, portrait.observe)
        full=args.full_body or (not args.portrait and restored_body(model))
        if labels:
            x,y,x1,y1 = metadata["face"]
            s = min(WIDTH/(1.78*(x1-x)),(HEIGHT-96)/(1.64*(y1-y)))
            # rig.face is already measured on the source canvas, even for
            # tilted heads whose individual layers use a local face frame.
            camera = [s,(x+x1)/2,(y+y1)/2+35/s]
        else:
            camera = portrait.camera(full)
        info = dict(fps=fps, frames=frames, width=WIDTH, height=HEIGHT, camera=camera,
                    labels=labels,output=str(exported), ffmpeg=args.ffmpeg)
        (temp/"info.json").write_text(json.dumps(info), encoding="utf-8")
        render_preview(temp,info)
        # Publish atomically so a browser never reads an incomplete MP4.
        exported.replace(output)
    print("Preview:", output, flush=True)


if __name__ == "__main__":
    main()
