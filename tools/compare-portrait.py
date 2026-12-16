"""Compare two rigs of the same portrait with the studio's 7s motion.

The original camera and two fixed close-up cameras are shared by both sides.
The slow replays use real 60 Hz samples of the same approximate physics3
simulation used for the studio preview. No frame blending or GPU is needed.
"""
import argparse
import json
import math
from pathlib import Path
import runpy
import subprocess
import tempfile

from live2d_video import ROOT, LOCAL, capture, default_ffmpeg, node_exe

preview = runpy.run_path(str(Path(__file__).with_name("preview-live2d.py")))
FPS, SECONDS = preview["FPS"], preview["SECONDS"]
W, H = preview["WIDTH"], preview["HEIGHT"]


def cameras(master, side):
    scale, cx, cy = master.camera()
    neutral = master.neutral
    (left, brow), (right, chin) = neutral.get("jaw", neutral.get("face"))
    width = right-left
    top = cy-H*.45/scale
    # Anchor on the crown and include both eyes throughout the turn.
    crown = min(W/(1.32*width), H/(.83*(chin-top)))
    eyes = [pair[1][1] for name,pair in neutral.items() if name.startswith("white")]
    eye = max(eyes, default=brow+.6*(chin-brow))
    ears = [((a+b)/2).tolist() for name,(a,b) in neutral.items() if name.startswith("ear")]
    sign = -1 if side == "left" else 1
    x, y = max(ears, key=lambda p:sign*p[0]) if ears else (cx+sign*width*.48, eye)
    return [[scale, cx, cy], [crown, cx, top+H*.46/crown],
            [W/(.88*width), x+sign*.04*width, y+.1*(chin-brow)]]


def body_cameras(views, model):
    import numpy as np
    stance=json.loads((model.parent/"rig.json").read_text(encoding="utf-8"))["body_motion"]
    low=np.minimum.reduce([v.box[0].min(axis=0) for v in views])
    high=np.maximum.reduce([v.box[1].max(axis=0) for v in views])
    x,y=(low+high)/2
    full=min(.94*W/(high[0]-low[0]),.95*H/(high[1]-low[1]))
    d=stance["unit"]
    hip=stance["hip"]
    bottom=stance["hem"] or min(hip+2*d,high[1])
    # Include the whole arc of a free hand, even on the bow.
    top=stance["neck"]-1.02*d
    for view in views:
        for i,name in enumerate(view.names):
            if name.startswith(("handwear","autoheld","forearm","objects")):
                top=min(top,view.box[0][i,1])
                bottom=max(bottom,view.box[1][i,1])
    upper=min(.94*W/(high[0]-low[0]),.945*H/max(1.,bottom-top))
    lower=min(upper*1.17,.965*H/max(1.,high[1]-hip+d))
    return [[full,x,y],[upper,x,(bottom+top)*.5],
            [lower,x,(high[1]+hip-d)*.5]]


def torso_demo(t):
    if t<2*SECONDS:
        return preview["motion"](t)
    # End with one isolated inhale and exhale, keeping the pose neutral.
    return dict(ParamBreath=.5-.5*math.cos(4*math.pi*(t-2*SECONDS)/SECONDS),
                ParamEyeLOpen=1,ParamEyeROpen=1)


def neck_demo(model):
    meta=json.loads((model.parent/"rig.json").read_text(encoding="utf-8"))
    toggles={"ParamShow"+p["group"] for p in (meta.get("pose_spec") or {}).get("parts",[])}
    def controls(t):
        if t<2*SECONDS:
            return preview["motion"](t)
        # Repeat the same head pitch with and without the removable layers.
        phase=(t-2*SECONDS)%(SECONDS/2)
        pitch=preview["envelope"](phase,[(0,0),(.3,0),(1.1,30),(1.6,30),(2.6,-20),(3.4,0)])
        values={"ParamAngleY":pitch,"ParamEyeLOpen":1,"ParamEyeROpen":1}
        values.update(dict.fromkeys(toggles,float(t<2.5*SECONDS)))
        return values
    return controls


def neck_cameras(views):
    master=views[0]
    top=min(v.box[0][:,1].min() for v in views)
    (left,_),(right,chin)=master.neutral["jaw"]
    center=.5*(left+right)
    width=right-left
    s=min(H/(chin-top+.85*width),W/(2.22*width))
    zoom=W/(1.62*width)
    return [[s,center,top+H*.455/s]]+[[zoom,center,chin-.18*width]]*2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--side", choices=("left", "right"), default="right", help="Screen side")
    parser.add_argument("--lib", type=Path, default=ROOT/".venv/psm.dll")
    parser.add_argument("--ffmpeg", default=default_ffmpeg())
    parser.add_argument("--stills", action="store_true", help="Write only a PNG proof next to the intended MP4")
    framing_mode=parser.add_mutually_exclusive_group()
    framing_mode.add_argument("--body",action="store_true",help="Compare full pose, upper body and footwork")
    framing_mode.add_argument("--neck",action="store_true",help="Repeat pitch with and without removable accessories")
    framing_mode.add_argument("--torso",action="store_true",help="Compare weight transfer, reversal and breath")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix.lower() != ".mp4" or (not args.stills and not args.ffmpeg):
        parser.error("Provide an .mp4 output path and install FFmpeg")
    if args.stills:
        output = output.with_suffix(".png")
    if output.exists():
        parser.error(f"Choose a new output file, {output} already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = LOCAL/"hair-v2/compare"
    scratch.mkdir(parents=True, exist_ok=True)
    # Keep one full warm-up cycle, exactly as preview-live2d.py does.
    cycle, replay = SECONDS*60, round(3.6*60)
    if args.body:
        replay=135
    ticks = [*range(0, cycle, 60//FPS), *range(replay), *range(replay)]
    if args.body:
        ticks=[*ticks[:SECONDS*FPS],*range(50,50+replay),*range(90,90+replay)]
    if args.neck:
        replay=SECONDS*FPS//2
        ticks=list(range(0,2*cycle,60//FPS))
    if args.torso:
        replay=SECONDS*FPS//2
        ticks=[*range(0,cycle,60//FPS),*range(60,60+replay),*range(cycle,cycle+cycle//2,60//FPS)]
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        temp = Path(folder)
        master = preview["Portrait"]()
        views=[]
        observed = iter(sorted(set(ticks)))
        def observe(model):
            # Only the original preview frames determine the camera.
            tick=next(observed)
            if args.body or args.torso or tick % (60//FPS) == 0:
                master.observe(model)
        frames = [0,78,283,365,499,581] if args.stills else list(range(len(ticks)))
        if args.stills and args.body:
            frames=[0,76,227,316,367,409]
        if args.stills and args.neck:
            frames=[0,78,210,249,315,354]
        if args.stills and args.torso:
            frames=[0,78,227,309,315,367]
        for tag, model in (("before",args.before),("after",args.after)):
            if args.body or args.neck or args.torso:
                observed=iter(sorted(set(ticks)))
                master=preview["Portrait"]()
                if args.torso:
                    stance=json.loads((model.parent/"rig.json").read_text(encoding="utf-8"))["body_motion"]
                    if stance.get("cropped"):
                        master.crop_unit=stance["unit"]
                views.append(master)
            capture(args.lib,model.resolve(),temp/tag,[cycle+i for i in ticks],
                    neck_demo(model) if args.neck else torso_demo if args.torso else preview["motion"],
                    observe if tag=="before" or views else None)
            if args.stills:
                binary = temp/tag/"poses.bin"
                size = binary.stat().st_size//len(ticks)
                with binary.open("rb") as stream:
                    samples = []
                    for frame in frames:
                        stream.seek(frame*size)
                        samples.append(stream.read(size))
                binary.write_bytes(b"".join(samples))
        if args.neck:
            framing=neck_cameras(views)
        elif args.torso:
            framing=[views[-1].camera()]*3
        else:
            framing=body_cameras(views,args.after) if args.body else cameras(master,args.side)
        info = dict(fps=FPS,width=W,height=H,cameras=framing,side=args.side,body=args.body,neck=args.neck,
                    torso=args.torso,
                    cuts=[0,SECONDS*FPS,SECONDS*FPS+replay,len(ticks)],ticks=ticks,
                    ffmpeg=args.ffmpeg,output=str(output),stills=args.stills,frames=frames)
        (temp/"info.json").write_text(json.dumps(info),encoding="utf-8")
        subprocess.run([node_exe(),str(Path(__file__).with_suffix(".cjs")),str(temp)],check=True)


if __name__ == "__main__":
    main()
