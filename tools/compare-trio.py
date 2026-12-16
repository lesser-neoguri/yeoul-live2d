"""Compare three native rigs of the same portrait, synchronized to the studio loop.

Use --stills for a PNG proof instead of rendering the entire MP4.
All three cameras use the initial model's coordinates. The replay samples
the 60 Hz physics3 approximation at half speed without interpolation.
"""
import argparse
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

from live2d_video import ROOT, LOCAL, capture, default_ffmpeg, node_exe, envelope

studio = runpy.run_path(str(Path(__file__).with_name("preview-live2d.py")))
FPS, SECONDS = studio["FPS"], studio["SECONDS"]
WIDTH, HEIGHT = 640, 712
TAGS = ("before", "middle", "after")
STOP_TEST = [(0,0), (6,0), (29,-18), (49,-18), (71,0), (105,0)]


def inputs(t):
    # After the warm-up and the entire studio loop, turn only in yaw.
    # The two holds leave every control except physics completely still.
    if t < 2*SECONDS:
        return studio["motion"](t)
    return {"ParamAngleX":envelope((t-2*SECONDS)*60,STOP_TEST)}


def dynamics_input(t,power):
    """Same motion in all three panes, with a quick reversal and a held stop."""
    pose=studio["motion"](t)
    if power is not None:
        pose["ParamHairPower"]=power
    u=t%SECONDS
    for control,amount in (("AngleX",23),("AngleZ",12),("BodyShift",.64),("BodyAngleX",7.2),
                           ("BodyAngleZ",5.2),("BodySway",.58)):
        key="Param"+control
        weight=envelope(u,[(3.62,0),(4.18,1),(6.72,1),(7,0)])
        lag={"BodyShift":.055,"BodyAngleX":.08,"BodyAngleZ":.12,"BodySway":.17}.get(control,0.)
        sweep=envelope(u-lag,[(3.68,0),(4.47,-1),(4.73,-1),(5.22,1),(5.6,1),(6.08,0),(7,0)])
        pose[key]+=weight*(sweep*amount-pose[key])
    return pose


def dynamics_camera(views, full, replay):
    import numpy as np
    # Use a fixed camera for the main turn. In the replay follow the same
    # reference jaw in all panes so we can see the bend relative to the head.
    low,high=[np.vstack([v.box[i] for v in views]) for i in (0,1)]
    if not full:
        hair=[n.startswith(("backhair","fronthair","autohead")) for v in views for n in v.names]
        low,high=low[hair],high[hair]
    def fit(lo,hi):
        scale=min(.96*WIDTH/(hi[0]-lo[0]),.96*HEIGHT/(hi[1]-lo[1]))
        return [scale,*((lo+hi)*.5)]
    normal=fit(low.min(axis=0),high.max(axis=0))
    rows=list(replay.values())
    close=fit(np.min([p["lo"] for p in rows],axis=0),np.max([p["hi"] for p in rows],axis=0))
    return [normal,close]


def cameras(master, fringe=False):
    scale, x, y = master.camera()
    scale *= WIDTH/studio["WIDTH"]
    # Keep cheek contours, the ear roots and the locks beside both cheeks
    # in view. The crop never follows an individual rig as it turns.
    (left, top), (right, chin) = master.neutral.get("jaw", master.neutral.get("face"))
    width, height = right-left, chin-top
    if fringe:
        # Frame the moving crown through the lower lashes. Ignore tall animal
        # ears and use one fixed camera so the locks can drift against the eyes.
        low, high = master.box
        crown = min((low[i,1] for i,n in enumerate(master.names) if n.endswith("hairbase")),
                    default=top-.29*height)
        eyes = [i for i,n in enumerate(master.names) if n.startswith(("white","lash"))]
        eye_line = max((high[i,1] for i in eyes), default=top+.70*height)
        x0 = min((low[i,0] for i in eyes), default=left)
        x1 = max((high[i,0] for i in eyes), default=right)
        span = max(1.22*width, x1-x0+.12*width)
        zoom = min(WIDTH/span, HEIGHT/(eye_line-crown+.14*width))
        bottom = min((low[i,1] for i,n in enumerate(master.names) if n.startswith("mouth")),
                     default=chin) - .015*width
        center_y = min(crown+HEIGHT*.47/zoom, bottom-HEIGHT*.5/zoom)
        return [[scale, x, y], [zoom, (x0+x1)*.5, center_y]]
    zoom = min(WIDTH/(1.50*width), HEIGHT/(1.23*height))
    return [[scale, x, y], [zoom, (left+right)*.5, top+.60*height]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*TAGS, "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--title", required=True, help="Portrait name, e.g. 여울, H3 or Qwen")
    parser.add_argument("--lib", type=Path, default=ROOT/".venv/psm.dll")
    parser.add_argument("--ffmpeg", default=default_ffmpeg())
    parser.add_argument("--stills", action="store_true")
    parser.add_argument("--fringe", action="store_true",
                        help="Compare current, double-strength and depth/inertia rigs at the bangs")
    parser.add_argument("--power",action="store_true",help="Compare old model with power 60 and 100")
    parser.add_argument("--full-body",action="store_true")
    args = parser.parse_args()
    versions = None
    baseline = None
    if args.power:
        versions = []
        for key in TAGS:
            rig = getattr(args,key).parent/"rig.json"
            version = json.loads(rig.read_text(encoding="utf-8")).get("hair_rig_version") if rig.exists() else None
            versions.append("v"+str(version) if version else "")
        if args.before.resolve() == args.middle.resolve():
            baseline = 0
        elif versions[0] and int(versions[0][1:])>=11:
            baseline = 60
    if args.power and args.fringe:
        parser.error("Choose either power or fringe comparison")
    output = args.output.resolve()
    if args.stills:
        output = output.with_suffix(".png")
    elif output.suffix.lower() != ".mp4" or not args.ffmpeg:
        parser.error("Provide an .mp4 output path and install FFmpeg")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = LOCAL/("hair-v4/compare" if args.fringe else "hair-v2/compare")
    scratch.mkdir(parents=True, exist_ok=True)
    cycle = SECONDS*60
    cut = FPS*SECONDS
    start, end = round(.4*60), round((3.65 if args.fringe else 3.5)*60)
    if args.power:
        start,end=round(3.85*60),round(6.64*60)
    ticks = [*range(0, cycle, 60//FPS), *range(start, end)]
    stop_cut = len(ticks)
    if args.fringe:
        ticks.extend(range(cycle,cycle+STOP_TEST[-1][0]))
    frames = list(range(len(ticks)))
    if args.stills:
        # Sample both directions at peak swing, then the end of the turn.
        frames = ([0, *(cut + tick-start for tick in (47,120,149,196)),stop_cut+71,stop_cut+84] if args.fringe
                  else [0, 78, cut+51, cut+132])
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        temp = Path(folder)
        if args.stills and args.power:
            frames=[0,65,cut+70,cut+98]
        master = studio["Portrait"]()
        views=[]
        replay={}
        for tag in TAGS:
            # Fit the camera over the same full-speed samples as preview-live2d.
            # For a proof, only the first model needs those extra packets.
            selected = [ticks[i] for i in frames]
            if args.stills and (tag=="before" or args.power):
                selected.extend(ticks[:cut])
            observed = iter(sorted(set(selected)))

            def observe(model):
                tick = next(observed)
                if tick < cycle and tick % (60//FPS) == 0:
                    master.observe(model)
                if args.power and start<=tick<end:
                    import numpy as np
                    if tick not in replay:
                        jaw=model.xy[master.names.index("jaw")]
                        pivot=jaw.mean(axis=0)*master.scale + master.origin
                        replay[tick]=dict(center=pivot,lo=np.full(2,np.inf),hi=np.full(2,-np.inf))
                    row=replay[tick]
                    points=np.concatenate([p for k,p in zip(master.names,model.xy)
                                           if k.startswith(("fronthair","backhair","autohead"))])
                    relative=points*master.scale + master.origin-row["center"]
                    row["lo"]=np.minimum(row["lo"],relative.min(axis=0))
                    row["hi"]=np.maximum(row["hi"],relative.max(axis=0))

            if args.power:
                master=studio["Portrait"]()
                views.append(master)
            power={"before":baseline,"middle":60,"after":100}[tag]
            capture(args.lib, getattr(args,tag).resolve(), temp/tag,
                    [cycle+t for t in selected], (lambda t:dynamics_input(t,power)) if args.power else inputs,
                    observe if tag=="before" or args.power else None)
        if args.power:
            framing=dynamics_camera(views,args.full_body,replay)
        else:
            framing=cameras(master,args.fringe)
        info = dict(fps=FPS, width=WIDTH, height=HEIGHT, cameras=framing, tags=TAGS,power=args.power, versions=versions,
                    centers={k:row["center"].tolist() for k,row in replay.items()}, baseline=baseline,
                    cut=cut, ticks=ticks, frames=frames, title=args.title, ffmpeg=args.ffmpeg,
                    output=str(output), stills=args.stills, fringe=args.fringe, stopCut=stop_cut,
                    holds=[STOP_TEST[2][0],STOP_TEST[3][0],STOP_TEST[4][0]])
        (temp/"info.json").write_text(json.dumps(info), encoding="utf-8")
        subprocess.run([node_exe(), str(Path(__file__).with_suffix(".cjs")), str(temp)], check=True)


if __name__ == "__main__":
    main()
