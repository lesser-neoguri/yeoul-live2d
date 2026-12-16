"""Evaluate two exports of one PSD with exactly the same 60 Hz input and camera."""
import argparse
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

import numpy as np
from live2d_video import ROOT, capture, default_ffmpeg, envelope, node_exe
from validate import Runtime
from validate_hair import binding

FPS=30
SECONDS=10
preview=runpy.run_path(str(Path(__file__).with_name("preview-live2d.py")))


def compare(before,after,output):
    a,b=[json.loads((p.parent/"rig.json").read_text(encoding="utf8")) for p in (before,after)]
    if a["source_sha256"]!=b["source_sha256"] or a["size"]!=b["size"]:
        raise ValueError("Comparison requires two rigs from the same PSD")
    contact=next(((k,v["cheek"]) for k,v in b["body_motion"]["arms"].items() if v.get("cheek")),None)
    def controls(t):
        t%=SECONDS
        # One turn and a held tilt, then transfer weight through the torso.
        values=preview["motion"](t*7/SECONDS,b.get("recovered_eye"),b.get("source_mouth",0))
        values["ParamAngleZ"]=envelope(t,[(0,0),(.42,0),(1.62,-22),(2.,-21),(3.6,22),(4.,22),
                                         (5.,0),(6.,-10),(7.7,16),(8.7,-14),(9.75,0)])
        return values
    data=dict(fps=FPS,output=str(output),ffmpeg=default_ffmpeg(),cameras=[],panels=[])
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work=Path(temp)
        limits=[]
        heads=[]
        cuts=[]
        for j,model in enumerate((before,after)):
            view=preview["Portrait"]()
            anchors=[]
            track=[]
            errors=[]
            if contact:
                side,point=contact
                neutral=Runtime(ROOT/".venv/psm.dll",model)
                neutral.pose({})
                for name in ("jaw","handwear-"+("r" if side=="L" else "l")+"-touch"):
                    i=neutral.names.index("Mesh_"+name)
                    uv=(point-np.array(neutral.origin))/[neutral.ppu.value,-neutral.ppu.value]
                    anchors.append((i,*binding(neutral.xy[i],neutral.idx[i],uv)))
            def observe(m):
                view.observe(m)
                jaw=(m.xy[m.names.index("Mesh_jaw")]*view.scale+view.origin)
                track.append((jaw.min(0)+jaw.max(0))/2)
                if contact:
                    p,q=[weights@m.xy[i][indices] for i,indices,weights in anchors]
                    errors.append(float(np.linalg.norm(p-q)*m.ppu.value))
            capture(ROOT/".venv/psm.dll",model,work/str(j),range(60*SECONDS,120*SECONDS,2),controls,observe)
            data["panels"].append(errors)
            lo,hi=view.box
            limits.append([lo.min(0),hi.max(0)])
            heads.append(track)
            cut=[i for i,key in enumerate(view.names) if key.startswith(("legwear","bottomwear","topwear"))
                 and view.neutral[key][1][1]>b["size"][1]-.1*b["body_motion"]["unit"]]
            if cut:
                cuts.append(min(view.neutral[view.names[i]][1][1] for i in cut))
        left,top=np.min(limits,axis=0)[0]
        right,bottom=np.max(limits,axis=0)[1]
        x,y,r,s=b["face"]
        # Pan both panels by the same fraction of their average movement.
        # Leave the source crop below the frame during the wider body view.
        track=np.mean(heads,axis=0)
        movement=track-track[0]
        close=min(720/(2.61*(r-x)),800/(2.10*(s-y)))
        wide=min(680/(right-left),792/(bottom-top))
        mid=(top+bottom)/2
        if cuts and not b["body_motion"]["planted"]:
            edge=min(cuts)-.48*b["body_motion"]["unit"]
            wide=742/(edge-top)
            mid=edge-400/wide
        for frame in range(SECONDS*FPS):
            t=frame/FPS
            z=envelope(t,[(0,0),(3.94,0),(4.85,1),(7.92,1),(8.84,0),(10,0)])
            scale=close*(wide/close)**z
            cx=((x+r)*.5+.60*movement[frame,0])*(1-z)+(left+right)*.5*z
            cy=((y+s+.39*(s-y))*.5+.28*movement[frame,1])*(1-z)+mid*z
            data["cameras"].append([scale,cx,cy])
        (work/"info.json").write_text(json.dumps(data),encoding="utf8")
        subprocess.run([node_exe(),Path(__file__).with_suffix(".cjs"),work],check=True)
        if contact:
            stats=[dict(mean_px=float(np.mean(e)),max_px=max(e),frames=len(e)) for e in data["panels"]]
            print(stats)
            output.with_suffix(".json").write_text(json.dumps(stats,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("before","after","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    compare(args.before.resolve(),args.after.resolve(),args.output.resolve())
