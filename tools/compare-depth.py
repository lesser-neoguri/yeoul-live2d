"""A/B two exports of the same registered PSD on a single 60 Hz timeline."""
import argparse
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

from live2d_video import ROOT, Runtime, capture, default_ffmpeg, node_exe

sys.path.insert(0,str(ROOT/"native"))
from validate_hair import canvas_point,read


def compare(previous,current,out,label,lib,parts=False,face=False,reveal=False,fringe=False):
    a,b=(read(d/"rig.json") for d in (previous,current))
    if a["source_sha256"]!=b["source_sha256"] or a["size"]!=b["size"]:
        raise ValueError("Comparisons require the same PSD and canvas")
    out.mkdir(exist_ok=True,parents=True)
    movie=out/("fringe.mp4" if fringe else "eye-reveal.mp4" if reveal else "face-parts.mp4" if face else "layers.mp4" if parts else "compare.mp4")
    inspection=[]
    if reveal:
        eyes=b["head_detail"].get("covered_eyes",[])
        if not eyes:
            raise ValueError("No overlapping eye in the new rig")
        side=max(eyes,key=lambda eye:eye["coverage"])["side"]
    if movie.exists():
        raise FileExistsError(movie)
    x,y,r,k=b["face"]
    center=canvas_point(b,[(x+r)/2,(y+k)/2])
    exercise=runpy.run_path(str(ROOT/"tools/compare-fringe.py"))["motion"]
    def motion(t):
        values=exercise(t)
        if face:
            from math import sin,pi
            values.update(ParamEyeBallX=.46*sin(pi*t),ParamMouthOpenY=.7*max(0.,sin(2.5*pi*t)) if 3.3<t<6.6 else 0.)
        return values
    ticks=list(range(0,200,2)) if fringe else list(range(0,480,2))
    names=[]
    with tempfile.TemporaryDirectory(dir=out) as td:
        tmp=Path(td)
        for j,d in enumerate((previous,current)):
            if (parts or face) and j==0:
                continue
            model=d/"AutoAvatar.model3.json"
            if j==1:
                names=[s.removeprefix("Mesh_") for s in Runtime(lib,model).names]
            count=3 if face else (1+len(b["hair_bands"]) if parts else 1)
            observe=None
            if reveal:
                count=3+j
                keys=[s.removeprefix("Mesh_") for s in Runtime(lib,model).names]
                index=keys.index("white"+side)
                track=[]
                inspection.append(dict(names=keys,side=side,track=track))
                def observe(m):
                    # Follow the aperture, independently of the hair and gaze.
                    xy=m.xy[index].mean(axis=0)*[m.ppu.value,-m.ppu.value]+m.origin[:]
                    track.append(xy.tolist())
            capture(lib,model,tmp/str(j),[t for t in ticks for _ in range(count)],motion,observe)
        by_name={p["name"]:p["group"] for p in b["layers"]}
        meta=dict(label=label,parts=parts,face=face,fringe=fringe,names=names,movie=str(movie),center=center.tolist(),
                  previous=a.get("head_detail",{}),inspection=inspection,
                  unit=b["body_motion"]["unit"],detail=b["head_detail"],
                  bands=b["hair_bands"],groups=[by_name[n] for n in names],
                  version=[a["hair_rig_version"],b["hair_rig_version"]],
                  frames=[motion(t/60) for t in ticks])
        (tmp/"meta.json").write_text(json.dumps(meta),encoding="utf8")
        subprocess.run([node_exe(),ROOT/"tools/compare-depth.cjs",tmp,default_ffmpeg()],check=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous",type=Path)
    cli.add_argument("current",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--label",default="Live2D")
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--parts",action="store_true")
    mode.add_argument("--face",action="store_true")
    mode.add_argument("--reveal",action="store_true",help="Track the most covered open eye in both compiled rigs")
    mode.add_argument("--fringe",action="store_true",help="Compare the bangs at close range over the same yaw cycle")
    cli.add_argument("--lib",type=Path,default=ROOT/".venv/psm.dll")
    args=cli.parse_args()
    compare(args.previous,args.current,args.output.resolve(),args.label,args.lib,args.parts,args.face,args.reveal,args.fringe)
