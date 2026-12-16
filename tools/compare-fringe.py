"""Render a shared hair exercise and separate skeleton, rig and mesh views."""
import argparse
import json
import subprocess
import sys
import tempfile
from math import pi, sin
from pathlib import Path

import numpy as np
from live2d_video import ROOT, Runtime, capture, default_ffmpeg, envelope, node_exe

sys.path.insert(0,str(ROOT/'native'))
from validate_hair import binding,canvas_point

# The repeat at half speed uses the same simulated frames, no second solve.
TICKS=[*range(0,720,2),*range(66,186)]


def motion(t):
    yaw=envelope(t,[(0,0),(.30,24),(1.25,24),(1.7,-24),(2.46,-24),(3.12,0)])
    tilted=envelope(t,[(3.44,0),(4.05,-19),(4.64,16),(5.26,-14),(5.82,0)])
    pitch=envelope(t,[(5.66,0),(6.1,-23),(6.54,13),(7.16,-13),(7.55,0)])
    env=envelope(t,[(7.9,0),(8.33,1),(10.61,1),(11.07,0)])
    phase=2*pi*(t-8.)/1.39
    sway=env*sin(phase)
    hip=env*sin(phase-.56)
    lid=min(1.,min(abs(t-blink)*11 for blink in (2.75,5.27,8.28,10.9)))
    return dict(ParamHairPower=60,ParamAngleX=yaw-.39*tilted+21*sway,ParamAngleZ=tilted-11*hip,
                ParamAngleY=pitch+5.4*env*sin(2*phase),ParamBodyAngleX=5.2*sway,
                ParamBodyAngleY=.19*pitch,ParamBodyAngleZ=.17*tilted+4.*hip,
                ParamBodyShift=.65*sway-.025*tilted,ParamBodySway=.62*hip,
                ParamBreath=.26*env,ParamEyeLOpen=lid,ParamEyeROpen=lid,
                ParamEyeBallX=.33*sway,ParamMouthForm=.26)


def inspect_rig(model,info,folder):
    # Project the physical link lengths along each traced mesh guide.
    settings=json.loads((folder/model.refs["Physics"]).read_text(encoding="utf8"))["PhysicsSettings"]
    lengths={}
    for chain in settings:
        if not chain["Output"]:
            continue
        radii=[v["Radius"] for v in chain["Vertices"][1:]]
        if radii and sum(radii)>0:
            lengths[chain["Output"][0]["Destination"]["Id"]]=(np.cumsum(radii)/sum(radii)).tolist()
    body=info['body_motion']
    model.pose({})
    names=[n.removeprefix('Mesh_') for n in model.names]
    xyz=[q*[model.ppu.value,-model.ppu.value]+model.origin[:] for q in model.xy]
    unit=body['unit']
    def anchor(options,point):
        # Bind the control to an actual neutral triangle, then reconstruct
        # its screen position from that triangle at each animation tick.
        for name in options:
            if name in names:
                i=names.index(name)
                hit=binding(xyz[i],model.idx[i],np.asarray(point))
                if hit is not None:
                    indices,weights=hit
                    return [i,indices.tolist(),weights.tolist()]
        return None
    joints={}
    for side,hand in zip('LR',('handwear-r','handwear-l')):
        arm=body['arms'].get(side,{})
        points=dict(body.get('structure',{}).get('joints',{}).get(side,{}))
        for tag in ('shoulder','elbow','wrist'):
            if tag in arm:
                points[tag]=arm[tag]
        for tag,point in points.items():
            options=([arm.get('linked') or hand,'ClothSleeve'+side,'topwear']
                     if tag in ('shoulder','elbow','wrist') else ['legwear','footwear'])
            joints[side+tag]=anchor(options,point)
    x0,y0,x1,y1=info['face']
    face=canvas_point(info,[(x0+x1)*.5,(y0+y1)*.5])
    joints['head']=anchor(['jaw'],face)
    joints['neck']=anchor(['neck','topwear'],[body['rib_center'],body['neck']])
    joints['waist']=anchor(['topwear','bottomwear'],[body['center'],body['waist']])
    guides=[]
    for strand in info['hair']:
        if strand['fixed'] or not strand.get('guide'):
            continue
        line=[anchor([strand['name']],canvas_point(info,p)) for p in strand['guide']]
        if None in line:
            continue
        parts=lengths.get(strand['params'][0],[])
        guides.append(dict(name=strand['name'],line=line,region=strand['region'],parts=parts,
                           span=strand['arc_length'],exposure=strand['exposure'],
                           front=strand['name'].startswith('FrontHair')))
    counts=[len(lengths.get(s['params'][0],[])) for s in info['hair'] if not s['fixed']]
    title=f"{len(counts)}개 묶음  ·  굽힘 제어 {sum(counts)}개"
    families={s['name']:s.get('family',s['name']) for s in info['hair'] if not s['fixed']}
    return dict(names=names,guide=guides,joints=joints,face=face.tolist(),unit=unit,title=title,
                families=families)


def compare(before,after,output,lib,label,quick=False,stems=False):
    output.mkdir(parents=True,exist_ok=True)
    ticks=[0,18,95,242,373,529] if quick else TICKS
    if stems:
        ticks=[0,96] if quick else list(range(0,240,2))
    low=np.full(2,np.inf)
    high=-low
    def observe(model):
        nonlocal low,high
        xy=np.concatenate(model.xy)*[model.ppu.value,-model.ppu.value]+model.origin[:]
        low=np.minimum(low,xy.min(axis=0))
        high=np.maximum(high,xy.max(axis=0))
    with tempfile.TemporaryDirectory(dir=output) as folder:
        tmp=Path(folder)
        for i,manifest in enumerate((before,after)):
            info=json.loads((manifest.parent/'rig.json').read_text(encoding='utf8'))
            if i==0:
                source=info['source_sha256']
            elif source!=info['source_sha256']:
                raise ValueError('Comparison requires the same artwork')
            capture(lib,manifest,tmp/str(i),ticks,motion,observe)
            meta=inspect_rig(Runtime(lib,manifest),info,manifest.parent)
            if i==0:
                previous=meta
        meta["previous"]=previous
        meta.update(low=low.tolist(),high=high.tolist(),ticks=ticks,label=label,quick=quick)
        (tmp/'meta.json').write_text(json.dumps(meta,ensure_ascii=False),encoding='utf8')
        renderer=Path(__file__).with_name("compare-stems.cjs") if stems else Path(__file__).with_suffix('.cjs')
        subprocess.run([node_exe(),str(renderer),tmp,default_ffmpeg()],check=True)
        for path in tmp.iterdir():
            if path.suffix in ('.png','.mp4'):
                path.replace(output/path.name)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['before','after','output']:
        ap.add_argument(k,type=Path)
    ap.add_argument('--lib',type=Path,default=ROOT/'.venv/psm.dll')
    ap.add_argument('--label',default='Live2D')
    ap.add_argument('--quick',action='store_true')
    ap.add_argument('--stems',action='store_true',help='Isolate front and rear hair families on the same motion')
    args=ap.parse_args()
    compare(args.before.resolve(),args.after.resolve(),args.output.resolve(),args.lib,args.label,args.quick,args.stems)
