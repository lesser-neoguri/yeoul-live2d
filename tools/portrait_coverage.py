"""Inspect actual composited coverage under the moving collar and forelocks.

Only analyse the skin-and-shirt stack. Negative space outside that stack,
e.g. an intentional loop between the ear and a strand, is not a collar gap.
"""
from pathlib import Path
import json
import tempfile

import cv2
import numpy as np
from PIL import Image

WIDTH,HEIGHT=552,400
SPAN=320.


def camera(info):
    x,y,x1,y1=info["face"]
    chin=np.array([.5*(x+x1),y1])
    if info.get("head_to_canvas"):
        chin=np.asarray(info["head_to_canvas"]) @ [*chin,1.]
    span=max(1,x1-x)
    return SPAN/span,chin[0],chin[1]+.219*span


def openings(neck,stack,reference=None):
    """Return bounded holes at the actual moving neckline in face-width units."""
    ys,xs=np.nonzero(neck>178)
    if len(xs)<.009*SPAN**2:
        return []
    cx=float(np.median(xs))
    low=int(ys.max())
    # A garment opening above the chin or outside the collar is not a leak.
    low=max(.37*HEIGHT,min(low,.79*HEIGHT))
    gaps=(stack<74).astype(np.uint8)
    count,labels,boxes,centres=cv2.connectedComponentsWithStats(gaps)
    items=[]
    for i,(x,y,w,h,size) in enumerate(boxes[1:],1):
        if min(x,y,stack.shape[1]-x-w,stack.shape[0]-y-h)<2 or size<6:
            continue
        gx,gy=centres[i]
        if not (abs(gx-cx)<.41*SPAN and low-.34*SPAN<gy<low+.26*SPAN):
            continue
        if max(w,h)>.84*SPAN or min(w,h)<2:
            continue
        part=np.s_[y-2:y+h+2,x-2:x+w+2]
        pixels=labels[part]==i
        if reference is not None and np.mean(reference[part][pixels]>215)<.9:
            continue
        dilated=cv2.dilate(pixels.astype(np.uint8),np.ones((5,5),np.uint8))
        if not np.any((dilated>0)&(neck[part]>100)):
            continue
        items.append(dict(area=int(size),fraction=round(float(size)/SPAN**2,6),
                     cx=round(float((gx-cx)/SPAN),3),cy=round(float((gy-low)/SPAN),3)))
    return items


def measure(render,info,ids,source=None):
    scale,cx,cy=camera(info)
    names=[p["name"] for p in info["layers"]]
    region=np.array([name.startswith(("neck","topwear","handwear","jaw","Body","arm","ear")) or
                     name=="face" for name in names])
    neck=np.array([name=="neck" for name in names])
    if not neck.any() or "topwear" not in names:
        return {"status":"no separate collar"}
    observed=None
    if source is not None:
        matrix=np.array([[scale,0.,WIDTH/2.-cx*scale],[0.,scale,HEIGHT/2.-cy*scale]])
        observed=cv2.warpAffine(source,matrix,(WIDTH,HEIGHT))
    sizes=[]
    worst=[]
    for i in ids:
        support=render.draw(i,scale,cx,cy,neck)[:,:,3].copy()
        stack=render.draw(i,scale,cx,cy,region)[:,:,3]
        items=openings(support,stack,observed if i==0 else None)
        peak=max([a["fraction"] for a in items],default=0.)
        sizes.append(peak)
        if items:
            worst.append((peak,int(i),items))
    return dict(status="measured",poses=len(ids),max_fraction=max(sizes),
                at_rest=sizes[0],large_poses=sum(k>.002 for k in sizes),
                affected=sum(k>0 for k in sizes),worst=sorted(worst,reverse=True)[:3])

def movement(t):
    """Common left, right, nod and shoulder sweep at 60 Hz."""
    import math
    x=math.sin(t*3.5)
    y=math.sin(t*4.7)
    return {"ParamAngleX":26*x,"ParamAngleY":20*y,"ParamAngleZ":11*y,
            "ParamBodyAngleX":9*x,"ParamBodyAngleZ":-6*y,"ParamBodyAngleY":4*y,
            "ParamBodySway":.78*x,"ParamBodyShift":.52*y}


def inspect(model):
    from live2d_video import capture,ROOT
    from portrait_cuda import Renderer
    folder=model.parent
    info=json.loads((folder/"rig.json").read_text(encoding="utf8"))
    path=folder.parent/"portrait"/"src_img.png"
    reference=None
    if path.is_file():
        with Image.open(path) as image:
            if list(image.size)==info["size"]:
                reference=np.array(image.convert("RGBA").getchannel("A"))
    with tempfile.TemporaryDirectory(dir=folder.parent) as stage:
        sequence=Path(stage)/"poses"
        ticks=range(0,241,10)
        capture((ROOT/".venv"/"psm.dll").resolve(),model,sequence,ticks,movement)
        with Renderer(sequence,WIDTH,HEIGHT,2) as renderer:
            return measure(renderer,info,range(len(ticks)),reference)


def main():
    import sys
    model=Path(sys.argv[1]).resolve()
    try:
        result=inspect(model)
    except (ImportError,OSError,RuntimeError) as exc:
        # CPU-only preview environments can still perform the geometry tests.
        print("Collar rendering check unavailable:",str(exc)[:160],flush=True)
        result={"status":"unavailable"}
    report=model.parent/"coverage-checks.json"
    report.write_text(json.dumps(result,indent=2),encoding="utf8")
    print("Collar coverage:",result.get("status"),result.get("max_fraction"),flush=True)


if __name__=="__main__":
    main()
