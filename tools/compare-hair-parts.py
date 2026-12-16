"""Compare hair segmentation from two single-atlas auto-rigs in neutral pose."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"native"))
from validate_hair import Runtime, read

BG = "#FCFAF5"
INK = "#203455"
MUTED = "#53647A"
LINE = "#D5DAD9"
BASE = ["#304365"]
DIRECT = ["#238F9F", "#5BC4B8", "#3881AE", "#3DB5A9", "#73BACC"]
BRANCH = ["#EE8261", "#FFC062", "#DA6881", "#F7A973", "#DA7660"]
FONT = "C:/Windows/Fonts/NotoSansKR-VF.ttf"


@lru_cache(None)
def font(size, weight=500):
    face = ImageFont.truetype(FONT, size)
    face.set_variation_by_axes([weight])
    return face


def rgb(hex_string):
    return np.array(list(bytes.fromhex(hex_string[1:])), np.float32)


def extract(path):
    meta = read(path.parent / "rig.json")
    model = Runtime(ROOT/".venv/psm.dll",path)
    model.pose({})
    atlas = [np.asarray(Image.open(path.parent/f).convert("RGBA")) for f in model.refs["Textures"]]
    layers = {}
    clips = {}
    w,h = list(map(int, model.w))
    for i,key in enumerate(model.names):
        name = key.removeprefix("Mesh_")
        if model.opacity[i] < .001 or not name.startswith(("FrontHair","BackHair","jaw","earL","earR","iris","white","lash","mouth","brow","nose")):
            continue
        if name == "jawShadow":
            continue
        # At rest these automatic meshes are an exact translation of their
        # packed atlas. Check this before using their original antialiasing.
        tex = atlas[model.texture_indices[i]]
        th,tw = tex.shape[:2]
        uv = model.uv[i]*[tw,-th]+[0,th]
        xy = model.xy[i]*[model.ppu.value,-model.ppu.value]+list(model.origin)
        offset = np.rint((xy-uv).mean(axis=0)).astype(int)
        if np.max(np.abs(xy-uv-offset)) > .01:
            raise ValueError(f"{name}: neutral geometry is not an atlas translation")
        l,t = np.rint(uv.min(0)).astype(int)
        r,b = np.rint(uv.max(0)).astype(int)
        image = tex[t:b,l:r].copy()
        x,y = np.array([l,t])+offset
        if model.masks[i]:
            assert len(model.masks[i]) == 1
            image[:,:,3] = np.rint(image[:,:,3]*(clips[model.masks[i][0]][y:y+b-t,x:x+r-l]/255))
        if name in ("jaw","whiteL","whiteR"):
            clips[i] = np.zeros((h,w),np.uint8)
            clips[i][y:y+b-t,x:x+r-l] = image[:,:,3]
        layers[name] = (int(x),int(y),image)
    return (w,h), layers, meta["hair"]


def tones(owners, locks):
    """Use different tints for adjacent locks in the same attachment class."""
    count = len(locks)+1
    pairs = np.zeros((count,count),np.int64)
    labels = owners.astype(np.int32)
    for shift in [1,2,3]:
        for a,b in ((labels[:-shift],labels[shift:]), (labels[:,:-shift],labels[:,shift:])):
            valid = (a!=b)&(a>0)&(b>0)
            pairs += np.bincount(a[valid]*count+b[valid], minlength=count*count).reshape((count,count))
    pairs = pairs + pairs.T
    result = np.zeros((count,3),np.float32)
    used = Counter()
    for i in np.argsort(-pairs.sum(1)):
        if i == 0:
            continue
        item = locks[i-1]
        colors = BASE if item["fixed"] else BRANCH if item.get("branch_of") else DIRECT
        def penalty(c):
            delta = ((rgb(c)-result)**2).sum(axis=1)
            return np.sum(pairs[i]/(delta+400)) + .002*used[c]
        chosen = min(colors,key=penalty)
        used[chosen] += 1
        result[i] = rgb(chosen)
    return result


def partition(size,layers,locks,face):
    # The exporter intentionally feathers each overlap for motion. The
    # original owner is opaque where other layers contain feather copies.
    w,h = size
    owner = np.zeros((h,w),np.uint16)
    best = np.zeros_like(owner)
    transmittance = np.ones((h,w),np.float32)
    light = np.zeros_like(best)
    for i,lock in enumerate(locks,1):
        x,y,image = layers[lock["name"]]
        rect = np.s_[y:y+len(image),x:x+image.shape[1]]
        a = image[:,:,3]
        win = a>best[rect]
        owner[rect][win] = i
        light[rect][win] = cv2.cvtColor(image,cv2.COLOR_RGBA2GRAY)[win]
        best[rect][win] = a[win]
        transmittance[rect] *= 1-a/255.
    assert np.array_equal(np.unique(owner),np.arange(len(locks)+1))
    paint = tones(owner,locks)[owner]
    # Retain the local linework and hair length cues from the source atlas.
    strength = np.clip(1+(light.astype(np.float32)-192)/360,.62,1.15)
    paint *= strength[:,:,None]
    # Only stroke boundaries shared by two pieces; keep outer wisps intact.
    edge = np.zeros_like(owner)
    for axis in (0,1):
        next_label = np.roll(owner,1,axis=axis)
        mask = (owner!=next_label)&(owner>0)&(next_label>0)&(transmittance<.5)
        edge[mask] = 255
    outline = cv2.GaussianBlur(edge,(3,3),.48).astype(np.float32)/255
    outline = np.minimum(1.,1.45*outline)[:,:,None]
    paint = paint*(1-outline)+rgb(BG)*outline
    alpha = 1-transmittance
    canvas = Image.new("RGBA",size,BG)
    if face:
        guide = Image.new("RGBA",size)
        for key,(x,y,im) in layers.items():
            if "Hair" not in key:
                guide.alpha_composite(Image.fromarray(im),(x,y))
        array = np.asarray(guide).astype(np.float32)
        lum = cv2.cvtColor(array,cv2.COLOR_RGBA2GRAY)
        array[:,:,:3] = array[:,:,:3]*.27 + lum[:,:,None]*.73
        array[:,:,3] *= .58
        canvas.alpha_composite(Image.fromarray(array.astype(np.uint8)))
    canvas.alpha_composite(Image.fromarray(np.dstack((paint,255*alpha)).clip(0,255).astype(np.uint8)))
    base = np.array([False]+[bool(p["fixed"]) for p in locks])
    fraction = np.sum(alpha[base[owner]])/max(alpha.sum(),1)
    return canvas.convert("RGB"), cv2.boundingRect((alpha>.06).astype(np.uint8)),fraction


def compare(before, after, title, output):
    figures = []
    for root in [before,after]:
        size,layers,hair = extract(root)
        if figures and size != figures[0][0].size:
            raise ValueError("Expected the same canvas in both rigs")
        for side in ("Front","Back"):
            locks = [p for p in hair if p["name"].startswith(side+"Hair")]
            panel,box,share = partition(size,layers,locks,side=="Front")
            figures.append((panel,box,share,sum(not p["fixed"] for p in locks)))
    boxes = [f[1] for f in figures]
    x0,y0 = [min(b[i] for b in boxes)-8 for i in (0,1)]
    x1,y1 = [max(b[i]+b[i+2] for b in boxes)+8 for i in (0,1)]
    W, header, footer = 2020, 160, 90
    scale = min(912/(x1-x0),850/(y1-y0))
    width,height = round((x1-x0)*scale),round((y1-y0)*scale)
    row = height+126
    H = header+2*row+footer
    canvas = Image.new("RGB",(W,H),BG)
    draw = ImageDraw.Draw(canvas)
    def label(x,y,text,size=32,weight=600,color=INK,anchor="lm"):
        draw.text((x,y),text,font=font(size,weight),fill=color,anchor=anchor)
    label(64,73,f"{title}  ·  머리카락 분리 비교",54,830)
    for x,palette,text in [(880,BASE,"공통 바탕"),(1190,DIRECT,"바탕에 직접 연결"),(1600,BRANCH,"가닥에서 분기")]:
        for j in range(3):
            draw.rectangle((x+j*20,55,x+20*(j+1),90),palette[j%len(palette)])
        label(x+78,71,text,31)
    for k,(figure,_,share,count) in enumerate(figures):
        i,j=divmod(k,2)
        left=j*W//2+64
        top=header+i*row
        label(left,top+46,("기존","개선")[i],37,800,INK if not i else "#087969")
        label(left+116,top+46,("앞쪽","뒤쪽")[j]+f"   {count}가닥",38,720)
        label((j+1)*W//2-64,top+46,f"공통 바탕 {share:.1%}",32,570,MUTED,"rm")
        print(("before","after")[i],("front","back")[j],count,round(share*100,2))
        chart = figure.crop((x0,y0,x1,y1)).resize((width,height),Image.Resampling.LANCZOS)
        canvas.paste(chart,(j*W//2+(W//2-width)//2,top+92))
    for y in [header-10,header+row-10,H-footer]:
        draw.line((64,y,W-64,y),fill=LINE,width=2)
    draw.line((W//2,header+10,W//2,H-footer-25),fill=LINE,width=2)
    label(64,H-44,"각 면의 머리카락에서 남색 바탕이 차지하는 비율입니다. 겹친 곳은 가장 불투명한 조각으로 집계했습니다.",29,500,MUTED)
    output.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(output)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before","after","output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--title", default="자동 리깅")
    args=parser.parse_args()
    compare(args.before,args.after,args.title,args.output)
