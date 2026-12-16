"""Drive one Studio export interactively on local CUDA device 0.

stdin accepts only bounded normalized control packets. The single writer sends
a length-prefixed description, then one JPEG per request. No model data or
source pixels are sent to any external process or service.
"""
import json
import math
import os
from pathlib import Path
import struct
import sys

import cv2
import numpy as np

from live2d_video import ROOT, Runtime, scene
from portrait_cuda import Renderer
from portrait_faces import expressions

WIDTH, HEIGHT = 800, 880

BACKDROPS = {"mist": (221, 229, 238), "slate": (44, 54, 75),
             "paper": (249, 248, 243), "green": (66, 178, 136)}


# Only expose controls backed by the loaded rig. The same scene can
# include a preset prop, a separate left/right sleeve or neither.
POSE_CONTROLS = {
    "ParamShowProp": "손에 든 소품", "ParamShowPlate": "접시",
    "ParamShowHeadwear": "머리 장식", "ParamShowPins": "머리핀",
    "ParamShowChest": "가슴 장식", "ParamShowDress": "옷 장식",
    "ParamRaiseL": "왼팔 들기", "ParamRaiseR": "오른팔 들기",
    "ParamGestureL": "왼손", "ParamGestureR": "오른손",
}


def pose_controls(limits):
    return {key:dict(label=label,initial=limits[key][1],
                     kind="axis" if key.startswith("ParamGesture") else "switch")
            for key,label in POSE_CONTROLS.items() if key in limits}


def inspection_layers(rig, names):
    """Map the published mesh IDs to masks without assuming a fixed part count.

    Group masks are evaluated in drawable order, independent of dynamic draw
    sorting. Stencils still use the original meshes even when hidden.
    """
    by_name = {"Mesh_"+p["name"]:p for p in rig.get("layers", ()) if p.get("name")}
    if not names or not all(n in by_name for n in names):
        return {}, {}
    parts = [by_name[n] for n in names]
    groups = [(p.get("group") or [""])[0] for p in parts]
    masks, menu = {}, {}

    def add(key, title, test):
        mask = np.array([test(p["name"],g) for p,g in zip(parts,groups)], dtype=bool)
        if mask.any() and not mask.all():
            masks[key] = mask
            menu[key] = {"label":title, "count":int(mask.sum())}

    front = ("FrontHair", "CrownCurl")
    rear = ("BackHair", "SideRoot", "HairLining", "innerCrown")
    add("face", "얼굴과 이목구비", lambda n,g:g=="Face")
    add("base", "얼굴 밑그림", lambda n,g:g=="Face" and n.startswith(
        ("ear", "jaw", "PlaneShade", "cheek")))
    add("eyes", "두 눈과 눈썹", lambda n,g:g=="Face" and n.startswith((
        "white", "iris", "pupil", "eyeLight", "starEye", "lid", "lash", "blink", "tear", "brow")))
    add("mouth", "입과 입 안", lambda n,g:g=="Face" and n.startswith(("mouth","tongue","teeth")))
    add("front", "앞머리와 옆머리", lambda n,g:n.startswith(front))
    add("rear", "뒷머리와 안쪽 머리", lambda n,g:n.startswith(rear))
    add("lining", "가르마와 뿌리 안쪽", lambda n,g:n.startswith((
        "ScalpCap", "HairLining", "SideRoot", "innerCrown")))
    add("sleeves", "소매", lambda n,g:n.startswith(("ClothSleeve","CoatUnderSleeve")))
    add("hair", "머리카락 전체", lambda n,g:g=="Hair" and "Shadow" not in n)
    add("outfit", "의상과 소매", lambda n,g:g=="Clothing" or n.startswith(
        ("topwear", "bottomwear", "footwear", "legwear", "neckwear", "AutoWear")))
    add("accessories", "소품과 장식", lambda n,g:g=="Accessory" or n=="objects")
    if "front" in masks:
        add("under", "앞머리 숨김", lambda n,g:not n.startswith(
            (*front, "ScalpCap", "fringeShadow", "hairShadow", "crownLight")))
    for key, section, label in (("FrontHair","front","앞·옆머리"), ("BackHair","rear","뒷머리")):
        if section not in masks:
            continue
        for i, p in enumerate(parts):
            n = p["name"]
            suffix = n[len(key):]
            if not n.startswith(key) or not suffix.isdigit() or p.get("hidden"):
                continue
            item = "part"+str(i)
            menu[item] = {"label":label+" "+suffix, "parent":section, "number":int(suffix), "count":1}
            masks[item] = np.arange(len(parts))==i
    return masks, menu


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))



def apply_expression(frame, spec, limits, amount):
    for entry in spec:
        name = entry["Id"]
        if name not in limits:
            continue
        lo, base, hi = limits[name]
        v = frame.get(name, base)
        weight = entry["Value"]
        mode = entry.get("Blend", "Add")
        goal = weight if mode == "Overwrite" else v*weight if mode == "Multiply" else v+weight
        frame[name] = max(lo, min(hi, v+(goal-v)*amount))


def response(x, y, t, talk, blink):
    # The eyes lead a change of direction. The torso follows with its own
    # smoothing below, leaving the exported physics to drive hair and cloth.
    breath = .45-.39*math.cos(2*math.pi*t/3.6)
    lid = 1.-max(0., 1.-abs((t+1.25)%3.57-.12)/.095) if blink else 1.
    mouth = min(1., .8*abs(math.sin(9*t))**1.6*(.6+.4*math.cos(3.2*t))) if talk else 0.
    return dict(AngleX=30*x, AngleY=30*y, AngleZ=9*x,
                BodyAngleX=9*x, BodyAngleY=7*y, BodyAngleZ=5.8*x,
                BodyShift=.6*x, BodySway=.52*x,
                EyeBallX=.76*x, EyeBallY=.65*y, EyeLOpen=lid, EyeROpen=lid,
                Breath=breath, MouthOpenY=mouth, MouthForm=.58*mouth)


def camera(rig, model, width, height):
    left, top, right, bottom = rig["face"]
    fx, fy = (left+right)*.5, (top+bottom)*.5
    face = max(1., right-left)
    points = np.concatenate(model.xy)*[model.ppu.value, -model.ppu.value]+model.origin
    a,b = points.min(axis=0)
    c,d = points.max(axis=0)
    return {
        "full": [min(.85*width/max(1,c-a), .89*height/max(1,d-b)), (a+c)/2, (b+d)/2],
        "chest": [min(.23*width/face, .46*height/max(1,bottom-b)), fx, fy+.91*face],
        "head": [min(.50*width/face, .65*height/max(1,bottom-b)), fx, fy-.04*face],
    }


class Player:
    def __init__(self, folder, width=WIDTH, height=HEIGHT):
        path = folder/"AutoAvatar.model3.json"
        rig = read(folder/"rig.json")
        self.model = Runtime(ROOT/".venv"/"psm.dll", path)
        stage, self.limits, self.chains = scene(self.model, path)
        self.expressions, self.labels = expressions(folder, self.model.refs)
        self.views = camera(rig, self.model, width, height)
        self.masks, self.menu = inspection_layers(rig, self.model.names)
        self.posed = False
        self.renderer = Renderer(stage, width, height, ss=2)
        self.state = {}
        self.selected = ""
        self.weight = 0.
        self.t = 0.
        self.detents = ("ParamHairPower", "ParamClothPower")
        self.flags = {
            k:self.limits[k][1] for k in self.detents if k in self.limits
        }

    def description(self):
        return {"expressions":self.labels, "defaults":self.flags, "pose":pose_controls(self.limits),
                "layers":self.menu, "width":self.renderer.width,
                "height":self.renderer.height}

    def tick(self, data):
        self.t += 1./60.
        goal = response(data["x"], data["y"], self.t, data["talk"], data["blink"])
        # Always advance physics at its authored time step even when the
        # display is slower. Never feed a frame's spring output back as input.
        frame = {}
        for key,value in goal.items():
            name = "Param"+key
            if name not in self.limits:
                continue
            low, base, high = self.limits[name]
            prev = self.state.get(name, base)
            speed = .13 if key.startswith("Body") else .235 if key.startswith("Angle") else .7
            self.state[name] = frame[name] = max(low,min(high,prev+speed*(value-prev)))
        if self.selected != data["expression"]:
            self.weight = max(0., self.weight-.15)
            if not self.weight:
                self.selected = data["expression"]
        if self.selected in self.expressions:
            if self.selected == data["expression"]:
                self.weight = min(1., self.weight+.13)
            apply_expression(frame,self.expressions[self.selected],self.limits,
                             self.weight*data.get("intensity",1.))
        for key,value in data.get("pose",{}).items():
            if key not in POSE_CONTROLS or key not in self.limits:
                continue
            lo,base,hi=self.limits[key]
            if key.startswith("ParamGesture"):
                # Keep prop and wrist coincident while easing a slider jump.
                last=self.state.get(key,base)
                value=last+.18*(value-last)
            self.state[key]=frame[key]=max(lo,min(hi,value))
        for name in self.flags:
            frame[name] = data["hair" if name == "ParamHairPower" else "cloth"]
        for chain in self.chains:
            chain.step(frame)
        return frame

    def render(self, data):
        # Hold the existing vertices as well as the face and springs.
        # The user can change layers or camera without advancing physics.
        if not self.posed or not data.get("hold", False):
            ticks = max(1, min(8, int(data["ticks"])))
            for _ in range(ticks):
                frame = self.tick(data)
            self.renderer.update_pose(self.model.order, self.model.pose(frame))
            self.posed = True
        scale, x, y = self.views[data["view"]]
        scale *= data["zoom"]
        x -= data["panX"]*self.renderer.width/scale
        y -= data["panY"]*self.renderer.height/scale
        selection = self.masks.get(data.get("layer", ""))
        canvas = self.renderer.draw(0, scale, x, y, include=selection,
                                    bgr_on=BACKDROPS[data["bg"]], wire=data.get("wire", False))
        ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 95,
                  cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        if not ok:
            raise ValueError("Preview encoding failed")
        return encoded.tobytes()


def main():
    # Isolate native library diagnostics from the framed pipe.
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    cv2.setNumThreads(2)
    def send(raw):
        out.write(struct.pack("<I", len(raw)))
        out.write(raw)
        out.flush()
    player = Player(Path(sys.argv[1]))
    try:
        send(json.dumps(player.description(), ensure_ascii=False).encode())
        for line in sys.stdin:
            send(player.render(json.loads(line)))
    finally:
        player.renderer.close()
        out.close()


if __name__ == "__main__":
    main()
