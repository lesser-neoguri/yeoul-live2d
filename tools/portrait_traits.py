"""Optional local semantic checks before accessory removal.

The same edit asking for ears on every character creates new anatomy. Using
the original before padding also keeps small ears legible on head-and-shoulders
art. Accessory scores help distinguish a bare source from failed restoration.
"""
import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_structure import MODELS

NAME="wd-swinv2-tagger-v3"
ACCESSORIES=("headphones","maid_headdress","hair_ornament","hat","hairclip","hairpin",
             "hair_ribbon","hairband","hair_bow","hair_tie","hair_flower","hair_scrunchie",
             "jewelry","earrings","ear_piercing","necklace","pendant","choker","bracelet",
             "ring","watch","glasses","sunglasses","neck_ribbon","necktie","bowtie",
             "wristband","holding")
LABELS=("animal_ears","fake_animal_ears","animal_ear_fluff","hair_over_one_eye","twintails",
        *ACCESSORIES)


def low_accessory_evidence(profile):
    """Missing scores or a single distant view cannot rule out small accessories."""
    views=profile.get("views",[])
    return (len(views)>=2 and all(view.get(key,1.)<.06
                                  for view in views for key in ACCESSORIES))


def folder():
    return Path(os.environ.get("YEOUL_WD_MODEL",MODELS/NAME))


def installed():
    return all((folder()/name).is_file() for name in ("model.safetensors","selected_tags.csv"))


def _tile(rgba):
    # Downsample before padding long screenshots to avoid creating very
    # large squares. Premultiplication discards arbitrary transparent RGB.
    w,h=rgba.size
    k=448/max(w,h)
    patch=rgba.resize((max(1,round(w*k)),max(1,round(h*k))),Image.Resampling.BICUBIC)
    out=Image.new("RGB",(448,448),"white")
    out.paste(patch,((448-patch.width)//2,(448-patch.height)//2),patch.getchannel('A'))
    return np.asarray(out)[:,:,::-1]


def views(image):
    rgba=image.convert("RGBA")
    box=rgba.getchannel("A").point(lambda n:255 if n>88 else 0).getbbox()
    yield _tile(rgba)
    if box:
        l,t,r,b=box
        h=b-t
        # A second look at the upper portrait helps when the character
        # occupies a narrow slice of a full-length image.
        if h>1.10*(r-l):
            yield _tile(rgba.crop((l,t,r,t+round(.57*h))))


class Reader:
    def __init__(self):
        import timm
        import torch
        from safetensors.torch import load_file
        if not torch.cuda.is_available():
            raise RuntimeError("Character analysis needs GPU 0")
        with (folder()/"selected_tags.csv").open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        self.indices={row["name"]:i for i,row in enumerate(rows)
                      if row["category"]=="0" and row["name"] in LABELS}
        if len(rows)!=10861 or len(self.indices)!=len(LABELS):
            raise ValueError("Wrong tag list for WD SwinV2 v3")
        # No hub request and no dynamic model code. The architecture and
        # normalization are the ones used by this local safetensors file.
        model=timm.create_model("swinv2_base_window8_256",pretrained=False,num_classes=len(rows),
                                img_size=448,window_size=14,act_layer="gelu_tanh")
        model.load_state_dict(load_file(folder()/"model.safetensors"))
        self.model=model.to("cuda:0").eval()

    def scores(self,image):
        import torch
        batch=torch.from_numpy(np.stack(list(views(image)))).to("cuda:0")
        batch=batch.permute(0,3,1,2).float()/127.5-1.
        with torch.inference_mode():
            scores=self.model(batch).sigmoid().cpu().numpy()
        return [{k:round(float(row[i]),4) for k,i in self.indices.items()} for row in scores]


def decide(scores):
    natural=len(scores)>1 and all(v["animal_ears"]>.60 and v["fake_animal_ears"]<.18
                                  for v in scores)
    for view in scores:
        p=view["animal_ears"]
        if p>=.48 and p-view["fake_animal_ears"]>.27 and (
                p>.72 or view["animal_ear_fluff"]>.17):
            natural=True
    return dict(model=NAME,views=scores,retain_ears=natural,available=True)


def conflict(source,edited):
    """Only act on a large reversal. Keep headbands a removable accessory."""
    if not source.get("views") or not edited.get("views"):
        return None
    def peak(trait):
        return max(v["animal_ears"] for v in trait["views"])
    if source["retain_ears"] and peak(edited)<.12:
        return "missing"
    if peak(source)<.12 and edited["retain_ears"] and peak(edited)>.72:
        return "invented"
    return None


def inspect(image):
    if not installed():
        return dict(available=False)
    try:
        return decide(Reader().scores(image))
    except (OSError,ValueError,RuntimeError,ImportError) as exc:
        return dict(available=False,error=type(exc).__name__)
