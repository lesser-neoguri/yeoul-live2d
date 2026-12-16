"""Calibrate new face presets on local renders before geometry validation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from live2d_video import ROOT, Runtime, capture, node_exe
from portrait_expressions import FITTED, FACES, candidates
from portrait_faces import LABELS, sheet_items


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def save(file, data):
    file.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def descriptors(images, path):
    """Compare the visible face, including small changes under hair, offline."""
    import torch
    from transformers import AutoModel
    cpu=os.getenv("YEOUL_FIT_CPU")=="1"
    device="cpu" if cpu else "cuda:0"
    if cpu:
        torch.set_num_threads(min(4,torch.get_num_threads()))
    elif torch.cuda.device_count()!=1:
        raise RuntimeError("Expected only GPU 0 to be visible")
    model = AutoModel.from_pretrained(str(path),local_files_only=True,
                                      dtype=torch.float32 if cpu else torch.bfloat16).eval().to(device)
    features = []
    with torch.inference_mode():
        for start in range(0,len(images),8):
            pixels = torch.from_numpy(images[start:start+8]).to(device).permute(0,3,1,2)/255.
            pixels = (pixels-pixels.new_tensor([.485,.456,.406])[None,:,None,None])
            pixels /= pixels.new_tensor([.229,.224,.225])[None,:,None,None]
            tokens = model(pixels.to(model.dtype)).last_hidden_state.float()
            unit = torch.nn.functional.normalize(tokens,dim=-1)
            # Both the full image token and the localized patch changes matter.
            features.append(torch.cat([unit[:,0],unit[:,1:].flatten(1)/(tokens.size(1)-1)**.5],1).cpu())
    return torch.cat(features).numpy()


def select(features, fixed, groups):
    """Choose visibly different variants without mistaking intensity for quality."""
    kernel = features @ features.T
    d = np.sqrt(np.maximum(0,kernel.diagonal()[:,None]+kernel.diagonal()[None,:]-2*kernel))
    if not np.isfinite(d).all():
        raise ValueError("Non-finite expression feature")
    # Start from the middle strength. Refine against neutral, existing faces
    # and the other selected additions, never against a sibling.
    selected = [group[1] for group in groups]
    for _ in range(2):
        for j,group in enumerate(groups):
            others = list(range(fixed))+selected[:j]+selected[j+1:]
            separation = d[np.ix_(group,others)].min(axis=1)
            scores = separation/np.maximum(separation.max(),1e-7)
            scores[1] += .055
            selected[j] = group[int(np.argmax(scores))]
    return selected


def sample_faces(tmp,count,size,camera,render):
    """Use the same rasterizer as the final movie for the DINOv2 probes."""
    backend=os.getenv("YEOUL_RENDERER","auto").lower()
    if backend!="cpu":
        try:
            from portrait_cuda import Renderer
            with Renderer(tmp/"model",size,size) as actor:
                for i in range(count):
                    layer=Image.fromarray(actor.draw(i,*camera))
                    plate=Image.new("RGB",layer.size,"#fdf2ea")
                    plate.paste(layer,mask=layer.getchannel("A"))
                    plate.save(tmp/f"{i}.png",compress_level=1)
            return "cuda"
        except (ImportError,OSError,ValueError,RuntimeError) as exc:
            if backend=="cuda":
                raise
            print("Face samples: CPU fallback:",str(exc)[:300],flush=True)
    subprocess.run([node_exe(),render,tmp],check=True)
    return "cpu"


def fit(manifest, weights):
    folder = manifest.parent
    render = Path(__file__).with_name("expression-sheet.cjs")
    lib = ROOT/".venv/psm.dll"
    runtime = Runtime(lib,manifest)
    entries = {e["Name"]:folder/e["File"] for e in runtime.refs["Expressions"]}
    limits = {k:tuple(map(float,r)) for k,r in zip(runtime.ids,zip(runtime.low,runtime.base,runtime.high))}
    choices = {k:v for k,v in FITTED.items() if k in entries}
    samples = [(0.,{})]
    if FACES.keys()-entries.keys():
        raise ValueError("Incomplete base expression set")
    originals = [name for name in entries if name in LABELS]
    for name in originals:
        original = read(entries[name])
        samples.append((1.,{p["Id"]:p["Value"] for p in original["Parameters"]}))
    fixed = len(samples)
    groups = []
    for label,values in choices.values():
        start = len(samples)
        samples.extend(candidates(values,limits))
        groups.append(list(range(start,len(samples))))
    x,y,x1,y1 = read(folder/"rig.json")["face"]
    size = 336
    camera = [size/max(1.43*(x1-x),1.26*(y1-y)), (x+x1)/2, (y+y1)/2]
    result = dict(engine="preset",faces=len(originals)+len(choices),controls=len(entries)-len(originals)-len(choices),
                  samples=len(samples),items=[])
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp = Path(temp)
        save(tmp/"camera.json",dict(count=len(samples),size=size,camera=camera))
        capture(lib,manifest,tmp/"model",range(len(samples)),lambda t:samples[round(t*60)][1])
        result["renderer"]=sample_faces(tmp,len(samples),size,camera,render)
        with_images = []
        for i in range(len(samples)):
            with Image.open(tmp/f"{i}.png") as face:
                with_images.append(np.asarray(face.convert("RGB").resize((224,224),Image.Resampling.BICUBIC)))
        images = np.stack(with_images)
        selected = [group[1] for group in groups]
        if (weights/"model.safetensors").is_file() and (weights/"config.json").is_file():
            print("Fitting expressions with local DINOv2 on", "CPU" if os.getenv("YEOUL_FIT_CPU")=="1" else "GPU 0",flush=True)
            features = descriptors(images,weights)
            selected = select(features,fixed,groups)
            result.update(engine=weights.name,gpu=0)
        else:
            result["warning"] = "로컬 DINOv2가 없어 새 표정은 기본 강도로 설정했습니다."
        frames = dict(zip(originals, range(1,fixed)))
        frames.update(zip(choices, selected))
        items = sheet_items(manifest, entries, frames, choices)
        keys = {item["name"]:item["key"] for item in items}
        shown = list(range(fixed))
        for (name,(label,_)),idx in zip(choices.items(),selected):
            strength,values = samples[idx]
            # Verify actual rendered changes. A hidden or unbound face can pass
            # numeric parameter checks while producing identical pictures.
            difference = abs(images[shown].astype(np.int16)-images[idx]).max(axis=-1)
            changed = int((difference>5).sum(axis=(1,2)).min())
            if not changed:
                raise ValueError("Indistinguishable face preset: "+name)
            shown.append(idx)
            data = read(entries[name])
            if {p["Id"] for p in data["Parameters"]} != values.keys():
                raise ValueError("Lost facial controls for "+name)
            for p in data["Parameters"]:
                p["Value"] = values[p["Id"]]
            save(entries[name],data)
            item = dict(name=name,label=label,key=keys[name],strength=strength,changed_pixels=changed)
            result["items"].append(item)
        result["sheet"] = [item["name"] for item in items]
        save(tmp/"items.json",items)
        subprocess.run([node_exe(),render,tmp,folder/"expressions.png"],check=True)
    save(folder/"expressions.json",result)
    print("Fitted",len(choices),"new expressions using",result["engine"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    args = parser.parse_args()
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="0",HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1",HF_HUB_DISABLE_PROGRESS_BARS="1")
    fit(args.manifest.resolve(),Path(os.getenv("ATUBER_EXPRESSION_MODEL","I:/MODELS/dinov2-large")))
