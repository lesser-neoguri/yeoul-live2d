"""Local masked editing worker. Run in the image environment, then release CUDA."""
import argparse
import json
import os
from pathlib import Path
import runpy


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("request", type=Path)
    cli.add_argument("--gpu", type=int, choices=[0], default=0)
    args = cli.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu),
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1")
    shared = runpy.run_path(str(Path(__file__).with_name("generate-portrait.py")))
    shared["_use_shared_torch"]()
    import torch
    import numpy as np
    from PIL import Image
    from diffusers import QwenImage21Pipeline
    from diffusers.utils import logging
    logging.disable_progress_bar()
    model = Path(os.environ.get("ATUBER_IMAGE_MODEL",shared["DEFAULT_MODEL"]))
    if not (model/"model_index.json").is_file():
        raise FileNotFoundError(model)
    print("Restoring with local", model.name, flush=True)
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expected only GPU 0 to be visible")
    print("GPU 0:",torch.cuda.get_device_name(0),flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(str(model), dtype=torch.bfloat16,
                                              local_files_only=True).to("cuda:0")
    pipe.set_progress_bar_config(disable=True)
    if str(args.request)=="-":
        # A local batch can reuse one copy of the model. No network listener.
        import sys,traceback
        print("READY",flush=True)
        for line in sys.stdin:
            try:
                item=json.loads(line)
                render(pipe,Path(item["folder"]),item["tasks"])
                print("DONE",flush=True)
            except Exception:
                traceback.print_exc()
                print("FAILED",flush=True)
    else:
        render(pipe,args.request.parent,json.loads(args.request.read_text(encoding="utf-8")))


def render(pipe,folder,requests):
    import torch
    import numpy as np
    from PIL import Image
    from portrait_edges import find_cuts, correction_mask
    from PIL import ImageFilter
    requests=list(requests)
    for request in requests:
        target = folder / request["output"]
        source = Image.open(folder / request["source"]).convert("RGB")
        if "garment_review" in request:
            import portrait_garment_review as inspection
            params = request["garment_review"]
            try:
                brief = params["brief"]
                items = (inspection.phrases(brief, params["items"]) if params.get("items")
                         else inspection.plan(pipe, brief))
                votes, checks = inspection.inspect(pipe, source, items, params.get("regions"))
                missing = [key for key, vote in votes.items() if vote == 0]
                hint = inspection.instruction(pipe, brief, missing, checks)
                data = dict(model="Qwen3-VL", items=items, votes=votes, suggestion=hint, locations=checks)
            except (TypeError, KeyError, IndexError, ValueError, RuntimeError) as ex:
                # Geometry and matte checks still run if an optional decoder is
                # missing, returns incomplete JSON or has insufficient memory.
                if isinstance(ex, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                data = dict(items=[], votes={}, error=type(ex).__name__)
            target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
            continue
        w,h = request.get("size",source.size)
        print("Editing",target.name,w,h,flush=True)
        gen = torch.Generator("cpu").manual_seed(request["seed"])
        callback = None
        with torch.inference_mode():
            if request.get("mask"):
                # Flow-matched inpainting. At each noise level the unmasked
                # tokens follow the source, using one consistent noise sample.
                a = pipe.image_processor.preprocess(source.convert("RGBA"), width=w, height=h).unsqueeze(2)
                z = pipe._encode_vae_image(a.to("cuda:0",pipe.vae.dtype), gen)
                _,ch,_,lh,lw = z.shape
                known = pipe._pack_latents(z,1,ch,lh,lw)
                noise = torch.randn(known.shape,generator=gen,dtype=known.dtype).to(known.device)
                mask = Image.open(folder/request["mask"]).convert("L").resize((lw,lh),Image.Resampling.BOX)
                free = torch.from_numpy(np.array(mask,dtype=np.float32)/255).reshape(1,-1,1).to(known)
                def anchor(pipeline,i,t,state):
                    sigma = pipeline.scheduler.sigmas[i+1].to(known)
                    protected = (1-sigma)*known+sigma*noise
                    return {"latents":torch.lerp(protected,state["latents"].to(known),free).to(state["latents"])}
                callback = anchor
            ref = Image.open(folder/request["reference"]).convert("RGB") if "reference" in request else source
            output = pipe(prompt=request["prompt"],image=ref,width=w,height=h,
                          generator=gen,use_kv_cache=True,callback_on_step_end=callback).images[0]
            image=output.convert("RGB")
            image.save(target)
            print("Saved",target.name,flush=True)
            if request.get("check_edges"):
                box,edges=request["check_edges"]
                cuts=find_cuts(image,box,edges)
                if cuts:
                    correction_mask(image,box,cuts).save(folder/"edge-mask.png")
                    # Append only one correction, keeping the labels and clean
                    # drawing independent of small edits at the frame border.
                    requests.append(dict(source=target.name,mask="edge-mask.png",output="edge-fix.png",
                        seed=request["seed"]+1,prompt=request["refine_prompt"],fix=[box,edges,cuts]))
            if request.get("fix"):
                box,edges,cuts=request["fix"]
                mask=Image.open(folder/request["mask"]).filter(ImageFilter.GaussianBlur(4))
                candidate=Image.composite(image,source,mask)
                remaining=find_cuts(candidate,box,edges)
                accepted=len(remaining)<len(cuts)
                if accepted:
                    candidate.save(folder/request["source"])
                (folder/"edges.json").write_text(json.dumps(dict(cuts=cuts,accepted=accepted,
                    remaining=remaining if accepted else cuts)),encoding="utf8")


if __name__ == "__main__":
    main()
