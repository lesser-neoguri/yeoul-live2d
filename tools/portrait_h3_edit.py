"""Reference-guided edits of registered animation plates in an isolated Comfy worker."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image

from portrait_comfy import COMFY, ROOT, runtime, save_png

ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VAE = "minimax_h3_image_vae_fp16.safetensors"


def _models():
    models = Path(os.environ.get("ATUBER_H3_MODELS", "I:/MODELS/H3"))
    precision = "int8_convrot" if os.environ.get("ATUBER_H3_PRECISION") == "int8_convrot" else "bf16"
    return models, f"minimax_h3_image_pruned_{precision}.safetensors"


def _dependencies():
    python = Path(os.environ.get("YEOUL_H3_PYTHON", COMFY/".venv/Scripts/python.exe"))
    models, weights = _models()
    return (python, COMFY/"comfy_extras/nodes_minimax_h3.py", models/"diffusion_models"/weights,
            models/"text_encoders"/ENCODER, models/"vae"/VAE)


def available():
    """Check local files only. Loading Comfy in the caller would change its CUDA state."""
    return all(path.is_file() for path in _dependencies())


def edit(folder, tasks, gpu=0):
    if str(gpu) != "0":
        raise ValueError("Only GPU 0 is available for avatar creation")
    tasks = list(tasks)
    if not tasks:
        return
    dependencies = _dependencies()
    for path in dependencies:
        if not path.is_file():
            raise FileNotFoundError(f"Missing local H3 dependency: {path}")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([dependencies[0], "-X", "utf8", "-B", "-u", Path(__file__).resolve(),
                    Path(folder).resolve()], input=json.dumps(tasks).encode("utf8"),
                   cwd=ROOT, env=env, check=True)


def _jobs(folder, tasks):
    def plate(name):
        path = Path(name)
        if path.anchor or ".." in path.parts or path.suffix.lower() != ".png":
            raise ValueError(f"Expected a relative PNG plate path: {name}")
        resolved = (folder/path).resolve()
        if not resolved.is_relative_to(folder):
            raise ValueError(f"Plate outside edit folder: {name}")
        return resolved

    jobs = []
    for task in tasks:
        source, output = plate(task["source"]), plate(task["output"])
        prompt, seed = task["prompt"].strip(), task["seed"]
        if not prompt or type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("H3 edits require a prompt and a seed in [0, 2**63)")
        if not prompt.startswith("Edit <Picture"):
            prompt = "Edit <Picture 1>. " + prompt
        with Image.open(source) as image:
            if image.format != "PNG" or image.width % 32 or image.height % 32:
                raise ValueError(f"H3 needs a PNG on the 32-pixel canvas grid: {source}")
            image.verify()
        jobs.append(SimpleNamespace(source=source, output=output, prompt=prompt, seed=seed, lora=None))
    outputs = {job.output for job in jobs}
    if len(outputs) != len(jobs) or outputs.intersection(job.source for job in jobs):
        raise ValueError("Each H3 edit needs a separate output, distinct from every input")
    return jobs


def _render(jobs):
    import numpy as np

    models, weights = _models()
    nodes, torch = runtime("h3", models)
    from comfy import model_management
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning

    with torch.inference_mode():
        vae, = nodes.VAELoader().load_vae(VAE)
        clip, = nodes.CLIPLoader().load_clip(ENCODER, "minimax")
        batch = []
        for job in jobs:
            with Image.open(job.source) as image:
                w, h = image.size
                ref = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32) / 255.)[None]
            print("H3 edit on GPU 0", job.source.name, w, h, job.seed, flush=True)
            torch.manual_seed(job.seed)
            # Both the vision encoder and the diffusion model need the original plate.
            # Explicit dimensions prevent H3's internal reference scaling from moving the rig.
            positive, latent = MiniMaxH3ImageConditioning.execute(
                clip=clip, vae=vae, prompt=job.prompt, width=w, height=h, images={"image_1": ref}).result
            negative, = nodes.ConditioningZeroOut().zero_out(positive)
            batch.append((job, w, h, positive, negative, latent))
        del clip
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        model, = nodes.UNETLoader().load_unet(weights, "default")
        for job, w, h, positive, negative, latent in batch:
            samples, = nodes.KSampler().sample(model, job.seed, 6, 1., "euler", "simple",
                                                positive, negative, latent, denoise=1.)
            images, = nodes.VAEDecode().decode(vae, samples)
            rgb = images[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
            if rgb.shape != (h, w, 3):
                raise RuntimeError(f"H3 changed the registered canvas for {job.source.name}")
            save_png(rgb, job, weights)


if __name__ == "__main__":
    _render(_jobs(Path(sys.argv[1]).resolve(), json.load(sys.stdin)))
