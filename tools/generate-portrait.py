"""Generate an original, rig-friendly avatar portrait from a local text file.

Run with .local/image-venv/Scripts/python.exe. The image venv uses a separate
Diffusers install and shares CUDA PyTorch with the See-through environment.
No model downloads, remote code, or cloud inference are used.
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile


DEFAULT_MODEL = Path("I:/MODELS/Qwen-Image-2.1-Turbo")


def _use_shared_torch():
    # Append last so image-specific packages win over See-through's older
    # Transformers/Diffusers. Never change the See-through environment.
    local = Path(__file__).resolve().parents[1] / ".local"
    shared = local / "seethrough-venv/Lib/site-packages"
    if (shared / "torch").is_dir() and str(shared) not in sys.path:
        sys.path.append(str(shared))


def portrait_prompt(description):
    return f"""A single original adult anime VTuber, age 26, with the following character design.
{description}

One high-quality, richly finished Japanese anime illustration made as source artwork for Live2D.
Vertical portrait, perfectly front-facing and centered, from the crown of the head to the waist.
The complete hairstyle has a clear white margin above and on both sides. Show the entire width
of the shoulders. The head occupies the upper half of the image. Level head, straight neck,
shoulders square to the camera. Both eyes wide open, irises looking directly ahead, both pupils
and brows visible, hair framing the face away from the eyes. Relaxed expression, gentle smile
with lips together and mouth fully closed. Arms lowered naturally against the sides, hands out
of frame. Fully clothed in opaque, modest, high-necked clothing covering the chest and shoulders.
Delicate clean tapered line art, luminous layered irises with crisp highlights, fine flowing
locks of hair, soft painterly cel shading, warm translucent blush and detailed fabric texture.
Uniform pure white background all the way to the edges. Isolated character only, no cast shadow,
no props, no text, no letters, no watermark, no layout panels, no reference sheet."""


def generate(description, output, seed, gpu, model, design=None):
    if gpu != 0:
        raise ValueError("Only GPU 0 is available for avatar creation")
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0",
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
    _use_shared_torch()
    import torch
    from diffusers import QwenImage21Pipeline
    from diffusers.utils import logging as diffusion_logging
    from PIL import Image, PngImagePlugin

    diffusion_logging.disable_progress_bar()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"GPU {gpu} must support CUDA and bfloat16")
    print(f"Loading {model.name} on GPU {gpu}", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(
        str(model), dtype=torch.bfloat16, local_files_only=True
    ).to("cuda:0")
    pipe.set_progress_bar_config(disable=True)
    # Use the eight-step sampling schedule bundled with the Turbo checkpoint.
    print(f"Generating portrait, seed {seed}", flush=True)
    with torch.inference_mode():
        prompt=design.base_prompt(description) if design else portrait_prompt(description)
        image = pipe(prompt=prompt, width=1280, height=1792,
                     use_kv_cache=True, generator=torch.Generator("cpu").manual_seed(seed)).images[0]

    output.parent.mkdir(parents=True, exist_ok=True)
    info = PngImagePlugin.PngInfo()
    info.add_text("Model", model.name)
    info.add_text("Seed", str(seed))
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".png", delete=False) as f:
        temp = Path(f.name)
    try:
        image.convert("RGB").save(temp, pnginfo=info)
        with Image.open(temp) as result:
            result.verify()
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-file", type=Path, required=True, help="UTF-8 character description")
    parser.add_argument("--output", type=Path, required=True, help="Destination PNG")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", type=int, choices=[0], default=0)
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("ATUBER_IMAGE_MODEL", DEFAULT_MODEL)))
    parser.add_argument("--body-spec", type=Path)
    args = parser.parse_args()
    description = args.prompt_file.read_text(encoding="utf-8-sig").strip()
    if not description:
        parser.error("Provide a non-empty character description")
    if args.output.suffix.lower() != ".png":
        parser.error("Output must be a PNG")
    if not 0 <= args.seed < 2**63:
        parser.error("Expected a seed in [0, 2**63)")
    if not (args.model / "model_index.json").is_file():
        parser.error(f"Missing local Qwen-Image-2.1-Turbo checkpoint at {args.model}")
    design=None
    if args.body_spec:
        from portrait_design import Design
        design=Design.read(args.body_spec)
    generate(description, args.output.resolve(), args.seed, args.gpu, args.model.resolve(), design)


if __name__ == "__main__":
    main()
