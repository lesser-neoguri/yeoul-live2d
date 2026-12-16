"""Local GPU 0 runtime shared by Anima and MiniMax H3 Image."""
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COMFY = Path(os.environ.get("ATUBER_COMFY_DIR",
             Path(os.environ.get("LOCALAPPDATA", "")) /
             "Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI"))


def runtime(engine, models):
    sys.dont_write_bytecode = True
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0",
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(COMFY))
    work = ROOT/".local"/(engine+"-runtime")
    work.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--base-directory", str(work)]
    import comfy.options
    comfy.options.enable_args_parsing()
    import folder_paths
    import nodes
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Local portrait generation requires CUDA GPU 0")
    for kind in ("diffusion_models", "text_encoders", "vae"):
        folder_paths.add_model_folder_path(kind, str(models/kind), is_default=True)
    return nodes, torch


def options(parser):
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", type=int, choices=[0], default=0)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--strength", type=float, default=.8)
    parser.add_argument("--trigger", default="")
    parser.add_argument("--body-spec", type=Path)
    args = parser.parse_args()
    description = args.prompt_file.read_text(encoding="utf-8-sig").strip()
    if not description or not 0 <= args.seed < 2**63:
        parser.error("Provide a nonempty brief and a seed in [0, 2**63)")
    if args.output.suffix.lower() != ".png":
        parser.error("Output must be a PNG")
    if args.lora:
        if args.lora.suffix.lower() != ".safetensors" or not args.lora.is_file():
            parser.error("Missing LoRA safetensors file")
        if not 0 < args.strength <= 1.5:
            parser.error("LoRA strength must be above 0 and at most 1.5")
        if args.trigger and args.trigger.casefold() not in description.casefold():
            description = args.trigger + ", " + description
    args.output = args.output.resolve()
    return args, description


def apply_lora(model, args):
    if not args.lora:
        return model
    import comfy.sd
    import comfy.utils
    print("Loading LoRA", args.lora.name, args.strength, flush=True)
    weights = comfy.utils.load_torch_file(str(args.lora), safe_load=True)
    patched, _ = comfy.sd.load_lora_for_models(model, None, weights, args.strength, 0.)
    count = len(patched.patches)
    if not count:
        raise ValueError("LoRA incompatible: no matching diffusion weights")
    print("LoRA patched", count, "weights", flush=True)
    return patched


def save_png(pixels, args, weights):
    from PIL import Image, PngImagePlugin
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Model", weights)
    metadata.add_text("Seed", str(args.seed))
    if args.lora:
        metadata.add_text("LoRA", args.lora.name)
        metadata.add_text("LoRA strength", str(args.strength))
        metadata.add_text("LoRA trigger", args.trigger)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".png", delete=False) as f:
        temp = Path(f.name)
    try:
        Image.fromarray(pixels).convert("RGB").save(temp, pnginfo=metadata)
        with Image.open(temp) as image:
            image.verify()
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {output}", flush=True)
