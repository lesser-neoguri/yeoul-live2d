"""One See-through stage per CUDA process for cards with limited VRAM."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("layers", "depth"))
    parser.add_argument("image", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("resolution", type=int)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
    from utils.inference_utils import apply_layerdiff, apply_marigold, further_extr
    from utils.torch_utils import seed_everything
    import torch

    seed_everything(args.seed)
    image = args.image.resolve()
    destination = image.parent
    options = dict(save_dir=str(destination), seed=args.seed, resolution=args.resolution)
    print(f"Running {args.stage} in a separate process", flush=True)
    if args.stage == "layers":
        apply_layerdiff(str(image), str(args.weights), num_inference_steps=30, **options)
    else:
        apply_marigold(str(image), str(args.weights), num_inference_steps=-1, **options)
        further_extr(str(destination / image.stem), rotate=False, save_to_psd=True, tblr_split=True)
    print(f"{args.stage} peak PyTorch reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
