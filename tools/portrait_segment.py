"""Point-driven, local-only segmentation for visibly missing costume parts.

The image encoder runs once for all prompts in a painting. Exporters without
the optional checkpoint can still open previously separated PSDs.
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_structure import MODELS

NAME = "sam2.1-hiera-large"
FILES = ("config.json", "processor_config.json", "preprocessor_config.json", "model.safetensors")


def folder():
    return Path(os.environ.get("YEOUL_SAM2_MODEL", MODELS / NAME))


def installed():
    root = folder()
    return all((root / f).is_file() for f in FILES)


def segments(rgba, points, labels):
    """Return the three low-resolution logits and predicted IoUs for each query."""
    import torch
    from transformers import Sam2Model, Sam2Processor
    from transformers.utils import logging as hf_logging

    if not torch.cuda.is_available():
        raise RuntimeError("Costume reconstruction needs local CUDA 0")
    if len(points) != len(labels) or not points:
        raise ValueError("Point and label counts disagree")
    # The official checkpoint also ships video memory. Only its shared
    # image encoder, point encoder and mask decoder are needed here.
    root = folder()
    processor = Sam2Processor.from_pretrained(root, local_files_only=True)
    # Studio captures stderr in its job log. Loading thousands of tensors
    # with a terminal progress bar buries the useful diagnosis in that file.
    progress = hf_logging.is_progress_bar_enabled()
    try:
        if progress:
            hf_logging.disable_progress_bar()
        model = Sam2Model.from_pretrained(root, local_files_only=True).eval().to("cuda:0")
    finally:
        if progress:
            hf_logging.enable_progress_bar()
    source = Image.fromarray(rgba)
    rgb = Image.new("RGB", source.size, "white")
    rgb.paste(source, mask=source.getchannel("A"))
    batch = processor(images=rgb, input_points=[points], input_labels=[labels],
                      return_tensors="pt").to("cuda:0")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                enabled=torch.cuda.is_bf16_supported()):
        out = model(**batch)
    masks = out.pred_masks[0].float().cpu().numpy()
    scores = out.iou_scores[0].float().cpu().numpy()
    if (masks.ndim != 4 or len(masks) != len(points) or masks.shape[:2] != scores.shape
            or not np.isfinite(scores).all() or not np.isfinite(masks).all()):
        raise ValueError("Invalid local segmentation output")
    return masks, scores
