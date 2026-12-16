"""Generate an Anima Base v1.0 portrait using the local ComfyUI library."""
import argparse
import os
from pathlib import Path

from h3_brief import english_hints
from portrait_comfy import COMFY, apply_lora, options, runtime, save_png

MODELS = Path(os.environ.get("ATUBER_ANIMA_MODELS", "I:/MODELS/Anima"))
WEIGHTS = "anima-base-v1.0.safetensors"
ENCODER = "qwen_3_06b_base.safetensors"
VAE = "qwen_image_vae.safetensors"
NEGATIVE = ("worst quality, low quality, score_1, score_2, score_3, artist name, blurry, "
            "jpeg artifacts, chromatic aberration, watermark, text, signature, multiple views, "
            "cropped head, profile, head tilt, closed eyes, open mouth, hands up, busy background")


def prompt(brief):
    cues = ", ".join(english_hints(brief))
    return (f"masterpiece, best quality, score_7, safe, solo, anime coloring, {cues}, "
            "looking at viewer, front view, upper body, simple background, white background. "
            f"Character design: {brief}. "
            "A single adult VTuber, age 26, in a fully clothed, centered waist-up portrait. "
            "Standing upright with level shoulders and both arms relaxed at the sides. "
            "Both eyes open, lips closed, subtle smile. Fine clean outlines and separate hair locks. "
            "The whole head is visible with white space above the hair and around the shoulders.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args, description = options(parser)
    for file in (COMFY/"comfy/text_encoders/anima.py", MODELS/"diffusion_models"/WEIGHTS,
                 MODELS/"text_encoders"/ENCODER, MODELS/"vae"/VAE):
        if not file.is_file():
            parser.error(f"Missing local dependency: {file}")
    nodes, torch = runtime("anima", MODELS)
    with torch.inference_mode():
        print("Anima: encoding character brief on GPU 0", flush=True)
        clip, = nodes.CLIPLoader().load_clip(ENCODER, "stable_diffusion")
        encode = nodes.CLIPTextEncode().encode
        if args.body_spec:
            from portrait_design import Design
            cues=", ".join(english_hints(description))
            text=("masterpiece, best quality, safe, adult, full body, solo, standing, front view, "
                  f"shoes, white background, anime coloring, {cues}. "+
                  Design.read(args.body_spec).base_prompt(description))
        else:
            text=prompt(description)
        positive, = encode(clip, text)
        negative, = encode(clip, NEGATIVE)
        del clip
        model, = nodes.UNETLoader().load_unet(WEIGHTS, "default")
        model = apply_lora(model, args)
        # One frame in the 16-channel Wan/Qwen latent format.
        latent = {"samples": torch.zeros((1, 16, 1, 1216//8, 896//8))}
        print("Generating portrait with Anima Base", flush=True)
        samples, = nodes.KSampler().sample(model, args.seed, 34, 4.5, "er_sde", "simple",
                                           positive, negative, latent)
        print("Anima: decoding portrait", flush=True)
        vae, = nodes.VAELoader().load_vae(VAE)
        images, = nodes.VAEDecode().decode(vae, samples)
        pixels = images[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    save_png(pixels, args, WEIGHTS)


if __name__ == "__main__":
    main()
