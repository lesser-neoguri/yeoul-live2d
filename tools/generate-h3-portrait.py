"""Run MiniMax H3 Image as a local library. No ComfyUI or H3 Studio server."""
import argparse
import os
from pathlib import Path
from h3_brief import english_hints
from portrait_comfy import COMFY, apply_lora, options, runtime, save_png

MODELS = Path(os.environ.get("ATUBER_H3_MODELS", "I:/MODELS/H3"))
ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VAE = "minimax_h3_image_vae_fp16.safetensors"


def portrait_prompt(description):
    hints = english_hints(description)
    notes = ""
    if hints:
        notes = ("\nEnglish cues from the character brief: " + ", ".join(hints) +
                 ". Follow the original brief if a cue is ambiguous.")
    return f"""Create a single original adult anime VTuber character, age 26.
Character brief: {description}{notes}
Vertical anime character illustration designed for Live2D rigging, perfectly symmetrical
frontal stance, face at eye level looking directly ahead, shoulders square to the viewer.
A centered waist-up portrait. Include the complete crown of the head and every hair tip,
with a little white margin around the head and both shoulders. The face is large, both
eyes open with luminous irises and delicate lashes, both brows visible, closed lips with
a soft friendly smile. Clear unobstructed facial features. Fully dressed in opaque
modest high-neck clothing covering chest and shoulders. Arms down, hands outside the frame.
Elegant Japanese anime key art, fine tapered linework, softly painted cel shading,
individual hair locks, gently glowing color, warm cheeks and finely textured fabric.
Pure white seamless background extending to all four edges. Only one isolated character.
No lettering, logos, props, framing elements, additional views or cast shadows."""


def generate(prompt, args, weights):
    nodes, torch = runtime("h3", MODELS)
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning
    with torch.inference_mode():
        print("H3 Image: encoding character brief on GPU 0", flush=True)
        clip, = nodes.CLIPLoader().load_clip(ENCODER, "minimax")
        positive, latent = MiniMaxH3ImageConditioning.execute(
            clip=clip, prompt=prompt, width=1664, height=2336).result
        negative, = nodes.ConditioningZeroOut().zero_out(positive)
        del clip
        print("H3 Image: sampling six steps", flush=True)
        model, = nodes.UNETLoader().load_unet(weights, "default")
        model = apply_lora(model, args)
        samples, = nodes.KSampler().sample(model, args.seed, 6, 1., "euler", "simple",
                                           positive, negative, latent)
        print("H3 Image: decoding portrait", flush=True)
        vae, = nodes.VAELoader().load_vae(VAE)
        images, = nodes.VAEDecode().decode(vae, samples)
        pixels = images[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    save_png(pixels, args, weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=["bf16", "int8_convrot"], default="bf16")
    args, description = options(parser)
    weights = f"minimax_h3_image_pruned_{args.precision}.safetensors"
    for file in (COMFY/"comfy_extras/nodes_minimax_h3.py", MODELS/"diffusion_models"/weights,
                 MODELS/"text_encoders"/ENCODER, MODELS/"vae"/VAE):
        if not file.is_file():
            parser.error(f"Missing local dependency: {file}")
    if args.body_spec:
        from portrait_design import Design
        prompt=Design.read(args.body_spec).base_prompt(description+", "+", ".join(english_hints(description)))
    else:
        prompt=portrait_prompt(description)
    generate(prompt, args, weights)


if __name__ == "__main__":
    main()
