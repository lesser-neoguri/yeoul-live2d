"""Shared, offline body-first controls for the image and rig environments."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

# Ratios are artistic design targets, not human measurements. DWPose reports
# the joints inside the shoulders and pelvis, not the garment silhouette.
BUILDS={
    "slim": ("a lean narrow frame",.135,.095,.108),
    "balanced": ("a balanced average build",.155,.110,.122),
    "athletic": ("an athletic build with broad shoulders and sturdy legs",.190,.118,.135),
    "soft": ("a fuller build with rounded hips and a soft waist",.167,.134,.158),
}


@dataclass(frozen=True)
class Design:
    height: int
    build: str
    outfit: str

    def __post_init__(self):
        if type(self.height) is not int or not 145<=self.height<=205:
            raise ValueError("Height must be an integer from 145 to 205 cm")
        if self.build not in BUILDS:
            raise ValueError("Unknown body type")
        if not isinstance(self.outfit,str) or not 1<=len(self.outfit.strip())<=500:
            raise ValueError("Enter the desired clothing (1 to 500 characters)")

    @classmethod
    def read(cls,path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def report(self):
        return asdict(self)

    @property
    def heads(self):
        return 6.65+(self.height-165)/47.

    @property
    def widths(self):
        # Retain some absolute body breadth when the height changes.
        return [round(n*(165./self.height)**.54,5) for n in BUILDS[self.build][1:]]

    def description(self):
        return (f"an adult of height {self.height} cm, {BUILDS[self.build][0]}, "
                f"natural proportions about {self.heads:.1f} heads tall")

    def base_prompt(self,brief,reference=False):
        who=("Redraw the adult character in the reference as a full-length fitting illustration. "
             "Keep the exact identity, gender presentation, skin tone, hairstyle, hair colour, eyes, "
             "accessories on the head, and the style of the illustration. "
             if reference else "Draw one original adult anime VTuber, age 26. ")
        return (who+f"Character design: {brief}. Body: {self.description()}. "
                "Full body from top of hair to both complete shoes. Use the character brief for the head and "
                "colour palette only. For this first fitting, dress them completely in a simple, opaque, "
                "matte charcoal long-sleeved athletic top with a high crew neck, fitted straight dark navy "
                "training trousers and simple low sneakers. No loose outer layers, props, jewellery on the "
                "body, straps or cape. Both arms relaxed with a small gap beside the waist, hands visible, "
                "feet slightly apart and legs straight. Straight-on view with level shoulders and head, "
                "both bright eyes open looking forward and a relaxed closed smile. Intricate Japanese anime "
                "key art for Live2D with delicate clean tapered ink, flowing layered hair, clear face, "
                "luminous irises and soft cel shading. Pure white background, no floor or shadows, no writing, "
                "no logos, no grid or additional views. A little white margin all around. Do not crop the shoes.")

    def refine_prompt(self,missing,suggestion=""):
        details=json.dumps(list(missing),ensure_ascii=False)
        correction=suggestion or f"Add the following missing garment details: {details}."
        return (f"{correction} Make this costume detail clearly visible. Keep the exact same "
                "illustration, line weight, character, pose and framing. Change nothing else.")

    def dress_prompt(self,issues=()):
        extra=(" Pay particular attention to "+", ".join(issues)+".") if issues else ""
        return (f"Redress this exact illustrated character in this outfit: {self.outfit}. "
                f"Fit the garment to the existing body, {self.description()}. "
                "Replace the entire training outfit including the grey collar directly below the chin, "
                "the trousers and footwear with a cohesive finished costume. "
                "Fully dressed in opaque clothing, from collar to both complete shoes. Draw natural seams, "
                "elegant fabric folds and overlapping edges, with precise clean linework and matching cel shading. "
                "Keep the same head, hair, face, neck, hands, arm gestures, waistline, hip locations, leg lengths "
                "and feet positions. Do not move, enlarge or crop the character. One character only, the same "
                "white background, no shadows on the ground or text."+extra)
