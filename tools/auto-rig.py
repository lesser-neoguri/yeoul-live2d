"""Rig a See-through --tblr_split PSD with the Windows portable PSD2Live CLI."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def prepare_layers(source, output, keep_order, keep_expressions):
    """Check the flat See-through stack against its aligned source, bottom to top."""
    reference = source.with_suffix("") / "src_img.png"
    if not reference.is_file() or not source.with_suffix(".psd.json").is_file():
        return source
    from PIL import Image, ImageChops, ImageStat
    from psd_tools import PSDImage

    psd = PSDImage.open(source)
    original = Image.open(reference).convert("RGBA")
    if psd.size != original.size or any(layer.kind != "pixel" for layer in psd):
        return source
    layers = {layer.name: layer for layer in psd}
    if len(layers) != len(psd):
        return source
    pixels = {name: layer.topil().convert("RGBA") for name, layer in layers.items()}
    order = list(layers)
    changes = []
    # Depth medians can put an iris behind opaque sclera or a pendant under clothing.
    pairs = [(f"irides-{s}", f"eyewhite-{s}") for s in ("r", "l")]
    for name, below in ([] if keep_order else [*pairs, ("neckwear", "topwear")]):
        if name not in layers or below not in layers or order.index(name) > order.index(below):
            continue
        target = layers[name]
        ref = original.crop(target.bbox)
        mask = ImageChops.darker(ref.getchannel("A"), pixels[name].getchannel("A"))
        mask = mask.point(lambda a: 255 if a > 64 else 0)
        if not mask.getbbox():
            continue

        def mean_error(stack):
            patch = Image.new("RGBA", ref.size)
            for key in stack:
                x = layers[key].left - target.left
                y = layers[key].top - target.top
                patch.alpha_composite(pixels[key], (x, y))
            delta = ImageChops.difference(patch.convert("RGB"), ref.convert("RGB"))
            return sum(ImageStat.Stat(delta, mask).mean) / 3

        trial = order.copy()
        trial.remove(name)
        trial.insert(trial.index(below) + 1, name)
        before, after = mean_error(order), mean_error(trial)
        if after < before:
            order = trial
            psd.insert(order.index(name), layers[name])
            changes.append(dict(layer=name, above=below, mae_before=round(before, 2),
                                mae_after=round(after, 2)))
    expressions = []
    if not keep_expressions:
        from draft_expressions import add_closed_lashes, add_open_mouth
        expressions = add_closed_lashes(psd) + add_open_mouth(psd)
    if not changes and not expressions:
        return source
    adjusted = output / source.name
    psd.save(adjusted)
    if changes:
        (output / "layer-order.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")
        print(f"Adjusted layer order on a copy: {changes}", flush=True)
    if expressions:
        (output / "generated-layers.json").write_text(json.dumps(expressions), encoding="utf-8")
        print(f"Procedural expression layers on a copy: {expressions}", flush=True)
    return adjusted


def preview(manifest, output, source):
    """Optional on other computers. A failed preview leaves the export available."""
    if not (ROOT / ".venv/psm.dll").is_file() or not (ROOT / "node_modules/pngjs").is_dir():
        print("Preview skipped. See docs/LOCAL-AUTOMATION.md for runtime dependencies.")
        return
    command = [sys.executable, "-B", ROOT / "native/preview_draft.py", manifest,
               output / "preview.png", "--blink-check", output / "blink-check.json"]
    index = source.with_suffix(".psd.json")
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf-8"))
        face = data.get("parts", {}).get("face", {}).get("xyxy")
        if face and data.get("frame_size"):
            w, h = data["frame_size"]
            x, y, x1, y1 = face
            size = min(w, h, max(2*(x1-x), round(1.6*(y1-y))))
            left = min(w-size, max(0, (x+x1-size)//2))
            top = min(h-size, max(0, (y+y1-size)//2))
            command.extend(["--crop", str(left), str(top), str(size)])
    env = dict(os.environ, PATH=str(ROOT / ".local/node22") + os.pathsep + os.environ["PATH"])
    if subprocess.run(command, cwd=ROOT, env=env).returncode:
        print("WARNING: Runtime preview failed. Check the exported draft manually.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Layered RGB PSD")
    parser.add_argument("--output", required=True, type=Path, help="New or empty directory")
    parser.add_argument("--psd2live", type=Path, default=ROOT / ".local" / "psd2live",
                        help="Portable directory containing app/ and runtime/")
    parser.add_argument("--keep-layer-order", action="store_true", help="Skip source-guided reordering")
    parser.add_argument("--keep-expressions", action="store_true", help="Keep original lashes and mouth only")
    parser.add_argument("--no-preview", action="store_true", help="Skip the optional six-pose preview")
    args = parser.parse_args()
    source, output, home = (p.resolve() for p in (args.input, args.output, args.psd2live))
    java, app = home / "runtime/bin/java.exe", home / "app"
    if not java.is_file() or not (app / "PSD2Live.cfg").is_file():
        parser.error(f"Extract the PSD2Live Windows portable release into {home}")
    if not source.is_file() or source.suffix.lower() != ".psd":
        parser.error(f"Missing input PSD: {source}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Refusing to overwrite existing output: {output}")

    # Use the bundled JVM directly for synchronous CLI output and exit status.
    temp = home / "temp"
    temp.mkdir(exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    original = source
    if not args.keep_layer_order or not args.keep_expressions:
        source = prepare_layers(source, output, args.keep_layer_order, args.keep_expressions)
    subprocess.run([
        java, "-Djava.awt.headless=true", "-Dfile.encoding=UTF-8",
        f"-Duser.home={home}", f"-Djava.io.tmpdir={temp}",
        f"-Dskiko.library.path={app}", f"-Dcompose.application.resources.dir={app / 'resources'}",
        "--enable-native-access=ALL-UNNAMED", "--sun-misc-unsafe-memory-access=allow",
        "-cp", str(app / "*"), "io.github.psd2live.MainKt",
        "--input", source, "--output", output, "--lang", "en", "--mesh-spacing", "40",
    ], cwd=home, check=True)

    manifests = list(output.rglob("*.model3.json"))
    if len(manifests) != 1:
        raise RuntimeError(f"Expected one .model3.json, found {len(manifests)}")
    manifest = manifests[0]
    refs = json.loads(manifest.read_text(encoding="utf-8-sig"))["FileReferences"]
    with (manifest.parent / refs["Moc"]).open("rb") as moc:
        if moc.read(4) != b"MOC3":
            raise RuntimeError("Invalid .moc3 signature")
    if not refs["Textures"] or not all((manifest.parent / t).is_file() for t in refs["Textures"]):
        raise RuntimeError("Missing Live2D textures")
    for ref in [refs["Physics"], refs["DisplayInfo"],
                *(e["File"] for e in refs.get("Expressions", [])),
                *(m["File"] for group in refs.get("Motions", {}).values() for m in group)]:
        json.loads((manifest.parent / ref).read_text(encoding="utf-8-sig"))
    print(f"Live2D model: {manifest}", flush=True)
    if not args.no_preview:
        preview(manifest, output, original)


if __name__ == "__main__":
    main()
