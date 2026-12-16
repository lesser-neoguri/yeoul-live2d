"""One list of facial presets for Studio and its local movie renderer."""
import json

LABELS = {
    "Joy": "기쁨", "Wink": "윙크", "Shy": "수줍음", "Surprise": "놀람",
    "Blush": "홍조", "Cry": "눈물", "Dim": "무표정", "Sparkle": "반짝임",
    "Smile": "미소", "SourcePose": "원화", "EyesOpen": "눈 뜨기"
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def expressions(folder, refs):
    labels = LABELS.copy()
    info = folder/"expressions.json"
    if info.exists():
        labels.update({i["name"]:i["label"] for i in read(info)["items"]})
    result = {}
    for item in refs.get("Expressions", []):
        name = item["Name"]
        if name in labels:
            f = (folder/item["File"]).resolve()
            if not f.is_relative_to(folder.resolve()):
                raise ValueError("Expression outside the export")
            result[name] = read(f)["Parameters"]
    return result, {name:labels[name] for name in result}


def face_items(model, names):
    """Resolve chords from the actual VTube Studio hotkeys, in model order."""
    doc = model.with_name(model.name.removesuffix(".model3.json")+".vtube.json")
    keys = {}
    modifiers = {"LeftControl": "Ctrl", "LeftShift": "Shift", "LeftAlt": "Alt"}
    if doc.exists():
        for entry in read(doc).get("Hotkeys", []):
            triggers = entry.get("Triggers", {})
            if entry.get("Action") != "ToggleExpression" or not entry.get("IsActive", True):
                continue
            chord = [triggers.get(f"Trigger{n}") for n in (1, 2, 3)]
            keys[entry.get("Name")] = " + ".join(modifiers.get(v, v.removeprefix("N"))
                                                 for v in chord if v)
    items = [dict(name=k, label=v, key=keys.get(k, "")) for k, v in names.items()]
    if not items:
        raise ValueError("The avatar has no registered facial expressions")
    return items


def catalogue(model):
    """Only faces. Cloth, hair power, prop switches and gestures are separate."""
    data, names = expressions(model.parent, read(model)["FileReferences"])
    return data, face_items(model, names)


def sheet_items(model, entries, frames, fitted):
    """Match the sheet to the live player, including an inferred eye's source pose."""
    labels = {**LABELS, **{k:v[0] for k,v in fitted.items()}}
    names = {k:labels[k] for k in entries if k in labels}
    if set(names) != set(frames):
        raise ValueError("Face sheet does not cover the registered expressions")
    return [dict(item, frame=frames[item["name"]]) for item in face_items(model, names)]
