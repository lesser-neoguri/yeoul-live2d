"""Create a first-run VTube Studio preset for an exported portrait."""
import json
from pathlib import Path
from uuid import uuid4

from portrait_expressions import EXTRA, REACTIONS


# Input, Cubism target, input interval, desired output interval, smoothing.
# Leave the extra eye and mouth range available for authored expressions.
_TRACKING = (
    ("FaceAngleX", "ParamAngleX", (-28, 28), (-30, 30), 18),
    ("FaceAngleY", "ParamAngleY", (-22, 22), (-30, 30), 18),
    ("FaceAngleZ", "ParamAngleZ", (-28, 28), (-30, 30), 24),
    ("FaceAngleX", "ParamBodyAngleX", (-30, 30), (-8, 8), 32),
    ("FaceAngleY", "ParamBodyAngleY", (-26, 26), (-7, 7), 34),
    ("FaceAngleZ", "ParamBodyAngleZ", (-30, 30), (-8, 8), 36),
    ("FacePositionX", "ParamBodyShift", (-8, 8), (-.84, .84), 28),
    ("FacePositionX", "ParamBodySway", (-8, 8), (-.76, .76), 52),
    ("EyeOpenLeft", "ParamEyeLOpen", (.08, .87), (0, 1), 12),
    ("EyeOpenRight", "ParamEyeROpen", (.08, .87), (0, 1), 12),
    ("EyeRightX", "ParamEyeBallX", (-1, 1), (.85, -.85), 14),
    ("EyeRightY", "ParamEyeBallY", (-1, 1), (-.8, .8), 14),
    ("BrowLeftY", "ParamBrowLY", (0, 1), (-.75, .75), 19),
    ("BrowRightY", "ParamBrowRY", (0, 1), (-.75, .75), 19),
    ("MouthOpen", "ParamMouthOpenY", (.04, 1), (0, .82), 6),
    ("MouthSmile", "ParamMouthForm", (0, 1), (-.48, .82), 9),
    ("", "ParamBreath", (0, 1), (0, 1), 0),
)


def _tracking(params, animated):
    for source, target, (a, b), (lo, hi), smoothing in _TRACKING:
        if target not in params or target in animated:
            continue
        keys, _ = params[target]
        low, high = float(min(keys)), float(max(keys))
        lo, hi = (max(low, min(high, x)) for x in (lo, hi))
        if lo == hi:
            continue
        yield dict(Name=target.removeprefix("Param"), Folder="", Input=source,
                   InputRangeLower=float(a), InputRangeUpper=float(b),
                   OutputRangeLower=float(lo), OutputRangeUpper=float(hi),
                   ClampInput=True, ClampOutput=True, UseBlinking=False,
                   UseBreathing=target == "ParamBreath", OutputLive2D=target,
                   Smoothing=smoothing, Minimized=False)


def _key(label, file, number):
    # VTS supports two-key chords. Reserve Ctrl+0 to clear every expression.
    if label in ("ClothStill","ClothSoft","ClothFree"):
        modifier, digit = "LeftShift", "F"+str(("ClothStill","ClothSoft","ClothFree").index(label)+1)
    elif label in ("HairBase","HairStrong","HairExtreme"):
        modifier, digit = "LeftControl", "F"+str(("HairBase","HairStrong","HairExtreme").index(label)+1)
    elif label in REACTIONS:
        modifier, digit = "LeftShift", "F"+str(4+list(REACTIONS).index(label))
    elif label in EXTRA:
        modifier, digit = "LeftAlt", "N"+str((list(EXTRA).index(label)+1)%10)
    elif number <= 9:
        modifier, digit = "LeftControl", f"N{number}"
    elif number <= 18:
        modifier, digit = "LeftShift", f"N{number-9}"
    else:
        modifier, digit = "", ""
    triggers = dict(Trigger1=modifier, Trigger2=digit, Trigger3="", ScreenButton=-1)
    return dict(HotkeyID=uuid4().hex, Name=label, File=file, Folder="",
                Action="ToggleExpression" if file else "RemoveAllExpressions",
                Triggers=triggers, IsActive=True, IsGlobal=False, Minimized=False,
                Position=dict(X=0., Y=0., Z=0., Rotation=0.),
                HandGestureSettings=dict(GestureLeft="", GestureRight="", GestureCombinator="AND",
                                         AllowMirroredGesture=False, DeactivateExpWhenGestureNotDetected=False,
                                         SecondsUntilDetection=.5, SecondsDetected=0., PercentDetected=0.),
                LoadModelSettings=dict(LoadAtCurrentPosition=True),
                ColorOverlay=dict(On=False, IsStaticColor=False, Display=-1, WindowName="",
                                  IncludeLeft=False, IncludeMid=False, IncludeRight=False,
                                  BaseValue=0, OverlayValue=0, Smoothing=0, IncludeItems=False,
                                  StaticColor=dict(r=0., g=0., b=0., a=1.)),
                ColorScreenMultiplyPreset=dict(ArtMeshMultiplyAndScreenColors=[]),
                StopsOnLastFrame=False, DeactivateAfterKeyUp=False,
                DeactivateAfterSeconds=False, DeactivateAfterSecondsAmount=5.0,
                OnlyLoadOneRandomItem=False, FadeSecondsAmount=.2,
                OnScreenHotkeyColor=dict(r=1., g=1., b=1., a=1.))


def save_preset(out: Path, name: str, params, expressions) -> Path:
    """Write the VTS companion once. Preserve any user-edited configuration."""
    out = Path(out)
    if not name or Path(name).name != name:
        raise ValueError("Expected a model name without a directory")
    target = out / f"{name}.vtube.json"
    if target.exists():
        return target
    manifest = out / f"{name}.model3.json"
    refs = json.loads(manifest.read_text(encoding="utf-8-sig"))["FileReferences"]

    # Cubism stores relative paths. VTS indexes animations and expressions by
    # filename, including files below motions/ and expressions/.
    def asset(entry):
        path = out / entry["File"]
        if not path.resolve().is_relative_to(out.resolve()) or not path.is_file():
            raise ValueError(f"Missing or non-local model asset: {entry['File']}")
        return path

    motions = refs.get("Motions", {})
    idle_entries = motions.get("TrackingIdle") or motions.get("Idle", [])
    idle = asset(idle_entries[0]) if idle_entries else None
    animated = set()
    if idle:
        curves = json.loads(idle.read_text(encoding="utf-8-sig"))["Curves"]
        animated = {c["Id"] for c in curves if c["Target"] == "Parameter"}
    hotkeys = [_key(e["Name"], asset(e).name, n)
               for n, e in enumerate(expressions, start=1)]
    if hotkeys:
        hotkeys.append(_key("Clear expressions", "", 0))
    preset = dict(
        Version=1, Name=name, ModelID=uuid4().hex,
        FileReferences=dict(Icon="", Model=manifest.name, IdleAnimation=idle.name if idle else "",
                            IdleAnimationWhenTrackingLost=""),
        SavedModelPosition=dict(Position=dict(x=0., y=0., z=0.),
                                Rotation=dict(x=0., y=0., z=0., w=1.),
                                Scale=dict(x=1., y=1., z=1.)),
        ModelPositionMovement=dict(Use=False, X=0, Y=0, Z=0,
                                   SmoothingX=0, SmoothingY=0, SmoothingZ=0),
        ItemSettings=dict(OnlyMoveWhenPinned=False, AllowNormalHotkeyTriggers=True,
                          Multiplier_HeadAngleX=1., Multiplier_HeadAngleY=1., Multiplier_HeadAngleZ=1.,
                          Shift_HeadAngleX=0., Shift_HeadAngleY=0.,
                          Smoothing_HeadAngleX=18., Smoothing_HeadAngleY=18., Smoothing_HeadAngleZ=24.),
        PhysicsSettings=dict(Use=bool(refs.get("Physics")), UseLegacyPhysics=False,
                             PhysicsStrength=50, WindStrength=0, DraggingPhysicsStrength=0),
        GeneralSettings=dict(TimeUntilTrackingLostIdleAnimation=0., EnableExpressionSaving=False),
        ParameterSettings=list(_tracking(params, animated)),
        Hotkeys=hotkeys,
        HotkeySettings=dict(UseKeyboardHotkeys=True, UseOnScreenHotkeys=False,
                            SendOnScreenHotkeysToPC=False, OnScreenHotkeyAlpha=80),
        ArtMeshDetails=dict(ArtMeshesExcludedFromPinning=[], ArtMeshesThatDeleteItemsOnDrop=[],
                            ArtMeshSceneLightingMultipliers=[], ArtMeshMultiplyAndScreenColors=[]),
        ParameterCustomization=dict(ParametersExcludedFromVNetSmoothing=[]),
        PhysicsCustomizationSettings=dict(PhysicsMultipliersPerPhysicsGroup=[],
                                          WindMultipliersPerPhysicsGroup=[],
                                          DraggingPhysicsMultipliersPerPhysicsGroup=[]),
        FolderInfo=dict(HotkeyFolders=[], ConfigItemFolders=[]),
        SavedActiveExpressions=[],
    )
    data = json.dumps(preset, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(data+"\n")
    except FileExistsError:
        # Another export or VTS itself may have created the preset meanwhile.
        pass
    return target
