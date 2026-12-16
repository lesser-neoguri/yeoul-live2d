"""The local player and the movie must present the same set of face controls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from portrait_faces import catalogue, sheet_items


class ExpressionList(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root/"Guide.model3.json"

    def export(self, names):
        entries = [dict(Name=n, File=n+".exp3.json") for n in names]
        self.model.write_text(json.dumps(dict(FileReferences=dict(Expressions=entries))), encoding="utf8")
        for item in entries:
            (self.root/item["File"]).write_text(json.dumps(dict(Parameters=[
                dict(Id="ParamEyeLOpen", Value=.18)])), encoding="utf8")

    def test_exclude_nonface_controls_and_resolve_hotkeys(self):
        self.export(["Joy", "HideShirt", "Wink", "Gentle", "HairStrong", "WaveR", "PropOff"])
        (self.root/"expressions.json").write_text(json.dumps(dict(
            items=[dict(name="Gentle", label="차분함")])), encoding="utf8")
        hotkeys = [dict(Name=n, IsActive=n!="Joy", Action="ToggleExpression",
                        Triggers=dict(Trigger1="LeftControl", Trigger2="N3"))
                   for n in ("Joy", "Gentle")]
        (self.root/"Guide.vtube.json").write_text(json.dumps(dict(Hotkeys=hotkeys)), encoding="utf8")
        values, labels = catalogue(self.model)
        self.assertEqual(list(values), ["Joy", "Wink", "Gentle"])
        self.assertEqual([i["label"] for i in labels], ["기쁨", "윙크", "차분함"])
        self.assertEqual([i["key"] for i in labels], ["", "", "Ctrl + 3"])

    def test_sheet_uses_movie_order_and_only_reported_chords(self):
        fitted = {"Focus":("집중",{})}
        entries = ["Wink","WaveR","Joy","SourcePose","EyesOpen","Focus"]
        self.export(entries)
        doc = dict(Hotkeys=[dict(Name="Focus", Action="ToggleExpression",
                                 Triggers=dict(Trigger1="LeftShift", Trigger2="F4"))])
        (self.root/"Guide.vtube.json").write_text(json.dumps(doc), encoding="utf8")
        (self.root/"expressions.json").write_text(json.dumps(dict(
            items=[dict(name="Focus", label="집중")])) , encoding="utf8")
        frames = dict(Joy=1,Wink=2,Focus=18,SourcePose=10,EyesOpen=11)
        sheet = sheet_items(self.model, entries, frames, fitted)
        self.assertEqual([s["frame"] for s in sheet], [2,1,10,11,18])
        self.assertEqual(sheet[-1]["key"],"Shift + F4")
        self.assertEqual([{k:v for k,v in s.items() if k!="frame"} for s in sheet],
                         catalogue(self.model)[1])
        del frames["Joy"]
        with self.assertRaisesRegex(ValueError, "does not cover"):
            sheet_items(self.model, entries, frames, fitted)

    def test_missing_vtube_sidecar_and_empty_export(self):
        self.export(["Smile"])
        self.assertEqual(catalogue(self.model)[1][0]["key"], "")
        self.export(["HideShirt", "HairStrong"])
        with self.assertRaisesRegex(ValueError, "no registered"):
            catalogue(self.model)

    def test_reject_escaping_file_reference(self):
        self.model.write_text(json.dumps(dict(FileReferences=dict(Expressions=[
            dict(Name="Joy", File="../other.exp3.json")]))), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "outside"):
            catalogue(self.model)


if __name__ == "__main__":
    unittest.main()
