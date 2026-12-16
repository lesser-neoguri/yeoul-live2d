"""Result publication and recovery with a half-finished first export."""
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from portrait_publish import install


class Publication(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run=Path(tmp.name)/"run"
        self.stage=self.run/"retry"
        self.backup=self.run/"rejected"
        for root,tag in ((self.run,"first"),(self.stage,"second")):
            root.mkdir()
            (root/"pose").mkdir()
            (root/"pose/manifest.json").write_text("same")
            (root/"pose/dressed.png").write_text("dressed")
            (root/"portrait.png").write_text("registered")
            (root/"portrait.psd").write_text(tag)
            (root/"portrait").mkdir()
            (root/"portrait/art.png").write_text(tag)
        self.items=("portrait","portrait.psd","portrait.png")

    def locked(self,count):
        rename=Path.rename
        def sometimes(src,dest):
            nonlocal count
            if src==self.stage/"portrait.psd" and count>0:
                count-=1
                raise PermissionError("still in use")
            return rename(src,dest)
        with patch.object(Path,"rename",sometimes),patch("portrait_publish.time.sleep"):
            install(self.run,self.stage,self.backup,self.items)

    def verify(self,root,tag):
        self.assertEqual((root/"portrait.psd").read_text(),tag)
        self.assertEqual((root/"portrait/art.png").read_text(),tag)

    def test_retry_locked_file_and_leave_identical_input_alone(self):
        self.locked(1)
        self.verify(self.run,"second")
        self.verify(self.backup,"first")
        self.assertFalse((self.backup/"portrait.png").exists())
        self.assertTrue((self.stage/"portrait.png").is_file())

    def test_rollback_with_first_pass_and_retry_intact(self):
        with self.assertRaises(PermissionError):
            self.locked(10)
        self.verify(self.run,"first")
        self.verify(self.stage,"second")
        self.assertFalse(self.backup.exists())

    def test_cannot_rename_outside_job(self):
        with self.assertRaises(ValueError):
            install(self.run,self.stage,self.run.parent/"rejected",self.items)
        with self.assertRaises(ValueError):
            install(self.run,self.stage,self.backup,("../source.png",))
        self.verify(self.run,"first")

    def test_recover_verified_same_input_only(self):
        select=runpy.run_path(str(Path(__file__).with_name("studio-upgrade.py")))["checked_retry"]
        def digest(txt):
            return hashlib.sha256(txt.encode()).hexdigest()
        (self.run.parent/"portrait.png").write_text("input")
        report=dict(portrait_error="failed",input_sha256=digest("input"),
                    sha256=digest("registered"),dressed_sha256=digest("dressed"),pose_guide=True,
                    separation_review=dict(attempts=[dict(failed=True),dict(verified=True)]))
        second=dict(seed=43,layers=["face"],sha256=report["sha256"],psd_sha256=digest("second"))
        (self.stage/"run.json").write_text(json.dumps(second))
        rig=self.stage/"portrait-rig"
        rig.mkdir()
        for name,data in (("rig",dict(face=[0,0,100,120],source_sha256=second["psd_sha256"])),
                          ("geometry-checks",dict(face_anchor_peak_px={},face_shape=dict(poses=65))),
                          ("hair-checks",dict(summary=dict(poses=28))),("motion-checks",dict(issues=[]))):
            (rig/(name+".json")).write_text(json.dumps(data))
        self.assertEqual(select(self.run,report),self.stage)
        self.assertEqual(report["seed"],43)
        (rig/"motion-checks.json").write_text('{"issues":["stretch"]}')
        with self.assertRaisesRegex(ValueError,"checks"):
            select(self.run,report)
        (self.stage/"portrait.psd").write_text("mismatch")
        with self.assertRaisesRegex(ValueError,"source"):
            select(self.run,report)
        self.verify(self.run,"first")
