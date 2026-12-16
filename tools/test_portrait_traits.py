"""Identity guards for the local accessory-removal pass. No GPU in CI."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import portrait_traits as traits
import portrait_repair as repair


def result(*scores,fake=.03,fluff=.05):
    return traits.decide([dict(animal_ears=p,fake_animal_ears=fake,animal_ear_fluff=fluff)
                          for p in scores])


class Traits(unittest.TestCase):
    def test_no_model_keeps_generic_prompt(self):
        with patch.object(traits,"installed",return_value=False):
            self.assertFalse(traits.inspect(None)["available"])
        self.assertNotIn("animal ears",repair.underpaint_prompt({}))
        self.assertIn("animal ears",repair.underpaint_prompt(result(.93)))

    def test_exclude_costume_and_ambiguous_views(self):
        self.assertFalse(result(.87,.9,fake=.85)["retain_ears"])
        self.assertFalse(result(.65,.18)["retain_ears"])
        self.assertTrue(result(.65,.7)["retain_ears"])
        self.assertTrue(result(.58,fluff=.34)["retain_ears"])

    def test_strong_reversals(self):
        self.assertEqual(traits.conflict(result(.9),result(.002)),"missing")
        self.assertEqual(traits.conflict(result(.004),result(.94)),"invented")
        self.assertIsNone(traits.conflict(result(.93),result(.26)))
        self.assertIsNone(traits.conflict(result(.94),{}))

    def test_transparent_pixels_cannot_drive_identity(self):
        im=Image.new("RGBA",(72,400),(20,250,100,0))
        im.paste((84,115,212,255),(8,10,63,281))
        full,head=list(traits.views(im))
        for tile in [full,head]:
            self.assertEqual(tile.shape,(448,448,3))
            self.assertTrue(np.all(tile[0,0]==255))
            np.testing.assert_array_equal(tile[180,224],[212,115,84])

    def test_retry_once_and_replace_only_on_registered_improvement(self):
        for feature_ok,pose_ok in [(True,True),(True,False),(False,True)]:
            with self.subTest(feature_ok=feature_ok,pose_ok=pose_ok), tempfile.TemporaryDirectory() as work:
                folder=Path(work)
                for p,color in [("labels","red"),("extended","blue"),("clean","white")]:
                    Image.new("RGB",(128,128),color).save(folder/(p+".png"))
                task=dict(source="extended.png",output="clean.png",prompt="keep",seed=99)
                report=dict(traits=result(.9),warnings=[])
                def render(path,tasks,gpu):
                    self.assertEqual(len(tasks),1)
                    self.assertEqual(gpu,0)
                    self.assertIn("animal ears",tasks[0]["prompt"])
                    Image.new("RGB",(128,128),"black").save(path/tasks[0]["output"])
                def align(*args):
                    if not pose_ok:
                        raise ValueError("pose drift")
                    return None,142
                runs=[result(.003),result(.96 if feature_ok else .002)]
                with patch.object(traits,"inspect",side_effect=runs), \
                     patch.object(repair,"edit",side_effect=render) as edit, \
                     patch.object(repair,"align_clean",side_effect=align):
                    repair.check_silhouette(folder,task,report,0)
                    self.assertEqual(edit.call_count,1)
                accepted=feature_ok and pose_ok
                self.assertEqual(report["silhouette_checks"][0]["accepted"],accepted)
                self.assertEqual(bool(report["warnings"]),not accepted)
                with Image.open(folder/"clean.png") as im:
                    self.assertEqual(im.getpixel((12,42))[0],0 if accepted else 255)

    def test_unused_head_proposal_never_triggers_retry(self):
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            Image.new("RGB",(128,128),"green").save(folder/"labels.png")
            with patch.object(traits,"inspect") as inspect:
                repair.check_silhouette(folder,{},dict(traits=result(.002)),0)
                inspect.assert_not_called()


if __name__=="__main__":
    unittest.main()
