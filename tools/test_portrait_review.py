"""Review thresholds for skin leaks in the compiled model."""
import json
from pathlib import Path
import tempfile
import unittest

from portrait_review import metrics
from portrait_refine import validate


class ScalpReview(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.rig = self.run/"portrait-rig"
        self.rig.mkdir()
        (self.rig/"rig.json").write_text('{"face":[0,0,100,120]}', encoding="utf8")
        (self.rig/"geometry-checks.json").write_text('{"face_anchor_peak_px":{}}', encoding="utf8")

    def report(self, **fields):
        summary = dict(head_hole_poses=0, **fields)
        (self.rig/"hair-checks.json").write_text(json.dumps(dict(summary=summary)), encoding="utf8")
        return metrics(self.run)

    def test_repeated_tear_under_the_neck_enters_the_retry_selection(self):
        path=self.rig/"coverage-checks.json"
        report=dict(status="measured",poses=25,large_poses=10,max_fraction=.006,at_rest=.003)
        path.write_text(json.dumps(report),encoding="utf8")
        self.assertIn("open neckline",metrics(self.run)["issues"])
        report.update(at_rest=0.,large_poses=1)
        path.write_text(json.dumps(report),encoding="utf8")
        self.assertFalse(metrics(self.run)["issues"])
        path.write_text('{"status":"unavailable"}',encoding="utf8")
        self.assertEqual(metrics(self.run)["collar_coverage"]["status"],"unavailable")

    def test_failed_cheek_review_explains_where_to_look(self):
        from portrait_review import review_message
        first=review_message(["cheek distortion"],retried=True)
        self.assertTrue(first.startswith("두 차례 검사 후에도 얼굴 위치"))
        self.assertIn("눈 밑",first)
        self.assertIn("턱",review_message(["jaw distortion"]))
        self.assertNotIn("눈 밑",review_message(["headwear seam"]))

    def test_replaced_rig_does_not_inherit_a_stale_chin_warning(self):
        from portrait_review import clear_rig_warnings, review_message
        warning=review_message(["chin projection"],retried=True)
        report=dict(repair=dict(warnings=["옷 경계 확인",warning]),rebuild_warning=warning)
        clear_rig_warnings(report)
        self.assertEqual(report,dict(repair=dict(warnings=["옷 경계 확인"])))

    def test_local_cheek_problem_is_separate_from_whole_jaw_rms(self):
        good=self.report(cheek_sag_max=.045,cheek_recess_max=.172,socket_recess_max=.083)
        self.assertFalse(good["issues"])
        for q in (dict(cheek_bend_deg=17.),dict(cheek_sag_max=.125),dict(cheek_recess_max=.29),
                  dict(socket_recess_max=.195)):
            self.assertIn("cheek distortion",self.report(**q)["issues"])

    def test_old_report_and_mild_exposure_remain_acceptable(self):
        old = self.report()
        self.assertFalse(old["issues"])
        self.assertIsNone(old["scalp_skin_peak_fraction"])
        mild = self.report(scalp_skin_peak_fraction=.005, scalp_skin_large_poses=1)
        self.assertFalse(mild["issues"])
        self.assertEqual(mild["scalp_skin_peak_fraction"], .005)

    def test_chin_overtaking_the_forehead_enters_retry_and_rejects_redraw(self):
        result=self.report(profile_motion=dict(forehead=.10,chin=.025))
        self.assertEqual(result["profile_motion"]["chin"],.025)
        self.assertFalse(result["issues"])
        for brow,tip in [(.05,.08),(-.08,-.10)]:
            self.assertIn("chin projection",self.report(profile_motion=dict(forehead=brow,chin=tip))["issues"])
            with self.assertRaisesRegex(ValueError,"chin projection"):
                validate(self.run/"original",self.run,result)
        self.report()
        with self.assertRaisesRegex(ValueError,"Missing forehead"):
            validate(self.run/"original",self.run,result)

    def test_severe_exposure_rejects_redraw_without_alpha_holes(self):
        for peak, count in ((.02, 1), (.0045, 3)):
            with self.subTest(peak=peak, count=count):
                qa = self.report(scalp_skin_peak_fraction=peak, scalp_skin_large_poses=count)
                self.assertEqual(qa["hole_poses"], 0)
                self.assertIn("scalp skin exposure", qa["issues"])
                with self.assertRaisesRegex(ValueError, "scalp skin exposure"):
                    validate(self.run/"original", self.run, {})
