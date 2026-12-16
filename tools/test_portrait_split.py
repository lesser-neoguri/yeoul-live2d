"""Exercise the split-process contract without loading Torch or downloading models."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import portrait_split


class SplitInferenceTest(unittest.TestCase):
    def test_model_calls_do_not_run_in_the_other_stage(self):
        api = Mock()
        modules = {"utils": Mock(), "utils.inference_utils": api,
                   "utils.torch_utils": Mock(), "torch": Mock()}
        modules["torch"].cuda.max_memory_reserved.return_value = 0
        with patch.dict(sys.modules, modules), patch.dict(os.environ), patch("builtins.print"):
            for stage, resolution in (("layers", 1024), ("depth", 768)):
                api.reset_mock()
                with patch.object(sys, "argv", ["worker", stage, "portrait.png", "local", str(resolution), "42"]):
                    portrait_split.main()
                self.assertEqual(api.apply_layerdiff.call_count, int(stage == "layers"))
                self.assertEqual(api.apply_marigold.call_count, int(stage == "depth"))
                self.assertEqual(api.further_extr.call_count, int(stage == "depth"))
                self.assertEqual(api.method_calls[0].kwargs["resolution"], resolution)
                self.assertEqual(api.method_calls[0].kwargs["seed"], 42)
                if stage == "depth":
                    self.assertTrue(api.further_extr.call_args.kwargs["save_to_psd"])
                    self.assertTrue(api.further_extr.call_args.kwargs["tblr_split"])

    def test_profile_inheritance_and_failure_stop(self):
        script = Path(__file__).with_name("auto-avatar.py")
        main = runpy.run_path(str(script))["main"]
        for flag, inherited in (([], "1"), (["--low-vram"], "0"), ([], "0")):
            with self.subTest(flag=flag, inherited=inherited), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                original = root / "input.jpg"
                original.write_bytes(b"mock")
                argv = ["auto-avatar.py", str(original), "--output", str(root / "out"),
                        "--resolution", "1024", "--layers-only", *flag]
                env = {"YEOUL_LOW_VRAM": inherited}
                failure = subprocess.CalledProcessError(1, "inference")
                with patch.object(sys, "argv", argv), patch.dict(os.environ, env), \
                        patch.dict(main.__globals__, stage_pose=lambda source, *_: source), \
                        patch.object(Path, "is_file", return_value=True), \
                        patch("subprocess.run", side_effect=failure) as run, patch("builtins.print"):
                    with self.assertRaises(subprocess.CalledProcessError):
                        main()
                run.assert_called_once()
                args, kwargs = run.call_args
                if flag or inherited == "1":
                    self.assertEqual(args[0][3].name, "portrait_split.py")
                    self.assertEqual(args[0][4], "layers")
                    self.assertEqual(kwargs["env"]["YEOUL_LOW_VRAM"], "1")
                else:
                    self.assertEqual(args[0][3].name, "inference_psd.py")
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0")
