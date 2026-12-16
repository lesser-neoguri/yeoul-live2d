"""CPU-only contract tests for the local H3 plate worker."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import portrait_h3_edit as h3


class H3PlateWorker(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        self.task = dict(source="FrontHair.png", output="FrontHair-edit.png",
                         prompt="Keep fine strands.", seed=2033456)
        Image.new("RGB", (64, 96)).save(self.folder/self.task["source"])

    def test_reference_prompt_and_seed(self):
        job, = h3._jobs(self.folder, [self.task])
        self.assertEqual(job.prompt, "Edit <Picture 1>. Keep fine strands.")
        self.assertEqual(job.seed, self.task["seed"])
        prefixed, = h3._jobs(self.folder, [dict(self.task, prompt=job.prompt)])
        self.assertEqual(job, prefixed)

    def test_protect_source_and_registered_size(self):
        for fields in ({"output": "../outside.png"}, {"output": "FrontHair.png"},
                       {"seed": -1}, {"seed": 2**63}, {"prompt": " "}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                h3._jobs(self.folder, [dict(self.task, **fields)])
        with self.assertRaises(ValueError):
            h3._jobs(self.folder, [self.task, self.task])
        Image.new("RGB", (65, 96)).save(self.folder/self.task["source"])
        with self.assertRaisesRegex(ValueError, "canvas"):
            h3._jobs(self.folder, [self.task])

    @patch.object(h3.subprocess, "run")
    def test_offline_worker_and_failure_propagation(self, run):
        with self.assertRaises(ValueError):
            h3.edit(self.folder, [self.task], gpu=2)
        with patch.object(h3, "_dependencies", return_value=(self.folder/"missing",)):
            self.assertFalse(h3.available())
            with self.assertRaises(FileNotFoundError):
                h3.edit(self.folder, [self.task])
        run.assert_not_called()
        run.side_effect = subprocess.CalledProcessError(1, "worker")
        with patch.object(h3, "_dependencies", return_value=(Path(__file__),)):
            self.assertTrue(h3.available())
            with self.assertRaises(subprocess.CalledProcessError):
                h3.edit(self.folder, [self.task])
        args = run.call_args.kwargs
        self.assertTrue(args["check"])
        self.assertEqual(json.loads(args["input"]), [self.task])
        self.assertEqual(args["env"]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(args["env"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(args["env"]["TRANSFORMERS_OFFLINE"], "1")
