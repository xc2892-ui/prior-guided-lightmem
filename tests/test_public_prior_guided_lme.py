"""Offline check for the LongMemEval-S paired launcher and its frozen imports."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PriorGuidedLongMemEvalTests(unittest.TestCase):
    def test_full_plan_binds_frozen_modules_without_execution(self):
        script = """
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd() / "scripts"))
import run_prior_guided_lme as launcher

assert Path(launcher.frozen.__file__).parent == launcher.FROZEN
assert Path(launcher.frozen.api_meter.__file__).parent == launcher.FROZEN
assert Path(launcher.frozen.lme.__file__).parent == launcher.REPRODUCTION

manifest = {
    "benchmark": "LongMemEval-S",
    "dataset_sha256": launcher.frozen.lme.PAPER_DATASET_SHA256,
    "dataset_history_count": 500,
    "selection": range(500),
    "paper_exclusions": range(5),
}
with (TemporaryDirectory() as tmp,
      patch.dict(os.environ, {}, clear=True),
      patch.object(launcher.frozen, "load_full_selection", return_value=(manifest, range(495))),
      patch.object(launcher, "execute", side_effect=AssertionError("Would execute")),
      patch.object(launcher, "validate_model", side_effect=AssertionError("Would load weights"))):
    data = Path(tmp) / "data.json"
    data.touch()
    assert launcher.main(["--data", str(data)]) == 0
"""
        output = subprocess.check_output([sys.executable, "-c", script], cwd=ROOT, text=True)
        plan = json.loads(output)
        self.assertEqual(plan["planned_pairs"], 495)
        self.assertEqual(plan["protocol_score_rows"], 500)
        self.assertEqual(plan["fixed_paper_exclusions"], 5)
        self.assertEqual(plan["treatment"], "short")
        self.assertEqual(plan["status"], "selection_only_no_API_or_model_inference")
