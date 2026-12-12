"""Offline checks for the portable LoCoMo comparison entry point."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PriorGuidedLoCoMoTests(unittest.TestCase):
    def test_all_scopes_plan_without_models_or_api(self):
        # Isolate module imports so the paired meter does not replace the baseline meter.
        script = """
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd() / 'scripts'))
import run_prior_guided_locomo as cli

data = [{'sample_id': f'conv-{i}', 'qa': [{'category': 1}] * 154} for i in range(10)]
pilot_order = [9, 8, 3, 1]
pilot = [(i, data[i]) for i in pilot_order]
with (TemporaryDirectory() as temp,
      patch.dict(os.environ, {}, clear=True),
      patch.object(cli.paired, 'load_pilot', return_value=(data, pilot)),
      patch.object(cli.paired, 'run_trial', side_effect=AssertionError('Would execute')),
      patch.object(cli, 'validate_model', side_effect=AssertionError('Would load weights'))):
    dataset = Path(temp) / 'locomo10.json'
    dataset.touch()
    for scope in ('full', 'pilot', 'smoke'):
        assert cli.main(['--data', str(dataset), '--scope', scope]) == 0
"""
        output = subprocess.check_output([sys.executable, "-c", script], cwd=ROOT, text=True)
        decoder = json.JSONDecoder()
        plans = []
        while output.strip():
            plan, end = decoder.raw_decode(output.lstrip())
            plans.append(plan)
            output = output.lstrip()[end:]
        self.assertEqual([p["questions_per_arm_and_snapshot"] for p in plans], [1540, 616, 154])
        self.assertEqual(plans[0]["history_ids"], [f"conv-{i}" for i in (9, 8, 3, 1, 0, 2, 4, 5, 6, 7)])
        self.assertEqual(plans[1]["history_ids"], plans[0]["history_ids"][:4])
        self.assertEqual(plans[2]["history_ids"], plans[0]["history_ids"][:1])
        for plan in plans:
            self.assertEqual(plan["arms"], ["lightmem", "plan1"])
            self.assertEqual(plan["snapshots"], ["pre", "post"])
            self.assertEqual(plan["planned_requests_sent"], 0)


if __name__ == "__main__":
    unittest.main()
