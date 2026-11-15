"""Run the frozen one-history pilot; receive the API key only on SSH stdin."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/hw3-lightmem"))
    args = parser.parse_args()
    root = args.root.resolve()
    # Refuse to launch before both hardware and the real local models passed.
    smoke = json.loads((root / "artifacts/local-smoke/report.json").read_text())
    if smoke.get("status") != "local_models_ready_not_a_benchmark" or smoke.get("api_requests") != 0:
        raise RuntimeError("Successful model-only smoke is required")
    assets = json.loads((root / "data/assets.verified.json").read_text())
    lock = json.loads((root / "reproduction/assets.lock.json").read_text())
    pilot = lock["pilot_selection"]
    if pilot["index"] != 0 or pilot["r"] != 0.7 or pilot["th"] != 512:
        raise RuntimeError("Pilot differs from the reviewed one-history configuration")
    if sys.stdin.isatty():
        raise RuntimeError("Send the key through a protected SSH input stream")
    key = sys.stdin.readline().strip()
    if not key.startswith("sk-") or len(key) < 20:
        raise RuntimeError("Missing project API credential on SSH input")
    os.environ["OPENAI_API_KEY"] = key
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY"):
        os.environ.pop(name, None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    python = str(root / ".venv/bin/python")
    command = [python, "-u", str(root / "reproduction/run_longmemeval.py"),
               "--data", assets["dataset"]["local_path"], "--limit", "1",
               "--r", "0.7", "--th", "512", "--model", "gpt-4o-mini-2024-07-18",
               "--llmlingua-model", assets["models"]["compressor"]["local_path"],
               "--embedding-model", assets["models"]["embedder"]["local_path"],
               "--vendor", str(root / "vendor/LightMem"),
               "--output", str(root / "artifacts/lme-gpt-r0p7-th512-pilot"),
               "--stage", "all", "--execute", "--budget-usd", "1"]
    os.execv(python, command)


if __name__ == "__main__":
    main()
