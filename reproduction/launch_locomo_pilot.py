"""One full LoCoMo history plus first three QA; key only on protected stdin."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys


def main():
    root = Path("/workspace/hw3-lightmem")
    assets = json.loads((root / "data/assets.verified.json").read_text())
    locomo = json.loads((root / "data/locomo.verified.json").read_text())
    if locomo["histories"] != 10 or locomo["non_adversarial_qa"] != 1540:
        raise RuntimeError("Frozen official LoCoMo coverage is required")
    key = sys.stdin.readline().strip()
    if not key.startswith("sk-") or len(key) < 20:
        raise RuntimeError("Missing project API key on protected stdin")
    output = root / "artifacts/locomo-gpt-r0p7-th512-pilot"
    os.environ.update(OPENAI_API_KEY=key, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HW3_GLOBAL_API_LEDGER=str(output / "pilot_budget.sqlite"), HW3_GLOBAL_API_CAP_USD="0.5")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY"):
        os.environ.pop(name, None)
    command = [str(root / ".venv/bin/python"), "-u", str(root / "reproduction/run_locomo.py"),
               "--data", locomo["local_path"], "--limit", "1", "--qa-limit", "3",
               "--r", "0.7", "--th", "512", "--model", "gpt-4o-mini-2024-07-18",
               "--judge-model", "gpt-4o-mini-2024-07-18",
               "--llmlingua-model", assets["models"]["compressor"]["local_path"],
               "--embedding-model", assets["models"]["embedder"]["local_path"],
               "--vendor", str(root / "vendor/LightMem"), "--output", str(output),
               "--stage", "all", "--execute", "--budget-usd", "0.5"]
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
