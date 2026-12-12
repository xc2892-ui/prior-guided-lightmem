#!/usr/bin/env python3
"""Plan or execute the frozen Prior-Guided LightMem LongMemEval-S comparison."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from public_assets import validate_model

REPO = Path(__file__).resolve().parents[1]
REPRODUCTION = REPO / "reproduction"
FROZEN = REPRODUCTION / "prior_guided/lme_frozen"
DEFAULT_DATA = REPO / "data/longmemeval_s_cleaned.json"
PREPARED = REPO / "data/prepared.json"

sys.path[:0] = [str(FROZEN), str(REPRODUCTION)]
import run_plan1 as frozen


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Checksum-pinned LongMemEval-S JSON")
    cli.add_argument("--scope", choices=("full", "smoke"), default="full",
                     help="Full uses the short treatment. Smoke selects the original 30-history pilot and its longer prompt.")
    cli.add_argument("--embedder", type=Path, help="Verified local MiniLM snapshot")
    cli.add_argument("--compressor", type=Path, help="Verified local LLMLingua-2 snapshot")
    cli.add_argument("--output", type=Path, help="Fresh directory, required for execution")
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    cli.add_argument("--execute", action="store_true", help="Run the paired experiment, including paid OpenAI calls")
    cli.add_argument("--max-usd", type=float, help="Cumulative API cap (full: at most 25 USD, smoke: at most 3 USD)")
    cli.add_argument("--deadline-utc", help="UTC deadline (full: within 30 hours, smoke: within four hours)")
    return cli


def inspect(data, full):
    select = frozen.load_full_selection if full else frozen.load_pilot_selection
    manifest, rows = select(data)
    print(json.dumps({
        "status": "selection_only_no_API_or_model_inference",
        "benchmark": manifest["benchmark"],
        "dataset_sha256": manifest["dataset_sha256"],
        "dataset_histories": manifest["dataset_history_count"],
        "planned_pairs": len(rows),
        "protocol_score_rows": len(manifest["selection"]),
        "fixed_paper_exclusions": len(manifest["paper_exclusions"]),
        "scope": "full" if full else "smoke",
        "treatment": "short" if full else "original_long_pilot",
    }, indent=2))
    return 0


def execution_deadline(args, full):
    cap = frozen.FULL_MAX_API_USD if full else frozen.MAX_API_USD
    wall = frozen.FULL_MAX_WALL if full else frozen.MAX_WALL
    if args.max_usd is None or not math.isfinite(args.max_usd) or not 0 < args.max_usd <= cap:
        raise ValueError(f"Execution requires --max-usd greater than zero and at most {cap}")
    try:
        deadline = datetime.fromisoformat(args.deadline_utc or "")
    except ValueError:
        raise ValueError("Supply --deadline-utc as an ISO 8601 timestamp with a UTC offset of zero") from None
    now = datetime.now(timezone.utc)
    minimum = timedelta(seconds=frozen.REQUEST_TIMEOUT + 1)
    if deadline.utcoffset() != timedelta(0) or not now + minimum < deadline <= now + wall:
        raise ValueError(f"Execution requires a UTC deadline more than {minimum.seconds} seconds away and within {wall}")
    return deadline.isoformat()


def verified_models(args):
    prepared = {}
    if not (args.embedder and args.compressor) and PREPARED.is_file():
        prepared = json.loads(PREPARED.read_text())["models"]
    model_paths = []
    for role in ("embedder", "compressor"):
        path = getattr(args, role) or prepared.get(role, {}).get("path")
        if not path:
            raise ValueError("Prepare weights with scripts/prepare.py --benchmark lme --models all or supply both snapshot paths")
        model_paths.append(validate_model(path, role)["path"])
    return model_paths


def execute(args, data, full):
    deadline = execution_deadline(args, full)
    if args.output is None:
        raise ValueError("Execution requires a fresh --output directory")
    output = args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a fresh --output directory. Preserve any previous run and its ledger.")
    if any(os.environ.get(name) for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY")):
        raise ValueError("Clear provider-routing overrides for the direct OpenAI protocol")
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY in the environment")
    if frozen.lme.sha256_file(data) != frozen.lme.PAPER_DATASET_SHA256:
        raise ValueError("Execution requires the checksum-pinned LongMemEval-S dataset")

    embedder, compressor = verified_models(args)
    try:
        import torch
    except ImportError:
        raise ValueError("Install the pinned LightMem dependencies before execution") from None
    if not torch.cuda.is_available():
        raise ValueError("The frozen comparison requires an available CUDA GPU")

    command = [sys.executable, str(FROZEN / "run_plan1.py"),
               "--data", str(data), "--vendor", str(REPO / "vendor/LightMem"),
               "--embedding-model", embedder, "--llmlingua-model", compressor,
               "--output", str(output), "--workers", str(args.workers),
               "--max-api-usd", str(args.max_usd), "--deadline-utc", deadline, "--execute"]
    if full:
        command.append("--full")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(FROZEN), str(REPRODUCTION))),
           "OPENAI_LOG": "error"}
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    if not full:
        print("Running the original 30-history pilot with its longer prompt.", flush=True)
    result = subprocess.run(command, cwd=REPO, env=env, check=False)
    if result.returncode:
        print("Run stopped. Preserve the receipts and ledger before starting another run.", file=sys.stderr)
    else:
        print(f"Read {output / 'summary.json'} for paired scores and phase-level usage.")
    return result.returncode


def main(argv=None):
    args = parser().parse_args(argv)
    data = args.data.expanduser().resolve()
    if not data.is_file():
        raise ValueError("Prepare the pinned dataset with scripts/prepare.py --benchmark lme or supply --data")
    full = args.scope == "full"
    if args.execute:
        return execute(args, data, full)
    return inspect(data, full)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
