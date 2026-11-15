#!/usr/bin/env python3
"""Run a frozen wrapper function inside the comparison's external hooks.

No algorithm is reimplemented here. Live metering or strictly offline response
replay is owned by official_comparison_hooks.session(), not another meter.
All artifacts belong to an isolated comparison directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--mode", choices=("offline-live", "construct-replay"), required=True)
    options = cli.parse_args(argv)
    config_path = options.config.resolve()
    config = json.loads(config_path.read_text())
    required = ("root", "vendor", "model", "compressor_path", "embedder_path", "r", "th",
                "question_id", "data_path", "output_dir", "collection_name", "budget_usd",
                "recording_path")
    if any(key not in config for key in required):
        raise ValueError("Comparison config is missing a required field")
    root = Path(config["root"]).resolve()
    vendor = Path(config["vendor"]).resolve()
    folder = Path(config["output_dir"]).resolve()
    wrapper_path = root / "reproduction/run_longmemeval.py"
    if (not math.isfinite(float(config["r"])) or not 0 < float(config["r"]) <= 1
            or int(config["th"]) < 1 or not math.isfinite(float(config["budget_usd"]))
            or float(config["budget_usd"]) <= 0):
        raise ValueError("Invalid bounded comparison parameters")
    if not isinstance(config["question_id"], str) or not config["question_id"]:
        raise ValueError("A fixed question identity is required")
    if not isinstance(config["collection_name"], str) or not config["collection_name"]:
        raise ValueError("An explicit existing collection identity is required")

    sys.path.insert(0, str(root / "reproduction"))
    sys.path.insert(0, str(vendor / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_longmemeval as r
    import official_comparison_hooks as hooks

    if Path(r.__file__).resolve() != wrapper_path.resolve():
        raise RuntimeError("Imported wrapper is not the configured frozen source")
    args = r.parser().parse_args([
        "--data", str(Path(config["data_path"]).resolve()),
        "--ids", config["question_id"],
        "--r", str(config["r"]), "--th", str(config["th"]),
        "--model", config["model"],
        "--llmlingua-model", str(config["compressor_path"]),
        "--embedding-model", str(config["embedder_path"]),
        "--output", str(folder), "--vendor", str(vendor),
        "--device", str(config.get("device", "cuda")),
        "--budget-usd", str(config["budget_usd"]),
        "--timeout", str(config.get("timeout", 120)),
    ])
    result_path = folder / "wrapper_result.json"
    if result_path.exists():
        raise RuntimeError("Existing comparison result requires review; no automatic replay")
    if options.mode == "offline-live":
        if not (folder / "post_store").is_dir():
            raise RuntimeError("Parent must prepare the isolated post_store clone first")
        stage = "offline-update"
        action = lambda: r.offline_update(args, folder, config["collection_name"])
    else:
        data = r.load_dataset(args.data)
        if len(data) != 1 or data[0]["question_id"] != config["question_id"]:
            raise ValueError("Replay data must contain exactly the configured complete history")
        turns, audit = r.history_turns(data[0]["haystack_sessions"], data[0]["haystack_dates"])
        if (folder / "pre_store").exists():
            raise RuntimeError("Replay output must have a fresh pre_store path")
        stage = "construct"
        action = lambda: r.construct(args, folder, config["collection_name"], turns, audit)

    folder.mkdir(parents=True, exist_ok=True)
    replay = options.mode == "construct-replay"
    with hooks.session(config_path, replay=replay):
        hooks.set_stage(stage)
        start = time.monotonic()
        result = action()
        wall_seconds = time.monotonic() - start
        method_timings = hooks.method_timings_summary()
    # Complete output is written only after the hooks' session has exited
    # successfully, including its accounting/replay checks.
    r.write_json(result_path, {
        "status": "complete", "mode": options.mode,
        "question_id": config["question_id"],
        "collection_name": config["collection_name"], "response_replay": replay,
        "wrapper_source_sha256": hashlib.sha256(wrapper_path.read_bytes()).hexdigest(),
        "result": result, "wall_seconds": wall_seconds,
        "method_timings": method_timings,
    })
    print(json.dumps({"status": "complete", "mode": options.mode,
                      "question_id": config["question_id"], "wall_seconds": wall_seconds}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
