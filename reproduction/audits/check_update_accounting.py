#!/usr/bin/env python3
"""Read closed JSON exports and mode=ro SQL; no model calls or vector DB access."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics
import sys


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def numeric_summary(values):
    if not values:
        return {"n": 0}
    return {"n": len(values), "sum": sum(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "min": min(values), "max": max(values)}


def ledger_interval(entries, stage):
    start, end = stamp(stage["started_at"]), stamp(stage["completed_at"])
    selected = [e for e in entries if e["stage"] == stage["stage"]
                and start <= stamp(e["started_at"]) <= end]
    if any(e["status"] != "success" for e in selected):
        raise ValueError("Closed stage has unsettled/failed API request")
    if any(stamp(e["ended_at"]) > end for e in selected):
        raise ValueError("API request ended after completion marker")
    if len({e["id"] for e in selected}) != len(selected):
        raise ValueError("Duplicate request in closed stage")
    return {"calls": len(selected),
            "prompt_tokens": sum(e["usage"]["prompt_tokens"] for e in selected),
            "completion_tokens": sum(e["usage"]["completion_tokens"] for e in selected),
            "actual_usd": sum(e["actual_nusd"] for e in selected) / 1e9,
            "request_elapsed_seconds": numeric_summary([e["elapsed_seconds"] for e in selected]),
            "models": dict(Counter(e["response_model"] for e in selected)),
            "sdk_retries": sorted(set(e["sdk_retries"] for e in selected)),
            "request_ids_unique": len({e["request_id"] for e in selected}) == len(selected)}


def audit(root, phase, per_shard):
    sys.path.insert(0, str(root / "reproduction"))
    import run_openai_phase as runner
    from api_global_budget import read_summary
    plan = read(phase / "plan.json")
    source_matches = {name: digest(root / "reproduction" / name) == value
                      for name, value in plan["source_sha256"].items()}
    if not all(source_matches.values()):
        raise ValueError("Frozen active source changed")
    con = sqlite3.connect((phase / "global_api_budget.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    samples = []
    try:
        for job in plan["jobs"]:
            if job["config_id"] != "lme-r0p5-th256":
                continue
            output = Path(job["output"])
            ledger = read(output / "api_usage.json")["entries"]
            count = 0
            for sid in job["expected_ids"]:
                folder = runner.lme.question_directory(output, sid)
                if not folder.exists():
                    continue
                stages = {name: runner.stage_record(folder, name, job["adapter_config_hash"])
                          for name in runner.lme.PHASES}
                if not all(stages.values()):
                    continue
                a, b = stages["construct"], stages["offline-update"]
                actual = {k: ledger_interval(ledger, stages[k]) for k in ("construct", "offline-update")}
                actual_offline = actual["offline-update"]
                stats = b["result"]["token_stats"]
                checks = {
                    "calls": stats["update_calls"] == actual_offline["calls"],
                    "prompt_tokens": stats["update_prompt_tokens"] == actual_offline["prompt_tokens"],
                    "completion_tokens": stats["update_completion_tokens"] == actual_offline["completion_tokens"],
                }
                row = con.execute(
                    "SELECT COUNT(*),COALESCE(SUM(actual_nusd),0),COALESCE(SUM(CASE WHEN status!='success' THEN 1 ELSE 0 END),0) "
                    "FROM requests WHERE run_tag=? AND stage=? AND started_at>=? AND started_at<=?",
                    (str(output), "offline-update", b["started_at"], b["completed_at"])).fetchone()
                checks["global_requests"] = row[0] == actual_offline["calls"] and row[2] == 0
                checks["global_cost"] = abs(row[1] / 1e9 - actual_offline["actual_usd"]) < 1e-10
                samples.append({
                    "id": sid, "job": job["id"], "folder": str(folder),
                    "construct_s": a["result"]["construction_seconds_excluding_model_init"],
                    "offline_s": b["result"]["offline_update_seconds_excluding_model_init"],
                    "construct_stage_wall_s": a["wall_seconds"], "offline_stage_wall_s": b["wall_seconds"],
                    "entries_before": b["result"]["entry_count_before"],
                    "entries_after": b["result"]["entry_count_after"],
                    "history_audit": a["result"]["history_audit"],
                    "effective_r": a["result"]["effective_r"], "effective_th": a["result"]["effective_th"],
                    "offline_parameters": {k: b["result"][k] for k in
                                           ("score_threshold", "top_k", "keep_top_n", "max_workers")},
                    "swallowed_failures": a["result"]["swallowed_failures"] + b["result"]["swallowed_failures"],
                    "actual_ledger": actual, "accounting_checks": checks,
                    "pre_export_sha256": digest(folder / "pre_entries.json"),
                    "post_export_sha256": digest(folder / "post_entries.json"),
                })
                count += 1
                if count >= per_shard:
                    break
    finally:
        con.close()
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "policy": "First N fully complete nonexcluded IDs in each frozen shard; closed exports only",
        "per_shard": per_shard, "source_hashes_match_frozen_plan": source_matches,
        "global_budget": read_summary(phase / "global_api_budget.sqlite"),
        "sample_count": len(samples),
        "all_accounting_checks_pass": all(all(s["accounting_checks"].values()) for s in samples),
        "means": {key: numeric_summary([s[key] for s in samples]) for key in
                  ("construct_s", "offline_s", "construct_stage_wall_s", "offline_stage_wall_s", "entries_before")},
        "samples": samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", type=Path, required=True)
    parser.add_argument("--per-shard", type=int, default=16)
    args = parser.parse_args()
    if args.per_shard < 1:
        parser.error("--per-shard must be positive")
    print(json.dumps(audit(args.root, args.phase, args.per_shard), indent=2))
