"""Detach the verified GPT-only phase; receive the key once through SSH stdin."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = Path("/workspace/hw3-lightmem")
    phase = root / "artifacts/openai-first-main-v2"
    prior = root / "artifacts/openai-first-main"
    compute_deadline, deadline = "2026-11-13T22:46:11Z", "2026-11-14T10:46:11Z"
    if not args.execute:
        print(json.dumps({"status": "inspection_only", "phase_root": str(phase), "rows": 9,
                          "workers": 4, "global_API_cap_usd": 49,
                          "compute_deadline_utc": compute_deadline, "submission_deadline_utc": deadline,
                          "server_stop": "manual"}))
        return 0
    parallel = json.loads((root / "artifacts/parallel-pilot/status.json").read_text())
    if parallel.get("status") != "complete" or parallel.get("worker_return_codes") != [0] * 4:
        raise RuntimeError("Four-worker complete-history validation is required")
    pilot = json.loads((root / "artifacts/locomo-gpt-r0p7-th512-pilot/summary.json").read_text())
    if not pilot.get("complete_selected_coverage") or pilot.get("judged") != 3:
        raise RuntimeError("Actual full-history LoCoMo pilot plus three QA must complete first")
    if (phase / "launcher.json").exists() or (phase / "status.json").exists():
        raise RuntimeError("Existing launch checkpoint: inspect instead of starting a duplicate")
    if sys.stdin.isatty():
        raise RuntimeError("Receive the credential through a protected input stream")
    key = sys.stdin.readline().strip()
    if not key.startswith("sk-") or len(key) < 20:
        raise RuntimeError("Missing project API credential")
    from api_global_budget import read_summary
    smoke_budget = read_summary(root / "artifacts/locomo-gpt-r0p7-th512-pilot/pilot_budget.sqlite")
    if (smoke_budget["unknown_requests"] or smoke_budget["in_flight_requests"]
            or smoke_budget.get("hard_stop_reason")):
        raise RuntimeError("Unresolved pilot calls require review")
    # Reviewed technical restart: preserve all old evidence/unknown charges and
    # deduct their conservative committed bound from the SAME $49 envelope.
    prior_state = json.loads((prior / "status.json").read_text())
    if prior_state.get("status") != "infra_failure":
        raise RuntimeError("Expected preserved interrupted first-generation evidence")
    for pid in [prior_state["controller_pid"], *[v["pid"] for v in prior_state["jobs"].values() if v.get("pid")]]:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        raise RuntimeError("A prior experiment process may still be active")
    old_path = prior / "global_api_budget.sqlite"
    old_summary = read_summary(old_path)
    if old_summary["in_flight_requests"] != old_summary["stale_in_flight_requests"]:
        raise RuntimeError("Prior requests still have live owners")
    with sqlite3.connect(old_path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        cap, spent, reserved, unknown = connection.execute(
            "SELECT cap_nusd,spent_nusd,reserved_nusd,unknown_nusd FROM metadata WHERE id=1").fetchone()
    if cap != 49_000_000_000:
        raise RuntimeError("Prior envelope differs from the reviewed49-dollar cap")
    remaining_nusd = cap - spent - reserved - unknown
    if remaining_nusd <= 0:
        raise RuntimeError("No remaining reviewed API budget")
    phase.mkdir(parents=True, exist_ok=True)
    from api_global_budget import GlobalBudgetGate
    from decimal import Decimal
    gate = GlobalBudgetGate(phase / "global_api_budget.sqlite", Decimal(remaining_nusd) / Decimal(10**9))
    gate.assert_healthy()
    effective = gate.summary()
    if Decimal(str(effective["budget_usd"])) * Decimal(10**9) != remaining_nusd:
        raise RuntimeError("Effective restart budget does not match the retained prior commitments")
    transfer = {"status": "reviewed_technical_restart_with_prior_expenses_retained",
                "prior_phase": str(prior), "prior_ledger_sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
                "prior_actual_nusd": spent, "prior_unknown_upper_bound_nusd": reserved + unknown,
                "new_cap_nusd": remaining_nusd, "combined_cap_nusd": cap,
                "reason": "Implement paperD.1's five corrupted-input dispositions after observed index380 failure",
                "old_records_action": "preserved; no request-level blind retry or expense reset",
                "new_results_policy": "fresh full cohort; previous partial trial is not merged or selected by accuracy"}
    (phase / "budget_transfer.json").write_text(json.dumps(transfer, indent=2) + "\n")
    bundle = phase / "implementation"
    bundle.mkdir()
    sources = ("run_openai_phase.py", "run_longmemeval.py", "run_locomo.py", "api_meter.py",
               "api_global_budget.py", "archive_completed_run.py", "launch_full_phase.py")
    hashes = {}
    for name in sources:
        source = root / "reproduction" / name
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copy2(source, bundle / name)
        if before != hashlib.sha256((bundle / name).read_bytes()).hexdigest() or before != hashlib.sha256(source.read_bytes()).hexdigest():
            raise RuntimeError("Implementation changed while freezing the launch")
        hashes[name] = before
    environment = dict(os.environ, OPENAI_API_KEY=key)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY", "OPENAI_LOG"):
        environment.pop(name, None)
    command = [str(root / ".venv/bin/python"), "-u", str(root / "reproduction/run_openai_phase.py"),
               "--root", str(root), "--phase-root", str(phase), "--phase", "all", "--workers", "4",
               "--wall-hours", "60", "--deadline-utc", deadline,
               "--compute-deadline-utc", compute_deadline, "--execute"]
    log_path = root / "logs/main-controller.log"
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    with log_path.open("ab", buffering=0) as log:
        process = subprocess.Popen(command, cwd=root, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record = {"controller_pid": process.pid, "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "command": command, "source_sha256": hashes, "log": str(log_path),
              "phase_root": str(phase), "key_delivery": "protected stdin to environment only",
              "pod_stop": "manual", "submission_deadline_utc": deadline}
    temporary = phase / "launcher.json.tmp"
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(phase / "launcher.json")
    time.sleep(1)
    if process.poll() is not None:
        raise RuntimeError("Controller exited during launch; inspect its preserved log/checkpoint")
    print(json.dumps({"status": "detached_controller_started", "pid": process.pid,
                      "phase_root": str(phase), "rows": 9, "workers": 4,
                      "global_API_envelope_usd": 49, "effective_new_API_cap_usd": effective["budget_usd"],
                      "prior_committed_API_usd": old_summary["committed_usd"], "submission_deadline_utc": deadline}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
