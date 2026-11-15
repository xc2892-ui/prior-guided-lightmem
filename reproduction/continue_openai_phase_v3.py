#!/usr/bin/env python3
"""Reviewed continuation: retain completed v2 r=.5; execute eleven fresh jobs.

Default is inspection only.  --execute --key-stdin runs in the foreground;
the caller may detach this controller.  No RunPod management API is used.
Old phases, ledgers and archived results are opened read-only and never edited.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import closing
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import sqlite3
import sys
import time


NUSD = 10**9
FULL_CAP_NUSD = 49 * NUSD
V1_SPENT_NUSD = 274754700
V1_UNKNOWN_UPPER_NUSD = 31649550
V2_SPENT_NUSD = 8817361800
V2_UNKNOWN_UPPER_NUSD = 20627400
IMPORTED_R05_SPENT_NUSD = 6451225050
PRIOR_ACTUAL_NUSD = V1_SPENT_NUSD + V2_SPENT_NUSD
PRIOR_UNKNOWN_NUSD = V1_UNKNOWN_UPPER_NUSD + V2_UNKNOWN_UPPER_NUSD
PRIOR_COMMITTED_NUSD = PRIOR_ACTUAL_NUSD + PRIOR_UNKNOWN_NUSD
NEW_CAP_NUSD = FULL_CAP_NUSD - PRIOR_COMMITTED_NUSD
COMPUTE_DEADLINE = "2026-11-13T22:46:11Z"
SUBMISSION_DEADLINE = "2026-11-14T10:46:11Z"
IMPORT_CONFIG = "lme-r0p5-th256"
REQUEST_TIMEOUT = 300
MAX_DRAIN_SECONDS = 330
FROZEN_SOURCES = ("run_openai_phase.py", "run_longmemeval.py", "run_locomo.py",
                  "api_meter.py", "api_global_budget.py", "archive_completed_run.py")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def usd(nusd):
    return float(Decimal(nusd) / NUSD)


def rounded_nusd(value):
    """For checking legacy float aggregates only; ledger math stays integer."""
    return int((Decimal(str(value)) * NUSD).to_integral_value(rounding=ROUND_HALF_EVEN))


def pid_alive(pid):
    if type(pid) is not int or pid <= 1:
        raise RuntimeError("Invalid recorded experiment PID")
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def ledger_readonly(path, *, verify_rows=False):
    """No gate constructor/recovery on old ledgers; mode=ro + query_only."""
    path = Path(path).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        meta = db.execute("SELECT * FROM metadata WHERE id=1").fetchone()
        if meta is None or meta["version"] != 1:
            raise RuntimeError("Unrecognized prior/global ledger schema")
        result = {key: meta[key] for key in ("cap_nusd", "spent_nusd", "reserved_nusd", "unknown_nusd", "hard_stop_reason")}
        if any(type(result[key]) is not int or result[key] < 0
               for key in ("cap_nusd", "spent_nusd", "reserved_nusd", "unknown_nusd")):
            raise RuntimeError("Invalid ledger balances")
        if verify_rows:
            sums = {row["status"]: (row["actual"], row["reserved"], row["n"])
                    for row in db.execute("SELECT status,COALESCE(SUM(actual_nusd),0) actual,COALESCE(SUM(reserved_nusd),0) reserved,COUNT(*) n FROM requests GROUP BY status")}
            if (sums.get("success", (0, 0, 0))[0] != result["spent_nusd"]
                    or sums.get("in_flight", (0, 0, 0))[1] != result["reserved_nusd"]
                    or sums.get("unknown", (0, 0, 0))[1] != result["unknown_nusd"]):
                raise RuntimeError("Prior ledger rows disagree with metadata")
            for row in db.execute("SELECT DISTINCT owner_pid,owner_host FROM requests WHERE status='in_flight'"):
                if row["owner_host"] != socket.gethostname() or pid_alive(row["owner_pid"]):
                    raise RuntimeError("A prior request owner is not proven dead on this host")
            result["request_counts"] = {key: value[2] for key, value in sums.items()}
    return result


def verify_priors(root, base):
    records = []
    for dirname, spent, unknown_upper, cap in (
            ("openai-first-main", V1_SPENT_NUSD, V1_UNKNOWN_UPPER_NUSD, FULL_CAP_NUSD),
            ("openai-first-main-v2", V2_SPENT_NUSD, V2_UNKNOWN_UPPER_NUSD,
             FULL_CAP_NUSD - V1_SPENT_NUSD - V1_UNKNOWN_UPPER_NUSD)):
        folder = root / "artifacts" / dirname
        state, plan = read_json(folder / "status.json"), read_json(folder / "plan.json")
        if state.get("status") not in base.TERMINAL_FAILURES:
            raise RuntimeError("Prior phase is not terminally failed")
        if (state.get("plan_hash") != plan.get("plan_hash")
                or base.canonical_hash({k: v for k, v in plan.items() if k != "plan_hash"}) != plan.get("plan_hash")):
            raise RuntimeError("Prior plan/state provenance mismatch")
        if any(job.get("status") in {"running", "launching"} for job in state["jobs"].values()):
            raise RuntimeError("Prior running job requires explicit reviewed disposition")
        pids = {state["controller_pid"], *[job["pid"] for job in state["jobs"].values() if job.get("pid")]}
        if any(pid_alive(pid) for pid in pids):
            raise RuntimeError("Prior controller/job process is still alive")
        ledger = folder / "global_api_budget.sqlite"
        before = sha256(ledger)
        balance = ledger_readonly(ledger, verify_rows=True)
        if (balance["cap_nusd"] != cap or balance["spent_nusd"] != spent
                or balance["reserved_nusd"] + balance["unknown_nusd"] != unknown_upper):
            raise RuntimeError("Prior expenses differ from the specifically reviewed continuation")
        if sha256(ledger) != before:
            raise RuntimeError("Prior ledger changed during verification")
        records.append({"phase": str(folder), "state": state, "plan": plan,
                        "status_sha256": sha256(folder / "status.json"),
                        "plan_sha256": sha256(folder / "plan.json"),
                        "ledger_sha256": before, "balances": balance,
                        "all_recorded_processes_dead": True})
    if NEW_CAP_NUSD != 39855606550 or PRIOR_COMMITTED_NUSD + NEW_CAP_NUSD != FULL_CAP_NUSD:
        raise RuntimeError("Continuation envelope arithmetic mismatch")
    if set(records[1]["plan"]["source_sha256"]) != set(FROZEN_SOURCES):
        raise RuntimeError("Unexpected v2 frozen-source set")
    for name, expected in records[1]["plan"]["source_sha256"].items():
        if sha256(root / "reproduction" / name) != expected:
            raise RuntimeError("A v2 frozen source was modified")
    return records


def exact_job_actual(job):
    entries = read_json(Path(job["output"]) / "api_usage.json")["entries"]
    if any(entry["status"] in {"unknown", "in_flight"} for entry in entries):
        raise RuntimeError("Imported/completed job has unresolved requests")
    return sum(entry["actual_nusd"] for entry in entries if entry["status"] == "success")


def plans_for_continuation(root, phase, workers, base):
    priors = verify_priors(root, base)
    engine = phase / "engine"
    args = base.parser().parse_args(["--root", str(root), "--phase-root", str(engine),
        "--phase", "all", "--workers", str(workers), "--wall-hours", "60",
        "--deadline-utc", SUBMISSION_DEADLINE, "--compute-deadline-utc", COMPUTE_DEADLINE])
    fresh, inputs = base.build_plan(args)
    previous = priors[1]
    imported = [copy.deepcopy(job) for job in previous["plan"]["jobs"] if job["config_id"] == IMPORT_CONFIG]
    if len(imported) != 4 or sorted(job["shard"] for job in imported) != [0, 1, 2, 3]:
        raise RuntimeError("Expected four completed imported r0.5 shards")
    fresh_jobs = {job["id"]: job for job in fresh["jobs"]}
    imported_checks = {}
    for job in imported:
        if not Path(job["output"]).resolve().is_relative_to(root / "artifacts/openai-first-main-v2"):
            raise RuntimeError("Imported result path is outside preserved v2")
        expected = fresh_jobs[job["id"]]
        for key in ("selection", "expected_ids", "adapter_config_hash", "dataset_sha256", "kind", "config_id"):
            if job[key] != expected[key]:
                raise RuntimeError("Imported shard differs from the frozen intended configuration")
        if (previous["state"]["jobs"][job["id"]].get("status") != "complete"
                or previous["state"].get("archives", {}).get(job["id"], {}).get("status") != "complete"):
            raise RuntimeError("Imported shard is not completed and archived")
        check = base.collect_job(job, inputs, require_complete=True)
        imported_checks[job["id"]] = check
        job["read_only_import_from_v2"] = True
    if (sum(v["pre_judged"] for v in imported_checks.values()) != 495
            or sum(v["post_judged"] for v in imported_checks.values()) != 495
            or sum(v["paper_excluded"] for v in imported_checks.values()) != 5
            or sum(v["post_accounted"] for v in imported_checks.values()) != 500
            or sum(exact_job_actual(job) for job in imported) != IMPORTED_R05_SPENT_NUSD):
        raise RuntimeError("Imported r0.5 coverage/cost differs from reviewed evidence")

    execution = copy.deepcopy(fresh)
    execution["jobs"] = [job for job in execution["jobs"] if job["config_id"] != IMPORT_CONFIG]
    execution["configs"] = [c for c in execution["configs"] if c["id"] != IMPORT_CONFIG]
    ids = {job["id"] for job in execution["jobs"]}
    execution["groups"] = [[jid for jid in group if jid in ids] for group in execution["groups"]]
    execution["groups"] = [group for group in execution["groups"] if group]
    for job in execution["jobs"]:
        if "--timeout" in job["command"]:
            raise RuntimeError("Unexpected timeout override already present")
        job["command"] += ["--timeout", str(REQUEST_TIMEOUT)]
    execution["source_sha256"][Path(__file__).name] = sha256(__file__)
    execution["global_api_cap_usd"] = usd(NEW_CAP_NUSD)
    execution["worker_environment"]["HW3_GLOBAL_API_CAP_USD"] = str(Decimal(NEW_CAP_NUSD) / NUSD)
    execution["continuation"] = {"request_timeout_seconds": REQUEST_TIMEOUT, "hidden_retries": 0,
        "row_count": 7, "prior_commitment_nusd": PRIOR_COMMITTED_NUSD,
        "new_cap_nusd": NEW_CAP_NUSD, "full_envelope_nusd": FULL_CAP_NUSD,
        "reused_config_in_execution": False}
    execution.pop("plan_hash", None)
    execution["plan_hash"] = base.canonical_hash(execution)
    if len(execution["jobs"]) != 11 or len(execution["configs"]) != 5:
        raise RuntimeError("Continuation must execute precisely eleven fresh jobs")

    report = copy.deepcopy(fresh)
    report["jobs"] = imported + copy.deepcopy(execution["jobs"])
    report["groups"] = []
    report["source_sha256"] = execution["source_sha256"]
    report["report_only_do_not_execute"] = True
    report["continuation"] = execution["continuation"]
    report.pop("plan_hash", None)
    report["plan_hash"] = base.canonical_hash(report)
    return args, execution, report, inputs, priors, imported_checks


def budget_carry(priors, new=None):
    new = new or {"cap_nusd": NEW_CAP_NUSD, "spent_nusd": 0, "reserved_nusd": 0, "unknown_nusd": 0}
    committed = new["spent_nusd"] + new["reserved_nusd"] + new["unknown_nusd"]
    return {"currency": "USD", "prior_actual_nusd": PRIOR_ACTUAL_NUSD,
        "prior_unknown_upper_bound_nusd": PRIOR_UNKNOWN_NUSD,
        "prior_committed_nusd": PRIOR_COMMITTED_NUSD, "new_effective_cap_nusd": NEW_CAP_NUSD,
        "new_actual_nusd": new["spent_nusd"], "new_reserved_nusd": new["reserved_nusd"],
        "new_unknown_nusd": new["unknown_nusd"], "new_committed_nusd": committed,
        "all_attempts_actual_nusd": PRIOR_ACTUAL_NUSD + new["spent_nusd"],
        "all_attempts_worst_case_committed_nusd": PRIOR_COMMITTED_NUSD + committed,
        "all_attempts_actual_usd": usd(PRIOR_ACTUAL_NUSD + new["spent_nusd"]),
        "all_attempts_worst_case_committed_usd": usd(PRIOR_COMMITTED_NUSD + committed),
        "full_API_envelope_usd": 49, "within_full_envelope": PRIOR_COMMITTED_NUSD + committed <= FULL_CAP_NUSD,
        "imported_r05_selected_job_cost_nusd": IMPORTED_R05_SPENT_NUSD,
        "imported_cost_already_in_prior_actual_not_added_again": True,
        "preparation_and_comparison_fees_are_separate_within_one_dollar_reserve": True,
        "GPU_storage_cash_not_in_this_API_ledger": True}


def continuation_controller(base, outer, priors):
    class ContinuationController(base.Controller):
        def save(self, status=None):
            super().save(status)
            balances = ledger_readonly(self.plan["global_ledger"])
            outer_status = "finalizing_full_9_rows" if self.state["status"] == "complete" else self.state["status"]
            base.write_json(outer / "status.json", {"version": 1, "status": outer_status,
                "updated_at": base.utc(), "controller_pid": os.getpid(), "engine_phase": str(self.root),
                "engine_status": self.state["status"], "engine_plan_hash": self.plan["plan_hash"],
                "active_jobs": list(self.active),
                "active_worker_pids": {jid: process.pid for jid, (process, _) in self.active.items()},
                "jobs": self.state["jobs"], "archives": self.state.get("archives", {}),
                "remaining_seconds": self.state.get("remaining_seconds"),
                "compute_stop_at": COMPUTE_DEADLINE, "submission_deadline_utc": SUBMISSION_DEADLINE,
                "imported_r05": {"read_only": True, "actual_judged_pre": 495,
                                 "actual_judged_post": 495, "paper_excluded": 5, "accounted": 500},
                "budget_carry": budget_carry(priors, balances),
                "global_API_usage": self.state.get("global_API_usage"),
                "drain": self.state.get("drain"), "error_type": self.state.get("error_type"),
                "complete_all_9_rows": False, "pod_shutdown": "manual"})

        def fail(self, status, error_type):
            # Stop admissions first, but give already-sent requests time to
            # settle.  Never cancel/zero uncertain charges to make a restart fit.
            allowance = min(MAX_DRAIN_SECONDS, max(0, self.remaining() - 10))
            self.state["drain"] = {"started_at": base.utc(), "maximum_seconds": allowance,
                "reason": error_type, "new_request_admissions": "blocked"}
            try:
                self.gate.GlobalBudgetGate(Path(self.plan["global_ledger"]),
                    Decimal(NEW_CAP_NUSD) / NUSD).fail("ContinuationDraining")
                self.save("draining")
                end = time.monotonic() + allowance
                while self.active and time.monotonic() < end and self.remaining() > 10:
                    if all(process.poll() is not None for process, _ in self.active.values()):
                        break
                    time.sleep(min(.5, max(0, end - time.monotonic())))
                    if time.monotonic() - self.last_saved_monotonic >= 5:
                        self.save("draining")
            finally:
                self.state["drain"]["ended_at"] = base.utc()
                super().fail(status, error_type)
    return ContinuationController


def publish_full(base, phase, report, inputs, execution, priors, *, require_complete):
    result = base.aggregate_plan(report, inputs)
    if len(result["rows"]) != 9:
        raise RuntimeError("Full report must contain precisely nine rows")
    for row in result["rows"]:
        if row["complete_fixed_coverage"]:
            if row["benchmark"] == "LongMemEval-S":
                expected = (495, 5, 500)
            else:
                expected = (1540, 0, 1540)
            if (row["actual_judged"], row["paper_excluded"], row["accounted"]) != expected:
                raise RuntimeError("Completed row has incorrect actual/accounted coverage")
    new = ledger_readonly(execution["global_ledger"])
    result["budget_carry"] = budget_carry(priors, new)
    engine_result = base.aggregate_plan(execution, inputs)
    result["engine_all_7_rows"] = bool(len(engine_result["rows"]) == 7
                                       and engine_result["complete_all_9_rows"])
    result["result_scope"] = "two read-only v2 r0.5 rows plus seven fresh v3 rows"
    result["operational_deviation"] = {"v3_request_timeout_seconds": REQUEST_TIMEOUT, "hidden_retries": 0,
        "timeout_is_not_in_legacy_adapter_config_hash": True, "scientific_parameters_unchanged": True}
    result["all_rows_coverage_complete"] = result["complete_all_9_rows"]
    if require_complete:
        if not result["complete_all_9_rows"] or not result["engine_all_7_rows"]:
            raise RuntimeError("The eleven new jobs did not complete all nine selected rows")
        current_exact = sum(exact_job_actual(job) for job in execution["jobs"])
        selected_exact = sum(exact_job_actual(job) for job in report["jobs"])
        if (current_exact != new["spent_nusd"] or selected_exact != IMPORTED_R05_SPENT_NUSD + current_exact
                or new["reserved_nusd"] or new["unknown_nusd"] or new["hard_stop_reason"]
                or not result["budget_carry"]["within_full_envelope"]):
            raise RuntimeError("Final new/selected/all-attempt billing reconciliation failed")
        result["selected_result_jobs_actual_nusd"] = selected_exact
        result["selected_result_jobs_actual_usd"] = usd(selected_exact)
        result["verification_status"] = "complete_coverage_and_reconciled_billing"
    else:
        result["complete_all_9_rows"] = False
        result["verification_status"] = "partial_or_failed_engine_requires_review"
    base.write_json(phase / "results.json", result)
    return result


def run_prepared_phase(root, phase, base, engine_args, execution, report, inputs, priors, imported_checks):
    bundle = phase / "implementation"
    bundle.mkdir()
    for name, expected in execution["source_sha256"].items():
        source = root / "reproduction" / name
        if sha256(source) != expected:
            raise RuntimeError("Source changed during continuation preparation")
        shutil.copy2(source, bundle / name)
        if sha256(bundle / name) != expected or sha256(source) != expected:
            raise RuntimeError("Source bundle verification failed")
    public_priors = [{k: v for k, v in p.items() if k not in {"state", "plan"}} for p in priors]
    base.write_json(phase / "budget_transfer.json", {"prior_evidence": public_priors,
        "budget_carry": budget_carry(priors), "reason": "Reviewed120sAPITimeout; retain completed r0.5, fresh remaining configurations with300s timeout",
        "old_partial_results": "preserved but not reused", "unknown_charges": "retained at full conservative upper bound"})
    base.write_json(phase / "full_report_plan.json", report)
    base.write_json(phase / "imported_r05_verification.json", imported_checks)
    gate = base.require_global_gate()
    new_gate = gate.GlobalBudgetGate(Path(execution["global_ledger"]), Decimal(NEW_CAP_NUSD) / NUSD)
    new_gate.assert_healthy()
    seeded = ledger_readonly(execution["global_ledger"])
    if seeded["cap_nusd"] != NEW_CAP_NUSD or any(seeded[k] for k in ("spent_nusd", "reserved_nusd", "unknown_nusd")):
        raise RuntimeError("Fresh gate is not exactly preseeded with the remaining envelope")
    engine_type = continuation_controller(base, phase, priors)
    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        with base.controller_lock(engine_args.phase_root):
            controller = engine_type(engine_args, execution, inputs, gate)
            code = controller.run()  # Original new-job/global reconciliation remains intact.
        result = publish_full(base, phase, report, inputs, execution, priors, require_complete=code == 0)
        state = read_json(phase / "status.json")
        state.update(status="complete" if code == 0 else state["status"], updated_at=base.utc(),
                     complete_all_9_rows=bool(code == 0 and result["complete_all_9_rows"]),
                     engine_all_7_rows=result["engine_all_7_rows"], budget_carry=result["budget_carry"])
        base.write_json(phase / "status.json", state)
        return code
    finally:
        signal.signal(signal.SIGTERM, previous)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/hw3-lightmem"))
    parser.add_argument("--phase-root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-plan", action="store_true", help="Read old evidence/assets and concrete plan, write nothing")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--key-stdin", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    phase = (args.phase_root or root / "artifacts/openai-first-main-v3").resolve()
    if args.workers not in range(1, 5) or (args.key_stdin and not args.execute):
        raise ValueError("Require workers1..4 and key-stdin only with execution")
    if not args.execute and not args.verify_plan:
        print(json.dumps({"status": "inspection_only", "prior_state_verified": False,
            "phase_root": str(phase), "fresh_jobs": 11, "fresh_rows": 7, "imported_rows": 2,
            "full_rows": 9, "API_requests": 0, "subprocesses": 0,
            "new_effective_API_cap_usd": usd(NEW_CAP_NUSD), "prior_commitment_usd": usd(PRIOR_COMMITTED_NUSD),
            "compute_deadline_utc": COMPUTE_DEADLINE, "pod_shutdown": "manual"}))
        return 0
    if Path(__file__).resolve() != root / "reproduction" / Path(__file__).name:
        raise RuntimeError("Continuation must execute the source at the configured project root")
    if args.execute and (not args.key_stdin or sys.stdin.isatty()):
        raise RuntimeError("Execution requires protected --key-stdin; credential is never put in arguments")
    if args.execute and phase.exists():
        raise RuntimeError("Continuation output exists; review required, no automatic replay or cap reset")
    old_roots = (root / "artifacts/openai-first-main", root / "artifacts/openai-first-main-v2")
    if not phase.is_relative_to(root / "artifacts") or any(phase.is_relative_to(old) for old in old_roots):
        raise RuntimeError("Continuation outputs must be a new isolated artifacts directory")
    sys.path.insert(0, str(root / "reproduction"))
    base = importlib.import_module("run_openai_phase")
    if Path(base.__file__).resolve() != root / "reproduction/run_openai_phase.py":
        raise RuntimeError("Wrong base controller module")
    engine_args, execution, report, inputs, priors, imported_checks = plans_for_continuation(root, phase, args.workers, base)
    if not args.execute:
        print(json.dumps({"status": "verified_read_only_plan", "API_requests": 0,
            "budget_carry": budget_carry(priors), "execution_plan": execution, "report_plan": report}))
        return 0
    if base.parse_utc(COMPUTE_DEADLINE) <= time.time() or not Path(execution["python"]).is_file():
        raise RuntimeError("Compute cutoff reached or verified Python runtime unavailable")
    key = sys.stdin.readline().strip()
    if not key.startswith("sk-") or len(key) < 20:
        raise RuntimeError("Missing protected project API credential")
    os.environ["OPENAI_API_KEY"] = key
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY", "OPENAI_LOG"):
        os.environ.pop(name, None)
    phase.mkdir(parents=True, exist_ok=False)
    base.write_json(phase / "status.json", {"status": "preparing", "controller_pid": os.getpid(),
        "budget_carry": budget_carry(priors), "complete_all_9_rows": False, "pod_shutdown": "manual"})
    try:
        return run_prepared_phase(root, phase, base, engine_args, execution, report, inputs, priors, imported_checks)
    except BaseException as error:
        # This directory was exclusively created by this invocation.  Never
        # write failure markers into an existing or preserved prior phase.
        state = read_json(phase / "status.json")
        state.update(status="infra_failure", updated_at=base.utc(), complete_all_9_rows=False,
                     error_type=type(error).__name__)
        if Path(execution["global_ledger"]).exists():
            state["budget_carry"] = budget_carry(priors, ledger_readonly(execution["global_ledger"]))
        base.write_json(phase / "status.json", state)
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "refused_or_failed", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(2)
