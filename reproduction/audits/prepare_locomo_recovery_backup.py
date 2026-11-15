#!/usr/bin/env python3
"""Gate-only extension for a terminal FullText recovery plus preserved LoCoMo.

The original workflow remains failed. A terminal selected1539 result may be
backed up as complete available evidence, but is never a full1540 result or
permission to Stop the Pod. NOT_READY templates fail before source discovery.
No SSH, model request, source mutation, lifecycle action or automatic replay.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import sys

sys.dont_write_bytecode = True
LEGACY_SHA = "6e385090a6dd13a53907eb5a3dff42d41a9f02a1242a3ea36db120ea2688f589"
CORE_SHA = "026112bd30af5d33e501ec51c85cac629c14eba72de6dfdfa7636b7977b00851"
NAIVE_CONFIG = "f30680b5a084355de27121be8582f14bb044243da09441a6ac0f56adfdedabff"
OLD_FULL_CONFIG = "4694bb7a70a801d9dbf2da338fb7ad2c016a39acae7c618432b1ab377f71a122"
NAIVE_RESULT_SHA = "9e8bc4d230b246521bb6759a7cce391312ddc11de046d91e3275ad72e3000e49"
OLD_WORKFLOW_SHA = "487378b8f393d35b8a5d9103bd4087d2c924800eb56a9e76a80a17f70056cc71"
OLD_WORKFLOW_HASH = "3cc089dc35160f960d6e1519ac37c81119376f4216d51ac34b09311c40a53a3c"
OLD_ACTUAL, OLD_UNKNOWN, OLD_COMMIT, NEW_CAP = 366098250, 15124200, 381222450, 14618777550
UNKNOWN_ID = "a92da28b831b40e0a8813cefccc9a2d5"
UNKNOWN_QID = "conv-42:43"
RUNNER_SHA = "2a7450e0f9c266aed0ed55a03dad98e1c1310469004129f933cb39cf67578a33"
ROOT = "/workspace/hw3-locomo-baselines-v2"
BASE_SCOPE_HASHES = {
    "allowed_roots": "9a18a7bede5ef4204703805209471900f90153c0b2c8783458f1e09c43243bb1",
    "excluded_roots": "a7d08c0e0c845ce2b27a4c77f8558abba94f938448e47959e7a818a27cd7b3e8",
    "runtime_python_allowlist": "7c1674151ae522fa83c8a710896e5d09380591bf8c22c600fa6cc2ac69acaa6f",
}
BASE_FILES_SHA = "4fde6f6b5f5888ebcd90f456297aaea1183157a9ecb9aa41a2f649c9777aaa2f"
BASE_PINS_SHA = "40b7bcc774e5ef29e72a524c8176d0aed4d0f9c135745db65a590e70100e63c8"


def _legacy():
    path = Path(__file__).absolute().with_name("prepare_locomo_backup.py")
    # The original helper itself applies lstat/no-link protections to its shared
    # helper. Do not silently follow a changed legacy helper or parent path.
    for part in [*reversed(path.parents), path]:
        if part.is_symlink():
            raise RuntimeError("Legacy helper symlink refused")
    if hashlib.sha256(path.read_bytes()).hexdigest() != LEGACY_SHA:
        raise RuntimeError("Exact original LoCoMo helper required")
    spec = importlib.util.spec_from_file_location("_locked_locomo_backup_before_recovery", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


LEGACY = _legacy()
SHARED, ScopeError = LEGACY.SHARED, LEGACY.ScopeError
canonical, hash_regular, read_json = SHARED.canonical, SHARED.hash_regular, SHARED.read_json


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def validate_plan(plan, *, require_ready=True):
    if plan.get("schema_version") != 1 or plan.get("kind") != "LoCoMo_Recovery_Baselines_Evidence":
        raise ScopeError("Separate reviewed LoCoMo recovery evidence scope required")
    LEGACY._shared_validate({**plan, "kind": "LME_NaiveRAG_Evidence"})
    if plan.get("legacy_helper_sha256") != LEGACY_SHA or plan.get("shared_helper_sha256") != LEGACY.SHARED_SHA:
        raise ScopeError("Original safety helpers must remain byte locked")
    for key, expected in BASE_SCOPE_HASHES.items():
        if canonical(plan[key]) != expected:
            raise ScopeError("Exact original allowed roots and runtime source allowlist required")
    extras = {ROOT + "/" + name: digest for name, digest in {
        "reproduction/fulltext_locomo_recovery.py": CORE_SHA,
        "reproduction/run_fulltext_locomo_recovery.py": RUNNER_SHA,
        "reproduction/audits/prepare_locomo_recovery_backup.py": plan["recovery_backup_helper_sha256"],
        "tests/test_fulltext_locomo_recovery.py": plan["recovery_test_sha256"],
        "tests/test_prepare_locomo_recovery_backup.py": plan["backup_test_sha256"],
    }.items()}
    if any(not _sha(value) for value in extras.values()):
        raise ScopeError("All source and test hashes must be explicit")
    scope_path = ROOT + "/artifacts/backup-preparation/locomo-recovery-source-plan.json"
    inherited_files = [r for r in plan["files"] if r["path"] not in {*extras, scope_path}]
    inherited_pins = [r for r in plan["identity_files"] if r["path"] not in extras]
    if canonical(inherited_files) != BASE_FILES_SHA or canonical(inherited_pins) != BASE_PINS_SHA:
        raise ScopeError("Original exact file and identity scope must not be pruned or widened")
    for field in ("files", "identity_files"):
        actual = {r["path"]: r for r in plan[field] if r["path"] in extras}
        if set(actual) != set(extras) or any(actual[path].get("sha256") != digest for path, digest in extras.items()):
            raise ScopeError("All five new recovery/audit/test sources require exact identity pins")
    if [r for r in plan["files"] if r["path"] == scope_path] != [{"path": scope_path}]:
        raise ScopeError("Exact independent new scope path required")
    receipts = plan["prerequisite_gates"]
    if len(receipts) != 2 or {(r["config_hash"], r["QA"], r["requests"], r["source_results_sha256"]) for r in receipts} != {
        (LEGACY.LME_CONFIG, 500, 1000, "7114634f10f7c790408104714c42b657e4b7f7ceb09d0e72c602137b401a44ec"),
        (NAIVE_CONFIG, 1540, 3080, NAIVE_RESULT_SHA)}:
        raise ScopeError("Exact genuine sequential predecessor proofs required")
    old, naive, recovery = plan["old_v2_gate"], plan["NaiveRAG_gate"], plan["FullText_recovery_gate"]
    if (old["workflow_file_sha256"] != OLD_WORKFLOW_SHA or old["workflow_hash"] != OLD_WORKFLOW_HASH
            or old["terminal_status"] != "infra_failure" or old["require_controller_dead"] is not True
            or naive["config_hash"] != NAIVE_CONFIG or naive["results_sha256"] != NAIVE_RESULT_SHA
            or naive["cap_nusd"] != 5000000000 or naive["actual_nusd"] != 1077338400):
        raise ScopeError("Preserved failed workflow and strict Naive cohort required")
    if (recovery["original_config_hash"] != OLD_FULL_CONFIG or recovery["core_sha256"] != CORE_SHA
            or recovery["old_actual_nusd"] != OLD_ACTUAL or recovery["old_unknown_nusd"] != OLD_UNKNOWN
            or recovery["old_committed_nusd"] != OLD_COMMIT or recovery["new_cap_nusd"] != NEW_CAP
            or recovery["original_cap_nusd"] != 15000000000 or recovery["old_unknown_global_id"] != UNKNOWN_ID):
        raise ScopeError("All previous actual and unknown fees must survive unchanged")
    if len(plan["trees"]) != 3 or set(plan["trees"]) != {
            str(Path(plan["old_zero_cost_gate"]["workflow_file"]).parent),
            str(Path(old["workflow_file"]).parent), recovery["phase_root"]}:
        raise ScopeError("Exactly old zero-cost, failed-v2, and new-recovery evidence trees required")
    original_zero = plan["old_zero_cost_gate"]
    expected_absence = {str(Path(original_zero["workflow_file"]).parent / method / name)
        for method in ("naiverag-gpt-locomo-v1", "fulltext-gpt-locomo-v1")
        for name in ("jobs", "histories", "global_api_budget.sqlite", "qa_pacer.sqlite")}
    if set(original_zero["must_remain_absent"]) != expected_absence:
        raise ScopeError("Original zero-cost proof requires all eight absent paths")
    if require_ready:
        ready = plan.get("final_binding", {})
        if ready.get("available_strict_readback_bound") is not True or ready.get("parent_reviewed") is not True:
            raise ScopeError("NOT_READY cannot enumerate or archive any phase")
        if type(ready.get("FullText_scientific_complete")) is not bool or ready.get("Stop_allowed_by_helper") is not False:
            raise ScopeError("Available evidence and scientific completion must be separate")
        selected = recovery.get("selected_target")
        if selected not in (1539, 1540) or ready["FullText_scientific_complete"] != (selected == 1540):
            raise ScopeError("1539 available answers cannot become full1540")
        for v in [old.get("status_sha256"), recovery.get("plan_sha256"), recovery.get("config_hash"), recovery.get("results_sha256")]:
            if not _sha(v):
                raise ScopeError("Actual final source and result SHA readback required")
        if type(recovery.get("new_actual_nusd")) is not int or not 0 < recovery["new_actual_nusd"] <= NEW_CAP:
            raise ScopeError("Actual fully settled new fee amount required")
        science = plan["scientific_identity"]
        if (science.get("FullText_selected_QA_target") != selected
                or science.get("FullText_actual_completed_QA_pending_final_readback") != selected
                or science.get("FullText_actual_successful_requests_pending_final_readback") != 484 + 2 * (selected - 242)
                or science["method_config_hashes"].get("FullText_new_recovery") != recovery["config_hash"]):
            raise ScopeError("Final manifest scientific identity must bind actual selected coverage")
        if not ready.get("review_evidence"):
            raise ScopeError("Independent final scope review must be referenced")


def load_plan(path, expected_sha):
    if hash_regular(Path(path))[0] != expected_sha:
        raise ScopeError("Reviewed recovery backup plan SHA required")
    plan = read_json(path); validate_plan(plan, require_ready=False); return plan


def _json(plan, path, digest=None):
    return LEGACY._json(plan, path, digest)


def _dead_status_jobs(status):
    LEGACY._dead(status["controller_pid"])
    if status.get("active_jobs"):
        raise ScopeError("Source controller still has active work")
    for row in status.get("jobs", {}).values():
        if "pid" in row:
            LEGACY._dead(row["pid"])


def _old_full_ledger(plan, phase):
    with LEGACY._closed_sqlite(plan, Path(phase) / "global_api_budget.sqlite") as db:
        db.row_factory = sqlite3.Row
        meta = dict(db.execute("SELECT * FROM metadata WHERE id=1").fetchone())
        rows = [dict(r) for r in db.execute("SELECT * FROM requests")]
    good = [r for r in rows if r["status"] == "success"]
    unknown = [r for r in rows if r["status"] == "unknown"]
    if (len(rows) != 485 or len(good) != 484 or len(unknown) != 1
            or sum(r["actual_nusd"] for r in good) != OLD_ACTUAL
            or unknown[0]["id"] != UNKNOWN_ID or unknown[0]["reserved_nusd"] != OLD_UNKNOWN
            or unknown[0]["error_type"] != "APIConnectionError" or unknown[0]["actual_nusd"] is not None
            or meta["spent_nusd"] != OLD_ACTUAL or meta["unknown_nusd"] != OLD_UNKNOWN
            or meta["reserved_nusd"] or meta["hard_stop_reason"] != "UnknownCharge"
            or meta["cap_nusd"] != 15000000000):
        raise ScopeError("Old485 attempts, unknown charge and sticky failure must be preserved")
    for row in rows:
        LEGACY._dead(row["owner_pid"])


def _naive_gate(plan):
    entry = plan["NaiveRAG_gate"]; phase = Path(entry["phase_root"])
    result = _json(plan, entry["results_file"], entry["results_sha256"])
    LEGACY._strict_result(result, "NaiveRAG", entry)
    state = _json(plan, phase / "status.json")
    if state.get("status") != "complete" or state.get("config_hash") != NAIVE_CONFIG:
        raise ScopeError("Actual Naive method is not terminal complete")
    jobs = {f"h{i:02d}" for i in range(10)}
    if set(entry["jobs"]) != jobs:
        raise ScopeError("Exact ten Naive histories required")
    for jid, selected in entry["jobs"].items():
        worker = _json(plan, phase / "jobs" / jid / "status.json")
        if (worker.get("status") != "complete" or worker.get("config_hash") != NAIVE_CONFIG
                or worker.get("job_id") != jid or worker.get("sample_id") != selected["sample_id"]
                or worker.get("index") != selected["index"] or worker.get("completed_qa_indices") != selected["qa_indices"]):
            raise ScopeError("Exact actual Naive selected history evidence required")
        LEGACY._dead(worker["pid"])
    with LEGACY._closed_sqlite(plan, phase / "global_api_budget.sqlite") as db:
        db.row_factory = sqlite3.Row
        meta = dict(db.execute("SELECT * FROM metadata WHERE id=1").fetchone())
        rows = [dict(r) for r in db.execute("SELECT * FROM requests")]
    if (len(rows) != 3080 or any(r["status"] != "success" for r in rows)
            or sum(r["actual_nusd"] for r in rows) != entry["actual_nusd"]
            or meta["cap_nusd"] != entry["cap_nusd"] or meta["spent_nusd"] != entry["actual_nusd"]
            or meta["reserved_nusd"] or meta["unknown_nusd"] or meta["hard_stop_reason"]):
        raise ScopeError("Naive3080 real settled calls must remain exact")
    with LEGACY._closed_sqlite(plan, phase / "qa_pacer.sqlite") as db:
        if db.execute("SELECT admitted,interval_seconds FROM pacing WHERE id=1").fetchone() != (1540, 5):
            raise ScopeError("Original Naive QA pacing evidence changed")


def _require_closed_phase_sql(plan, phase):
    # Read-only/immutable only; never checkpoint an unexpected journal.
    for name in ("global_api_budget.sqlite", "qa_pacer.sqlite"):
        with LEGACY._closed_sqlite(plan, Path(phase) / name) as db:
            db.execute("SELECT 1").fetchone()


def _recovery_gate(plan):
    gate = plan["FullText_recovery_gate"]; phase = Path(gate["phase_root"])
    _require_closed_phase_sql(plan, gate["old_phase_root"])
    _require_closed_phase_sql(plan, phase)
    state = _json(plan, phase / "status.json")
    terminal = "complete" if gate["selected_target"] == 1540 else "selected_complete_unknown_question_pending"
    if state.get("status") != terminal or state.get("config_hash") != gate["config_hash"]:
        raise ScopeError("New recovery has not reached its actual selected terminal state")
    _dead_status_jobs(state)
    recovery_plan = _json(plan, gate["plan_file"], gate["plan_sha256"])
    if recovery_plan["config_hash"] != gate["config_hash"]:
        raise ScopeError("New recovery cohort mismatch")
    p = recovery_plan["protocol"]
    if p["selected_target"] != gate["selected_target"] or p["new_QA_target"] != gate["selected_target"] - 242:
        raise ScopeError("Selected safe subset cannot be relabeled1540")
    core_path = Path(gate["core_file"]); SHARED.check_path(plan, core_path)
    if hash_regular(core_path)[0] != CORE_SHA:
        raise ScopeError("Exact reviewed recovery collector required")
    spec = importlib.util.spec_from_file_location("_locked_FullText_recovery_for_backup", core_path)
    core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    base = core.load_base(p["paths"]["root"], p["base_source_sha256"])
    os.environ["TIKTOKEN_CACHE_DIR"] = str(Path(p["paths"]["root"]) / "cache/tiktoken")
    os.environ["USE_GPT4O_CAPTION"] = "0"
    with base.official.no_network():
        data = base.official.load_data(p["dataset"]["path"])
        actual = core.collect_recovery(recovery_plan, data, require_selected_complete=True, verify_payloads=True)
    saved = _json(plan, gate["results_file"], gate["results_sha256"])
    if canonical(actual) != canonical(saved):
        raise ScopeError("Saved recovery result differs from genuine raw/source/fee collector")
    _result_semantics(saved, gate)
    for jid in recovery_plan["jobs"]:
        worker = _json(plan, phase / "jobs" / jid / "status.json")
        LEGACY._dead(worker["pid"])
    return saved


def _result_semantics(value, gate):
    selected = gate["selected_target"]; new_count = selected - 242
    full = selected == 1540
    checks = {"method": "FullText", "benchmark": "LoCoMo", "config_hash": gate["config_hash"],
        "original_reference_config_hash": OLD_FULL_CONFIG, "complete": full, "full_complete": full,
        "available_coverage_complete": True, "strict_verified_available_coverage": True,
        "strict_raw_and_store_verification": True, "local_global_usage_cost_payload_and_score_chain_verified": True,
        "final_fixed_denominator": 1540, "selected_target": selected, "actual_QA": selected, "actual_judged": selected,
        "pending_user_decision_ids": [] if full else [UNKNOWN_QID], "missing_ids": [],
        "unknown_original_attempt_preserved": True, "all_attempts_API_unknown_requests": 1,
        "all_attempts_API_in_flight_requests": 0, "API_successful_requests": 484 + 2 * new_count,
        "all_attempts_API_attempt_records": 485 + 2 * new_count,
        "API_actual_nusd": OLD_ACTUAL + gate["new_actual_nusd"],
        "all_attempts_API_committed_nusd": OLD_COMMIT + gate["new_actual_nusd"],
        "billing_all_attempts_settled": False, "memory_construction_LLM_calls": 0, "memory_construction_LLM_tokens": 0}
    if any(value.get(k) != v or type(value.get(k)) is not type(v) for k, v in checks.items()):
        raise ScopeError("Available evidence, unknown liability and scientific completeness differ")
    ids = value.get("completed_question_ids", [])
    if len(ids) != selected or len(set(ids)) != selected or (not full and UNKNOWN_QID in ids):
        raise ScopeError("Exact unique selected identities required")
    carry = value.get("budget_carry", {})
    if carry != {"old_actual_nusd": OLD_ACTUAL, "old_unknown_committed_nusd": OLD_UNKNOWN,
            "old_committed_nusd": OLD_COMMIT, "new_cap_nusd": NEW_CAP,
            "new_actual_nusd": gate["new_actual_nusd"], "total_known_actual_nusd": OLD_ACTUAL + gate["new_actual_nusd"],
            "total_committed_nusd": OLD_COMMIT + gate["new_actual_nusd"], "original_cap_nusd": 15000000000}:
        raise ScopeError("Full original cumulative commitment must reconcile")
    if value["QA_pacer"]["interval_seconds"] != 10 or value["QA_pacer"]["admitted"] != 245 + new_count:
        raise ScopeError("Actual transferred245 pacing admissions must not become1540")
    cats = value.get("by_category", {})
    if (set(cats) != {"1", "2", "3", "4"}
            or {k: v["target_denominator"] for k, v in cats.items()} != {"1": 282, "2": 321, "3": 96, "4": 841}
            or sum(v["judged"] for v in cats.values()) != selected or sum(v["correct"] for v in cats.values()) != value["correct"]):
        raise ScopeError("Full denominator and actual judged categories must remain distinct")
    if full:
        if not math.isclose(value["accuracy"], value["correct"] / 1540, rel_tol=0, abs_tol=1e-12):
            raise ScopeError("Full accuracy must use1540")
    elif value["accuracy"] is not None or value["accuracy_percent"] is not None:
        raise ScopeError("Partial1539 has no primary1540 accuracy")


def verify_gates(plan):
    validate_plan(plan)  # BEFORE discovery or any experiment access.
    for row in plan["identity_files"]:
        SHARED.check_path(plan, Path(row["path"])); digest, size, _ = hash_regular(Path(row["path"]))
        if digest != row["sha256"] or ("bytes" in row and row["bytes"] != size):
            raise ScopeError("Frozen source or old-lineage bytes changed")
    old = plan["old_v2_gate"]
    _json(plan, old["workflow_file"], old["workflow_file_sha256"])
    state = _json(plan, old["status_file"], old["status_sha256"])
    if state.get("status") != "infra_failure" or state.get("workflow_hash") != OLD_WORKFLOW_HASH:
        raise ScopeError("Original failed workflow must remain failed")
    _dead_status_jobs(state)
    old_full = _json(plan, Path(plan["FullText_recovery_gate"]["old_phase_root"]) / "status.json")
    if old_full.get("status") != "infra_failure" or old_full.get("config_hash") != OLD_FULL_CONFIG:
        raise ScopeError("Original FullText failure cannot be relabeled complete")
    _old_full_ledger(plan, plan["FullText_recovery_gate"]["old_phase_root"])
    _naive_gate(plan)
    result = _recovery_gate(plan)
    zero = plan["old_zero_cost_gate"]
    for path in zero["must_remain_absent"]:
        if os.path.lexists(path):
            raise ScopeError("Old zero-cost generation gained execution artifacts")
    _json(plan, zero["workflow_file"], zero["workflow_sha256"])
    workflow = _json(plan, old["workflow_file"], old["workflow_file_sha256"])
    if workflow["prior_zero_API_allocation_transfer"] != zero["frozen_transfer_proof"]:
        raise ScopeError("Zero-cost original allocation-transfer proof changed")
    for pid in zero["frozen_transfer_proof"]["prior_controller_pids_dead"]:
        LEGACY._dead(pid)
    for info in plan["prerequisite_gates"]:
        receipt = _json(plan, info["path"]); c = receipt["completion"]
        if (receipt["config_hash"] != info["config_hash"] or receipt["verification"] != "strict_raw_store_source_ledger_chain"
                or canonical(c) != receipt["completion_sha256"] or receipt["source_results_sha256"] != info["source_results_sha256"]
                or c.get("complete") is not True or c.get("actual_QA") != info["QA"]
                or c.get("actual_judged") != info["QA"] or c.get("API_successful_requests") != info["requests"]
                or c.get("strict_raw_and_store_verification") is not True
                or c.get("local_global_usage_cost_payload_and_score_chain_verified") is not True):
            raise ScopeError("True sequential predecessor receipts required")
    return {"FullText_scientific_complete": result["complete"],
        "available_evidence_complete": True, "pending_ids": result["pending_user_decision_ids"],
        "Stop_allowed_by_helper": False}


SHARED.validate_plan = validate_plan
SHARED.verify_gates = verify_gates


def enumerate_sources(plan, plan_sha):
    validate_plan(plan)
    result = SHARED.enumerate_sources(plan, plan_sha)
    result["scope_semantics"] = "Preserved zero-costLoCoMov1 + failedv2/strictNaive + terminal explicitFullText recovery. Available1539 evidence may be archived; it is NOT full1540 and does not permit Stop."
    result["FullText_scientific_complete"] = plan["final_binding"]["FullText_scientific_complete"]
    result["Stop_allowed_by_helper"] = False
    return result


def _manifest_semantics(plan, manifest):
    if (manifest.get("FullText_scientific_complete") is not plan["final_binding"]["FullText_scientific_complete"]
            or manifest.get("Stop_allowed_by_helper") is not False):
        raise ScopeError("Archive metadata cannot promote partial science or authorize Stop")


def verify_sources(plan, manifest):
    validate_plan(plan); _manifest_semantics(plan, manifest)
    return SHARED.verify_sources(plan, manifest)


def pack_stdout(plan, manifest, output):
    validate_plan(plan); _manifest_semantics(plan, manifest)
    return SHARED.pack_stdout(plan, manifest, output)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True); cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--mode", choices=("inspect", "enumerate", "verify-sources", "pack-stdout"), default="inspect")
    cli.add_argument("--manifest", type=Path); cli.add_argument("--manifest-sha256"); cli.add_argument("--execute", action="store_true")
    args = cli.parse_args(argv); plan = load_plan(args.plan, args.plan_sha256)
    if args.mode == "inspect":
        print(json.dumps({"status": "inspection_only_NO_source_enumeration", "final_binding": plan["final_binding"],
            "archive_created": False, "API_requests": 0, "Stop_allowed_by_helper": False})); return 0
    validate_plan(plan)
    if not args.manifest:
        raise ScopeError("Explicit outside-source manifest path required")
    if args.mode == "enumerate":
        SHARED.guard_output(plan, args.manifest)
        value = enumerate_sources(plan, args.plan_sha256)
        with args.manifest.open("x") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False); handle.write("\n")
        print(json.dumps({"status": "source_manifest_complete_NO_archive", "manifest_sha256": hash_regular(args.manifest)[0],
            "files": value["file_count"], "source_bytes": value["source_bytes"], "FullText_scientific_complete": value["FullText_scientific_complete"]})); return 0
    if not args.manifest_sha256 or hash_regular(args.manifest)[0] != args.manifest_sha256:
        raise ScopeError("Reviewed complete source manifest SHA required")
    manifest = read_json(args.manifest)
    if manifest["scope_plan_sha256"] != args.plan_sha256:
        raise ScopeError("Manifest belongs to another source plan")
    if args.mode == "verify-sources":
        verify_sources(plan, manifest); print(json.dumps({"status": "sources_unchanged", "archive_verified": False})); return 0
    if not args.execute:
        raise ScopeError("Archive stdout stream needs explicit execute")
    print(json.dumps(pack_stdout(plan, manifest, sys.stdout.buffer)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "refused", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(1)
