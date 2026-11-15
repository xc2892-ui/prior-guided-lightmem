#!/usr/bin/env python3
"""LoCoMo-only completion gates around the byte-locked regular-file packer.

No SSH, model, SDK, transfer, pruning or server lifecycle operation is provided.
A template with unknown final SHAs/costs is inspection-only and fails before
any source enumeration. The shared LME audit helper is imported read-only.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from decimal import Decimal
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import sys

SHARED_SHA = "9aae3b5dcc6a4c1c39ee6997f3e80193ac17dc0d34f0d83bd8ebc535d48fbf6d"
METHOD_CONFIGS = {
    "NaiveRAG": "f30680b5a084355de27121be8582f14bb044243da09441a6ac0f56adfdedabff",
    "FullText": "4694bb7a70a801d9dbf2da338fb7ad2c016a39acae7c618432b1ab377f71a122",
}
WORKFLOW_HASH = "3cc089dc35160f960d6e1519ac37c81119376f4216d51ac34b09311c40a53a3c"
LME_CONFIG = "5ce30e985a7162ed91a8c9c7a9af6204ebb9cc60659d48087e15438ffbcf7529"


def _load_shared():
    path = Path(__file__).absolute().with_name("prepare_lme_backup.py")
    for part in [*reversed(path.parents), path]:
        if stat.S_ISLNK(part.lstat().st_mode):
            raise RuntimeError("Shared helper or parent symlink refused")
    if not stat.S_ISREG(path.lstat().st_mode) or hashlib.sha256(path.read_bytes()).hexdigest() != SHARED_SHA:
        raise RuntimeError("Reviewed shared backup helper SHA required")
    spec = importlib.util.spec_from_file_location("_hw3_regular_backup_shared_locomo", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


SHARED = _load_shared()
ScopeError = SHARED.ScopeError
_shared_validate = SHARED.validate_plan
canonical, hash_regular, read_json = SHARED.canonical, SHARED.hash_regular, SHARED.read_json


def validate_plan(plan, *, require_ready=True):
    if plan.get("schema_version") != 1 or plan.get("kind") != "LoCoMo_Baselines_Evidence":
        raise ScopeError("Reviewed LoCoMo-only source plan required")
    # Reuse exact root/path/regular-file/venv allowlist validation unchanged.
    _shared_validate({**plan, "kind": "LME_NaiveRAG_Evidence"})
    if plan.get("shared_helper_sha256") != SHARED_SHA:
        raise ScopeError("Wrong shared audit implementation")
    methods = plan["methods"]
    if set(methods) != set(METHOD_CONFIGS) or plan["workflow_gate"]["workflow_hash"] != WORKFLOW_HASH:
        raise ScopeError("Wrong two-method workflow cohort")
    for method, config in METHOD_CONFIGS.items():
        entry = methods[method]
        if (entry["config_hash"] != config or entry["cap_nusd"] != (5 if method == "NaiveRAG" else 15) * 10**9
                or set(entry["jobs"]) != {f"h{i:02d}" for i in range(10)}
                or sum(len(j["qa_indices"]) for j in entry["jobs"].values()) != 1540):
            raise ScopeError("Wrong config, cap or full1540 history selection")
        if len({j["sample_id"] for j in entry["jobs"].values()}) != 10:
            raise ScopeError("Ten unique complete histories required")
    receipts = plan["prerequisite_gates"]
    if (len(receipts) != 2 or {(r["config_hash"], r["QA"], r["requests"]) for r in receipts}
            != {(LME_CONFIG, 500, 1000), (METHOD_CONFIGS["NaiveRAG"], 1540, 3080)}):
        raise ScopeError("Both true sequential predecessor proof gates are mandatory")
    absent_paths = plan["old_zero_cost_gate"]["must_remain_absent"]
    old_workflow_root = Path(plan["old_zero_cost_gate"]["workflow_file"]).parent
    expected_absence = {str(old_workflow_root / basename / name)
        for basename in ("naiverag-gpt-locomo-v1", "fulltext-gpt-locomo-v1")
        for name in ("jobs", "histories", "global_api_budget.sqlite", "qa_pacer.sqlite")}
    if len(absent_paths) != 8 or set(absent_paths) != expected_absence:
        raise ScopeError("Both old zero-cost method phases require all eight absence conditions")
    for value in absent_paths:
        path = SHARED.safe_absolute(value)
        if SHARED.unsafe_component(path) or not any(path.is_relative_to(Path(r)) for r in plan["allowed_roots"]):
            raise ScopeError("Old zero-cost absence check must stay in the reviewed roots")
    if require_ready:
        ready = plan.get("final_binding", {})
        if ready.get("strict_final_readback_bound") is not True or ready.get("parent_reviewed") is not True:
            raise ScopeError("NOT_READY template cannot enumerate or archive active phases")
        shas = [plan["workflow_gate"].get("results_sha256"), *[m.get("results_sha256") for m in methods.values()],
            *[r.get("source_results_sha256") for r in receipts]]
        if any(not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in shas):
            raise ScopeError("Actual reviewed final result SHAs required")
        for entry in methods.values():
            fee = entry.get("actual_nusd")
            if type(fee) is not int or not 0 < fee <= entry["cap_nusd"]:
                raise ScopeError("Actual fully settled final method costs required")


def load_plan(path, expected_sha):
    if hash_regular(Path(path))[0] != expected_sha:
        raise ScopeError("Reviewed LoCoMo scope JSON SHA mismatch")
    value = read_json(path); validate_plan(value, require_ready=False)
    return value


def _json(plan, path, digest=None):
    path = Path(path); SHARED.check_path(plan, path)
    if digest is not None and hash_regular(path)[0] != digest:
        raise ScopeError("Frozen or final LoCoMo metadata SHA changed")
    return read_json(path)


def _dead(pid):
    if type(pid) is not int or pid <= 0:
        raise ScopeError("Valid terminal controller PID required")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    raise ScopeError("Controller still exists; active phase backup forbidden")


@contextmanager
def _closed_sqlite(plan, path):
    path = Path(path); SHARED.check_path(plan, path)
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ScopeError("Unreviewed live SQLite journal needs explicit closed-set review")
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        yield db
    finally:
        db.close()


def _strict_result(value, method, entry):
    expected = {"method": method, "benchmark": "LoCoMo", "config_hash": METHOD_CONFIGS[method],
        "mode": "full", "complete": True, "target_histories": 10, "target": 1540,
        "final_fixed_denominator": 1540, "complete_histories": 10, "actual_QA": 1540,
        "actual_judged": 1540, "API_successful_requests": 3080,
        "strict_raw_and_store_verification": True,
        "local_global_usage_cost_payload_and_score_chain_verified": True,
        "API_actual_nusd": entry["actual_nusd"], "excluded_adversarial_QA": 446}
    if any(value.get(k) != v or type(value.get(k)) is not type(v) for k, v in expected.items()):
        raise ScopeError("Each exact method requires genuine strict1540 and3080 completion")
    if (value.get("missing_ids") != [] or value.get("infra_failures") != []
            or value["stage_counts"] != {"construct": 10, "retrieve": 1540, "qa": 1540, "judge": 1540}
            or type(value["correct"]) is not int or not 0 <= value["correct"] <= 1540):
        raise ScopeError("Partial or failed scientific coverage is not a backup completion gate")
    categories = value["by_category"]
    if (set(categories) != {"1", "2", "3", "4"}
            or {k: v["target"] for k, v in categories.items()} != {"1": 282, "2": 321, "3": 96, "4": 841}
            or any(v["judged"] != v["target"] for v in categories.values())
            or sum(v["correct"] for v in categories.values()) != value["correct"]
            or not math.isclose(value["accuracy"], value["correct"] / 1540, rel_tol=0, abs_tol=1e-12)
            or value.get("memory_construction_LLM_calls") != 0 or value.get("memory_construction_LLM_tokens") != 0):
        raise ScopeError("Complete category and accuracy metadata must be internally consistent")


def verify_gates(plan):
    validate_plan(plan)  # Refuse template/active phases before any source read.
    for row in plan["identity_files"]:
        path = Path(row["path"]); SHARED.check_path(plan, path)
        digest, size, _ = hash_regular(path)
        if digest != row["sha256"] or ("bytes" in row and size != row["bytes"]):
            raise ScopeError("Frozen source/zero-cost lineage identity changed")
    gate = plan["workflow_gate"]
    status = _json(plan, gate["status_file"])
    keys = {f"{m}:h{i:02d}" for m in METHOD_CONFIGS for i in range(10)}
    if (status.get("status") != "complete" or status.get("workflow_hash") != WORKFLOW_HASH
            or status.get("active_jobs") or set(status.get("jobs", {})) != keys
            or any(j.get("status") != "complete" or j.get("returncode") != 0 for j in status["jobs"].values())
            or set(status.get("methods", {})) != set(METHOD_CONFIGS)
            or any(m.get("status") != "complete" for m in status["methods"].values())):
        raise ScopeError("Both methods and all20 history jobs must finish before backup")
    if gate.get("require_controller_dead", True):
        _dead(status["controller_pid"])
    output = _json(plan, gate["results_file"], gate["results_sha256"])
    if (output.get("status") != "complete" or output.get("complete_both_baselines") is not True
            or output.get("workflow_hash") != WORKFLOW_HASH or output.get("old_campaign_fees_preserved") is not True
            or output.get("all_new_cumulative_caps_USD") != 20):
        raise ScopeError("Final complete two-baseline workflow receipt required")
    total = 0
    for method, entry in plan["methods"].items():
        phase = Path(entry["phase_root"])
        result = _json(plan, entry["results_file"], entry["results_sha256"])
        _strict_result(result, method, entry); total += entry["actual_nusd"]
        for record in (status["methods"][method], output["methods"][method]):
            if record.get("status") != "complete" or record.get("results_sha256") != entry["results_sha256"]:
                raise ScopeError("Workflow result does not bind each actual final method SHA")
        method_status = _json(plan, str(phase / "status.json"))
        if method_status.get("status") != "complete" or method_status.get("config_hash") != METHOD_CONFIGS[method]:
            raise ScopeError("Method is not terminal complete")
        for jid, selection in entry["jobs"].items():
            worker = _json(plan, str(phase / "jobs" / jid / "status.json"))
            if (worker.get("status") != "complete" or worker.get("config_hash") != METHOD_CONFIGS[method]
                    or worker.get("job_id") != jid or worker.get("index") != selection["index"]
                    or worker.get("sample_id") != selection["sample_id"]
                    or worker.get("completed_qa_indices") != selection["qa_indices"]):
                raise ScopeError("Every complete history must account for its exact original QA indices")
        with _closed_sqlite(plan, phase / "global_api_budget.sqlite") as db:
            db.row_factory = sqlite3.Row
            meta = dict(db.execute("SELECT * FROM metadata WHERE id=1").fetchone())
            rows = [dict(r) for r in db.execute("SELECT * FROM requests")]
        if (len(rows) != 3080 or any(r["status"] != "success" for r in rows)
                or sum(r["actual_nusd"] for r in rows) != entry["actual_nusd"]
                or meta["spent_nusd"] != entry["actual_nusd"] or meta["cap_nusd"] != entry["cap_nusd"]
                or meta["reserved_nusd"] or meta["unknown_nusd"] or meta["hard_stop_reason"]):
            raise ScopeError("Final cumulative method ledger has missing, in-flight or unknown fees")
        with _closed_sqlite(plan, phase / "qa_pacer.sqlite") as db:
            row = db.execute("SELECT admitted,interval_seconds FROM pacing WHERE id=1").fetchone()
        if row != (1540, 5 if method == "NaiveRAG" else 10):
            raise ScopeError("Closed QA pacer must account for exactly1540 admissions")
    if not math.isclose(float(output["new_actual_API_USD"]), total / 10**9, rel_tol=0, abs_tol=1e-9):
        raise ScopeError("Final workflow cost does not equal both settled method costs")
    zero = plan["old_zero_cost_gate"]
    for path in zero["must_remain_absent"]:
        # Reject a link or special entry too; absence is required, not followed.
        if os.path.lexists(path):
            raise ScopeError("Old zero-cost generation gained execution artifacts")
    old_workflow = _json(plan, zero["workflow_file"], zero["workflow_sha256"])
    new_workflow = _json(plan, gate["workflow_file"], gate["workflow_file_sha256"])
    proof = new_workflow["prior_zero_API_allocation_transfer"]
    if (proof != zero["frozen_transfer_proof"] or proof["prior_actual_nusd"] != 0
            or proof["new_money_authorized_by_recovery"] is not False
            or proof["same_existing_API_allocation_USD"] != {"NaiveRAG": 5, "FullText": 15}):
        raise ScopeError("Original zero-cost allocation-transfer proof changed")
    for pid in proof["prior_controller_pids_dead"]:
        _dead(pid)
    # Bind real sequential completion receipts, not a made-up prior success.
    for receipt_info in plan["prerequisite_gates"]:
        receipt = _json(plan, receipt_info["path"])
        result = receipt["completion"]
        if (receipt.get("config_hash") != receipt_info["config_hash"]
                or receipt.get("verification") != "strict_raw_store_source_ledger_chain"
                or canonical(result) != receipt.get("completion_sha256")
                or receipt.get("source_results_sha256") != receipt_info["source_results_sha256"]
                or result.get("config_hash") != receipt_info["config_hash"]
                or result.get("strict_raw_and_store_verification") is not True
                or result.get("local_global_usage_cost_payload_and_score_chain_verified") is not True
                or result.get("complete") is not True or result.get("actual_QA") != receipt_info["QA"]
                or result.get("actual_judged") != receipt_info["QA"]
                or result.get("API_successful_requests") != receipt_info["requests"]):
            raise ScopeError("True full predecessor completion receipt required")
        if (receipt_info["config_hash"] == METHOD_CONFIGS["NaiveRAG"]
                and receipt_info["source_results_sha256"] != plan["methods"]["NaiveRAG"]["results_sha256"]):
            raise ScopeError("FullText prerequisite must bind the actual final NaiveRAG result")


# Only the privately loaded module's function bindings change; its source bytes
# and the frozen LME execution/import environment are never modified.
SHARED.validate_plan = validate_plan
SHARED.verify_gates = verify_gates


def enumerate_sources(plan, plan_sha):
    validate_plan(plan)
    manifest = SHARED.enumerate_sources(plan, plan_sha)
    manifest["scope_semantics"] = "Old zero-cost LoCoMov1 plus both strict-completed LoCoMov2 methods;10whole histories/1540QA each; public runtime sources only; no LME histories or active phase."
    manifest["shared_helper_sha256"] = SHARED_SHA
    return manifest


def verify_sources(plan, manifest):
    validate_plan(plan); return SHARED.verify_sources(plan, manifest)


def pack_stdout(plan, manifest, output):
    validate_plan(plan); return SHARED.pack_stdout(plan, manifest, output)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True); cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--mode", choices=("inspect", "enumerate", "verify-sources", "pack-stdout"), default="inspect")
    cli.add_argument("--manifest", type=Path); cli.add_argument("--manifest-sha256"); cli.add_argument("--execute", action="store_true")
    args = cli.parse_args(argv); plan = load_plan(args.plan, args.plan_sha256)
    if args.mode == "inspect":
        print(json.dumps({"status": "inspection_only_no_source_enumeration", "final_binding": plan["final_binding"],
            "API_requests": 0, "archive_created": False})); return 0
    validate_plan(plan)
    if not args.manifest:
        raise ScopeError("Explicit outside-source manifest path required")
    if args.mode == "enumerate":
        SHARED.guard_output(plan, args.manifest)
        value = enumerate_sources(plan, args.plan_sha256)
        with args.manifest.open("x") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False); handle.write("\n")
        print(json.dumps({"status": "source_manifest_complete_no_archive", "manifest_sha256": hash_regular(args.manifest)[0],
            "files": value["file_count"], "source_bytes": value["source_bytes"]})); return 0
    if not args.manifest_sha256 or hash_regular(args.manifest)[0] != args.manifest_sha256:
        raise ScopeError("Reviewed completed source manifest SHA required")
    manifest = read_json(args.manifest)
    if manifest["scope_plan_sha256"] != args.plan_sha256:
        raise ScopeError("Manifest belongs to another scope")
    if args.mode == "verify-sources":
        verify_sources(plan, manifest); print(json.dumps({"status": "sources_unchanged", "archive_verified": False})); return 0
    if not args.execute:
        raise ScopeError("Archive stream requires explicit execute")
    result = pack_stdout(plan, manifest, sys.stdout.buffer); print(json.dumps(result), file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "refused", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(1)
