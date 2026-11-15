#!/usr/bin/env python3
"""Four-tree LoCoMo evidence gates after the exact authorized q43 successor.

All original helpers and experiment source bytes remain unchanged. A genuinely
complete selected1540 result is required here; a1539 terminal engine alone is
insufficient. No SSH, model request, lifecycle action, or source mutation.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = "/workspace/hw3-locomo-baselines-v2"
ENGINE_HELPER_SHA = "84be39dae5b359fcf7b4e7c7a57a56fc67a205a335263e3b8e83ed93091b26fc"
ONCE_SHA = "a9fe1be7b8c7ad17726e70242dc2a3cc93736fb6b274829c66222157119c8bb1"
ONCE_TEST_SHA = "d1990a68e1922b2716141d719f473ed7406a4104f1ab2ee98aa94400fac1a5c8"
AUTH_SHA = "79f97a25dd13060a8c1782e8c3048da0952c2b53cbfc99c0fc963c554ccb3719"
OLD_REQUEST_SHA = "7dc64489a11b4e1aa0064eba3ff993ca0fa64432fdc33cec6ad4b0c82ee8efe4"
ENGINE_CONFIG = "96c2bb7c0dd3d422b054e85603605ea4921a2f81a80e30030c91f07f1e141c89"
ENGINE_PLAN_SHA = "74cd51e7820317acb09b7fde2a274d649566f8af1e348fa16ef240e680a76943"
ONCE_CAP = 46662600


def _load_engine_helper():
    path = Path(__file__).absolute().with_name("prepare_locomo_recovery_backup.py")
    for part in [*reversed(path.parents), path]:
        if part.is_symlink():
            raise RuntimeError("Source helper symlink refused")
    if hashlib.sha256(path.read_bytes()).hexdigest() != ENGINE_HELPER_SHA:
        raise RuntimeError("Exact independently reviewed engine backup helper required")
    spec = importlib.util.spec_from_file_location("_locked1539_backup_for_final_once", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


ENGINE = _load_engine_helper()
SHARED, ScopeError = ENGINE.SHARED, ENGINE.ScopeError
canonical, hash_regular, read_json = SHARED.canonical, SHARED.hash_regular, SHARED.read_json


def _extra_paths(plan):
    return {ROOT + "/" + rel: digest for rel, digest in {
        "reproduction/complete_fulltext_locomo_once.py": ONCE_SHA,
        "tests/test_complete_fulltext_locomo_once.py": ONCE_TEST_SHA,
        "reproduction/audits/prepare_locomo_final_backup.py": plan["final_backup_helper_sha256"],
        "tests/test_prepare_locomo_final_backup.py": plan["final_backup_test_sha256"],
    }.items()}


def engine_projection(plan):
    """Only the exact original three-tree gate view; source bytes are not edited."""
    extras = _extra_paths(plan)
    scope = ROOT + "/artifacts/backup-preparation/locomo-final-source-plan.json"
    value = {**plan, "kind": "LoCoMo_Recovery_Baselines_Evidence",
        "trees": [t for t in plan["trees"] if t != plan["once_gate"]["phase_root"]],
        "files": [r for r in plan["files"] if r["path"] not in {*extras, scope}],
        "identity_files": [r for r in plan["identity_files"] if r["path"] not in extras],
        "final_binding": plan["engine_final_binding"],
        "scientific_identity": plan["engine_scientific_identity"]}
    return value


def validate_plan(plan, *, require_ready=True):
    if plan.get("schema_version") != 1 or plan.get("kind") != "LoCoMo_Final_Four_Generation_Evidence":
        raise ScopeError("Separate reviewed final four-tree LoCoMo plan required")
    # Apply regular-file/path/no-secrets guards to the entire actual four trees.
    ENGINE.LEGACY._shared_validate({**plan, "kind": "LME_NaiveRAG_Evidence"})
    if plan.get("engine_backup_helper_sha256") != ENGINE_HELPER_SHA:
        raise ScopeError("Original reviewed1539 safety gate must stay unchanged")
    gate = plan["once_gate"]
    if (gate["phase_root"] != ROOT + "/artifacts/fulltext-locomo-once-v1"
            or gate["source_sha256"] != ONCE_SHA or gate["authorization_sha256"] != AUTH_SHA
            or gate["original_unknown_request_sha256"] != OLD_REQUEST_SHA
            or gate["engine_config_hash"] != ENGINE_CONFIG or gate["engine_plan_sha256"] != ENGINE_PLAN_SHA
            or gate["required_reservation_nusd"] != ONCE_CAP or len(plan["trees"]) != 4
            or gate["phase_root"] not in plan["trees"]):
        raise ScopeError("Exact authorized one-use question and four evidence trees required")
    extras = _extra_paths(plan)
    if any(not ENGINE._sha(value) for value in extras.values()):
        raise ScopeError("Explicit final source/test SHA required")
    for key in ("files", "identity_files"):
        rows = {r["path"]: r for r in plan[key] if r["path"] in extras}
        if set(rows) != set(extras) or any(rows[path].get("sha256") != digest for path, digest in extras.items()):
            raise ScopeError("Both once and final-backup source/test identities required")
    scope = ROOT + "/artifacts/backup-preparation/locomo-final-source-plan.json"
    if [r for r in plan["files"] if r["path"] == scope] != [{"path": scope}]:
        raise ScopeError("Unique final scope path required")
    projection = engine_projection(plan)
    ENGINE.validate_plan(projection, require_ready=False)
    if (projection["FullText_recovery_gate"]["config_hash"] != ENGINE_CONFIG
            or projection["FullText_recovery_gate"]["plan_sha256"] != ENGINE_PLAN_SHA
            or projection["FullText_recovery_gate"]["selected_target"] != 1539):
        raise ScopeError("Original1297 engine remains the real1539 partial cohort")
    if require_ready:
        ready = plan.get("final_binding", {})
        if (ready.get("strict_final1540_readback_bound") is not True
                or ready.get("parent_reviewed") is not True or ready.get("Stop_allowed_by_helper") is not False
                or not ready.get("review_evidence")):
            raise ScopeError("NOT_READY final template cannot enumerate or archive")
        ENGINE.validate_plan(projection)
        for key in ("formula_sha256", "formula_config_hash", "execution_sha256", "execution_config_hash", "results_sha256", "status_sha256"):
            if not ENGINE._sha(gate.get(key)):
                raise ScopeError("Actual final formula/execution/result/status SHA readback required")
        if (type(gate.get("actual_nusd")) is not int or not 0 < gate["actual_nusd"] <= ONCE_CAP
                or gate.get("cap_nusd") != ONCE_CAP):
            raise ScopeError("Actual exact once cap and settled fees required")
        science = plan["scientific_identity"]
        expected = {"FullText_actual_QA": 1540, "FullText_actual_judged": 1540,
            "FullText_actual_successful_requests": 3080, "FullText_all_attempt_records": 3081,
            "FullText_preserved_unknown_attempts": 1, "FullText_scientific_complete": True,
            "FullText_final_execution_config_hash": gate["execution_config_hash"]}
        if any(science.get(k) != v or type(science.get(k)) is not type(v) for k, v in expected.items()):
            raise ScopeError("Final manifest must bind genuine1540/3080 and preserved unknown")


def load_plan(path, expected_sha):
    if hash_regular(Path(path))[0] != expected_sha:
        raise ScopeError("Reviewed final scope byte SHA required")
    value = read_json(path); validate_plan(value, require_ready=False); return value


def _final_semantics(result, plan):
    gate, engine = plan["once_gate"], plan["FullText_recovery_gate"]
    efee, fee = engine["new_actual_nusd"], gate["actual_nusd"]
    expected = {"method": "FullText", "benchmark": "LoCoMo", "config_hash": gate["execution_config_hash"],
        "recovery_cohort_config_hash": gate["execution_config_hash"], "predecessor1539_config_hash": ENGINE_CONFIG,
        "formula_config_hash": gate["formula_config_hash"], "complete": True, "full_complete": True,
        "available_coverage_complete": True, "actual_QA": 1540, "actual_judged": 1540,
        "final_fixed_denominator": 1540, "selected_target": 1540, "API_successful_requests": 3080,
        "all_attempts_API_attempt_records": 3081, "all_attempts_API_unknown_requests": 1,
        "all_attempts_API_in_flight_requests": 0, "billing_all_attempts_settled": False,
        "API_actual_nusd": 366098250 + efee + fee, "all_attempts_API_committed_nusd": 381222450 + efee + fee,
        "explicit_user_authorization_sha256": AUTH_SHA, "once_actual_nusd": fee, "once_successful_requests": 2,
        "original_failed_workflow_relabelled_complete": False, "unknown_original_attempt_preserved": True,
        "strict_all1540_identity_source_payload_and_fee_chain_verified": True,
        "strict_raw_and_store_verification": True, "local_global_usage_cost_payload_and_score_chain_verified": True,
        "pending_user_decision_ids": [], "missing_ids": [], "memory_construction_LLM_calls": 0, "memory_construction_LLM_tokens": 0}
    if any(result.get(k) != v or type(result.get(k)) is not type(v) for k, v in expected.items()):
        raise ScopeError("Genuine authorized1540 identity/fee/result semantics required")
    carry = {"old_actual_nusd": 366098250, "old_unknown_committed_nusd": 15124200,
        "old_committed_nusd": 381222450, "engine_new_actual_nusd": efee,
        "successor_cap_nusd": ONCE_CAP, "successor_actual_nusd": fee,
        "total_known_actual_nusd": 366098250 + efee + fee,
        "total_committed_nusd": 381222450 + efee + fee, "original_cap_nusd": 15000000000}
    if result.get("budget_carry") != carry or carry["total_committed_nusd"] > 15000000000:
        raise ScopeError("All three FullText generations must retain old unknown and original15USD cap")
    if result["QA_pacer"]["interval_seconds"] != 10 or result["QA_pacer"]["admitted"] != 1543:
        raise ScopeError("Final actual245+1297+1 pacing admissions required")
    ids = result.get("completed_question_ids", [])
    if len(ids) != 1540 or len(set(ids)) != 1540 or "conv-42:43" not in ids:
        raise ScopeError("Exactly1540 unique actual questions including authorized q43 required")


def verify_gates(plan):
    validate_plan(plan)  # Refuse NOT_READY before any source discovery.
    projection = engine_projection(plan)
    # This exact private gate verifies old v1 zero allocation, old failed v2,
    # genuine Naive1540, and terminal1539 engine including raw/source/fees.
    ENGINE.verify_gates(projection)
    gate = plan["once_gate"]; engine = plan["FullText_recovery_gate"]; phase = Path(gate["phase_root"])
    for path in _extra_paths(plan):
        SHARED.check_path(plan, Path(path))
        expected = next(r for r in plan["identity_files"] if r["path"] == path)
        digest, size, _ = hash_regular(Path(path))
        if digest != expected["sha256"] or ("bytes" in expected and expected["bytes"] != size):
            raise ScopeError("Final source/test byte identity changed")
    state = ENGINE._json(plan, phase / "status.json", gate["status_sha256"])
    if (state.get("status") != "complete" or state.get("config_hash") != gate["execution_config_hash"]
            or state.get("formula_config_hash") != gate["formula_config_hash"]
            or state.get("actual_new_API_requests") != 2 or state.get("results_sha256") != gate["results_sha256"]):
        raise ScopeError("Authorized successor is not actually terminal complete")
    ENGINE._dead_status_jobs(state)
    worker = ENGINE._json(plan, phase / "jobs/once-q43/status.json")
    if worker.get("status") != "complete" or worker.get("config_hash") != gate["execution_config_hash"]:
        raise ScopeError("Actual one-question worker must terminate complete")
    ENGINE.LEGACY._dead(worker["pid"])
    ENGINE._require_closed_phase_sql(plan, phase)
    formula = ENGINE._json(plan, gate["formula_file"], gate["formula_sha256"])
    execution = ENGINE._json(plan, gate["execution_file"], gate["execution_sha256"])
    if formula["config_hash"] != gate["formula_config_hash"] or execution["config_hash"] != gate["execution_config_hash"]:
        raise ScopeError("Actual formula/execution cohorts differ")
    proof = execution["protocol"]["predecessor_proof"]
    factory = execution["protocol"]["factory_validation"]
    if (proof["results_sha256"] != engine["results_sha256"] or proof["engine_new_actual_nusd"] != engine["new_actual_nusd"]
            or execution["protocol"]["budget"]["cap_nusd"] != ONCE_CAP
            or factory["status"] != "mechanically_validated_by_independently_reviewed_factory"
            or factory["future_independent_human_or_agent_actual_readback_review_claimed"] is not False):
        raise ScopeError("Exact actual1539 predecessor and honest deterministic factory binding required")
    source = Path(gate["source_file"]); SHARED.check_path(plan, source)
    if hash_regular(source)[0] != ONCE_SHA:
        raise ScopeError("Exact reviewed one-use collector source required")
    spec = importlib.util.spec_from_file_location("_locked_once_source_for_final_backup", source)
    once = importlib.util.module_from_spec(spec); spec.loader.exec_module(once)
    core, engine_plan = once.verify_formula(formula)
    base = core.load_base(formula["protocol"]["root"], engine_plan["protocol"]["base_source_sha256"])
    with base.official.no_network():
        actual = once.collect_combined(formula, require_complete=True)
    saved = ENGINE._json(plan, gate["results_file"], gate["results_sha256"])
    if canonical(actual) != canonical(saved):
        raise ScopeError("Final saved result must equal actual1540 source/SDK/score/fee collector")
    _final_semantics(saved, plan)
    return {"both_LoCoMo_methods_scientific_complete": True, "FullText_actual_QA": 1540,
        "FullText_successful_requests": 3080, "FullText_all_attempt_records": 3081,
        "old_unknown_charge_preserved_nusd": 15124200, "Stop_allowed_by_helper": False}


SHARED.validate_plan = validate_plan
SHARED.verify_gates = verify_gates


def enumerate_sources(plan, plan_sha):
    validate_plan(plan)
    value = SHARED.enumerate_sources(plan, plan_sha)
    value["scope_semantics"] = "Four quiescent LoCoMo trees: zeroAPIv1, failedv2+strictNaive, strict1539 engine, explicitone-useq43+genuine1540combined result. Original unknown charge/failed markers remain; no false oldworkflow completion."
    value["both_LoCoMo_methods_scientific_complete"] = True
    value["Stop_allowed_by_helper"] = False
    return value


def _manifest_semantics(plan, manifest):
    if manifest.get("both_LoCoMo_methods_scientific_complete") is not True or manifest.get("Stop_allowed_by_helper") is not False:
        raise ScopeError("Final archive metadata cannot omit true completion or authorize lifecycle actions")


def verify_sources(plan, manifest):
    validate_plan(plan); _manifest_semantics(plan, manifest); return SHARED.verify_sources(plan, manifest)


def pack_stdout(plan, manifest, output):
    validate_plan(plan); _manifest_semantics(plan, manifest); return SHARED.pack_stdout(plan, manifest, output)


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
            "files": value["file_count"], "source_bytes": value["source_bytes"]})); return 0
    if not args.manifest_sha256 or hash_regular(args.manifest)[0] != args.manifest_sha256:
        raise ScopeError("Reviewed completed source manifest SHA required")
    manifest = read_json(args.manifest)
    if manifest["scope_plan_sha256"] != args.plan_sha256:
        raise ScopeError("Manifest belongs to another final scope")
    if args.mode == "verify-sources":
        verify_sources(plan, manifest); print(json.dumps({"status": "sources_unchanged", "archive_verified": False})); return 0
    if not args.execute:
        raise ScopeError("Archive stdout requires explicit execute")
    print(json.dumps(pack_stdout(plan, manifest, sys.stdout.buffer)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "refused", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(1)
