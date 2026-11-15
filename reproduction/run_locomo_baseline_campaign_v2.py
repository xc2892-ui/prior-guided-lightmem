#!/usr/bin/env python3
"""Bridge the unchanged LoCoMo campaign to the genuine LME recovery cohort.

Only this adapter is new. The six reviewed LoCoMo sources are checksum-locked
and loaded privately; their files, prompts, models and budgets are unchanged.
Preparation and predecessor verification send no model requests.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

REFERENCE = "113b92cb102e5ff5ca7fbc59199d7ee9096a78d17c927839f4ed9a60660a24fc"
REFERENCE_PLAN_SHA = "a00484fd3426f9b012cbef163628a2fc637893b2f98dc18331407112dda959ab"
PRIOR_ACTUAL_NUSD = 47_443_200
NEW_CAP_NUSD = 4_952_556_800
ORIGINAL_CAP_NUSD = 5_000_000_000
BASE_SHA = {
    "api_global_budget.py": "b5b2cd8234e8a472697c335438d696cc527831c9de60dde7a475e04d0c0f49aa",
    "api_meter.py": "87d050608d77d6a8e1563f8330758b13d8695ec6559bcea2d795304a85b77c40",
    "launch_locomo_baseline_campaign.py": "abad72f7aa42846a0b4ea8c8dba88b7dae9c5459c7935714de3c63c59f17ac73",
    "locomo_baselines_official.py": "65ea643b7de74fc736fecaaf03aa0b68074cca75db814ae3c12be6f1f9c2256f",
    "run_locomo_baseline_campaign.py": "47230db9b663bad24e93c8a5afe3becbe91ab5bc953d7f3d4016d2cc27cc6f35",
    "run_locomo_baseline_worker.py": "57fb5b0026c6b5a62fa5e908f64953eead3f7588b638ca3feab7fbe591c14b1a",
}
ADAPTER_FILES = ("run_locomo_baseline_campaign_v2.py", "launch_locomo_baseline_campaign_v2.py")
FORBIDDEN_ROOTS = tuple(map(Path, ("/workspace/hw3-lightmem", "/workspace/hw3-naiverag-lme", "/workspace/hw3-locomo-baselines")))


class BridgeError(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_base(root):
    root = Path(root).resolve()
    for filename, expected in BASE_SHA.items():
        if sha(root / "reproduction" / filename) != expected:
            raise BridgeError("Frozen_LoCoMo_base_bytes_changed")
    spec = importlib.util.spec_from_file_location("_locomo_frozen_v1_for_recovery_bridge",
        root / "reproduction/run_locomo_baseline_campaign.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SOURCE_FILES = (*module.SOURCE_FILES, *ADAPTER_FILES)
    module.verify_lme_predecessor = verify_recovery_predecessor
    return module


def audit_recovery_plan(phase, expected_sha, expected_config):
    phase = Path(phase).resolve()
    path = phase / "plan.json"
    if sha(path) != expected_sha:
        raise BridgeError("Reviewed_LME_recovery_plan_bytes_changed")
    plan = read(path)
    if (plan.get("schema_version") != 2 or plan.get("config_hash") != expected_config
            or canonical(plan["protocol"]) != expected_config
            or canonical({k: v for k, v in plan.items() if k != "plan_hash"}) != plan.get("plan_hash")):
        raise BridgeError("Genuine_recovery_cohort_plan_hash_required")
    protocol = plan["protocol"]
    if protocol.get("old_config_hash") != REFERENCE:
        raise BridgeError("Original_LME_scientific_reference_changed")
    sources = protocol["source_sha256"]
    if len(sources) != 4 or "naiverag_recovery_core.py" not in sources:
        raise BridgeError("Four_reviewed_recovery_sources_required")
    root = Path(protocol["paths"]["root"]).resolve()
    for filename, expected in sources.items():
        if Path(filename).name != filename or sha(root / "reproduction" / filename) != expected:
            raise BridgeError("Frozen_LME_recovery_source_changed")
    old_root = Path(protocol["paths"]["old_base_root"]).resolve()
    base_sources = protocol["base_source_sha256"]
    if len(base_sources) != 7:
        raise BridgeError("Seven_original_LME_base_sources_required")
    original_path = Path(protocol["paths"]["old_phase_root"]) / "plan.json"
    if sha(original_path) != REFERENCE_PLAN_SHA or protocol["old_plan_sha256"] != REFERENCE_PLAN_SHA:
        raise BridgeError("Original_LME_scientific_plan_bytes_changed")
    original = read(original_path)
    if (original["config_hash"] != REFERENCE or canonical(original["protocol"]) != REFERENCE
            or original["protocol"]["source_sha256"] != base_sources
            or original["protocol"]["scientific_settings"] != protocol["scientific_settings"]
            or original["protocol"]["dataset"]["sha256"] != protocol["dataset"]["sha256"]):
        raise BridgeError("Recovery_changed_original_LME_scientific_setting")
    for filename, expected in base_sources.items():
        if Path(filename).name != filename or sha(old_root / "reproduction" / filename) != expected:
            raise BridgeError("Original_LME_base_source_changed")
    return {"phase_root": str(phase), "plan_file_sha256": expected_sha,
        "config_hash": expected_config, "original_scientific_reference": REFERENCE,
        "original_plan_file_sha256": REFERENCE_PLAN_SHA,
        "root": str(root), "python": protocol["paths"]["python"],
        "source_sha256": sources, "base_source_sha256": base_sources,
        "collector": "naiverag_recovery_core.collect_recovery",
        "required_QA": 500, "required_total_requests": 1000,
        "old_success_requests": 229, "expected_new_success_requests": 771,
        "prior_actual_nusd": PRIOR_ACTUAL_NUSD, "new_cap_nusd": NEW_CAP_NUSD,
        "original_cap_nusd": ORIGINAL_CAP_NUSD}


def prior_zero_proof(folder):
    """Prove the unused original LoCoMo allocation is transferred, not doubled."""
    folder = Path(folder).resolve()
    workflow_file = folder / "workflow.json"
    workflow = read(workflow_file)
    if canonical({k: v for k, v in workflow.items() if k != "workflow_hash"}) != workflow.get("workflow_hash"):
        raise BridgeError("Original_zero_API_workflow_hash_changed")
    pids, state_files = set(), {}
    for name in ("status.json", "launcher.json"):
        path = folder / name
        if path.exists():
            value = read(path)
            if type(value.get("controller_pid")) is int:
                pids.add(value["controller_pid"])
            state_files[name] = sha(path)
    for pid in pids:
        if pid <= 0:
            raise BridgeError("Invalid_prior_controller_PID")
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        except PermissionError:
            raise BridgeError("Prior_controller_liveness_unknown") from None
        else:
            raise BridgeError("Original_LoCoMo_controller_must_be_stopped")
    methods = {}
    for method in ("NaiveRAG", "FullText"):
        info = workflow["methods"][method]
        plan_path = Path(info["plan_file"]).resolve()
        if not plan_path.is_relative_to(folder):
            raise BridgeError("Original_method_plan_outside_workflow")
        plan = read(plan_path)
        protocol = plan["protocol"]
        if (canonical(protocol) != plan["config_hash"] or plan["config_hash"] != info["config_hash"]
                or canonical({k: v for k, v in plan.items() if k != "plan_hash"}) != plan["plan_hash"]
                or plan["plan_hash"] != info["plan_hash"] or protocol["source_sha256"] != BASE_SHA
                or protocol["budget"]["cap_usd"] != (5 if method == "NaiveRAG" else 15)):
            raise BridgeError("Original_zero_API_method_plan_changed")
        phase = Path(protocol["paths"]["phase_root"]).resolve()
        if not phase.is_relative_to(folder):
            raise BridgeError("Original_method_phase_outside_workflow")
        if any((phase / name).exists() for name in ("jobs", "histories", "global_api_budget.sqlite", "qa_pacer.sqlite")):
            raise BridgeError("Original_LoCoMo_has_execution_artifacts_no_zero_cost_transfer")
        methods[method] = {"plan_file_sha256": sha(plan_path), "config_hash": plan["config_hash"],
            "all_execution_artifacts_absent": True, "actual_nusd": 0,
            "unknown_reserved_nusd": 0, "in_flight_reserved_nusd": 0}
    return {"schema_version": 1, "prior_workflow_root": str(folder),
        "workflow_file_sha256": sha(workflow_file), "workflow_hash": workflow["workflow_hash"],
        "state_file_sha256": state_files, "prior_controller_pids_dead": sorted(pids),
        "methods": methods, "prior_actual_nusd": 0, "new_money_authorized_by_recovery": False,
        "same_existing_API_allocation_USD": {"NaiveRAG": 5, "FullText": 15},
        "combined_existing_LoCoMo_allocation_USD": 20}


def validate_recovery_result(value, bridge):
    carry = value.get("budget_carry", {})
    if (value.get("config_hash") != bridge["config_hash"]
            or value.get("recovery_cohort_config_hash") != bridge["config_hash"]
            or value.get("original_config_reference") != REFERENCE
            or value.get("original_reference_config_hash") != REFERENCE
            or value.get("complete") is not True
            or value.get("strict_raw_and_store_verification") is not True
            or value.get("local_global_usage_cost_payload_and_score_chain_verified") is not True
            or value.get("actual_QA") != 500 or value.get("actual_judged") != 500
            or value.get("API_successful_requests") != 1000):
        raise BridgeError("Genuine_recovery_500_QA_1000_call_strict_proof_required")
    required = {"prior_actual_nusd": PRIOR_ACTUAL_NUSD, "new_cap_nusd": NEW_CAP_NUSD,
        "original_cap_nusd": ORIGINAL_CAP_NUSD, "old_success_requests": 229, "new_success_requests": 771}
    if any(type(carry.get(k)) is not int or carry.get(k) != expected for k, expected in required.items()):
        raise BridgeError("Permanent_old_fee_and_request_carry_changed")
    if (type(carry.get("new_actual_nusd")) is not int or carry["new_actual_nusd"] < 0
            or carry["new_actual_nusd"] > NEW_CAP_NUSD
            or type(carry.get("total_actual_nusd")) is not int
            or carry["total_actual_nusd"] != PRIOR_ACTUAL_NUSD + carry["new_actual_nusd"]
            or carry["total_actual_nusd"] > ORIGINAL_CAP_NUSD
            or value.get("all_attempts_API_actual_nusd") != carry["total_actual_nusd"]):
        raise BridgeError("Cumulative_LME_five_dollar_budget_mismatch")


def verify_recovery_predecessor(workflow):
    bridge = workflow["LME_recovery_predecessor"]
    current = audit_recovery_plan(bridge["phase_root"], bridge["plan_file_sha256"], bridge["config_hash"])
    if current != bridge:
        raise BridgeError("Frozen_recovery_predecessor_changed")
    phase = Path(bridge["phase_root"])
    status_path = phase / "status.json"
    if not status_path.exists():
        return None
    status = read(status_path)
    if status.get("config_hash") != bridge["config_hash"]:
        raise BridgeError("Recovery_status_cohort_mismatch")
    if status.get("status") != "complete":
        if status.get("status") in ("infra_failure", "timed_out", "cancelled", "draining", "unknown"):
            raise BridgeError("Recovery_failed_no_LoCoMo_admissions")
        return None
    saved_path = phase / "results.json"
    saved = read(saved_path)
    validate_recovery_result(saved, bridge)
    script = """import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())
r=Path(p['protocol']['paths']['root']);sys.path.insert(0,str(r/'reproduction'))
import run_naiverag_recovery as recovery
recovery.check_sources(p)
d=recovery.load_data(p['protocol']['dataset']['path'])
x=recovery.collect_recovery(p,d,require_complete=True,verify_payloads=True)
print(json.dumps(x,sort_keys=True))
"""
    finished = subprocess.run([bridge["python"], "-I", "-c", script, str(phase / "plan.json")],
        cwd=bridge["root"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=300, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    if finished.returncode:
        raise BridgeError("Recovery_readonly_strict_collector_failed")
    actual = json.loads(finished.stdout)
    validate_recovery_result(actual, bridge)
    if actual != saved:
        raise BridgeError("Recovery_saved_result_differs_from_strict_import_raw_billing_collector")
    return actual


def build_workflow(args):
    root, workflow_root = Path(args.root).resolve(), Path(args.workflow_root).resolve()
    prior = Path(args.prior_workflow_root).resolve()
    if (any(root.is_relative_to(old) for old in FORBIDDEN_ROOTS)
            or workflow_root == root / "artifacts" or not workflow_root.is_relative_to(root / "artifacts")
            or workflow_root == prior or root.is_relative_to(Path(read(prior / "workflow.json")["root"]).resolve())):
        raise BridgeError("Fresh_LoCoMo_v2_root_required")
    bridge = audit_recovery_plan(args.lme_recovery_phase_root,
        args.lme_recovery_plan_sha256, args.lme_recovery_config_hash)
    zero = prior_zero_proof(prior)
    base = load_base(root)
    base.LME_CONFIG, base.LME_PLAN_SHA = bridge["config_hash"], bridge["plan_file_sha256"]
    args.lme_phase_root = Path(bridge["phase_root"])
    workflow, plans, data = base.build_workflow(args)
    for method in ("NaiveRAG", "FullText"):
        plan = plans[method]
        protocol = plan["protocol"]
        protocol["recovery_predecessor_bridge"] = bridge
        protocol["prior_zero_API_allocation_transfer"] = zero
        if method == "NaiveRAG":
            protocol["prerequisite"]["kind"] = "LME-S-NaiveRAG-recovery-v2"
        else:
            protocol["prerequisite"]["required_config_hash"] = plans["NaiveRAG"]["config_hash"]
        plan["config_hash"] = canonical(protocol)
        plan["plan_hash"] = canonical({k: v for k, v in plan.items() if k != "plan_hash"})
        workflow["methods"][method].update(config_hash=plan["config_hash"], plan_hash=plan["plan_hash"])
    workflow["LME_recovery_predecessor"] = bridge
    workflow["prior_zero_API_allocation_transfer"] = zero
    workflow["sequence"][0] = "LME-S-NaiveRAG-recovery-v2-strict500"
    workflow["bridge_adapter_files"] = list(ADAPTER_FILES)
    workflow["new_additional_API_money_USD"] = 0
    workflow["workflow_hash"] = canonical({k: v for k, v in workflow.items() if k != "workflow_hash"})
    return base, workflow, plans, data


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("/workspace/hw3-locomo-baselines-v2"))
    cli.add_argument("--workflow-root", type=Path, default=Path("/workspace/hw3-locomo-baselines-v2/artifacts/locomo-baselines-v2"))
    for name in ("data", "official-root", "snap-root", "embedding-model", "lme-recovery-phase-root", "prior-workflow-root"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--lme-recovery-plan-sha256", required=True)
    cli.add_argument("--lme-recovery-config-hash", required=True)
    cli.add_argument("--dependency-proof", type=Path)
    cli.add_argument("--python", type=Path)
    cli.add_argument("--deadline-utc", default="2026-11-13T22:46:11Z")
    cli.add_argument("--mode", choices=("prepare", "run", "aggregate"), default="prepare")
    cli.add_argument("--write-plan", action="store_true")
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--key-stdin", action="store_true")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    os.environ["TIKTOKEN_CACHE_DIR"] = str(Path(args.root).resolve() / "cache/tiktoken")
    base, workflow, plans, data = build_workflow(args)
    folder = Path(workflow["workflow_root"])
    if args.mode == "prepare":
        if args.write_plan:
            base.freeze_workflow(workflow, plans)
        print(json.dumps({"status": "prepared_0API" if args.write_plan else "inspection_only",
            "workflow": workflow, "additional_API_money_USD": 0}, sort_keys=True))
        return 0
    if args.mode == "aggregate":
        if args.execute:
            raise BridgeError("Aggregate_is_read_only")
        print(json.dumps({name: base.collect_phase(plan, data) for name, plan in plans.items()}, sort_keys=True))
        return 0
    if not args.execute:
        raise BridgeError("Explicit_execute_required")
    if read(folder / "workflow.json") != workflow:
        raise BridgeError("Frozen_v2_workflow_required")
    for plan in plans.values():
        if read(Path(plan["protocol"]["paths"]["phase_root"]) / "plan.json") != plan:
            raise BridgeError("Frozen_v2_plan_required")
        base.check_sources(plan)
    if args.key_stdin:
        if sys.stdin.isatty():
            raise BridgeError("Protected_stdin_required")
        key = sys.stdin.readline().strip()
        if not key.startswith("sk-") or len(key) < 20 or any(c.isspace() for c in key):
            raise BridgeError("Invalid_key")
        os.environ["OPENAI_API_KEY"] = key
    if not os.environ.get("OPENAI_API_KEY"):
        raise BridgeError("Project_key_missing")
    sys.path.insert(0, str(Path(args.root) / "reproduction"))
    import api_global_budget
    def stopped(*_):
        raise TimeoutError("Stop_requested")
    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)
    with base.campaign_lock(folder):
        return base.Controller(args, workflow, plans, data, api_global_budget).run()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "refused", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(2)
