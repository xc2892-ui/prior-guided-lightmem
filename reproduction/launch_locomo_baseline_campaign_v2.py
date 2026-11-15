#!/usr/bin/env python3
"""Detach the frozen recovery-aware LoCoMo workflow; credential only on stdin."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import run_locomo_baseline_campaign_v2 as bridge


def inspect_workflow(root, folder, reviewed_sha):
    root, folder = Path(root).resolve(), Path(folder).resolve()
    if (any(root.is_relative_to(old) for old in bridge.FORBIDDEN_ROOTS)
            or folder == root / "artifacts" or not folder.is_relative_to(root / "artifacts")):
        raise bridge.BridgeError("Fresh_LoCoMo_v2_root_required")
    path = folder / "workflow.json"
    if bridge.sha(path) != reviewed_sha:
        raise bridge.BridgeError("Reviewed_v2_workflow_bytes_changed")
    workflow = bridge.read(path)
    if (bridge.canonical({k: v for k, v in workflow.items() if k != "workflow_hash"}) != workflow.get("workflow_hash")
            or workflow.get("root") != str(root) or workflow.get("workflow_root") != str(folder)
            or workflow.get("new_additional_API_money_USD") != 0):
        raise bridge.BridgeError("Frozen_recovery_workflow_identity_changed")
    predecessor = workflow["LME_recovery_predecessor"]
    if bridge.audit_recovery_plan(predecessor["phase_root"], predecessor["plan_file_sha256"], predecessor["config_hash"]) != predecessor:
        raise bridge.BridgeError("Reviewed_LME_recovery_predecessor_changed")
    zero = workflow["prior_zero_API_allocation_transfer"]
    if bridge.prior_zero_proof(zero["prior_workflow_root"]) != zero:
        raise bridge.BridgeError("Original_zero_API_allocation_changed")
    base = bridge.load_base(root)
    plans = {}
    for method, info in workflow["methods"].items():
        plan = bridge.read(info["plan_file"])
        protocol = plan["protocol"]
        phase = Path(protocol["paths"]["phase_root"]).resolve()
        if (plan["config_hash"] != info["config_hash"] or plan["plan_hash"] != info["plan_hash"]
                or bridge.canonical(protocol) != plan["config_hash"]
                or bridge.canonical({k: v for k, v in plan.items() if k != "plan_hash"}) != plan["plan_hash"]
                or protocol["method"] != method or protocol["paths"]["root"] != str(root)
                or protocol["paths"]["workflow_root"] != str(folder) or not phase.is_relative_to(folder)
                or protocol["recovery_predecessor_bridge"] != predecessor
                or protocol["prior_zero_API_allocation_transfer"] != zero
                or set(protocol["source_sha256"]) != set(bridge.BASE_SHA) | set(bridge.ADAPTER_FILES)):
            raise bridge.BridgeError("Frozen_v2_method_plan_changed")
        base.check_sources(plan)
        plans[method] = plan
    if (set(plans) != {"NaiveRAG", "FullText"}
            or [plans[x]["protocol"]["budget"]["cap_usd"] for x in ("NaiveRAG", "FullText")] != [5, 15]
            or plans["NaiveRAG"]["protocol"]["prerequisite"]["required_config_hash"] != predecessor["config_hash"]
            or plans["FullText"]["protocol"]["prerequisite"]["required_config_hash"] != plans["NaiveRAG"]["config_hash"]):
        raise bridge.BridgeError("Genuine_new_cohort_sequence_or_existing_caps_changed")
    return base, workflow, plans


def command_for(workflow, plans):
    protocol = plans["NaiveRAG"]["protocol"]
    paths = protocol["paths"]
    predecessor = workflow["LME_recovery_predecessor"]
    return [paths["python"], "-u", str(Path(paths["root"]) / "reproduction/run_locomo_baseline_campaign_v2.py"),
        "--root", paths["root"], "--workflow-root", workflow["workflow_root"],
        "--data", protocol["dataset"]["path"], "--official-root", paths["official_root"],
        "--snap-root", paths["snap_root"], "--embedding-model", paths["embedding_model"],
        "--python", paths["python"], "--dependency-proof", paths["dependency_provenance_file"],
        "--lme-recovery-phase-root", predecessor["phase_root"],
        "--lme-recovery-plan-sha256", predecessor["plan_file_sha256"],
        "--lme-recovery-config-hash", predecessor["config_hash"],
        "--prior-workflow-root", workflow["prior_zero_API_allocation_transfer"]["prior_workflow_root"],
        "--deadline-utc", workflow["deadline_utc"], "--mode", "run", "--execute", "--key-stdin"]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("/workspace/hw3-locomo-baselines-v2"))
    cli.add_argument("--workflow-root", type=Path, default=Path("/workspace/hw3-locomo-baselines-v2/artifacts/locomo-baselines-v2"))
    cli.add_argument("--reviewed-workflow-sha256", required=True)
    cli.add_argument("--execute", action="store_true")
    args = cli.parse_args(argv)
    root, folder = args.root.resolve(), args.workflow_root.resolve()
    base, workflow, plans = inspect_workflow(root, folder, args.reviewed_workflow_sha256)
    if not args.execute:
        print(json.dumps({"status": "inspection_only", "workflow_hash": workflow["workflow_hash"],
            "same_existing_LoCoMo_API_allocation_USD": 20, "additional_API_money_USD": 0, "API_calls": 0}))
        return 0
    if sys.stdin.isatty():
        raise bridge.BridgeError("Protected_credential_stdin_required")
    key = sys.stdin.readline().strip()
    if not key.startswith("sk-") or len(key) < 20 or any(c.isspace() for c in key):
        raise bridge.BridgeError("Invalid_project_key")
    receipt_path = folder / "launcher.json"
    with (folder / "launcher.lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt_path.exists() or (folder / "status.json").exists():
            raise bridge.BridgeError("Existing_v2_launch_no_replay")
        for plan in plans.values():
            phase = Path(plan["protocol"]["paths"]["phase_root"])
            if any((phase / name).exists() for name in ("status.json", "jobs", "histories", "global_api_budget.sqlite", "qa_pacer.sqlite")):
                raise bridge.BridgeError("Existing_method_execution_no_replay")
        command = command_for(workflow, plans)
        record = {"schema_version": 2, "status": "launching", "workflow_hash": workflow["workflow_hash"],
            "reviewed_workflow_sha256": args.reviewed_workflow_sha256, "command": command,
            "controller_pid": None, "new_additional_API_money_USD": 0,
            "existing_method_caps_USD": {"NaiveRAG": 5, "FullText": 15}, "Pod_control": "manual",
            "key_delivery": "stdin to child pipe to environment; never argv/log/file"}
        base.write(receipt_path, record)
        env = dict(os.environ)
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY", "OPENAI_LOG", "HW3_GLOBAL_API_LEDGER", "HW3_GLOBAL_API_CAP_USD"):
            env.pop(name, None)
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            TIKTOKEN_CACHE_DIR=str(root / "cache/tiktoken"))
        previous = signal.getsignal(signal.SIGHUP)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            with (folder / "controller.log").open("xb", buffering=0) as output:
                process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE,
                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                record.update(controller_pid=process.pid, status="started")
                base.write(receipt_path, record)
                try:
                    process.stdin.write((key + "\n").encode())
                    process.stdin.close()
                except BaseException:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    raise
        finally:
            signal.signal(signal.SIGHUP, previous)
        end = time.monotonic() + 45
        while time.monotonic() < end:
            if process.poll() is not None:
                raise bridge.BridgeError("Controller_exited_preserve_receipt_no_replay")
            status_path = folder / "status.json"
            status = bridge.read(status_path) if status_path.exists() else None
            if status and status.get("controller_pid") == process.pid:
                record["startup_status"] = status["status"]
                print(json.dumps(record))
                return 0
            time.sleep(.25)
        record["startup_status"] = "alive_initializing_do_not_relaunch"
        print(json.dumps(record))
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "refused", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(2)
