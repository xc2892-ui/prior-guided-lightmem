#!/usr/bin/env python3
"""Fixed GPT-only HW3 batch controller. Default: read-only plan, no subprocesses.

Execute only with explicit --execute, --phase-root and --workers (1..4). A
shared SQLite API gate is mandatory; keys are inherited from the environment or
received once with --key-stdin, never saved or put in commands. This controller
does not stop the Pod. Interrupted/failed/unknown jobs require human review.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_longmemeval as lme
import run_locomo as locomo

GLOBAL_CAP_USD = 49
LOCAL_CAP_USD = 50
DEFAULT_COMPUTE_DEADLINE = "2026-11-13T22:46:11Z"
SUBMISSION_DEADLINE = "2026-11-14T10:46:11Z"
LME_CONFIGS = ((.5, 256), (.6, 256), (.7, 512))
LOCOMO_CONFIGS = ((.7, 512), (.7, 768), (.8, 768))
THREAD_ENV = {name: "2" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
THREAD_ENV.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
TERMINAL_FAILURES = {"infra_failure", "unknown", "cancelled", "timed_out", "interrupted"}
write_json, read_json = lme.write_json, lme.read_json
sha256_file, canonical_hash = lme.sha256_file, lme.canonical_hash


class PhaseError(RuntimeError):
    """Safe local label; never include provider messages or environment values."""


def utc(timestamp=None):
    return datetime.fromtimestamp(time.time() if timestamp is None else timestamp, timezone.utc).isoformat()


def parse_utc(value):
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if result.tzinfo is None or result.utcoffset() != timedelta(0):
            raise ValueError()
        return result.timestamp()
    except (AttributeError, ValueError):
        raise ValueError("Deadline must be an explicit UTC ISO timestamp") from None


def config_id(kind, r, th):
    return f"{kind}-r{str(r).replace('.', 'p')}-th{th}"


def load_inputs(args):
    """Verify public assets only; never discover or read credential files."""
    lock_path = args.root / "reproduction/assets.lock.json"
    lock = read_json(lock_path)
    assets_path = args.assets or args.root / "data/assets.verified.json"
    assets = read_json(assets_path)
    data_path = Path(assets["dataset"]["local_path"]).resolve()
    if sha256_file(data_path) != lock["dataset"]["sha256"] or assets["dataset"].get("verified_sha256") != lock["dataset"]["sha256"]:
        raise PhaseError("LME_dataset_checksum_mismatch")
    data = lme.load_dataset(data_path)
    ids = [row["question_id"] for row in data]
    if len(data) != 500 or ids != assets["dataset"]["question_ids"]:
        raise PhaseError("LME_requires_exact_frozen_500_IDs")
    model_paths = {}
    for role in ("compressor", "embedder"):
        model = assets["models"][role]
        if any(model.get(k) != lock["models"][role][k] for k in ("repo_id", "revision")):
            raise PhaseError("local_model_revision_mismatch")
        path = Path(model["local_path"]).resolve()
        hashes = model.get("file_sha256", {})
        if "model.safetensors" not in hashes:
            raise PhaseError("model_weight_manifest_missing")
        for relative, expected in hashes.items():
            part = Path(relative)
            if part.is_absolute() or ".." in part.parts or sha256_file(path / part) != expected:
                raise PhaseError("local_model_file_checksum_mismatch")
        model_paths[role] = str(path)
    locomo_report_path = args.locomo_assets or args.root / "data/locomo.verified.json"
    report = read_json(locomo_report_path)
    locomo_path = Path(report["local_path"]).resolve()
    raw = locomo_path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    locomo_data = locomo.load_dataset(locomo_path)
    counts = Counter(qa["category"] for item in locomo_data for qa in item["qa"])
    if (blob != locomo.DATASET_BLOB or report.get("git_blob_sha1") != blob
            or report.get("source_commit") != locomo.DATASET_COMMIT
            or hashlib.sha256(raw).hexdigest() != report.get("sha256")
            or len(locomo_data) != 10 or dict(counts) != locomo.CATEGORY_COUNTS
            or report.get("sample_ids") != [item["sample_id"] for item in locomo_data]):
        raise PhaseError("LoCoMo_requires_exact_frozen_10_histories_1540_QA")
    return {"lme_path": str(data_path), "lme": data, "locomo_path": str(locomo_path),
            "locomo": locomo_data, "models": model_paths,
            "asset_hashes": {"lock": sha256_file(lock_path), "assets": sha256_file(assets_path),
                             "locomo_assets": sha256_file(locomo_report_path)}}


def build_plan(args, inputs=None):
    inputs = load_inputs(args) if inputs is None else inputs
    python = str(args.python or args.root / ".venv/bin/python")
    global_ledger = args.phase_root / "global_api_budget.sqlite"
    jobs, configs = [], []
    safe_environment = {**THREAD_ENV, "HW3_GLOBAL_API_LEDGER": str(global_ledger),
                        "HW3_GLOBAL_API_CAP_USD": str(GLOBAL_CAP_USD)}
    for kind, settings, adapter, dataset, path in (
            ("lme", LME_CONFIGS, lme, inputs["lme"], inputs["lme_path"]),
            ("locomo", LOCOMO_CONFIGS, locomo, inputs["locomo"], inputs["locomo_path"])):
        for r, th in settings:
            cid = config_id(kind, r, th)
            base = ["--data", path, "--r", str(r), "--th", str(th),
                    "--llmlingua-model", inputs["models"]["compressor"],
                    "--embedding-model", inputs["models"]["embedder"],
                    "--model", "gpt-4o-mini-2024-07-18", "--device", "cuda",
                    "--vendor", str(args.root / "vendor/LightMem")]
            full_selection = "--all-questions" if kind == "lme" else "--all-histories"
            settings_args = adapter.parser().parse_args(base + [full_selection, "--output", str(args.phase_root / "unused")])
            if kind == "lme":
                protocol, expected_hash = adapter.frozen_protocol(settings_args, list(enumerate(dataset)), len(dataset))
            else:
                protocol, expected_hash = adapter.frozen_protocol(settings_args, list(enumerate(dataset)), dataset)
            configs.append({"id": cid, "kind": kind, "r": r, "th": th,
                            "adapter_config_hash": expected_hash,
                            "dataset_sha256": protocol["dataset_sha256"],
                            "expected_histories": 500 if kind == "lme" else 10,
                            "expected_qa": 500 if kind == "lme" else 1540})
            selections = [list(enumerate(dataset))[i * 125:(i + 1) * 125] for i in range(4)] if kind == "lme" else [list(enumerate(dataset))]
            for shard, selection in enumerate(selections):
                jid = cid + (f"-s{shard}" if kind == "lme" else "")
                output = args.phase_root / "jobs" / jid
                script = args.root / "reproduction" / ("run_longmemeval.py" if kind == "lme" else "run_locomo.py")
                if kind == "lme":
                    ids = [item["question_id"] for _, item in selection]
                    select = ["--ids", *ids]
                    identity = [{"dataset_index": i, "question_id": item["question_id"]} for i, item in selection]
                else:
                    ids = [item["sample_id"] for _, item in selection]
                    select = ["--all-histories"]
                    identity = [{"dataset_index": i, "sample_id": item["sample_id"],
                                 "qa_indices": [n for n, _ in locomo.selected_qa(item)]} for i, item in selection]
                command = [python, "-u", str(script), *base, "--output", str(output), *select,
                           "--stage", "all", "--execute", "--budget-usd", str(LOCAL_CAP_USD)]
                jobs.append({"id": jid, "config_id": cid, "kind": kind, "shard": shard,
                             "output": str(output), "expected_ids": ids, "selection": identity,
                             "dataset_sha256": protocol["dataset_sha256"],
                             "adapter_config_hash": expected_hash, "command": command})
    source_files = ["run_openai_phase.py", "run_longmemeval.py", "run_locomo.py", "api_meter.py",
                    "api_global_budget.py", "archive_completed_run.py"]
    hashes = {name: sha256_file(args.root / "reproduction" / name)
              if (args.root / "reproduction" / name).is_file() else None for name in source_files}
    deadlines = [parse_utc(args.compute_deadline_utc)] if args.compute_deadline_utc else []
    deadlines.append(parse_utc(args.deadline_utc or SUBMISSION_DEADLINE) - 12 * 3600)
    if not args.compute_deadline_utc and not args.deadline_utc:
        deadlines.append(parse_utc(DEFAULT_COMPUTE_DEADLINE))
    plan = {"version": 1, "root": str(args.root), "phase_root": str(args.phase_root),
            "python": python, "source_sha256": hashes, "asset_sha256": inputs["asset_hashes"],
            "global_api_cap_usd": GLOBAL_CAP_USD, "per_job_api_cap_usd": LOCAL_CAP_USD,
            "preparation_reserve_usd": 1, "total_experiment_api_ceiling_usd": 50,
            "global_ledger": str(global_ledger), "worker_environment": safe_environment,
            "wall_hours": args.wall_hours, "compute_deadline_utc": utc(min(deadlines)),
            "submission_deadline_utc": args.deadline_utc or SUBMISSION_DEADLINE,
            "maximum_workers": 4, "configs": configs, "jobs": jobs,
            "groups": [[job["id"] for job in jobs if job["config_id"] == config["id"]]
                       for config in configs if config["kind"] == "lme"] + [[job["id"] for job in jobs if job["kind"] == "locomo"]],
            "archive_policy": "After all four LME shards of a configuration complete, archive and prune each shard before the next configuration",
            "recovery_policy": "Complete jobs verified and skipped; failed/unknown/previously running jobs never replayed automatically",
            "pod_shutdown": "manual; controller does not call RunPod"}
    plan["plan_hash"] = canonical_hash(plan)
    return plan, inputs


def require_global_gate():
    meter = importlib.import_module("api_meter")
    gate = importlib.import_module("api_global_budget")
    if (getattr(meter, "GLOBAL_GATE_VERSION", None) != 1
            or getattr(gate, "GLOBAL_GATE_VERSION", None) != 1
            or not callable(getattr(gate, "read_summary", None))
            or not callable(getattr(gate, "GlobalBudgetGate", None))):
        raise PhaseError("real_global_API_gate_not_available")
    return gate


def stage_record(folder, name, config_hash):
    path = Path(folder) / (name + ".json")
    if not path.exists():
        return None
    record = read_json(path)
    if record.get("config_hash") != config_hash or record.get("stage") != name:
        raise PhaseError("stage_protocol_mismatch")
    return record if record.get("status") == "complete" else None


def ledger_summary(path):
    if not Path(path).exists():
        return {"actual_usd": 0, "unknown_requests": 0, "in_flight_requests": 0, "by_stage": {}}
    ledger = read_json(path)
    if ledger.get("version") != 1 or not isinstance(ledger.get("entries"), list):
        raise PhaseError("invalid_API_ledger")
    totals = {"actual_usd": 0, "unknown_requests": 0, "in_flight_requests": 0, "by_stage": {}}
    request_ids = set()
    for entry in ledger["entries"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not isinstance(entry.get("stage"), str):
            raise PhaseError("invalid_API_ledger_entry")
        if entry["id"] in request_ids:
            raise PhaseError("duplicate_API_ledger_request")
        request_ids.add(entry["id"])
        if entry["status"] == "unknown":
            totals["unknown_requests"] += 1
        elif entry["status"] == "in_flight":
            totals["in_flight_requests"] += 1
        elif entry["status"] == "success":
            if (type(entry.get("actual_nusd")) is not int or entry["actual_nusd"] < 0
                    or any(type(entry.get("usage", {}).get(name)) is not int or entry["usage"][name] < 0
                           for name in ("prompt_tokens", "completion_tokens"))):
                raise PhaseError("invalid_settled_API_usage")
            bucket = totals["by_stage"].setdefault(entry["stage"], {"input_tokens": 0, "output_tokens": 0, "calls": 0, "actual_usd": 0})
            bucket["input_tokens"] += entry["usage"]["prompt_tokens"]
            bucket["output_tokens"] += entry["usage"]["completion_tokens"]
            bucket["calls"] += 1
            bucket["actual_usd"] += entry["actual_nusd"] / 1_000_000_000
            totals["actual_usd"] += entry["actual_nusd"] / 1_000_000_000
        else:
            raise PhaseError("unknown_API_ledger_status")
    return totals


def collect_job(job, inputs, *, require_complete=False):
    output, expected_hash = Path(job["output"]), job["adapter_config_hash"]
    data = inputs["lme"] if job["kind"] == "lme" else inputs["locomo"]
    key = "question_id" if job["kind"] == "lme" else "sample_id"
    rows = {row[key]: row for row in data}
    target = len(job["expected_ids"]) if job["kind"] == "lme" else sum(len(locomo.selected_qa(rows[sid])) for sid in job["expected_ids"])
    result = {"target": target, "pre_judged": 0, "pre_correct": 0, "post_judged": 0, "post_correct": 0,
              "histories_complete": 0, "construction_seconds": 0, "update_seconds": 0,
              "construction_stage_wall_seconds": 0, "update_stage_wall_seconds": 0,
              "paper_excluded": 0, "paper_excluded_ids": [], "pre_accounted": 0, "post_accounted": 0,
              "histories_accounted": 0, "constructed_histories": 0, "missing_ids": []}
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        protocol = read_json(protocol_path)
        settings = protocol.get("protocol", {})
        if (protocol.get("config_hash") != expected_hash or settings.get("selection") != job["selection"]
                or canonical_hash({key: value for key, value in settings.items() if key != "selection"}) != expected_hash):
            raise PhaseError("job_protocol_or_selection_mismatch")
        expected_dirs = {lme.question_directory(output, sid).name for sid in job["expected_ids"]}
        questions = output / "questions"
        if questions.exists() and {path.name for path in questions.iterdir()} - expected_dirs:
            raise PhaseError("unexpected_history_directory")
    elif require_complete:
        raise PhaseError("completed_job_missing_protocol")
    index_by_id = {entry[key]: entry["dataset_index"] for entry in job["selection"]}
    expected_receipts = set()
    if job["kind"] == "lme":
        for sid in job["expected_ids"]:
            if lme.paper_exclusion_for(index_by_id[sid], rows[sid], job["dataset_sha256"]):
                expected_receipts.add(lme.paper_exclusion_path(output, sid).name)
        dispositions = output / "dispositions"
        if dispositions.exists() and {path.name for path in dispositions.iterdir()} - expected_receipts:
            raise PhaseError("unexpected_paper_exclusion_receipt")
    for sid in job["expected_ids"]:
        folder = lme.question_directory(output, sid)
        if job["kind"] == "lme" and lme.paper_exclusion_for(index_by_id[sid], rows[sid], job["dataset_sha256"]):
            receipt_path = lme.paper_exclusion_path(output, sid)
            if folder.exists():
                raise PhaseError("paper_excluded_history_has_execution_artifacts")
            if not receipt_path.exists():
                result["missing_ids"].append(sid)
                continue
            lme.validate_paper_exclusion(read_json(receipt_path), index_by_id[sid], sid,
                                        expected_hash, job["dataset_sha256"])
            result["paper_excluded"] += 1
            result["paper_excluded_ids"].append(sid)
            result["pre_accounted"] += 1
            result["post_accounted"] += 1
            result["histories_accounted"] += 1
            continue
        phases = lme.PHASES if job["kind"] == "lme" else locomo.PHASES
        markers = {name: stage_record(folder, name, expected_hash) for name in phases}
        complete = all(markers.values())
        if markers["construct"]:
            result["constructed_histories"] += 1
            seconds = markers["construct"]["result"]["construction_seconds_excluding_model_init"]
            if not isinstance(seconds, (float, int)) or not math.isfinite(seconds) or seconds < 0:
                raise PhaseError("invalid_construction_runtime")
            result["construction_seconds"] += seconds
            result["construction_stage_wall_seconds"] += markers["construct"].get("wall_seconds", 0)
        if markers["offline-update"]:
            seconds = markers["offline-update"]["result"]["offline_update_seconds_excluding_model_init"]
            if not isinstance(seconds, (float, int)) or not math.isfinite(seconds) or seconds < 0:
                raise PhaseError("invalid_update_runtime")
            result["update_seconds"] += seconds
            result["update_stage_wall_seconds"] += markers["offline-update"].get("wall_seconds", 0)
        if job["kind"] == "lme":
            for variant in ("pre", "post"):
                prerequisites = ("construct", "pre-qa", "pre-judge") if variant == "pre" else ("construct", "clone-post", "offline-update", "post-qa", "post-judge")
                if all(markers[name] for name in prerequisites):
                    judged = markers[variant + "-judge"]["result"]
                    if type(judged.get("correct")) is not bool or judged.get("question_id") != sid:
                        raise PhaseError("LME_judge_identity_or_label_mismatch")
                    result[variant + "_judged"] += 1
                    result[variant + "_correct"] += int(judged["correct"])
                    result[variant + "_accounted"] += 1
        else:
            for index, qa in locomo.selected_qa(rows[sid]):
                qfolder = locomo.qa_directory(folder, index)
                children = {name: stage_record(qfolder, name, expected_hash) for name in locomo.PHASES[4:]}
                if not all(children.values()):
                    complete = False
                    continue
                identity_path = qfolder / "identity.json"
                if not identity_path.exists() or read_json(identity_path) != {"config_hash": expected_hash, "qa_index": index, "qa_sha256": canonical_hash(qa)}:
                    raise PhaseError("LoCoMo_QA_identity_mismatch")
                if all(markers[name] for name in locomo.PHASES[:4]):
                    judged = children["post-judge"]["result"]
                    if type(judged.get("correct")) is not bool or judged.get("category") != qa["category"]:
                        raise PhaseError("LoCoMo_judge_category_or_label_mismatch")
                    result["post_judged"] += 1
                    result["post_correct"] += int(judged["correct"])
                    result["post_accounted"] += 1
        result["histories_complete"] += int(complete)
        result["histories_accounted"] += int(complete)
        if not complete:
            result["missing_ids"].append(sid)
    result["usage"] = ledger_summary(output / "api_usage.json")
    result["complete"] = bool(protocol_path.exists() and (output / "api_usage.json").exists() and not result["missing_ids"]
                              and result["post_accounted"] == target
                              and not result["usage"]["unknown_requests"] and not result["usage"]["in_flight_requests"])
    if require_complete and (not result["complete"] or not (output / "api_usage.json").exists()):
        raise PhaseError("job_exited_without_complete_fixed_coverage_or_settled_usage")
    return result


def aggregate_plan(plan, inputs):
    """Nine rows, fixed identity coverage. Never average shard accuracies."""
    rows, jobs = [], {}
    for job in plan["jobs"]:
        jobs[job["id"]] = collect_job(job, inputs)
    for config in plan["configs"]:
        group = [job for job in plan["jobs"] if job["config_id"] == config["id"]]
        collected = [jobs[job["id"]] for job in group]
        expected = [sid for job in group for sid in job["expected_ids"]]
        if len(expected) != len(set(expected)) or len(expected) != config["expected_histories"]:
            raise PhaseError("configuration_ID_partition_incomplete_or_duplicated")
        if any(job["adapter_config_hash"] != config["adapter_config_hash"] for job in group):
            raise PhaseError("shards_do_not_share_same_configuration_hash")
        if any(job["dataset_sha256"] != config["dataset_sha256"] for job in group):
            raise PhaseError("shards_do_not_share_same_frozen_dataset")
        complete = all(item["complete"] for item in collected)
        exclusions_planned = (sum(lme.paper_exclusion_for(entry["dataset_index"],
                                  {"question_id": entry["question_id"]}, config["dataset_sha256"])
                                  for job in group for entry in job["selection"])
                              if config["kind"] == "lme" else 0)
        constructed_normalizer = config["expected_histories"] - exclusions_planned
        usage = {}
        for item in collected:
            for stage, values in item["usage"]["by_stage"].items():
                bucket = usage.setdefault(stage, {"input_tokens": 0, "output_tokens": 0, "calls": 0, "actual_usd": 0})
                for key, value in values.items():
                    bucket[key] += value
        construction_seconds = sum(item["construction_seconds"] for item in collected)
        update_seconds = sum(item["update_seconds"] for item in collected)
        variants = ("online", "offline-incremental") if config["kind"] == "lme" else ("online+offline",)
        for variant in variants:
            judge_variant = "pre" if variant == "online" else "post"
            correct = sum(item[judge_variant + "_correct"] for item in collected)
            judged = sum(item[judge_variant + "_judged"] for item in collected)
            excluded = sum(item.get("paper_excluded", 0) for item in collected)
            accounted = sum(item.get(judge_variant + "_accounted",
                                     item[judge_variant + "_judged"] + item.get("paper_excluded", 0))
                            for item in collected)
            stages = ("construct",) if variant == "online" else (("offline-update",) if variant == "offline-incremental" else ("construct", "offline-update"))
            metrics = {key: sum(usage.get(stage, {}).get(key, 0) for stage in stages)
                       for key in ("input_tokens", "output_tokens", "calls", "actual_usd")}
            runtime = construction_seconds if variant == "online" else (update_seconds if variant == "offline-incremental" else construction_seconds + update_seconds)
            metrics.update(total_tokens=metrics["input_tokens"] + metrics["output_tokens"], runtime_seconds=runtime)
            rows.append({"benchmark": "LongMemEval-S" if config["kind"] == "lme" else "LoCoMo",
                "config_id": config["id"], "r": config["r"], "th": config["th"], "variant": variant,
                "adapter_config_hash": config["adapter_config_hash"], "target_denominator": config["expected_qa"],
                "judged": judged, "actual_judged": judged, "paper_excluded": excluded,
                "accounted": accounted, "scored": accounted, "correct": correct,
                "accuracy": correct / config["expected_qa"] if complete and accounted == config["expected_qa"] else None,
                "complete_fixed_coverage": complete, "memory_metrics_total": metrics,
                "memory_metrics_per_history": {key: value / config["expected_histories"] for key, value in metrics.items()},
                "memory_metrics_per_scheduled_history": {key: value / config["expected_histories"] for key, value in metrics.items()},
                "memory_metrics_per_constructed_history": {key: value / constructed_normalizer for key, value in metrics.items()} if constructed_normalizer else None,
                "normalizers": {"scheduled": config["expected_histories"], "constructed": constructed_normalizer},
                "completed_constructed_histories": sum(item.get("constructed_histories", 0) for item in collected),
                "paper_exclusion_measurement_policy": "Not run: measured runtimes null; zero workload contribution, not an observed zero runtime" if exclusions_planned else None,
                "stage_wall_seconds_including_model_init": {
                    "construct": sum(item["construction_stage_wall_seconds"] for item in collected),
                    "offline-update": sum(item["update_stage_wall_seconds"] for item in collected)},
                "actual_API_usd_including_QA_and_judge": sum(item["usage"]["actual_usd"] for item in collected),
                "actual_API_usage_by_stage": usage,
                "combined_online_offline_memory_tokens": sum(usage.get(name, {}).get("input_tokens", 0) + usage.get(name, {}).get("output_tokens", 0) for name in ("construct", "offline-update")),
                "paper_reproduction_complete": False, "protocol_review_required": True})
    return {"plan_hash": plan["plan_hash"], "rows": rows, "jobs": jobs,
            "complete_all_9_rows": all(row["complete_fixed_coverage"] for row in rows),
            "actual_API_usd_including_QA_and_judge": sum(job["usage"]["actual_usd"] for job in jobs.values()),
            "gpu_cost_included": False}


@contextmanager
def controller_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "controller.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PhaseError("another_controller_is_active") from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def stop_processes(active):
    for process, _handle in active.values():
        # A leader may have exited while descendants still own its process group.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    end = time.monotonic() + 10
    while any(process.poll() is None for process, _ in active.values()) and time.monotonic() < end:
        time.sleep(.1)
    for process, handle in active.values():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        handle.close()


class Controller:
    def __init__(self, args, plan, inputs, gate):
        self.args, self.plan, self.inputs, self.gate = args, plan, inputs, gate
        self.root = args.phase_root
        self.active = {}
        self.jobs = {job["id"]: job for job in plan["jobs"]}
        self.status_path = self.root / "status.json"
        frozen_path = self.root / "plan.json"
        if frozen_path.exists() and read_json(frozen_path) != plan:
            raise PhaseError("frozen_controller_plan_changed")
        if not frozen_path.exists():
            if any(Path(job["output"]).exists() for job in plan["jobs"]):
                raise PhaseError("existing_job_output_without_controller_provenance")
            write_json(frozen_path, plan)
        if self.status_path.exists():
            self.state = read_json(self.status_path)
            if self.state.get("plan_hash") != plan["plan_hash"]:
                raise PhaseError("controller_status_protocol_mismatch")
            if self.state.get("status") in TERMINAL_FAILURES:
                raise PhaseError("previous_controller_failure_requires_review")
            if any(job.get("status") in TERMINAL_FAILURES | {"running", "launching"} for job in self.state["jobs"].values()):
                for job in self.state["jobs"].values():
                    if job.get("status") in {"running", "launching"}:
                        job.update(status="unknown", error_type="PreviousControllerInterrupted")
                self.state.update(status="infra_failure", error_type="PreviousJobRequiresReview", updated_at=utc())
                write_json(self.status_path, self.state)
                raise PhaseError("failed_or_uncertain_job_requires_review_no_automatic_replay")
            if any(record.get("status") != "complete" for record in self.state.get("archives", {}).values()):
                raise PhaseError("unfinished_archive_requires_review_no_automatic_replay")
        else:
            started = time.time()
            deadline = min(started + args.wall_hours * 3600, parse_utc(plan["compute_deadline_utc"]))
            self.state = {"version": 1, "plan_hash": plan["plan_hash"], "first_started_at": utc(started),
                          "deadline_unix": deadline, "compute_stop_at": utc(deadline),
                          "submission_deadline_utc": plan["submission_deadline_utc"], "pod_shutdown": "manual",
                          "jobs": {job["id"]: {"status": "pending"} for job in plan["jobs"]}, "archives": {}}
        self.monotonic_deadline = time.monotonic() + max(0, self.state["deadline_unix"] - time.time())

    def remaining(self):
        return min(self.state["deadline_unix"] - time.time(), self.monotonic_deadline - time.monotonic())

    def save(self, status=None):
        if status is not None:
            self.state["status"] = status
        self.state.update(updated_at=utc(), controller_pid=os.getpid(), active_jobs=list(self.active),
                          remaining_seconds=max(0, self.remaining()), selected_phase=self.args.phase)
        ledger = Path(self.plan["global_ledger"])
        self.state["global_API_usage"] = self.gate.read_summary(ledger) if ledger.exists() else {"budget_usd": GLOBAL_CAP_USD, "spent_usd": 0}
        write_json(self.status_path, self.state)
        self.last_saved_monotonic = time.monotonic()

    def spawn(self, job):
        for name, expected in self.plan["source_sha256"].items():
            if expected is None or sha256_file(self.args.root / "reproduction" / name) != expected:
                raise PhaseError("frozen_controller_or_adapter_source_changed")
        jid = job["id"]
        self.state["jobs"][jid] = {"status": "launching", "started_at": utc()}
        self.save("running")
        log = self.root / "logs" / (jid + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("ab", buffering=0)
        environment = {**os.environ, **self.plan["worker_environment"]}
        try:
            process = subprocess.Popen(job["command"], cwd=self.args.root, env=environment,
                                       stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        except BaseException:
            handle.close()
            self.state["jobs"][jid].update(status="infra_failure", error_type="WorkerLaunchFailure")
            raise
        self.active[jid] = (process, handle)
        self.state["jobs"][jid].update(status="running", pid=process.pid, process_group=process.pid, log=str(log))
        self.save()

    def fail(self, status, error_type):
        stop_processes(self.active)
        for jid in self.active:
            if jid.startswith("archive-"):
                self.state["archives"][jid[len("archive-"):]].update(status="timed_out" if status == "timed_out" else "infra_failure",
                                                                   error_type=error_type, ended_at=utc())
                continue
            if self.state["jobs"][jid]["status"] == "running":
                self.state["jobs"][jid].update(status="timed_out" if status == "timed_out" else "cancelled",
                                               error_type=error_type, ended_at=utc())
        self.active.clear()
        self.state["error_type"] = error_type
        self.save(status)
        try:
            write_json(self.root / "results.json", aggregate_plan(self.plan, self.inputs))
        except Exception:
            self.state["aggregation_error_type"] = "CoverageOrProtocolError"
            self.save()

    def archive_configuration(self, group):
        if not group or self.jobs[group[0]]["kind"] != "lme":
            return
        cid = self.jobs[group[0]]["config_id"]
        for jid in group:
            if self.state["archives"].get(jid, {}).get("status") == "complete":
                continue
            if self.remaining() <= 0:
                raise TimeoutError()
            self.state["archives"][jid] = {"status": "running", "started_at": utc()}
            command = [self.plan["python"], "-u", str(self.args.root / "reproduction/archive_completed_run.py"),
                       "--run-root", self.jobs[jid]["output"], "--execute", "--prune-stores"]
            record = {"id": "archive-" + jid, "command": command}
            self.save("archiving")
            log = self.root / "logs" / (record["id"] + ".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("ab", buffering=0) as handle:
                process = subprocess.Popen(command, cwd=self.args.root, stdin=subprocess.DEVNULL,
                    stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                    env={**os.environ, **self.plan["worker_environment"]})
                self.active[record["id"]] = (process, handle)
                while process.poll() is None:
                    if self.remaining() <= 0:
                        raise TimeoutError()
                    time.sleep(.25)
                if process.returncode != 0:
                    self.state["archives"][jid].update(status="infra_failure", returncode=process.returncode)
                    raise PhaseError("archive_verification_or_prune_failed")
                del self.active[record["id"]]
            self.state["archives"][jid].update(status="complete", completed_at=utc(), config_id=cid,
                                              command=command)
            self.save()

    def run(self):
        self.save("running")
        try:
            # Initialize before worker spawning, avoiding readers observing an
            # empty SQLite file during concurrent first-time schema creation.
            shared_gate = self.gate.GlobalBudgetGate(Path(self.plan["global_ledger"]), GLOBAL_CAP_USD)
            shared_gate.assert_healthy()
            for group in self.plan["groups"]:
                chosen = [jid for jid in group if self.args.phase == "all"
                          or (self.args.phase == "longmemeval") == (self.jobs[jid]["kind"] == "lme")]
                if not chosen:
                    continue
                pending = []
                for jid in chosen:
                    if self.state["jobs"][jid]["status"] == "complete":
                        collect_job(self.jobs[jid], self.inputs, require_complete=True)
                    else:
                        pending.append(jid)
                while pending or self.active:
                    if self.remaining() <= 0:
                        raise TimeoutError()
                    shared_gate.assert_healthy()
                    # Check every exit before admitting more work.
                    finished = [(jid, process.poll()) for jid, (process, _) in self.active.items() if process.poll() is not None]
                    for jid, code in finished:
                        process, handle = self.active[jid]
                        self.state["jobs"][jid].update(returncode=code, ended_at=utc())
                        if code != 0:
                            self.state["jobs"][jid].update(status="infra_failure", error_type="WorkerNonzeroExit")
                            raise PhaseError("worker_nonzero_exit")
                        try:
                            verified = collect_job(self.jobs[jid], self.inputs, require_complete=True)
                        except BaseException:
                            self.state["jobs"][jid].update(status="infra_failure", error_type="CoverageOrProtocolError")
                            raise
                        self.active.pop(jid)
                        handle.close()
                        self.state["jobs"][jid].update(status="complete", verification=verified)
                        self.save()
                    while pending and len(self.active) < self.args.workers:
                        self.spawn(self.jobs[pending.pop(0)])
                    if time.monotonic() - self.last_saved_monotonic >= 5:
                        self.save()
                    if self.active:
                        time.sleep(.5)
                self.archive_configuration(chosen)
                write_json(self.root / "results.json", aggregate_plan(self.plan, self.inputs))
            self.save("complete" if all(job["status"] == "complete" for job in self.state["jobs"].values()) else "phase_complete")
            results = aggregate_plan(self.plan, self.inputs)
            global_usage = self.gate.read_summary(Path(self.plan["global_ledger"]))
            if (self.state["status"] == "complete"
                    and abs(results["actual_API_usd_including_QA_and_judge"] - global_usage["spent_usd"]) > 1e-8):
                raise PhaseError("global_and_job_billing_totals_disagree")
            write_json(self.root / "results.json", results)
            return 0
        except TimeoutError:
            self.fail("timed_out", "ComputeDeadlineReached")
            return 2
        except BaseException as error:
            self.fail("interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "infra_failure", type(error).__name__)
            return 2


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument("--phase-root", type=Path, required=True, help="Fresh output directory, separate from every pilot")
    cli.add_argument("--assets", type=Path)
    cli.add_argument("--locomo-assets", type=Path)
    cli.add_argument("--python", type=Path)
    cli.add_argument("--phase", choices=("all", "longmemeval", "locomo"), default="all")
    cli.add_argument("--workers", type=int, help="Explicit independent worker count, maximum 4")
    cli.add_argument("--wall-hours", type=float, default=60, help="Main-compute cap, at most 60h across phases")
    cli.add_argument("--deadline-utc", help="Submission deadline; reserve its final 12h")
    cli.add_argument("--compute-deadline-utc", help="Absolute compute stop, combined with wall cap using min")
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--key-stdin", action="store_true", help="Receive key once on protected stdin, execution only")
    cli.add_argument("--aggregate-only", action="store_true", help="Read-only verified aggregation to stdout")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    if not math.isfinite(args.wall_hours) or not 0 < args.wall_hours <= 60:
        raise ValueError("Require 0 < --wall-hours <= 60")
    if args.workers is not None and not 1 <= args.workers <= 4:
        raise ValueError("Require 1 <= --workers <= 4")
    if args.execute and args.workers is None:
        raise ValueError("--execute requires an explicit --workers")
    if args.key_stdin and (not args.execute or args.aggregate_only):
        raise ValueError("--key-stdin requires execution")
    if args.aggregate_only and args.execute:
        raise ValueError("--aggregate-only is read-only")
    args.root, args.phase_root = args.root.resolve(), args.phase_root.resolve()
    plan, inputs = build_plan(args)
    if args.aggregate_only:
        print(json.dumps(aggregate_plan(plan, inputs), sort_keys=True))
        return 0
    if not args.execute:
        print(json.dumps({"status": "read_only_plan", "API_requests": 0, "subprocesses": 0, "plan": plan}, sort_keys=True, indent=2))
        return 0
    gate = require_global_gate()
    if not Path(plan["python"]).is_file():
        raise PhaseError("configured_python_missing")
    if args.key_stdin:
        if sys.stdin.isatty():
            raise PhaseError("key_stdin_requires_a_protected_input_stream")
        key = sys.stdin.readline().strip()
        if not key.startswith("sk-") or len(key) < 20:
            raise PhaseError("invalid_credential_input")
        os.environ["OPENAI_API_KEY"] = key
    if not os.environ.get("OPENAI_API_KEY"):
        raise PhaseError("API_key_required_in_environment_or_stdin")
    if any(os.environ.get(name) for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL", "OPENROUTER_API_KEY")):
        raise PhaseError("clear_provider_routing_overrides")
    with controller_lock(args.phase_root):
        # SIGTERM (including a parent shutdown) must stop child process groups.
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            return Controller(args, plan, inputs, gate).run()
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "refused", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(2)
