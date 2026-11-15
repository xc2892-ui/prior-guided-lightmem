#!/usr/bin/env python3
"""One fresh process per unfinished history; frozen original algorithm/transport."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time

if __package__:
    from . import naiverag_recovery_core as core
else:
    import naiverag_recovery_core as core


def utc():
    return datetime.now(timezone.utc).isoformat()


def execute(args, plan, data, inventory, base):
    p = plan["protocol"]; entry = inventory["entries"][args.index]
    if entry["mode"] == "complete_import":
        raise core.RecoveryError("Completed imported histories must never execute")
    root = args.phase_root; job_root = root / "jobs" / args.job_id
    folder = core.history_directory(root, entry["question_id"])
    if folder.exists() or job_root.exists():
        raise core.RecoveryError("Existing recovery work requires review; no automatic replay")
    job_root.mkdir(parents=True); folder.mkdir(parents=True)
    phase = "initialization"
    def status(state, error=None):
        value = {"schema_version": 2, "status": state, "config_hash": args.config_hash,
            "original_config_reference": core.OLD_CONFIG, "job_id": args.job_id,
            "question_id": entry["question_id"], "dataset_index": args.index,
            "pid": os.getpid(), "updated_at": utc(), "phase": phase}
        if error is not None:
            value["safe_exception"] = core.safe_exception(error, phase)
        core.write(job_root / "status.json", value)
    with (job_root / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status("running")
        try:
            args.deadline_timestamp = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00")).timestamp()
            if time.time() >= args.deadline_timestamp - 330:
                raise TimeoutError("Compute cutoff")
            key = os.environ.get("OPENAI_API_KEY", "")
            if not key.startswith("sk-") or len(key) < 20:
                raise core.RecoveryError("Protected project API credential required")
            ledger = root / "global_api_budget.sqlite"
            if (Path(os.environ.get("HW3_GLOBAL_API_LEDGER", "missing")).resolve() != ledger.resolve()
                    or Decimal(os.environ.get("HW3_GLOBAL_API_CAP_USD", "0")) != Decimal(core.CAP_NUSD) / 10**9):
                raise core.RecoveryError("Approved narrowed recovery gate environment required")
            for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_LOG"):
                os.environ.pop(name, None)
            os.environ.update(MEM0_DIR=str(job_root / "mem0-state"), MEM0_TELEMETRY="false",
                HF_HOME=str(args.root / "cache/hf"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                TIKTOKEN_CACHE_DIR=str(args.root / "cache/tiktoken"))
            from openai import OpenAI
            base.gate.GlobalBudgetGate(ledger, float(Decimal(core.CAP_NUSD) / 10**9)).assert_healthy()
            def stop(*_):
                raise TimeoutError("Controller stop or compute deadline")
            signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGALRM, stop)
            signal.setitimer(signal.ITIMER_REAL, max(.01, args.deadline_timestamp - time.time()))
            identity = {"question_id": entry["question_id"], "dataset_index": args.index}
            args.device = "cuda"; args.top_k = 10; args.model = core.MODEL
            runtime = None
            if not entry["qa_adoption"]:
                with base.worker.quiet_dependencies(), base.official.no_network():
                    runtime = base.official.load_runtime(args.official_root)
                    if runtime.dependency != p["dependency_provenance"]:
                        raise core.RecoveryError("Imported dependency provenance changed")
                    converted = runtime.Dataset.read_raw_data(str(args.data))
                trajectory, pairs = converted[args.index]
            else:
                trajectory = None
            judge = base.benchmark.load_official(args.benchmark_root)
            core.write(job_root / "runtime.json", {"config_hash": args.config_hash,
                "original_config_reference": core.OLD_CONFIG, "process_isolation": "one_history_per_fresh_process",
                "root_cause": "Transient failure not reproduced in isolated snapshot process; not established.",
                "dependency": runtime.dependency if runtime else base.official.dependency_proof(),
                "base_source_sha256": p["base_source_sha256"], "source_sha256": p["source_sha256"],
                "embedding_API_requests": 0, "retrieval_store_policy": "Verified closed snapshot copied to a new private retrieval-store before each newly executed query; no load_memory."})
            audit = base.worker.Audit(job_root, base.metering)
            with OpenAI(api_key=key, timeout=300, max_retries=0) as client, audit.installed(), \
                    base.metering.metered_openai(job_root / "api_usage.json", float(Decimal(core.CAP_NUSD) / 10**9)) as meter:
                phase = "construct"
                if entry["mode"] == "fresh":
                    construction = base.worker.stage_record(args, identity, "construct", lambda:
                        base.worker.construct_history(args, identity, trajectory, runtime, job_root))
                else:
                    original = core.verify_construct(entry["stage_refs"]["construct"], data[args.index], base)
                    construction = original["result"]
                meter.assert_healthy(); phase = "closed-snapshot-clone"
                source = construction["store_snapshot"]
                base.worker.validate_snapshot(source)
                begin = time.monotonic(); clone = folder / "retrieval-store"
                shutil.copytree(source["path"], clone)
                base.worker.validate_snapshot(source)
                clone_manifest = base.worker.file_manifest(clone)
                source_files = {r["path"]: (r["bytes"], r["sha256"]) for r in source["files"]}
                clone_files = {r["path"]: (r["bytes"], r["sha256"]) for r in clone_manifest["files"]}
                if source_files != clone_files:
                    raise core.RecoveryError("Closed snapshot clone differs from source")
                reference = entry["stage_refs"].get("construct") or core.ref(folder / "construct.json",
                    root, args.job_id, args.config_hash, "new_native")
                construction = {**construction, "store_path": str(clone)}
                core.write(folder / "clone.json", {"schema_version": 2, "status": "complete",
                    **identity, "config_hash": args.config_hash, "original_config_reference": core.OLD_CONFIG,
                    "source_construct_ref": reference, "source_snapshot": source,
                    "clone_snapshot_before_retrieval": clone_manifest, "clone_path": str(clone),
                    "wall_seconds": time.monotonic() - begin,
                    "query_executed": not bool(entry["qa_adoption"]),
                    "policy": "Explicit new save_dir/original collection+UID/on_disk=True; original load_memory is never called."})
                meter.assert_healthy(); phase = "retrieve"
                if entry["qa_adoption"]:
                    retrieval = core.resolve(entry["stage_refs"]["retrieve"])["result"]
                    adopted = core.read(root / "adoptions" / (entry["question_id"] + ".json"))
                    if adopted != {**entry["qa_adoption"], "recovery_cohort_config_hash": args.config_hash}:
                        raise core.RecoveryError("Reviewed adoption sidecar changed")
                    qa = adopted["proof"]
                else:
                    retrieval = base.worker.stage_record(args, identity, "retrieve", lambda:
                        base.worker.retrieve_history(args, identity, data[args.index]["question"], runtime, construction))
                    meter.assert_healthy(); phase = "qa"
                    qa = base.worker.stage_record(args, identity, "qa", lambda: base.worker.request_stage(args,
                        identity, "qa", retrieval["messages"], client, meter, base.metering, audit, judge))
                phase = "judge"
                messages = [{"role": "user", "content": base.benchmark.build_judge_prompt(data[args.index], qa["text"], official=judge)}]
                base.worker.stage_record(args, identity, "judge", lambda: base.worker.request_stage(args,
                    identity, "judge", messages, client, meter, base.metering, audit, judge))
                meter.assert_healthy(); base.worker.validate_snapshot(construction["store_snapshot"])
                summary = meter.summary(); expected = 1 if entry["qa_adoption"] else 2
                if summary["successful_requests"] != expected or summary["unknown_requests"] or summary["in_flight_requests"]:
                    raise core.RecoveryError("Recovery request count/settlement mismatch")
                phase = "complete"
                core.write(job_root / "result.json", {"schema_version": 2, "status": "complete",
                    "config_hash": args.config_hash, "question_id": entry["question_id"], "API": summary,
                    "known_HTTP_QA_adopted": bool(entry["qa_adoption"]), "new_requests": expected})
                status("complete")
        except BaseException as error:
            status("infra_failure", error)
            core.write(folder / "safe-exception.json", core.safe_exception(error, phase))
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "phase-root", "data", "official-root", "benchmark-root", "embedding-model", "plan", "selection-file"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--job-id", required=True); p.add_argument("--index", type=int, choices=range(500), required=True)
    p.add_argument("--config-hash", required=True); p.add_argument("--deadline-utc", required=True)
    p.add_argument("--execute", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    for name in ("root", "phase_root", "data", "official_root", "benchmark_root", "embedding_model", "plan", "selection_file"):
        setattr(args, name, getattr(args, name).resolve())
    plan = core.read(args.plan)
    if args.config_hash != plan["config_hash"] or not re.fullmatch(r"q\d{5}", args.job_id):
        raise core.RecoveryError("Worker cohort/job identity mismatch")
    if core.sha(args.data) != core.DATA_SHA:
        raise core.RecoveryError("Frozen full500 data checksum mismatch")
    data = core.read(args.data); inventory = core.verify_plan(plan, data)
    job = plan["jobs"][args.job_id]
    if (job["index"] != args.index or job["question_id"] != data[args.index]["question_id"]
            or core.read(args.selection_file) != {"schema_version": 2, "config_hash": args.config_hash, **job}):
        raise core.RecoveryError("Fixed one-history worker selection mismatch")
    p = plan["protocol"]
    for key in ("root", "phase_root", "official_root", "benchmark_root", "embedding_model"):
        if Path(p["paths"][key]).resolve() != getattr(args, key).resolve():
            raise core.RecoveryError("Worker path differs from frozen plan")
    if args.deadline_utc != p["deadline_utc"]:
        raise core.RecoveryError("Worker deadline differs from frozen plan")
    if not args.execute:
        print(json.dumps({"status": "inspection_only", "question_id": job["question_id"], "API_requests": 0})); return 0
    base = core.load_base(p["paths"]["old_base_root"], p["base_source_sha256"])
    execute(args, plan, data, inventory, base)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "infra_failure", "safe_exception": core.safe_exception(error, "worker_main")}), file=sys.stderr)
        raise SystemExit(1)
