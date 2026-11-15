#!/usr/bin/env python3
"""Versioned FullText recovery; default read-only inspection, no automatic replay."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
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

if __package__:
    from . import fulltext_locomo_recovery as core
else:
    import fulltext_locomo_recovery as core

DEADLINE = "2026-11-13T22:46:11Z"


def utc():
    return datetime.now(timezone.utc).isoformat()


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise core.RecoveryError("UTC-aware deadline required")
    return parsed.timestamp()


def json_file_sha(value):
    return hashlib.sha256((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()).hexdigest()


def build_plan(args):
    root = args.root.absolute(); phase = args.phase_root.absolute(); old = args.old_phase_root.absolute()
    if phase == old or phase.is_relative_to(old) or not phase.is_relative_to(root / "artifacts"):
        raise core.RecoveryError("Separate new recovery phase required")
    old_plan = core.read(old / "plan.json"); original = old_plan["protocol"]
    if old_plan["config_hash"] != core.OLD_CONFIG or core.sha(old / "plan.json") != core.OLD_PLAN_SHA:
        raise core.RecoveryError("Exact stopped FullText generation required")
    base = core.load_base(root, original["source_sha256"])
    os.environ.update(TIKTOKEN_CACHE_DIR=str(root / "cache/tiktoken"), USE_GPT4O_CAPTION="0")
    data_path = Path(original["dataset"]["path"])
    if core.sha(data_path) != core.DATA_SHA:
        raise core.RecoveryError("Exact full LoCoMo data required")
    data = base.official.load_data(data_path)
    inventory = core.build_inventory(old_plan, data, base)
    auth = core.authorization(args.unknown_authorization, args.unknown_authorization_sha256, inventory)
    deadline = min(timestamp(args.deadline_utc), timestamp(DEADLINE))
    paths = {**original["paths"], "root": str(root), "phase_root": str(phase), "old_phase_root": str(old),
        "old_plan": str(old / "plan.json"), "inventory_file": str(phase / "inventory.json"),
        "python": str(args.python.absolute()) if args.python else str(Path(sys.executable).absolute())}
    protocol = {"schema_version": 1, "method": "FullText", "benchmark": "LoCoMo", "paths": paths,
        "original_reference_config_hash": core.OLD_CONFIG, "old_plan_sha256": core.OLD_PLAN_SHA,
        "dataset": original["dataset"], "scientific_settings": original["scientific_settings"],
        "official_source_proof": original["official_source_proof"], "dependency_provenance": original["dependency_provenance"],
        "dependency_provenance_file_sha256": original["dependency_provenance_file_sha256"],
        "embedding_assets": original["embedding_assets"],
        "base_source_sha256": original["source_sha256"],
        "source_sha256": {n: core.sha(root / "reproduction" / n) for n in core.NEW_FILES},
        "inventory_sha256": json_file_sha(inventory), "authorization": auth,
        "selected_target": 1540 if auth else 1539, "new_QA_target": 1298 if auth else 1297,
        "budget": {"old_actual_nusd": core.OLD_ACTUAL, "old_unknown_committed_nusd": core.OLD_UNKNOWN,
            "old_committed_nusd": core.OLD_COMMIT, "new_cap_nusd": core.CAP,
            "new_cap_usd": str(Decimal(core.CAP) / 10**9), "original_cap_nusd": 15000000000,
            "ledger": str(phase / "global_api_budget.sqlite")},
        "deadline_utc": datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
        "pacer_transfer": {"source": str(old / "qa_pacer.sqlite"), "sha256": inventory["old_pacer_SHA256"],
            "row": inventory["old_pacer"], "interval_seconds": 10, "old_source_writes": 0},
        "execution_adaptations": ["New explicit recovery cohort; original4694 phase is not relabeled complete.",
            "Only242 completed old pairs become source-only imports; no old HTTP call is repeated by default.",
            "One serial process per remaining history, maximum3processes, fresh pure context packet; no mutable store or whole original execute() reuse.",
            "Original public construct/retrieve/request/Audit/run_stage are reused; subset selection and narrowed budget are explicit new harness code.",
            "The old unknown charge/stop/markers are immutable. Exactconv-42:43 remains unadmitted unless a separate explicit user authorization record and new plan review permit one new QA+judge.",
            "Original pacing row is copied explicitly, including245 prior admissions and last next_start; aborted pre-send admissions are not counted as actual QA.",
            "New safe failure diagnostics contain exception module/type/frame/status/request-id whitelists, never messages/headers/locals/keys."]}
    jobs = {}
    for index, item in enumerate(data):
        selected = [e["qa_index"] for e in inventory["entries"] if e["index"] == index and
            (e["mode"] == "new_never_prepared" or (e["mode"] == "unknown_blocked" and auth))]
        if selected:
            jid = f"h{index:02d}"; jobs[jid] = {"job_id": jid, "index": index, "sample_id": item["sample_id"],
                "qa_indices": selected, "selection_file": str(phase / "selections" / (jid + ".json"))}
    if sum(len(j["qa_indices"]) for j in jobs.values()) != protocol["new_QA_target"] or "h00" in jobs:
        raise core.RecoveryError("Exact remaining selection required; completed pilot must never replay")
    plan = {"schema_version": 1, "config_hash": core.canonical(protocol), "protocol": protocol, "jobs": jobs}
    plan["plan_hash"] = core.canonical(plan)
    return plan, inventory, data


def freeze(plan, inventory):
    p = plan["protocol"]; phase = Path(p["paths"]["phase_root"])
    if phase.exists() and any(phase.iterdir()):
        raise core.RecoveryError("Fresh recovery directory required; no automatic replay")
    for name, digest in {**p["base_source_sha256"], **p["source_sha256"]}.items():
        target = phase / "implementation" / name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(p["paths"]["root"]) / "reproduction" / name, target)
        if core.sha(target) != digest:
            raise core.RecoveryError("Source changed during freeze")
    core.write(p["paths"]["inventory_file"], inventory)
    for entry in inventory["entries"]:
        if entry["mode"] == "old_complete_import":
            core.write(phase / "imports" / (hashlib.sha256(entry["question_id"].encode()).hexdigest() + ".json"),
                {"schema_version": 1, "recovery_config_hash": plan["config_hash"], "original_reference_config_hash": core.OLD_CONFIG, "entry": entry})
    core.write(phase / "preserved-unknown.json", inventory["unknown"])
    core.write(phase / "pacer-transfer.json", p["pacer_transfer"])
    for jid, job in plan["jobs"].items():
        core.write(job["selection_file"], {"schema_version": 1, "config_hash": plan["config_hash"], **job})
    core.write(phase / "plan.json", plan)
    core.check_sources(plan)


def worker(args, plan):
    p = plan["protocol"]; inventory = core.check_sources(plan)
    job = plan["jobs"][args.job_id]; root = Path(p["paths"]["root"]); phase = Path(p["paths"]["phase_root"])
    if core.read(job["selection_file"]) != {"schema_version": 1, "config_hash": plan["config_hash"], **job}:
        raise core.RecoveryError("Frozen subset selection changed")
    job_root = phase / "jobs" / args.job_id; folder = core.history(phase, job["sample_id"])
    if job_root.exists() or folder.exists():
        raise core.RecoveryError("Existing recovery work cannot be blindly replayed")
    args.method = "FullText"; args.root = root; args.phase_root = phase; args.config_hash = plan["config_hash"]
    args.index = job["index"]; args.deadline_timestamp = timestamp(p["deadline_utc"])
    for name in ("official_root", "snap_root", "embedding_model"):
        setattr(args, name, Path(p["paths"][name]))
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key.startswith("sk-") or len(key) < 20:
        raise core.RecoveryError("Protected project API credential required")
    if (os.environ.get("HW3_GLOBAL_API_LEDGER") != p["budget"]["ledger"]
            or Decimal(os.environ.get("HW3_GLOBAL_API_CAP_USD", "0")) != Decimal(core.CAP) / 10**9):
        raise core.RecoveryError("Only reviewed cumulative narrowed budget gate is allowed")
    job_root.mkdir(parents=True); folder.mkdir(parents=True); done = []; phase_name = "initialization"; qid = None
    def status(state, error=None):
        value = {"status": state, "config_hash": plan["config_hash"], "job_id": args.job_id,
            "sample_id": job["sample_id"], "index": job["index"], "pid": os.getpid(),
            "completed_qa_indices": done, "updated_at": utc()}
        if error:
            value["safe_error"] = core.safe_exception(error, phase_name, qid)
        core.write(job_root / "status.json", value)
    try:
        if time.time() >= args.deadline_timestamp - 330:
            raise TimeoutError("Compute cutoff")
        for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_LOG"):
            os.environ.pop(name, None)
        os.environ.update(TIKTOKEN_CACHE_DIR=str(root / "cache/tiktoken"), USE_GPT4O_CAPTION="0",
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MEM0_TELEMETRY="false", LITELLM_TELEMETRY="False")
        base = core.load_base(root, p["base_source_sha256"])
        data = base.official.load_data(p["dataset"]["path"]); item = data[job["index"]]
        with base.official.no_network():
            records = base.official.formatted_history(item, base.official.load_renderer(args.snap_root))
        args.expected_speech_count = len(records)
        input_path = folder / "input-audit.json"
        core.write(input_path, {"sample_id": item["sample_id"], "config_hash": plan["config_hash"],
            "speaker_names": [item["conversation"]["speaker_a"], item["conversation"]["speaker_b"]], "records": records})
        core.write(job_root / "runtime.json", {"dependency": base.official.dependency_proof(),
            "official_source_proof": base.official.source_proof(args.official_root, args.snap_root),
            "source_sha256": p["source_sha256"], "input_audit_sha256": core.sha(input_path),
            "embedding_API_requests": 0, "images_downloaded": 0, "whole_original_execute_reused": False})
        runtime = core.read(job_root / "runtime.json")
        if runtime["dependency"] != p["dependency_provenance"] or runtime["official_source_proof"] != p["official_source_proof"]:
            raise core.RecoveryError("Actual runtime provenance must match before any API call")
        def stop(*_):
            raise TimeoutError("Controller stop or compute cutoff")
        signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGALRM, stop)
        signal.setitimer(signal.ITIMER_REAL, max(.01, args.deadline_timestamp - time.time()))
        from openai import OpenAI
        audit = base.worker.Audit(job_root, base.meter)
        pacer = base.worker.QAPacer(phase / "qa_pacer.sqlite", 10)
        with OpenAI(api_key=key, timeout=300, max_retries=0) as client, audit.installed(), \
                base.meter.metered_openai(job_root / "api_usage.json", float(Decimal(core.CAP) / 10**9)) as meter:
            phase_name = "construct"; status("running"); state = {}
            identity = {"question_id": item["sample_id"], "sample_id": item["sample_id"], "dataset_index": args.index}
            construction = base.worker.run_stage(folder / "construct.json", args, identity, "construct", lambda:
                base.worker.construct(args, item, None, records, None, folder, state))
            layer = state["layer"]
            for qi in job["qa_indices"]:
                qa = item["qa"][qi]; qid = f'{item["sample_id"]}:{qi}'
                if qid == core.UNKNOWN_QID and not p["authorization"]:
                    raise core.RecoveryError("Unknown call is blocked without explicit user authorization")
                identity = {"question_id": qid, "sample_id": item["sample_id"], "dataset_index": args.index,
                    "qa_index": qi, "category": qa["category"]}
                qpath = core.qfolder(phase, item["sample_id"], qi)
                phase_name = "retrieve"
                retrieval = base.worker.run_stage(qpath / "retrieve.json", args, identity, "retrieve", lambda:
                    base.worker.retrieve(args, qa, layer))
                phase_name = "qa"
                answer = base.worker.run_stage(qpath / "qa.json", args, identity, "qa", lambda:
                    base.worker.request(args, identity, "qa", retrieval["messages"], client, meter, base.meter, audit, pacer))
                messages = [{"role": "user", "content": base.official.judge_prompt(args.official_root, qa["question"], qa["answer"], answer["text"])}]
                phase_name = "judge"
                base.worker.run_stage(qpath / "judge.json", args, identity, "judge", lambda:
                    base.worker.request(args, identity, "judge", messages, client, meter, base.meter, audit, pacer))
                done.append(qi); status("running")
            base.worker.validate_snapshot(construction["store_snapshot"]); meter.assert_healthy()
            summary = meter.summary()
            if summary["successful_requests"] != 2 * len(done) or summary["unknown_requests"] or summary["in_flight_requests"]:
                raise core.RecoveryError("Actual newly selected request count differs")
            core.write(job_root / "result.json", {"status": "complete", "config_hash": plan["config_hash"],
                "sample_id": item["sample_id"], "completed_qa_indices": done, "actual_QA": len(done),
                "actual_judged": len(done), "API": summary})
            status("complete")
    except BaseException as error:
        status("infra_failure", error)
        core.write(job_root / "safe-exception.json", core.safe_exception(error, phase_name, qid))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def initialize_pacer(plan):
    p = plan["protocol"]; path = Path(p["paths"]["phase_root"]) / "qa_pacer.sqlite"
    if path.exists():
        raise core.RecoveryError("New pacing state cannot be silently reused or reset")
    transfer = p["pacer_transfer"]; row = transfer["row"]
    if core.sha(transfer["source"]) != transfer["sha256"]:
        raise core.RecoveryError("Old immutable pacing transfer source changed")
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE pacing(id INTEGER PRIMARY KEY CHECK(id=1),next_start REAL NOT NULL,admitted INTEGER NOT NULL,interval_seconds REAL NOT NULL)")
        db.execute("INSERT INTO pacing VALUES(1,?,?,10)", (row["next_start"], row["admitted"]))


def stop_and_drain(active, deadline, save, drain_seconds=330):
    """Stop admissions, allow known calls to settle, then bound group cleanup.

    No request is replayed. A group still alive after the absolute cutoff is
    recorded explicitly; a controller receipt is written even if wait fails.
    """
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    for s in saved: signal.signal(s, signal.SIG_IGN)
    end = min(time.monotonic() + drain_seconds, time.monotonic() + max(0., deadline - time.time()))
    last_save = 0.
    try:
        while any(proc.poll() is None for proc, _ in active.values()) and time.monotonic() < end - 2:
            if time.monotonic() - last_save >= 5:
                try: save()
                except Exception: pass
                last_save = time.monotonic()
            time.sleep(.1)
        for proc, _ in active.values():
            # A dead group leader can still leave live descendants.
            try: os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError: pass
        grace = min(end - .4, time.monotonic() + 1.)
        while any(proc.poll() is None for proc, _ in active.values()) and time.monotonic() < grace:
            time.sleep(.02)
        for proc, _ in active.values():
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        # One shared deadline, never five seconds multiplied by worker count.
        while any(proc.poll() is None for proc, _ in active.values()) and time.monotonic() < end:
            time.sleep(.01)
        return [{"job_id": jid, "pid": proc.pid, "returncode": proc.poll(),
                 "alive_after_bounded_cleanup": proc.poll() is None}
                for jid, (proc, _) in active.items()]
    finally:
        for proc, handle in active.values():
            if proc.poll() is not None:
                try: proc.wait(timeout=0)
                except subprocess.TimeoutExpired: pass
            handle.close()
        for s, handler in saved.items(): signal.signal(s, handler)


def run(plan):
    p = plan["protocol"]; phase = Path(p["paths"]["phase_root"]); core.check_sources(plan)
    if any((phase / name).exists() for name in ("status.json", "jobs", "histories", "global_api_budget.sqlite", "qa_pacer.sqlite")):
        raise core.RecoveryError("Existing execution requires reviewed next-generation recovery")
    base = core.load_base(p["paths"]["root"], p["base_source_sha256"])
    gate = base.gate.GlobalBudgetGate(phase / "global_api_budget.sqlite", float(Decimal(core.CAP) / 10**9)); gate.assert_healthy()
    initialize_pacer(plan); active = {}; pending = list(plan["jobs"].values()); deadline = timestamp(p["deadline_utc"])
    state = {"status": "running", "config_hash": plan["config_hash"], "controller_pid": os.getpid(),
        "started_at": utc(), "jobs": {}, "unknown_question_default_blocked": not bool(p["authorization"])}
    last_save = 0.
    def save(status=None):
        nonlocal last_save
        if status: state["status"] = status
        try: api = gate.summary()
        except Exception as error: api = {"safe_error": core.safe_exception(error, "budget_read")}
        state.update(updated_at=utc(), active_jobs=list(active), API=api)
        core.write(phase / "status.json", state)
        last_save = time.monotonic()
    try:
        save()
        while pending or active:
            if time.time() >= deadline - 330: raise TimeoutError("Compute admission cutoff")
            gate.assert_healthy()
            for jid in list(active):
                proc, handle = active[jid]; code = proc.poll()
                if code is None: continue
                state["jobs"][jid].update(status="complete" if code == 0 else "infra_failure", returncode=code)
                if code: raise core.RecoveryError("Recovery worker failed; no automatic replay")
                active.pop(jid); handle.close(); save()
            while pending and len(active) < 3:
                core.check_sources(plan); job = pending.pop(0); jid = job["job_id"]
                log = phase / "logs" / (jid + ".log"); log.parent.mkdir(parents=True, exist_ok=True); handle = log.open("xb")
                env = dict(os.environ); env.update(HW3_GLOBAL_API_LEDGER=p["budget"]["ledger"],
                    HW3_GLOBAL_API_CAP_USD=p["budget"]["new_cap_usd"], PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): env[name] = "2"
                command = [p["paths"]["python"], "-u", str(Path(p["paths"]["root"]) / "reproduction/run_fulltext_locomo_recovery.py"),
                    "--mode", "worker", "--plan", str(phase / "plan.json"), "--job-id", jid, "--execute"]
                try:
                    proc = subprocess.Popen(command, cwd=p["paths"]["root"], env=env, stdin=subprocess.DEVNULL,
                        stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                except BaseException:
                    handle.close(); raise
                active[jid] = (proc, handle); state["jobs"][jid] = {"status": "running", "pid": proc.pid}; save()
            if time.monotonic() - last_save >= 5: save()
            if active: time.sleep(.5)
        data = base.official.load_data(p["dataset"]["path"])
        result = core.collect_recovery(plan, data, require_selected_complete=True, verify_payloads=True)
        core.write(phase / "results.json", result)
        save("complete" if result["complete"] else "selected_complete_unknown_question_pending")
        return 0
    except BaseException as error:
        try: gate.fail(type(error).__name__)
        except Exception as gate_error: state["gate_stop_error"] = core.safe_exception(gate_error, "budget_stop")
        state["safe_error"] = core.safe_exception(error, "controller")
        try: save("draining_after_failure")
        except Exception: pass
        cleanup = stop_and_drain(active, deadline, save)
        state["cleanup"] = cleanup
        for value in cleanup:
            state["jobs"][value["job_id"]].update(status="stopped_after_failure", **{k:v for k,v in value.items() if k != "job_id"})
        active.clear()
        try: save("infra_failure")
        except Exception: pass
        return 2


def launch(args, plan):
    """Detach this exact reviewed source, with a one-use stdin credential pipe."""
    phase = Path(plan["protocol"]["paths"]["phase_root"])
    if not args.reviewed_plan_sha256 or core.sha(args.plan) != args.reviewed_plan_sha256:
        raise core.RecoveryError("An independently reviewed exact plan-file SHA is required")
    if not args.key_stdin or sys.stdin.isatty():
        raise core.RecoveryError("Detached launch requires the protected credential stdin pipe")
    with (phase / "launcher.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((phase / name).exists() for name in ("launch-receipt.json", "launcher.log", "status.json", "jobs", "histories", "global_api_budget.sqlite", "qa_pacer.sqlite")):
            raise core.RecoveryError("A previous launch/execution cannot be automatically replayed")
        key = sys.stdin.readline().strip()
        if not key.startswith("sk-") or len(key) < 20 or any(c.isspace() for c in key):
            raise core.RecoveryError("Invalid protected credential input")
        command = [plan["protocol"]["paths"]["python"], "-u", str(Path(plan["protocol"]["paths"]["root"]) / "reproduction/run_fulltext_locomo_recovery.py"),
            "--mode", "run", "--plan", str(args.plan.absolute()), "--reviewed-plan-sha256", args.reviewed_plan_sha256, "--execute", "--key-stdin"]
        record = {"schema_version": 1, "status": "launching", "config_hash": plan["config_hash"],
            "reviewed_plan_sha256": args.reviewed_plan_sha256, "command": command, "controller_pid": None,
            "key_delivery": "one-use child stdin pipe to process environment; never argv/log/file", "created_at": utc()}
        core.write(phase / "launch-receipt.json", record)
        env = dict(os.environ); env.pop("OPENAI_API_KEY", None)
        old_hup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            with (phase / "launcher.log").open("xb") as log:
                proc = subprocess.Popen(command, cwd=plan["protocol"]["paths"]["root"], env=env,
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, text=True)
                record["controller_pid"] = proc.pid
                try:
                    proc.stdin.write(key + "\n"); proc.stdin.flush(); proc.stdin.close()
                except BaseException as error:
                    record.update(status="credential_delivery_failed", safe_error=core.safe_exception(error, "launch_pipe"))
                    core.write(phase / "launch-receipt.json", record)
                    raise
        finally:
            signal.signal(signal.SIGHUP, old_hup)
        record.update(status="detached", launched_at=utc()); core.write(phase / "launch-receipt.json", record)
        return record


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/workspace/hw3-locomo-baselines-v2"))
    p.add_argument("--old-phase-root", type=Path, default=Path("/workspace/hw3-locomo-baselines-v2/artifacts/locomo-baselines-v2/fulltext-gpt-locomo-v1"))
    p.add_argument("--phase-root", type=Path, default=Path("/workspace/hw3-locomo-baselines-v2/artifacts/fulltext-locomo-recovery-v1"))
    p.add_argument("--python", type=Path); p.add_argument("--deadline-utc", default=DEADLINE)
    p.add_argument("--mode", choices=("inspect", "prepare", "launch", "run", "worker", "aggregate"), default="inspect")
    p.add_argument("--plan", type=Path); p.add_argument("--job-id")
    p.add_argument("--reviewed-plan-sha256")
    p.add_argument("--unknown-authorization", type=Path); p.add_argument("--unknown-authorization-sha256")
    p.add_argument("--execute", action="store_true"); p.add_argument("--write-plan", action="store_true"); p.add_argument("--key-stdin", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.mode in ("inspect", "prepare"):
        plan, inventory, data = build_plan(args)
        if args.mode == "prepare" and args.write_plan: freeze(plan, inventory)
        print(json.dumps({"status": "prepared_no_HTTP" if args.write_plan else "inspection_only", "config_hash": plan["config_hash"],
            "selected_target": plan["protocol"]["selected_target"], "new_QA": plan["protocol"]["new_QA_target"], "unknown_authorized": bool(plan["protocol"]["authorization"])})); return 0
    if not args.plan: raise core.RecoveryError("Explicit reviewed frozen plan required")
    plan = core.read(args.plan); core.check_sources(plan)
    if args.mode == "aggregate":
        base = core.load_base(plan["protocol"]["paths"]["root"], plan["protocol"]["base_source_sha256"])
        print(json.dumps(core.collect_recovery(plan, base.official.load_data(plan["protocol"]["dataset"]["path"])), sort_keys=True)); return 0
    if not args.execute: raise core.RecoveryError("Execution requires explicit execute")
    if args.mode == "launch":
        print(json.dumps(launch(args, plan), sort_keys=True)); return 0
    if args.mode == "run" and (not args.reviewed_plan_sha256 or core.sha(args.plan) != args.reviewed_plan_sha256):
        raise core.RecoveryError("Exact independently reviewed plan-file SHA required before reading a key")
    if args.key_stdin:
        if sys.stdin.isatty(): raise core.RecoveryError("Protected credential pipe required")
        key = sys.stdin.readline().strip()
        if not key.startswith("sk-") or len(key) < 20 or any(c.isspace() for c in key): raise core.RecoveryError("Invalid credential input")
        os.environ["OPENAI_API_KEY"] = key
    if args.mode == "worker": worker(args, plan); return 0
    if not os.environ.get("OPENAI_API_KEY"): raise core.RecoveryError("Protected API credential required")
    phase = Path(plan["protocol"]["paths"]["phase_root"])
    with (phase / "controller.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        return run(plan)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "refused", "safe_error": core.safe_exception(error, "main")}), file=sys.stderr)
        raise SystemExit(1)
