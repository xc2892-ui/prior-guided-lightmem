#!/usr/bin/env python3
"""One isolated LoCoMo baseline worker; read-only inspection unless --execute.

No failed/in-progress history or job is automatically replayed. NaiveRAG uses
the official incremental core; FullText uses the original snap whole-context
renderer. Construction is stored once, with retrieval/QA/judge per selected QA.
Only QA/judge may reach the network; requests and actual SDK responses are
audited independently of stage markers and reconciled by the phase controller.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stdout, redirect_stderr, closing
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time
import uuid

if __package__:
    from . import locomo_baselines_official as official
else:
    import locomo_baselines_official as official

STAGES = ("construct", "retrieve", "qa", "judge")
MODEL = official.MODEL


def utc():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return official.canonical(value)


def sha(path):
    return official.sha(path)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("x") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_gzip(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as handle:
            handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False).encode())
        raw.flush()
        os.fsync(raw.fileno())


def history_directory(root, question_id):
    return Path(root) / "histories" / hashlib.sha256(question_id.encode()).hexdigest()




def deadline_timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Deadline must include its UTC offset")
    return parsed.timestamp()




@contextmanager
def changed_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


@contextmanager
def quiet_dependencies():
    old_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            yield
    finally:
        logging.disable(old_disable)


def file_manifest(folder):
    folder = Path(folder)
    return {"path": str(folder), "files": [{"path": str(path.relative_to(folder)),
        "bytes": path.stat().st_size, "sha256": sha(path)}
        for path in sorted(folder.rglob("*")) if path.is_file()]}


def validate_snapshot(manifest):
    folder = Path(manifest["path"])
    if file_manifest(folder) != manifest:
        raise RuntimeError("Closed construction snapshot changed")




class Audit:
    """Raw request/response chain attached before transport and after settlement."""
    def __init__(self, root, metering):
        self.root, self.metering = Path(root), metering
        self.current = None
        self.request_ids = {}
        self.last_response_id = None

    @contextmanager
    def installed(self):
        old_prepare = self.metering.APIMeter.prepare
        old_settle = self.metering.APIMeter.settle
        audit = self
        def prepare(instance, resource, args, kwargs):
            if audit.current is None or audit.current[1] not in ("qa", "judge"):
                raise RuntimeError("LLM calls forbidden in construction/retrieval")
            result = old_prepare(instance, resource, args, kwargs)
            _, body, identifier = result
            try:
                gid = instance._global_ids[identifier]
                metadata = {**getattr(audit, "identity", {}), "question_id": audit.current[0], "stage": audit.current[1],
                    "local_request_id": identifier, "global_request_id": gid}
                write_gzip(audit.root / "requests" / (identifier + ".json.gz"),
                    {**metadata, "prepared_at": utc(), "request_sha256": canonical(body), "body": body})
                audit.request_ids[identifier] = metadata
                return result
            except BaseException as error:
                try:
                    instance.unknown(identifier, "NaiveRAGAuditBeforeSend")
                finally:
                    instance.fail(error)
                raise
        def settle(instance, identifier, response, seconds):
            error = None
            value = None
            try:
                value = old_settle(instance, identifier, response, seconds)
            except BaseException as exc:
                error = exc
            raw = response.model_dump(mode="json")
            write(audit.root / "responses" / (identifier + ".json"), {
                **audit.request_ids[identifier], "recorded_at": utc(),
                "settlement_succeeded": error is None,
                "settlement_error_type": type(error).__name__ if error else None,
                "network_seconds": seconds, "response": raw,
                "response_sha256": canonical(raw),
                "provider_request_id": getattr(response, "_request_id", None)})
            audit.last_response_id = identifier
            if error is not None:
                raise error
            return value
        self.metering.APIMeter.prepare = prepare
        self.metering.APIMeter.settle = settle
        try:
            yield self
        finally:
            self.metering.APIMeter.prepare = old_prepare
            self.metering.APIMeter.settle = old_settle


class QAPacer:
    """One SQLite gate shared by a method's workers, including pilot/full."""
    def __init__(self, path, interval=10):
        import sqlite3
        self.path, self.interval = Path(path), interval
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS pacing(id INTEGER PRIMARY KEY CHECK(id=1),next_start REAL NOT NULL,admitted INTEGER NOT NULL,interval_seconds REAL NOT NULL)")
            db.execute("INSERT OR IGNORE INTO pacing VALUES(1,0,0,?)", (interval,))
            if db.execute("SELECT interval_seconds FROM pacing WHERE id=1").fetchone()[0] != interval:
                raise RuntimeError("Frozen global QA pacing interval changed")
            db.commit()

    def wait(self, deadline):
        import sqlite3
        begin = time.monotonic()
        while True:
            if time.time() >= deadline - 310:
                raise TimeoutError("No time for paced QA before compute cutoff")
            with closing(sqlite3.connect(self.path, timeout=30)) as db:
                db.execute("BEGIN IMMEDIATE")
                next_start = db.execute("SELECT next_start FROM pacing WHERE id=1").fetchone()[0]
                now = time.time()
                if next_start <= now:
                    db.execute("UPDATE pacing SET next_start=?,admitted=admitted+1 WHERE id=1", (now + self.interval,))
                    db.commit()
                    return time.monotonic() - begin
                db.rollback()
            time.sleep(min(.2, max(.001, next_start - time.time())))


def run_stage(path, args, identity, stage, action):
    path = Path(path)
    if path.exists():
        raise RuntimeError("Existing stage requires reviewed recovery; no replay")
    if time.time() >= args.deadline_timestamp:
        raise TimeoutError("LoCoMo compute cutoff reached")
    marker = {"schema_version": 1, **identity, "config_hash": args.config_hash,
        "job_id": args.job_id, "stage": stage, "status": "in_progress", "started_at": utc()}
    write(path, marker)
    begin = time.monotonic()
    try:
        result = action()
        write(path, {**marker, "status": "complete", "completed_at": utc(),
            "wall_seconds": time.monotonic() - begin, "result": result})
        return result
    except BaseException as exc:
        write(path, {**marker, "status": "infra_failure", "failed_at": utc(),
            "wall_seconds": time.monotonic() - begin, "error_type": type(exc).__name__,
            "recovery": "Keep all artifacts and actual/unknown fees. No automatic replay or fabricated score."})
        raise


def construct(args, item, trajectory, records, runtime, folder, state):
    if args.method == "FullText":
        begin = time.monotonic()
        with official.no_network():
            packet = official.render_full_context(item, args.snap_root)
        if packet["raw_message_count"] != len(records):
            raise RuntimeError("Full-context packet lost original source speeches")
        store = folder / "full-context-store"
        store.mkdir()
        write(store / "context-packet.json", packet)
        snapshot = folder / "store-snapshot"
        shutil.copytree(store, snapshot)
        state["layer"] = packet
        return {"raw_message_count": len(records), "stored_speech_count": len(records),
            "stored_entry_count": 1, "full_context_packets": 1,
            "context_sha256": packet["context_sha256"], "no_truncation": packet["no_truncation"],
            "store_path": str(store), "store_snapshot": file_manifest(snapshot),
            "official_total_add_time_seconds": None,
            "construction_wall_seconds": time.monotonic() - begin,
            "sleep_seconds_scheduled": 0, "memory_management_LLM_calls": 0,
            "memory_management_LLM_tokens": 0,
            "construction_protocol": "Original snap whole-conversation get_input_context; no toolkit FullContext or artificial incremental construction."}
    work = folder / "work"
    work.mkdir()
    uid = "user_LoCoMo_locomo_" + str(args.index)
    core_name = "NaiveRAG" if args.method == "NaiveRAG" else "FullContext"
    callback = official.preprocessor(records)
    captured = []
    fidelity = {}
    raw_path = folder / "stored-entries.json.gz"
    def factory(cfg):
        layer = runtime.Layers[args.method](cfg)
        captured.append(layer)
        original_add, original_save = layer.add_message, layer.save_memory
        def add(*pos, **kw):
            if time.time() >= args.deadline_timestamp:
                raise TimeoutError("Compute cutoff during original incremental construction")
            return original_add(*pos, **kw)
        def save():
            nonlocal fidelity
            if args.method == "NaiveRAG":
                value = layer.memory_layer.get_all(user_id=uid, limit=len(records) + 1)
                entries = value.get("results", []) if isinstance(value, dict) else value
                vectors = official.vector_rows(layer, len(records))
                if {str(x["id"]) for x in entries} != {str(x["id"]) for x in vectors}:
                    raise RuntimeError("Stored entry/vector identity mismatch")
            else:
                entries = list(layer._memories.values())
                vectors = []
            fidelity = official.validate_formatted_entries(entries, records)
            write_gzip(raw_path, {"sample_id": item["sample_id"], "config_hash": args.config_hash,
                "entries": entries, "vectors": vectors})
            original_save()
            official.close_layer(layer)
        layer.add_message, layer.save_memory = add, save
        return layer
    old = runtime.namespace["MEMORY_LAYERS_MAPPING"]
    runtime.namespace["MEMORY_LAYERS_MAPPING"] = {**old, core_name: factory}
    begin = time.monotonic()
    try:
        with quiet_dependencies(), official.no_network(), changed_directory(work):
            stats = runtime.construct(core_name, uid, trajectory, config=official.config(args.method, args.embedding_model),
                rerun=True, dataset_type="LoCoMo", message_preprocessor=callback)
    finally:
        runtime.namespace["MEMORY_LAYERS_MAPPING"] = old
        for layer in captured:
            try:
                with quiet_dependencies():
                    official.close_layer(layer)
            finally:
                layer.__dict__.pop("add_message", None)
                layer.__dict__.pop("save_memory", None)
    wall = time.monotonic() - begin
    if len(captured) != 1 or Counter(callback.seen) != Counter(r["dia_id"] for r in records):
        raise RuntimeError("Original incremental loop did not consume every speech exactly once")
    store = work / f"{core_name}_{MODEL}" / uid
    snapshot = folder / "store-snapshot"
    shutil.copytree(store, snapshot)
    manifest = file_manifest(snapshot)
    if args.method == "FullText":
        state["layer"] = captured[0]  # Original in-memory full store; no load-time eviction/reordering.
    result = {**fidelity, "user_id": uid, "store_path": str(store), "store_snapshot": manifest,
        "stored_entries": {"path": str(raw_path), "bytes": raw_path.stat().st_size, "sha256": sha(raw_path)},
        "official_total_add_time_seconds": stats["total_add_time"],
        "official_construction_wall_seconds": wall, "construction_wall_seconds": time.monotonic() - begin,
        "sleep_seconds_scheduled": .2 * len(records), "memory_management_LLM_calls": 0,
        "memory_management_LLM_tokens": 0, "fulltext_order": "reverse_all_rendered_speeches" if args.method == "FullText" else None}
    return result


def retrieve(args, qa, layer):
    with quiet_dependencies(), official.no_network():
        if args.method == "FullText":
            if layer["stored_speech_count"] != args.expected_speech_count or not layer["no_truncation"]:
                raise RuntimeError("FullText packet does not include every source speech")
            entries = [{"content": layer["context"], "used_content": layer["context"],
                "metadata": {"context_sha256": layer["context_sha256"], "full_context_packets": 1}}]
        else:
            entries = layer.retrieve(qa["question"], k=official.settings(args.method)["top_k"])
        if not entries:
            raise RuntimeError("Empty original baseline retrieval")
        messages = official.build_qa_messages(args.official_root, qa["question"], entries)
    return {"messages": messages, "messages_sha256": canonical(messages),
        "retrieved_memories": entries, "retrieved_count": len(entries),
        "top_k": official.settings(args.method)["top_k"], "question_sha256": canonical(qa["question"])}


def request(args, identity, stage, messages, client, meter, metering, audit, pacer):
    import tiktoken
    with official.no_network():
        enc = tiktoken.get_encoding("o200k_base")
    tokens = sum(len(enc.encode(m["content"], allowed_special={"<|endoftext|>"})) for m in messages) + 32
    cap = 800 if stage == "qa" else 256
    if tokens + cap > 128000:
        raise RuntimeError("Full QA/judge does not fit128k; no silent truncation")
    if time.time() >= args.deadline_timestamp - 310:
        raise TimeoutError("Insufficient compute time for bounded API request")
    meter.assert_healthy()
    wait = pacer.wait(args.deadline_timestamp) if stage == "qa" and pacer else 0
    meter.assert_healthy()
    audit.current = (identity["question_id"], stage)
    audit.identity = dict(identity)
    audit.last_response_id = None
    kwargs = {"model": MODEL, "messages": messages, "n": 1, "temperature": 0,
        "max_tokens": cap, "stream": False}
    if stage == "judge":
        kwargs["response_format"] = {"type": "json_object"}
    try:
        with metering.stage(stage):
            response = client.chat.completions.create(**kwargs)
            meter.assert_healthy()
    finally:
        audit.current = None
    if len(response.choices) != 1:
        raise RuntimeError("Exactly one actual completion required")
    choice = response.choices[0]
    text = choice.message.content
    if choice.finish_reason not in ("stop", "length") or not isinstance(text, str) or not text.strip():
        raise RuntimeError("Empty/abnormal actual completion")
    if not audit.last_response_id:
        raise RuntimeError("Missing settled audited response")
    result = {"text": text.strip(), "finish_reason": choice.finish_reason,
        "local_request_id": audit.last_response_id, "messages_sha256": canonical(messages),
        "estimated_input_tokens": tokens, "output_cap": cap, "rate_wait_seconds": wait}
    if stage == "judge":
        result["correct"] = official.parse_judge_label(result["text"])
    return result


def validate_prerequisite(protocol):
    requirement = protocol["prerequisite"]
    receipt_path = Path(requirement["completion_receipt"])
    receipt = read(receipt_path)
    if (receipt.get("schema_version") != 1 or receipt.get("kind") != requirement["kind"]
            or receipt.get("config_hash") != requirement["required_config_hash"]
            or receipt.get("verification") != "strict_raw_store_source_ledger_chain"
            or canonical(receipt["completion"]) != receipt.get("completion_sha256")):
        raise RuntimeError("Predecessor completion receipt identity/proof mismatch")
    path = Path(receipt["source_results_file"])
    if sha(path) != receipt["source_results_sha256"]:
        raise RuntimeError("Predecessor completed result bytes changed")
    source = read(path)
    for value in (source, receipt["completion"]):
        if (value.get("config_hash") != requirement["required_config_hash"]
                or value.get("complete") is not True
                or value.get("strict_raw_and_store_verification") is not True
                or value.get("local_global_usage_cost_payload_and_score_chain_verified") is not True
                or value.get("actual_QA") != requirement["required_QA"]
                or value.get("actual_judged") != requirement["required_QA"]
                or value.get("API_successful_requests") != requirement["required_requests"]):
            raise RuntimeError("Required predecessor full coverage/billing proof is incomplete")
    for key in ("actual_QA", "actual_judged", "API_successful_requests", "API_actual_nusd", "correct"):
        if key in source or key in receipt["completion"]:
            if source.get(key) != receipt["completion"].get(key):
                raise RuntimeError("Predecessor receipt and completed result differ")
    return {"path": str(receipt_path), "sha256": sha(receipt_path),
        "kind": requirement["kind"], "config_hash": requirement["required_config_hash"]}


def verify_plan(args):
    plan = read(args.plan)
    if plan.get("schema_version") != 1 or canonical({k: v for k, v in plan.items() if k != "plan_hash"}) != plan.get("plan_hash"):
        raise RuntimeError("LoCoMo plan hash mismatch")
    p = plan["protocol"]
    if canonical(p) != args.config_hash or plan.get("config_hash") != args.config_hash:
        raise RuntimeError("Canonical config hash mismatch")
    if p["method"] != args.method or p["benchmark"] != "LoCoMo" or p["scientific_settings"] != official.settings(args.method):
        raise RuntimeError("Scientific protocol mismatch")
    if sha(args.data) != official.DATA_SHA256 or p["dataset"]["sha256"] != official.DATA_SHA256:
        raise RuntimeError("LoCoMo data checksum mismatch")
    for name in ("root", "phase_root", "official_root", "snap_root", "embedding_model"):
        if Path(p["paths"][name]).resolve() != getattr(args, name).resolve():
            raise RuntimeError("Frozen path mismatch")
    if Path(p["dataset"]["path"]).resolve() != args.data.resolve() or deadline_timestamp(p["deadline_utc"]) != deadline_timestamp(args.deadline_utc):
        raise RuntimeError("Frozen data path/deadline mismatch")
    if p["official_source_proof"] != official.source_proof(args.official_root, args.snap_root):
        raise RuntimeError("Official source drift")
    for filename, expected in p["source_sha256"].items():
        if sha(args.root / "reproduction" / filename) != expected:
            raise RuntimeError("Implementation source drift")
    provenance = Path(p["paths"]["dependency_provenance_file"])
    if (sha(provenance) != p["dependency_provenance_file_sha256"]
            or read(provenance) != p["dependency_provenance"]
            or official.dependency_proof() != p["dependency_provenance"]):
        raise RuntimeError("External dependency drift")
    for name, expected in p["embedding_assets"]["file_sha256"].items():
        if sha(args.embedding_model / name) != expected:
            raise RuntimeError("Frozen local MiniLM assets changed")
    cap = official.CAPS[args.method]
    ledger = args.phase_root / "global_api_budget.sqlite"
    if p["budget"]["cap_usd"] != cap or args.api_cap_usd != cap or Path(p["budget"]["ledger"]).resolve() != ledger.resolve():
        raise RuntimeError("Independent method budget mismatch")
    if args.execute and (Path(os.environ.get("HW3_GLOBAL_API_LEDGER", "missing")).resolve() != ledger.resolve()
            or Decimal(os.environ.get("HW3_GLOBAL_API_CAP_USD", "0")) != cap):
        raise RuntimeError("Separate method global gate environment required")
    selected = read(args.selection_file)
    job = plan["jobs"][args.job_id]
    if selected != {"schema_version": 1, "config_hash": args.config_hash, **job}:
        raise RuntimeError("Job selection file mismatch")
    if job["index"] != args.index or job["sample_id"] != p["dataset"]["sample_ids"][args.index]:
        raise RuntimeError("Assigned history identity mismatch")
    if args.execute:
        validate_prerequisite(p)
    return plan, job


def execute(args, plan, job):
    args.deadline_timestamp = deadline_timestamp(args.deadline_utc)
    predecessor_proof = validate_prerequisite(plan["protocol"])
    if time.time() >= args.deadline_timestamp - 330:
        raise TimeoutError("Compute deadline reached")
    job_root = args.phase_root / "jobs" / args.job_id
    job_root.mkdir(parents=True, exist_ok=True)
    with (job_root / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(p.name != "worker.lock" for p in job_root.iterdir()):
            raise RuntimeError("Existing job artifacts cannot be replayed")
        done = []
        def status(state, error=None):
            write(job_root / "status.json", {"schema_version": 1, "status": state,
                "config_hash": args.config_hash, "job_id": args.job_id, "index": args.index,
                "sample_id": job["sample_id"], "pid": os.getpid(), "updated_at": utc(),
                "completed_qa_indices": done, "error_type": type(error).__name__ if error else None})
        layer = None
        try:
            status("running")
            key = os.environ.get("OPENAI_API_KEY", "")
            if not key.startswith("sk-") or len(key) < 20:
                raise RuntimeError("Protected API key missing")
            for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_LOG"):
                os.environ.pop(name, None)
            os.environ.update(MEM0_DIR=str(job_root / "mem0-state"), MEM0_TELEMETRY="false",
                USE_GPT4O_CAPTION="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                HF_HOME=str(args.root / "cache/hf"), HF_HUB_DISABLE_TELEMETRY="1",
                TIKTOKEN_CACHE_DIR=str(args.root / "cache/tiktoken"),
                TOKENIZERS_PARALLELISM="false", LITELLM_LOCAL_MODEL_COST_MAP="True")
            os.environ["LITELLM_TELEMETRY"] = "False"
            from openai import OpenAI
            if __package__:
                from . import api_meter as metering
                from . import api_global_budget as gate
            else:
                import api_meter as metering
                import api_global_budget as gate
            if gate.GLOBAL_GATE_VERSION != 1 or metering.GLOBAL_GATE_VERSION != 1:
                raise RuntimeError("Reviewed global budget gate required")
            gate.GlobalBudgetGate(args.phase_root / "global_api_budget.sqlite", official.CAPS[args.method]).assert_healthy()
            data = official.load_data(args.data)
            item = data[args.index]
            if item["sample_id"] != job["sample_id"] or [i for i, _ in official.selected_qa(item)] != job["qa_indices"]:
                raise RuntimeError("Actual data differs from assigned whole-history QA selection")
            folder = history_directory(args.phase_root, item["sample_id"])
            if folder.exists():
                raise RuntimeError("Existing history cannot be silently reconstructed")
            folder.mkdir(parents=True)
            with quiet_dependencies(), official.no_network():
                renderer = official.load_renderer(args.snap_root)
                records = official.formatted_history(item, renderer)
                if args.method == "NaiveRAG":
                    runtime = official.load_runtime(args.official_root, args.snap_root)
                    if runtime.dependency != plan["protocol"]["dependency_provenance"]:
                        raise RuntimeError("Imported backend provenance mismatch")
                    converted = runtime.Dataset.read_raw_data(str(args.data))
                    trajectory, converted_qa = converted[args.index]
                else:
                    runtime, trajectory = None, None
            args.expected_speech_count = len(records)
            input_path = folder / "input-audit.json"
            write(input_path, {"sample_id": item["sample_id"], "config_hash": args.config_hash,
                "speaker_names": [item["conversation"]["speaker_a"], item["conversation"]["speaker_b"]], "records": records})
            write(job_root / "runtime.json", {"dependency": runtime.dependency if runtime else official.dependency_proof(),
                "official_source_proof": runtime.source_proof if runtime else official.source_proof(args.official_root, args.snap_root), "input_audit_sha256": sha(input_path),
                "embedding_API_requests": 0, "images_downloaded": 0,
                "verified_predecessor": predecessor_proof})
            def stopped(*_):
                raise TimeoutError("Controller stop or compute deadline")
            signal.signal(signal.SIGTERM, stopped)
            signal.signal(signal.SIGALRM, stopped)
            signal.setitimer(signal.ITIMER_REAL, max(.01, args.deadline_timestamp - time.time()))
            audit = Audit(job_root, metering)
            pacer = QAPacer(args.phase_root / "qa_pacer.sqlite", official.settings(args.method)["QA_start_interval_seconds"])
            try:
                with OpenAI(api_key=key, timeout=300, max_retries=0) as client, audit.installed(), \
                        metering.metered_openai(job_root / "api_usage.json", official.CAPS[args.method]) as meter:
                    identity = {"question_id": item["sample_id"], "sample_id": item["sample_id"], "dataset_index": args.index}
                    state = {}
                    construction = run_stage(folder / "construct.json", args, identity, "construct", lambda:
                        construct(args, item, trajectory, records, runtime, folder, state))
                    meter.assert_healthy()
                    if args.method == "FullText":
                        layer = state["layer"]
                    else:
                        cfg = official.config(args.method, args.embedding_model)
                        cfg.update(user_id=construction["user_id"], save_dir=construction["store_path"])
                        with quiet_dependencies(), official.no_network():
                            layer = runtime.Layers[args.method](runtime.Configs[args.method](**cfg))
                    for qa_index, qa in official.selected_qa(item):
                        identity = {"question_id": f'{item["sample_id"]}:{qa_index}', "sample_id": item["sample_id"],
                            "dataset_index": args.index, "qa_index": qa_index, "category": qa["category"]}
                        qfolder = folder / "qas" / f"{qa_index:05d}"
                        retrieval = run_stage(qfolder / "retrieve.json", args, identity, "retrieve", lambda: retrieve(args, qa, layer))
                        answer = run_stage(qfolder / "qa.json", args, identity, "qa", lambda: request(args,
                            identity, "qa", retrieval["messages"], client, meter, metering, audit, pacer))
                        messages = [{"role": "user", "content": official.judge_prompt(args.official_root,
                            qa["question"], qa["answer"], answer["text"])}]
                        run_stage(qfolder / "judge.json", args, identity, "judge", lambda: request(args,
                            identity, "judge", messages, client, meter, metering, audit, pacer))
                        done.append(qa_index)
                        status("running")
                    official.close_layer(layer)
                    layer = None
                    validate_snapshot(construction["store_snapshot"])
                    meter.assert_healthy()
                    summary = meter.summary()
                    if summary["successful_requests"] != 2 * len(done) or summary["unknown_requests"] or summary["in_flight_requests"]:
                        raise RuntimeError("Actual settled calls differ from full eligible QA coverage")
                    write(job_root / "result.json", {"status": "complete", "config_hash": args.config_hash,
                        "sample_id": item["sample_id"], "actual_QA": len(done), "actual_judged": len(done),
                        "completed_qa_indices": done, "API": summary})
                    status("complete")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        except BaseException as error:
            status("infra_failure", error)
            raise
        finally:
            if layer is not None:
                with quiet_dependencies():
                    official.close_layer(layer)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    for name in ("phase-root", "data", "official-root", "snap-root", "embedding-model", "plan", "selection-file"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--method", choices=("NaiveRAG", "FullText"), required=True)
    p.add_argument("--job-id", required=True)
    p.add_argument("--index", type=int, choices=range(10), required=True)
    p.add_argument("--config-hash", required=True)
    p.add_argument("--deadline-utc", required=True)
    p.add_argument("--api-cap-usd", type=int, required=True)
    p.add_argument("--execute", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    for name in ("root", "phase_root", "data", "official_root", "snap_root", "embedding_model", "plan", "selection_file"):
        setattr(args, name, getattr(args, name).resolve())
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.job_id):
        raise ValueError("Invalid job ID")
    plan, job = verify_plan(args)
    if not args.execute:
        print(json.dumps({"status": "read_only_inspection", "method": args.method,
            "index": args.index, "sample_id": job["sample_id"], "API_requests": 0}))
        return 0
    execute(args, plan, job)
    print(json.dumps({"status": "complete", "job_id": args.job_id}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "infra_failure", "error_type": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1)


