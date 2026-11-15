#!/usr/bin/env python3
"""One isolated NaiveRAG worker; read-only inspection unless --execute.

No failed/in-progress history or job is automatically replayed. Each history
uses the unchanged official incremental baseline and has four durable stages.
Only QA/judge may reach the network; requests and actual SDK responses are
audited independently of stage markers and reconciled by the phase controller.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stdout, redirect_stderr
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
    from . import naiverag_official as official
    from . import fulltext_official as benchmark
else:
    import naiverag_official as official
    import fulltext_official as benchmark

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


def parse_indices(values):
    result = []
    for value in values:
        for part in value.split(","):
            if not re.fullmatch(r"\d+", part):
                raise ValueError("Indices must be explicit nonnegative integers")
            result.append(int(part))
    if not result or len(set(result)) != len(result) or any(i >= 500 for i in result):
        raise ValueError("Indices must be unique in the full500 dataset")
    return result


def deadline_timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Deadline must include its UTC offset")
    return parsed.timestamp()


def verify_plan(args):
    """Verify the immutable controller plan and this exact assigned selection."""
    plan = read(args.plan)
    if plan.get("schema_version") != 1:
        raise RuntimeError("Unsupported NaiveRAG plan schema")
    without = {k: v for k, v in plan.items() if k != "plan_hash"}
    if canonical(without) != plan.get("plan_hash"):
        raise RuntimeError("Plan checksum mismatch")
    protocol = plan["protocol"]
    if canonical(protocol) != args.config_hash or plan.get("config_hash") != args.config_hash:
        raise RuntimeError("Canonical protocol/config hash mismatch")
    if protocol["method"] != "NaiveRAG" or protocol["benchmark"] != "LongMemEval-S":
        raise RuntimeError("Unexpected experimental method/benchmark")
    if protocol["scientific_settings"] != official.SETTINGS:
        raise RuntimeError("Scientific settings differ from the frozen official adapter")
    dataset = protocol["dataset"]
    if (dataset["instances"] != 500 or dataset["sha256"] != official.DATA_SHA256
            or len(dataset["question_ids"]) != 500 or len(set(dataset["question_ids"])) != 500
            or sha(args.data) != official.DATA_SHA256):
        raise RuntimeError("Exact full500 dataset/hash required")
    expected_all = [{"dataset_index": i, "question_id": qid}
        for i, qid in enumerate(dataset["question_ids"])]
    if dataset["selection"] != expected_all:
        raise RuntimeError("Full500 identity list differs from the frozen order")
    path_args = {"root": args.root, "phase_root": args.phase_root,
        "official_root": args.official_root, "benchmark_root": args.benchmark_root,
        "embedding_model": args.embedding_model}
    for key, actual in path_args.items():
        if Path(protocol["paths"][key]).resolve() != actual.resolve():
            raise RuntimeError("Worker path differs from immutable plan: " + key)
    if Path(dataset["path"]).resolve() != args.data.resolve():
        raise RuntimeError("Dataset path differs from immutable plan")
    if deadline_timestamp(protocol["deadline_utc"]) != deadline_timestamp(args.deadline_utc):
        raise RuntimeError("Worker deadline differs from immutable plan")
    budget = protocol["budget"]
    ledger = args.phase_root / "global_api_budget.sqlite"
    if (Decimal(str(budget["cap_usd"])) != Decimal("5")
            or Decimal(str(args.api_cap_usd)) != Decimal("5")
            or Path(budget["ledger"]).resolve() != ledger.resolve()):
        raise RuntimeError("Worker must use only the separate cumulative USD5 ledger")
    if args.execute and (Path(os.environ.get("HW3_GLOBAL_API_LEDGER", "missing")).resolve() != ledger.resolve()
            or Decimal(os.environ.get("HW3_GLOBAL_API_CAP_USD", "0")) != Decimal("5")):
        raise RuntimeError("Execution requires the controller's separate USD5 global gate environment")
    for filename, expected in protocol["source_sha256"].items():
        source = Path(filename)
        if not source.is_absolute():
            source = args.root / "reproduction" / filename
        if sha(source) != expected:
            raise RuntimeError("Frozen implementation source mismatch")
    if official.source_proof(args.official_root) != protocol["official_source_proof"]:
        raise RuntimeError("Official NaiveRAG source proof changed")
    if benchmark.audit_sources(args.benchmark_root) != protocol["benchmark_source_proof"]:
        raise RuntimeError("Official benchmark source proof changed")
    embedding = protocol["embedding_assets"]
    files = embedding.get("file_sha256", {})
    if not files:
        raise RuntimeError("Frozen local embedding asset checksums required")
    for name, expected in files.items():
        asset = args.embedding_model / name
        if not asset.resolve().is_relative_to(args.embedding_model.resolve()) or sha(asset) != expected:
            raise RuntimeError("Local embedding asset checksum mismatch")
    provenance_path = Path(protocol["paths"]["dependency_provenance_file"])
    if (not provenance_path.resolve().is_relative_to(args.root.resolve())
            or sha(provenance_path) != protocol["dependency_provenance_file_sha256"]
            or read(provenance_path) != protocol["dependency_provenance"]
            or official.dependency_proof() != protocol["dependency_provenance"]):
        raise RuntimeError("External mem0 dependency provenance differs from the frozen plan")
    selected = read(args.selection_file)
    job = plan["jobs"][args.job_id]
    expected = [{"dataset_index": i, "question_id": dataset["question_ids"][i]}
        for i in args.indices]
    if (selected.get("schema_version") != 1 or selected.get("config_hash") != args.config_hash
            or selected.get("job_id") != args.job_id or selected.get("mode") != job["mode"]
            or selected.get("indices") != args.indices or selected.get("selection") != expected
            or job["indices"] != args.indices
            or job["question_ids"] != [item["question_id"] for item in expected]
            or Path(job["selection_file"]).resolve() != args.selection_file.resolve()):
        raise RuntimeError("Worker selection differs from the frozen job")
    if args.top_k != 10 or args.model != MODEL or args.device != "cuda":
        raise RuntimeError("Only the fixed GPU MiniLM/top10/GPT4omini setting is allowed")
    return plan, expected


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


def stage_record(args, item, stage, action):
    folder = history_directory(args.phase_root, item["question_id"])
    marker_path = folder / (stage + ".json")
    if marker_path.exists():
        raise RuntimeError("No automatic replay of an existing history stage")
    if time.time() >= args.deadline_timestamp:
        raise TimeoutError("NaiveRAG compute cutoff reached")
    marker = {"schema_version": 1, "stage": stage, "status": "in_progress",
        "question_id": item["question_id"], "dataset_index": item["dataset_index"],
        "job_id": args.job_id, "config_hash": args.config_hash, "started_at": utc()}
    write(marker_path, marker)
    begin = time.monotonic()
    try:
        result = action()
        write(marker_path, {**marker, "status": "complete", "completed_at": utc(),
            "wall_seconds": time.monotonic() - begin, "result": result})
        return result
    except BaseException as error:
        write(marker_path, {**marker, "status": "infra_failure", "failed_at": utc(),
            "wall_seconds": time.monotonic() - begin, "error_type": type(error).__name__,
            "recovery": "Keep partial stores/raw requests/responses/fees; explicit review required. No automatic retry or false score."})
        raise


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
                metadata = {"question_id": audit.current[0], "stage": audit.current[1],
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


def construct_history(args, identity, trajectory, runtime, job_root):
    folder = history_directory(args.phase_root, identity["question_id"])
    work = folder / "work"
    work.mkdir()
    uid = "user_LongMemEval_longmemeval_" + identity["question_id"]
    config = official.config(args.embedding_model, args.device)
    captured = []
    fidelity = {}
    raw_path = folder / "raw-vectors.json.gz"
    def factory(config_object):
        layer = runtime.Layer(config_object)
        captured.append(layer)
        original_add, original_save = layer.add_message, layer.save_memory
        def guarded_add(*positional, **keywords):
            if time.time() >= args.deadline_timestamp:
                raise TimeoutError("Compute cutoff during original incremental construction")
            return original_add(*positional, **keywords)
        def audited_save():
            nonlocal fidelity
            expected_count = sum(len(session) for session in trajectory)
            raw = layer.memory_layer.get_all(user_id=uid, limit=expected_count + 1)
            entries = raw.get("results", []) if isinstance(raw, dict) else raw
            if not isinstance(entries, list):
                raise RuntimeError("Official raw entry enumeration failed")
            fidelity = official.validate_raw_entries(entries, trajectory)
            vectors = official.vector_rows(layer, expected_count)
            if {str(x["id"]) for x in vectors} != {str(x["id"]) for x in entries}:
                raise RuntimeError("Enumerated raw entries and vectors differ")
            write_gzip(raw_path, {"question_id": identity["question_id"],
                "config_hash": args.config_hash, "entries": entries, "vectors": vectors})
            original_save()
            official.close_layer(layer)
        layer.add_message, layer.save_memory = guarded_add, audited_save
        return layer
    original_mapping = runtime.namespace["MEMORY_LAYERS_MAPPING"]
    runtime.namespace["MEMORY_LAYERS_MAPPING"] = {"NaiveRAG": factory}
    begin = time.monotonic()
    try:
        with quiet_dependencies(), official.no_network(), changed_directory(work):
            stats = runtime.construct("NaiveRAG", uid, trajectory,
                config=config, rerun=True, dataset_type="LongMemEval")
    finally:
        runtime.namespace["MEMORY_LAYERS_MAPPING"] = original_mapping
        for layer in captured:
            try:
                with quiet_dependencies():
                    official.close_layer(layer)
            finally:
                # Remove instance guard closures after this transaction, so
                # captured bound methods cannot retain a GPU model in a cycle.
                layer.__dict__.pop("add_message", None)
                layer.__dict__.pop("save_memory", None)
    official_wall = time.monotonic() - begin
    if not fidelity or len(captured) != 1:
        raise RuntimeError("Original construction did not produce one validated saved store")
    store = work / f"NaiveRAG_{MODEL}" / uid
    snapshot = folder / "store-snapshot"
    shutil.copytree(store, snapshot)
    manifest = file_manifest(snapshot)
    if not manifest["files"]:
        raise RuntimeError("Closed store snapshot is empty")
    return {**fidelity, "user_id": uid, "store_path": str(store),
        "store_snapshot": manifest,
        "raw_vectors": {"path": str(raw_path), "bytes": raw_path.stat().st_size, "sha256": sha(raw_path)},
        "official_total_add_time_seconds": stats["total_add_time"],
        "official_avg_add_time_as_returned": stats["avg_add_time"],
        "official_construction_wall_seconds": official_wall,
        "construction_wall_seconds": time.monotonic() - begin,
        "sleep_seconds_scheduled": .2 * fidelity["raw_message_count"],
        "memory_management_LLM_calls": 0, "memory_management_LLM_tokens": 0,
        "runtime_note": "Original total_add_time excludes sleep/model init. Construction wall includes all original work and added audit/closed-snapshot IO."}


def retrieve_history(args, identity, question, runtime, construction):
    layer = None
    try:
        with quiet_dependencies(), official.no_network():
            config = official.config(args.embedding_model, args.device)
            config.update(user_id=construction["user_id"], save_dir=construction["store_path"])
            layer = runtime.Layer(runtime.Config(**config))
            # Direct original retrieve, without load_memory's extra backend rebuild.
            # The persisted store is opened by the unchanged official constructor.
            backend = layer.memory_layer
            if backend.embedding_model.config.huggingface_base_url:
                raise RuntimeError("Remote embedding backend forbidden")
            retrieved = layer.retrieve(question, k=args.top_k)
            if not isinstance(retrieved, list) or not retrieved or len(retrieved) > 10:
                raise RuntimeError("Official top10 retrieval is empty or invalid")
            messages = runtime.qa_messages(question, retrieved)
    finally:
        if layer is not None:
            with quiet_dependencies():
                official.close_layer(layer)
    validate_snapshot(construction["store_snapshot"])
    return {"retrieved_memories": retrieved, "retrieved_count": len(retrieved),
        "top_k": 10, "question_sha256": canonical(question),
        "messages": messages, "messages_sha256": canonical(messages),
        "memory_management_LLM_calls": 0, "memory_management_LLM_tokens": 0,
        "original_timestamp_behavior": "NaiveRAGLayer used_content reads top-level timestamp unchanged; metadata timestamp may not appear in the QA body."}


def request_stage(args, identity, stage, messages, client, meter, metering, audit, judge):
    if time.time() >= args.deadline_timestamp - 310:
        raise TimeoutError("Insufficient compute time for one bounded API request")
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    estimated = sum(len(enc.encode(m["content"], allowed_special={"<|endoftext|>"})) for m in messages) + 32
    cap = 800 if stage == "qa" else 10
    if estimated + cap > 128000:
        raise RuntimeError("Original retrieved QA prompt exceeds the fixed model context; no silent truncation")
    audit.current = (identity["question_id"], stage)
    audit.last_response_id = None
    try:
        with metering.stage(stage):
            response = client.chat.completions.create(model=MODEL, messages=messages,
                n=1, temperature=0, max_tokens=cap, stream=False)
            meter.assert_healthy()
    finally:
        audit.current = None
    if len(response.choices) != 1:
        raise RuntimeError("Exactly one actual answer is required")
    choice = response.choices[0]
    text = choice.message.content
    if not isinstance(text, str) or not text.strip() or choice.finish_reason not in ("stop", "length"):
        raise RuntimeError("Empty or abnormal provider completion; no fabricated label")
    if not audit.last_response_id:
        raise RuntimeError("Provider response lacks a settled audited request")
    result = {"text": text.strip(), "finish_reason": choice.finish_reason,
        "local_request_id": audit.last_response_id, "messages_sha256": canonical(messages),
        "estimated_input_tokens": estimated, "output_cap": cap}
    if stage == "judge":
        result["correct"] = judge.score_parser(result["text"])
    return result


def execute(args, plan, selection):
    if not args.job_id or not re.fullmatch(r"[a-zA-Z0-9_-]+", args.job_id):
        raise ValueError("Invalid job id")
    args.deadline_timestamp = deadline_timestamp(args.deadline_utc)
    if time.time() >= args.deadline_timestamp - 330:
        raise TimeoutError("Insufficient time before NaiveRAG compute cutoff")
    job_root = args.phase_root / "jobs" / args.job_id
    job_root.mkdir(parents=True, exist_ok=True)
    with (job_root / "worker.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        unexpected = [p for p in job_root.iterdir() if p.name != "worker.lock"]
        if unexpected:
            raise RuntimeError("Existing worker artifacts require reviewed recovery; no replay")
        completed = []
        current = None
        def status(state, error=None):
            write(job_root / "status.json", {"schema_version": 1, "status": state,
                "job_id": args.job_id, "config_hash": args.config_hash, "pid": os.getpid(),
                "updated_at": utc(), "deadline_utc": args.deadline_utc,
                "selected_indices": args.indices, "completed_question_ids": completed,
                "current_question_id": current, "error_type": type(error).__name__ if error else None})
        try:
            status("running")
            key = os.environ.get("OPENAI_API_KEY", "")
            if not key.startswith("sk-") or len(key) < 20:
                raise RuntimeError("Protected API credential is missing from the environment")
            for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_LOG"):
                os.environ.pop(name, None)
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_TELEMETRY="1", MEM0_TELEMETRY="false",
                MEM0_DIR=str(job_root / "mem0-state"), TOKENIZERS_PARALLELISM="false")
            from openai import OpenAI
            if __package__:
                from . import api_meter as metering
                from . import api_global_budget as gate
            else:
                import api_meter as metering
                import api_global_budget as gate
            if metering.GLOBAL_GATE_VERSION != 1 or gate.GLOBAL_GATE_VERSION != 1:
                raise RuntimeError("Independent global budget gate required")
            gate.GlobalBudgetGate(args.phase_root / "global_api_budget.sqlite", 5).assert_healthy()
            with quiet_dependencies(), official.no_network():
                runtime = official.load_runtime(args.official_root)
                if runtime.dependency != plan["protocol"]["dependency_provenance"]:
                    raise RuntimeError("Imported external backend provenance differs from the frozen plan")
                dataset = runtime.Dataset.read_raw_data(str(args.data))
            if len(dataset) != 500:
                raise RuntimeError("Official dataset conversion changed the full500 denominator")
            converted = list(dataset)
            ids = [pairs[0].metadata["id"] for _, pairs in converted]
            if ids != plan["protocol"]["dataset"]["question_ids"]:
                raise RuntimeError("Official dataset conversion identity/order differs")
            write(job_root / "runtime.json", {"config_hash": args.config_hash,
                "dependency": runtime.dependency, "official_source_proof": runtime.source_proof,
                "dataset_sha256": official.DATA_SHA256,
                "network_in_memory_stages": "forbidden", "embedding_api_requests": 0})
            judge = benchmark.load_official(args.benchmark_root)
            audit = Audit(job_root, metering)
            def stopped(*_):
                raise TimeoutError("Worker deadline or controller stop signal")
            signal.signal(signal.SIGTERM, stopped)
            signal.signal(signal.SIGALRM, stopped)
            signal.setitimer(signal.ITIMER_REAL, max(.01, args.deadline_timestamp - time.time()))
            try:
                with OpenAI(api_key=key, timeout=300, max_retries=0) as client, audit.installed(), \
                        metering.metered_openai(job_root / "api_usage.json", 5) as meter:
                    for identity in selection:
                        current = identity["question_id"]
                        status("running")
                        folder = history_directory(args.phase_root, current)
                        if folder.exists():
                            raise RuntimeError("Existing history artifacts require review; no automatic replay")
                        folder.mkdir(parents=True)
                        trajectory, qa_pairs = converted[identity["dataset_index"]]
                        if len(qa_pairs) != 1:
                            raise RuntimeError("Exactly one QA per LongMemEval history required")
                        qa_pair = qa_pairs[0]
                        construction = stage_record(args, identity, "construct", lambda:
                            construct_history(args, identity, trajectory, runtime, job_root))
                        meter.assert_healthy()
                        retrieval = stage_record(args, identity, "retrieve", lambda:
                            retrieve_history(args, identity, qa_pair.question, runtime, construction))
                        meter.assert_healthy()
                        qa = stage_record(args, identity, "qa", lambda: request_stage(args, identity,
                            "qa", retrieval["messages"], client, meter, metering, audit, judge))
                        judge_item = {"question_id": current, "question_type": qa_pair.metadata["question_type"],
                            "question": qa_pair.question, "answer": qa_pair.answer_list[0]}
                        judge_messages = [{"role": "user", "content": benchmark.build_judge_prompt(
                            judge_item, qa["text"], official=judge)}]
                        stage_record(args, identity, "judge", lambda: request_stage(args, identity,
                            "judge", judge_messages, client, meter, metering, audit, judge))
                        validate_snapshot(construction["store_snapshot"])
                        completed.append(current)
                        status("running")
                    meter.assert_healthy()
                    report = meter.summary()
                    if (report["unknown_requests"] or report["in_flight_requests"]
                            or report["successful_requests"] != 2 * len(selection)
                            or set(report["by_stage"]) != {"qa", "judge"}):
                        raise RuntimeError("Job coverage and settled API counts differ")
                    write(job_root / "result.json", {"status": "complete", "config_hash": args.config_hash,
                        "job_id": args.job_id, "question_ids": completed,
                        "actual_QA": len(completed), "actual_judged": len(completed),
                        "paper_excluded": 0, "API": report})
                    status("complete")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        except BaseException as error:
            status("infra_failure", error)
            raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--phase-root", type=Path, required=True)
    p.add_argument("--job-id", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--indices", nargs="+", required=True)
    p.add_argument("--official-root", "--vendor", dest="official_root", type=Path, required=True)
    p.add_argument("--benchmark-root", type=Path, required=True)
    p.add_argument("--embedding-model", type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=["cuda"])
    p.add_argument("--top-k", type=int, default=10, choices=[10])
    p.add_argument("--model", default=MODEL, choices=[MODEL])
    p.add_argument("--config-hash", required=True)
    p.add_argument("--deadline-utc", "--deadline", dest="deadline_utc", required=True)
    p.add_argument("--api-cap-usd", type=Decimal, default=Decimal("5"))
    p.add_argument("--plan", type=Path)
    p.add_argument("--selection-file", type=Path)
    p.add_argument("--execute", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    args.indices = parse_indices(args.indices)
    for name in ("root", "phase_root", "data", "official_root", "benchmark_root", "embedding_model"):
        setattr(args, name, getattr(args, name).resolve())
    args.plan = (args.plan or args.phase_root / "plan.json").resolve()
    args.selection_file = (args.selection_file or args.phase_root / "selections" / (args.job_id + ".json")).resolve()
    plan, selection = verify_plan(args)
    if not args.execute:
        print(json.dumps({"status": "read_only_worker_inspection", "job_id": args.job_id,
            "config_hash": args.config_hash, "indices": args.indices,
            "question_ids": [x["question_id"] for x in selection], "API_requests": 0}))
        return 0
    execute(args, plan, selection)
    print(json.dumps({"status": "complete", "job_id": args.job_id,
        "completed_histories": len(selection)}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        # Provider/config exceptions can contain secrets. Never print repr,
        # message or traceback; durable markers retain only safe error classes.
        print(json.dumps({"status": "infra_failure", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(1)
