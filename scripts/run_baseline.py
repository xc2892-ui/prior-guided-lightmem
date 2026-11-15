#!/usr/bin/env python3
"""Fresh, serial public entry point; original reproduction sources stay unchanged.

Default is a source-verified plan printed to stdout, without importing SDKs or
models. This new orchestration was not used to produce the archived 13 rows.
Execution always requires a new output directory, explicit spending/deadline,
and the user's OPENAI_API_KEY environment variable. There is no resume/retry.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction"))
sys.path.insert(0, str(ROOT / "scripts"))
MODEL = "gpt-4o-mini-2024-07-18"
LME_SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
LOCOMO_SHA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def selected(data, benchmark, limit=None):
    """Limit selects whole histories, never a favorable QA/category subset."""
    if limit is not None and (limit < 1 or limit > len(data)):
        raise ValueError("--limit must select between one and all histories")
    histories = data if limit is None else data[:limit]
    rows = []
    for index, item in enumerate(histories):
        if benchmark == "lme":
            rows.append({"dataset_index": index, "history_id": item["question_id"],
                "question_ids": [item["question_id"]]})
        else:
            rows.append({"dataset_index": index, "history_id": item["sample_id"],
                "question_ids": [f'{item["sample_id"]}:{i}' for i, qa in enumerate(item["qa"])
                    if qa["category"] in (1, 2, 3, 4)]})
    ids = [qid for row in rows for qid in row["question_ids"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty or duplicate eligible question IDs")
    return histories, rows


def deadline(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("--deadline-utc requires an explicit UTC offset")
    return parsed.timestamp()


def admission(args, now=None):
    """No output, credential, SDK or model work occurs before this guard."""
    if not args.execute:
        raise ValueError("Explicit --execute required")
    if args.max_usd is None or not math.isfinite(args.max_usd) or args.max_usd <= 0:
        raise ValueError("Positive finite --max-usd required")
    if not args.deadline_utc or deadline(args.deadline_utc) <= (time.time() if now is None else now) + 330:
        raise ValueError("A future --deadline-utc with at least 330 seconds remaining is required")
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("Execution requires a nonexistent fresh --output; no automatic resume")
    if any(os.environ.get(name) for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY")):
        raise ValueError("Clear provider-routing overrides for direct OpenAI")
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY in the environment")


def plan(args):
    expected_sha = LME_SHA if args.benchmark == "lme" else LOCOMO_SHA
    if sha(args.data) != expected_sha:
        raise ValueError("Dataset differs from the locked benchmark file")
    data = json.loads(args.data.read_text())
    if not isinstance(data, list) or len(data) != (500 if args.benchmark == "lme" else 10):
        raise ValueError("Incorrect full benchmark coverage")
    histories, selection = selected(data, args.benchmark, args.limit)
    source_proof = {}
    embedding_assets = None
    if args.benchmark == "lme":
        benchmark = importlib.import_module("fulltext_official")
        source_proof["LongMemEval"] = benchmark.audit_sources(args.longmemeval_source)
        # QA sees only original role/content, not answer/evidence annotations.
        for item in histories:
            if any(set(message) - {"role", "content", "has_answer"}
                   for session in item["haystack_sessions"] for message in session):
                raise ValueError("Unexpected source annotation requires a leakage review")
        if args.method == "naiverag":
            source_proof["LightMem"] = importlib.import_module("naiverag_official").source_proof(args.vendor)
    else:
        official = importlib.import_module("locomo_baselines_official")
        official.load_data(args.data)  # Checks exact 10 IDs/category counts.
        source_proof["LightMem_and_snap"] = official.source_proof(args.vendor, args.snap_source)
    if args.method == "naiverag":
        if args.embedder is None:
            raise ValueError("--embedder must be a prepared local MiniLM snapshot")
        embedding_assets = importlib.import_module("public_assets").validate_model(args.embedder, "embedder")
    p = {"schema_version": 1, "entry_point": "portable_serial_baseline_v1",
        "is_original_archived_orchestration": False, "method": args.method,
        "benchmark": args.benchmark, "model": MODEL, "dataset_sha256": expected_sha,
        "selection": selection, "target_QA": sum(len(x["question_ids"]) for x in selection),
        "dataset_full_QA": 500 if args.benchmark == "lme" else 1540,
        "paper_exclusions": [], "QA_output_cap": 800,
        "judge_output_cap": 10 if args.benchmark == "lme" else 256,
        "top_k": (10 if args.benchmark == "lme" else 60) if args.method == "naiverag" else None,
        "SDK_retries": 0, "timeout_seconds": 300, "temperature": 0,
        "memory_management_LLM_calls": 0, "source_proof": source_proof,
        "embedding_assets": embedding_assets,
        "entry_source_sha256": sha(__file__), "max_usd": args.max_usd,
        "adapter_source_sha256": {name: sha(ROOT / "reproduction" / name) for name in (
            "api_meter.py", "api_global_budget.py", "fulltext_official.py", "naiverag_official.py",
            "locomo_baselines_official.py", "run_locomo_baseline_worker.py")},
        "deadline_utc": args.deadline_utc,
        "limitations": ["New serial orchestration; not a rerun of the historical recovery campaign.",
            "Original public prompts and scoring are reused; paper-era payload equivalence is not established.",
            "LoCoMo baseline system+user QA differs from the completed LightMem system-only QA.",
            "Usage costs use locked historical rates, not a verified current provider invoice."]}
    p["config_hash"] = canonical(p)
    return p, data, histories


@contextmanager
def environment(args):
    values = {"HW3_GLOBAL_API_LEDGER": str(args.output / "global_api_budget.sqlite"),
        "HW3_GLOBAL_API_CAP_USD": str(args.max_usd), "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "MEM0_TELEMETRY": "false", "OPENAI_LOG": "error",
        "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
        "MEM0_DIR": str(args.output / "mem0-state"), "USE_GPT4O_CAPTION": "0"}
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class Pacer:
    def __init__(self, interval):
        self.interval, self.next_start = interval, 0.0

    def wait(self, stop):
        wait = max(0, self.next_start - time.monotonic())
        if time.time() + wait >= stop - 310:
            raise TimeoutError("Insufficient request time before deadline")
        if wait:
            time.sleep(wait)
        self.next_start = time.monotonic() + self.interval
        return wait


def request(args, identity, stage, messages, client, meter, metering, audit, encoding, pacer):
    stop = deadline(args.deadline_utc)
    cap = 800 if stage == "qa" else (10 if args.benchmark == "lme" else 256)
    tokens = sum(len(encoding.encode(x["content"], allowed_special={"<|endoftext|>"})) for x in messages) + 32
    if tokens + cap > 128000:
        raise RuntimeError("Prompt/output exceeds context; no silent truncation")
    if time.time() >= stop - 310:
        raise TimeoutError("Insufficient bounded request time")
    wait = pacer.wait(stop) if stage == "qa" else 0
    meter.assert_healthy()
    audit.current, audit.identity, audit.last_response_id = (identity, stage), {"question_id": identity}, None
    kwargs = {"model": MODEL, "messages": messages, "n": 1, "temperature": 0,
        "max_tokens": cap, "stream": False}
    if args.benchmark == "locomo" and stage == "judge":
        kwargs["response_format"] = {"type": "json_object"}
    try:
        with metering.stage(stage):
            response = client.chat.completions.create(**kwargs)
            meter.assert_healthy()
    finally:
        audit.current = None
    if len(response.choices) != 1:
        raise RuntimeError("Exactly one completion required")
    choice = response.choices[0]
    if choice.finish_reason not in ("stop", "length") or not isinstance(choice.message.content, str) or not choice.message.content.strip():
        raise RuntimeError("Empty/abnormal completion; no fabricated score")
    if not audit.last_response_id:
        raise RuntimeError("No settled audited actual response")
    return {"text": choice.message.content.strip(), "finish_reason": choice.finish_reason,
        "local_request_id": audit.last_response_id, "messages_sha256": canonical(messages),
        "rate_wait_seconds": wait, "output_cap": cap}


def construct_naive(args, runtime, trajectory, identity, folder, records=None):
    """Original incremental loop; keep its fully built layer for direct retrieval."""
    binding = importlib.import_module("naiverag_official" if args.benchmark == "lme" else "locomo_baselines_official")
    config = binding.config(args.embedder, "cuda") if args.benchmark == "lme" else binding.config("NaiveRAG", args.embedder)
    captured = []
    old_mapping = runtime.namespace["MEMORY_LAYERS_MAPPING"]
    def factory(cfg):
        layer = runtime.Layer(cfg)
        captured.append(layer)
        original_add = layer.add_message
        def guarded_add(*positional, **keywords):
            if time.time() >= deadline(args.deadline_utc):
                raise TimeoutError("Construction deadline reached")
            return original_add(*positional, **keywords)
        layer.add_message = guarded_add
        return layer
    runtime.namespace["MEMORY_LAYERS_MAPPING"] = {"NaiveRAG": factory}
    old_cwd = Path.cwd()
    folder.mkdir(parents=True)
    start = time.monotonic()
    callback = binding.preprocessor(records) if records is not None else None
    try:
        os.chdir(folder)
        with binding.no_network():
            kwargs = {"config": config, "rerun": True,
                "dataset_type": "LongMemEval" if args.benchmark == "lme" else "LoCoMo"}
            if callback:
                kwargs["message_preprocessor"] = callback
            stats = runtime.construct("NaiveRAG", identity, trajectory, **kwargs)
        if len(captured) != 1:
            raise RuntimeError("Expected exactly one original NaiveRAG layer")
        layer = captured[0]
        with binding.no_network():
            count = len(records) if records is not None else sum(len(session) for session in trajectory)
            raw = layer.memory_layer.get_all(user_id=identity, limit=count + 1)
            entries = raw.get("results", []) if isinstance(raw, dict) else raw
            fidelity = binding.validate_formatted_entries(entries, records) if records is not None else binding.validate_raw_entries(entries, trajectory)
        # Remove the construction guard closure before handing the built layer
        # back; otherwise its bound add method retains a model through a cycle.
        layer.__dict__.pop("add_message", None)
        return layer, {**fidelity, "stats_as_returned": stats,
            "construction_wall_seconds": time.monotonic() - start,
            "memory_management_LLM_calls": 0, "memory_management_LLM_tokens": 0}
    except BaseException:
        for layer in captured:
            try:
                binding.close_layer(layer)
            finally:
                layer.__dict__.pop("add_message", None)
        raise
    finally:
        runtime.namespace["MEMORY_LAYERS_MAPPING"] = old_mapping
        os.chdir(old_cwd)


def execute(args, p, data, histories):
    admission(args)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "plan.json", p)
    completed, started = [], utc()
    state = {"status": "running", "config_hash": p["config_hash"], "started_at": started,
        "target_QA": p["target_QA"], "completed_QA": 0, "primary_accuracy": None}
    write(args.output / "status.json", state)
    metering = None
    try:
        with environment(args):
            import tiktoken
            from openai import OpenAI
            metering = importlib.import_module("api_meter")
            gate = importlib.import_module("api_global_budget")
            worker = importlib.import_module("run_locomo_baseline_worker")
            encoding = tiktoken.get_encoding("o200k_base")  # Public tokenizer may fetch its cache.
            gate.GlobalBudgetGate(args.output / "global_api_budget.sqlite", args.max_usd).assert_healthy()
            lme = importlib.import_module("fulltext_official")
            naive = importlib.import_module("naiverag_official")
            locomo = importlib.import_module("locomo_baselines_official")
            op = lme.load_official(args.longmemeval_source) if args.benchmark == "lme" else None
            runtime = None
            converted = None
            if args.method == "naiverag":
                binding = naive if args.benchmark == "lme" else locomo
                with binding.no_network():
                    runtime = binding.load_runtime(args.vendor) if args.benchmark == "lme" else binding.load_runtime(args.vendor, args.snap_source)
                    converted = list(runtime.Dataset.read_raw_data(str(args.data)))
                write(args.output / "runtime-provenance.json", runtime.dependency)
            interval = (20 if args.method == "fulltext" else 0) if args.benchmark == "lme" else (10 if args.method == "fulltext" else 5)
            pacer = Pacer(interval)
            audit = worker.Audit(args.output, metering)
            with OpenAI(timeout=300, max_retries=0) as client, audit.installed(), metering.metered_openai(args.output / "api_usage.json", args.max_usd) as meter:
                for index, item in enumerate(histories):
                    hid = item["question_id"] if args.benchmark == "lme" else item["sample_id"]
                    folder = args.output / "histories" / hashlib.sha256(hid.encode()).hexdigest()
                    folder.mkdir(parents=True)
                    layer = None
                    try:
                        if args.method == "naiverag":
                            records = None
                            if args.benchmark == "locomo":
                                records = locomo.formatted_history(item, locomo.load_renderer(args.snap_source, encoding))
                            trajectory, _ = converted[index]
                            layer, construction = construct_naive(args, runtime, trajectory, "user_" + hid, folder / "work", records)
                            write(folder / "construct.json", construction)
                        elif args.benchmark == "locomo":
                            start = time.monotonic()
                            layer = locomo.render_full_context(item, args.snap_source, encoding)
                            write(folder / "context-packet.json", layer)
                            write(folder / "construct.json", {"construction_wall_seconds": time.monotonic() - start,
                                "memory_management_LLM_calls": 0, "memory_management_LLM_tokens": 0,
                                "stored_entry_count": 1, "stored_speech_count": layer["stored_speech_count"]})
                        qa_items = [(None, item)] if args.benchmark == "lme" else locomo.selected_qa(item)
                        for qa_index, qa in qa_items:
                            qid = hid if qa_index is None else f"{hid}:{qa_index}"
                            qfolder = folder / "qas" / ("00000" if qa_index is None else f"{qa_index:05d}")
                            if args.method == "naiverag":
                                binding = naive if args.benchmark == "lme" else locomo
                                with binding.no_network():
                                    entries = layer.retrieve(qa["question"], k=p["top_k"])
                                    if not entries:
                                        raise RuntimeError("Empty original retrieval")
                                    messages = naive.build_qa_messages(args.vendor, qa["question"], entries) if args.benchmark == "lme" else locomo.build_qa_messages(args.vendor, qa["question"], entries)
                            elif args.benchmark == "lme":
                                formatting_begin = time.monotonic()
                                messages = lme.build_fulltext_messages(qa, encoding, official=op)
                                write(folder / "construct.json", {"formatting_wall_seconds": time.monotonic() - formatting_begin,
                                    "memory_management_LLM_calls": 0, "memory_management_LLM_tokens": 0,
                                    "construction_note": "Original benchmark FullText prompt formatting; QA API cost is separate."})
                            else:
                                messages = locomo.build_qa_messages(args.vendor, qa["question"], [{"content": layer["context"], "used_content": layer["context"]}])
                            write(qfolder / "retrieve.json", {"question_id": qid, "messages": messages, "messages_sha256": canonical(messages)})
                            answer = request(args, qid, "qa", messages, client, meter, metering, audit, encoding, pacer)
                            write(qfolder / "qa.json", answer)
                            judge_messages = [{"role": "user", "content": lme.build_judge_prompt(qa, answer["text"], official=op) if args.benchmark == "lme" else locomo.judge_prompt(args.vendor, qa["question"], qa["answer"], answer["text"])}]
                            judged = request(args, qid, "judge", judge_messages, client, meter, metering, audit, encoding, pacer)
                            correct = op.score_parser(judged["text"]) if args.benchmark == "lme" else locomo.parse_judge_label(judged["text"])
                            write(qfolder / "judge.json", {**judged, "correct": correct})
                            completed.append({"question_id": qid, "correct": correct})
                            state.update(completed_QA=len(completed), updated_at=utc())
                            write(args.output / "status.json", state)
                    finally:
                        if args.method == "naiverag" and layer is not None:
                            (naive if args.benchmark == "lme" else locomo).close_layer(layer)
                            layer = None
                summary = meter.summary()
                if summary["successful_requests"] != 2 * p["target_QA"] or summary["unknown_requests"] or summary["in_flight_requests"]:
                    raise RuntimeError("Actual settled requests do not cover every selected QA/judge")
            ids = [row["question_id"] for row in completed]
            expected = [qid for row in p["selection"] for qid in row["question_ids"]]
            if ids != expected:
                raise RuntimeError("Actual unique completion IDs differ from exact selection")
            result = {"status": "complete_selected", "config_hash": p["config_hash"],
                "actual_QA": len(ids), "actual_judged": len(ids), "correct": sum(row["correct"] for row in completed),
                "primary_accuracy": sum(row["correct"] for row in completed) / len(ids),
                "full_benchmark_complete": len(ids) == p["dataset_full_QA"], "rows": completed, "API": summary,
                "new_orchestration_not_archived_result": True}
            write(args.output / "results.json", result)
            state.update(status="complete_selected", primary_accuracy=result["primary_accuracy"], finished_at=utc())
            write(args.output / "status.json", state)
            print(json.dumps({key: value for key, value in result.items() if key != "rows"}, sort_keys=True))
    except BaseException as error:
        state.update(status="infra_failure", error_type=type(error).__name__, updated_at=utc(), primary_accuracy=None,
            recovery="Preserve all requests/responses/fees/stores. No automatic retry or resume.")
        write(args.output / "status.json", state)
        raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--method", choices=("fulltext", "naiverag"), required=True)
    cli.add_argument("--benchmark", choices=("lme", "locomo"), required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--embedder", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--vendor", type=Path, default=ROOT / "vendor/LightMem")
    cli.add_argument("--longmemeval-source", type=Path, default=ROOT / "artifacts/fulltext-sources/LongMemEval-9e0b455f4ef0e2ab8f2e582289761153549043fc")
    cli.add_argument("--snap-source", type=Path, default=ROOT / "vendor/locomo")
    cli.add_argument("--limit", type=int, help="First N whole histories; omit for all")
    cli.add_argument("--max-usd", type=float)
    cli.add_argument("--deadline-utc")
    cli.add_argument("--execute", action="store_true")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    # Keep the output's final component unresolved so a dangling symlink also
    # fails the fresh-directory guard; source inputs can be resolved normally.
    args.output = args.output.absolute()
    for name in ("data", "vendor", "longmemeval_source", "snap_source", "embedder"):
        if getattr(args, name, None) is not None:
            setattr(args, name, getattr(args, name).resolve())
    if args.execute:
        admission(args)
    p, data, histories = plan(args)
    if not args.execute:
        print(json.dumps({"status": "plan_only_no_API_no_models", "plan": p}, indent=2))
        return 0
    execute(args, p, data, histories)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "refused_or_failed", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(2)
