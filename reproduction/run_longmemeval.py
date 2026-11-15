#!/usr/bin/env python3
"""Traceable LongMemEval adapter for the pinned official LightMem implementation.

Default execution is inspection only. A paid run requires --execute, an explicit
question selection and --budget-usd. Completed question/stage files are reused;
an interrupted mutating stage is deliberately NOT automatically replayed, since
upstream's in-memory sensory/short-term buffers cannot be safely reconstructed.
No benchmark calls, model imports or credential reads happen on module import.
"""
from __future__ import annotations

import argparse
import ast
import copy
import concurrent.futures
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace


UPSTREAM_COMMIT = "09b57f75d82cc90148b8c14ab258f2a49a3fae21"
DEFAULT_VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "LightMem"
PHASES = ("construct", "pre-qa", "pre-judge", "clone-post", "offline-update",
          "post-qa", "post-judge")
TASKS = {"single-session-user", "single-session-assistant", "multi-session",
         "temporal-reasoning", "knowledge-update", "single-session-preference"}
PAPER_DATASET_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
PAPER_CORRUPTED_SAMPLES = {74: "e831120c", 183: "ef66a6e5", 278: "gpt4_7ddcf75f",
                           351: "gpt4_78cf46a3", 380: "4d6b87c8"}
PAPER_EXCLUSION_POLICY = {
    "dataset_sha256": PAPER_DATASET_SHA256, "index_base": 0,
    "fixed_samples": [{"dataset_index": index, "question_id": qid}
                      for index, qid in PAPER_CORRUPTED_SAMPLES.items()],
    "reason": "paper_declared_corrupted_sample",
    "source_url": "https://arxiv.org/html/2510.18866v4",
    "source_section": "Appendix D.1: Datasets and Baselines",
    "score_policy": "count_incorrect_in_full_denominator",
    "receipt_location": "dispositions/<question_directory_basename>.json",
    "measured_runtime_policy": "null_not_run; workload contribution zero",
    "normalizers": {"scheduled": 500, "constructed": 495},
}


class InfraFailure(RuntimeError):
    """An infrastructure/protocol failure; never counted as a wrong answer."""


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    """Atomic replacement on the same persistent filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def question_directory(root, question_id):
    readable = re.sub(r"[^A-Za-z0-9_.-]", "_", question_id)[:72] or "question"
    suffix = hashlib.sha256(question_id.encode()).hexdigest()[:12]
    return Path(root) / "questions" / f"{readable}-{suffix}"


def paper_exclusion_path(root, question_id):
    return Path(root) / "dispositions" / (question_directory(root, question_id).name + ".json")


def paper_exclusion_for(dataset_index, item, dataset_sha256):
    """Predeclared paper policy, activated only for the exact frozen release."""
    if dataset_sha256 != PAPER_DATASET_SHA256:
        return False
    qid = item["question_id"]
    expected = PAPER_CORRUPTED_SAMPLES.get(dataset_index)
    if expected is not None and expected != qid:
        raise InfraFailure("Paper-corrupted index/question ID mapping differs from the frozen release")
    if qid in PAPER_CORRUPTED_SAMPLES.values() and expected != qid:
        raise InfraFailure("Paper-corrupted question is at an unexpected dataset index")
    return expected is not None


def exclusion_receipt(dataset_index, question_id, config_hash, recorded_at):
    return {"schema_version": 1, "status": "paper_excluded", "config_hash": config_hash,
            "dataset_sha256": PAPER_DATASET_SHA256, "dataset_index": dataset_index,
            "question_id": question_id, "reason": PAPER_EXCLUSION_POLICY["reason"],
            "source_url": PAPER_EXCLUSION_POLICY["source_url"],
            "source_section": PAPER_EXCLUSION_POLICY["source_section"],
            "score_policy": PAPER_EXCLUSION_POLICY["score_policy"],
            "score": {"pre": False, "post": False}, "actual_judged": False, "api_requests": 0,
            "measured_runtime_seconds": {"construct": None, "offline_update": None},
            "workload_contribution": {"construction_seconds": 0, "update_seconds": 0,
                                      "input_tokens": 0, "output_tokens": 0, "api_calls": 0},
            "recorded_at": recorded_at}


def validate_paper_exclusion(receipt, dataset_index, question_id, config_hash, dataset_sha256):
    if not paper_exclusion_for(dataset_index, {"question_id": question_id}, dataset_sha256):
        raise InfraFailure("Exclusion is not in the frozen paper-corrupted whitelist")
    if (not isinstance(receipt, dict) or not isinstance(receipt.get("recorded_at"), str)
            or not receipt["recorded_at"]
            or receipt != exclusion_receipt(dataset_index, question_id, config_hash, receipt["recorded_at"])):
        raise InfraFailure("Paper-exclusion receipt was changed or does not match its frozen identity/policy")
    # Equality alone would accept 0 in place of False (or vice versa).
    if (receipt["actual_judged"] is not False or receipt["score"]["pre"] is not False
            or receipt["score"]["post"] is not False or type(receipt["api_requests"]) is not int
            or any(type(value) is not int for value in receipt["workload_contribution"].values())):
        raise InfraFailure("Paper-exclusion receipt has invalid types")
    return True


def record_paper_exclusion(root, dataset_index, item, config_hash, dataset_sha256):
    qid = item["question_id"]
    if question_directory(root, qid).exists():
        raise InfraFailure("Executed/partial history artifacts cannot be replaced by a paper-exclusion receipt")
    path = paper_exclusion_path(root, qid)
    if path.exists():
        receipt = read_json(path)
    else:
        receipt = exclusion_receipt(dataset_index, qid, config_hash, now())
        validate_paper_exclusion(receipt, dataset_index, qid, config_hash, dataset_sha256)
        write_json(path, receipt)
    validate_paper_exclusion(receipt, dataset_index, qid, config_hash, dataset_sha256)
    return receipt


def load_dataset(path):
    data = read_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError("--data must contain a nonempty LongMemEval JSON array")
    seen = set()
    required = {"question_id", "question_type", "question", "answer", "question_date",
                "haystack_sessions", "haystack_dates"}
    for index, item in enumerate(data):
        if not isinstance(item, dict) or required - item.keys():
            raise ValueError(f"Invalid LongMemEval row at dataset index {index}")
        qid = item["question_id"]
        if not isinstance(qid, str) or not qid or qid in seen:
            raise ValueError(f"Missing/duplicate question_id at dataset index {index}")
        seen.add(qid)
        if item["question_type"] not in TASKS:
            raise ValueError(f"Unsupported question_type at dataset index {index}")
        if len(item["haystack_sessions"]) != len(item["haystack_dates"]):
            raise ValueError(f"Unequal history/date counts at dataset index {index}")
    return data


def select_questions(data, ids=None, limit=None):
    """Preserve dataset order and never choose questions by answers or success."""
    if ids:
        requested = [qid for token in ids for qid in token.split(",") if qid]
        if len(set(requested)) != len(requested):
            raise ValueError("--ids contains duplicate question IDs")
        unknown = set(requested) - {item["question_id"] for item in data}
        if unknown:
            raise ValueError("Unknown question IDs: " + ", ".join(sorted(unknown)))
        return [(i, item) for i, item in enumerate(data)
                if item["question_id"] in set(requested)]
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    return list(enumerate(data))[:limit]


def history_turns(sessions, dates):
    """Author's pairing and final-flush policy; accepts history only, never QA.

    Copy only role/content from haystack messages. Dropped initial messages,
    odd tails, and invalid pairs are exposed in the audit rather than silently
    changing which information was passed to the official core.
    """
    if len(sessions) != len(dates):
        raise ValueError("History/date counts differ")
    turns, audit = [], {"sessions": len(sessions), "trimmed_leading_messages": 0,
                        "unpaired_tail_messages": 0, "invalid_pairs": 0}
    for session_index, (session, timestamp) in enumerate(zip(sessions, dates)):
        messages = [{"role": msg["role"], "content": msg["content"]}
                    for msg in session]
        while messages and messages[0]["role"] != "user":
            messages.pop(0)
            audit["trimmed_leading_messages"] += 1
        audit["unpaired_tail_messages"] += len(messages) % 2
        pair_count = len(messages) // 2
        for pair_index in range(pair_count):
            pair = messages[2 * pair_index:2 * pair_index + 2]
            if [m["role"] for m in pair] != ["user", "assistant"]:
                audit["invalid_pairs"] += 1
                continue
            for message in pair:
                message["time_stamp"] = timestamp
            is_last = session_index == len(sessions) - 1 and pair_index == pair_count - 1
            turns.append((pair, is_last))
    audit["valid_turns"] = len(turns)
    audit["official_final_flush_reached"] = bool(turns and turns[-1][1])
    if not turns:
        raise InfraFailure("History has no valid user-assistant turn pairs")
    # Upstream does not add a fallback flush when the final session becomes
    # empty after trimming. Preserve that behavior and expose it in the audit.
    return turns, audit


def official_judge_functions(vendor):
    """Compile ONLY upstream prompt/parser definitions (not top-level execution).

    The rest of upstream's experiment also contains a Python 3.12-only f-string;
    parsing the prefix works under the supported Python 3.11 runtime.
    """
    source_path = Path(vendor) / "experiments/longmemeval/run_lightmem_gpt.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split("\nclass LLMModel:", 1)[0]
    wanted = {"get_anscheck_prompt", "true_or_false"}
    functions = [node for node in ast.parse(prefix).body
                 if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if {node.name for node in functions} != wanted:
        raise InfraFailure("Cannot locate pinned upstream judge functions")
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source_path), "exec"), namespace)
    return namespace["get_anscheck_prompt"], namespace["true_or_false"]


def memory_config(args, store, collection):
    """Config excludes credentials; the SDK obtains the key from environment."""
    return {
        "pre_compress": True,
        "pre_compressor": {"model_name": "llmlingua-2", "configs": {
            "llmlingua_config": {"model_name": args.llmlingua_model,
                                 "device_map": args.device, "use_llmlingua2": True},
            "compress_config": {"instruction": "", "rate": args.r, "target_token": -1}}},
        "topic_segment": True, "precomp_topic_shared": True,
        "topic_segmenter": {"model_name": "llmlingua-2"},
        "messages_use": "user_only", "metadata_generate": True, "text_summary": True,
        "memory_manager": {"model_name": "openai", "configs": {
            "model": args.model, "max_tokens": 16000}},
        "extract_threshold": 0.1, "index_strategy": "embedding",
        "text_embedder": {"model_name": "huggingface", "configs": {
            "model": args.embedding_model, "embedding_dims": 384,
            "model_kwargs": {"device": args.device}}},
        "retrieve_strategy": "embedding",
        "embedding_retriever": {"model_name": "qdrant", "configs": {
            "collection_name": collection, "embedding_model_dims": 384,
            "path": str(store), "on_disk": True}},
        "update": "offline", "history_db_path": str(store.parent / "history.db"),
        "kv_cache_path": str(store.parent / "kv_cache.db"),
        "logging": {"level": "WARNING", "console_enabled": True, "file_enabled": False},
    }


def capture_failures(memory):
    """Upstream catches extraction exceptions / ignores executor.map exceptions.

    Wrapping object methods records those failures without changing successful
    algorithm calls, so an empty memory DB is not mistaken for scientific output.
    """
    failures, lock = [], threading.Lock()

    def guard(obj, name, validate_json=False):
        original = getattr(obj, name)

        def wrapped(*args, **kwargs):
            try:
                value = original(*args, **kwargs)
                if validate_json and kwargs.get("response_format", {}).get("type") == "json_object":
                    json.loads(value[0])
                return value
            except Exception as error:
                with lock:
                    failures.append({"component": name, "error_type": type(error).__name__})
                raise
        setattr(obj, name, wrapped)

    guard(memory.manager, "generate_response", validate_json=True)
    guard(memory.manager, "_call_update_llm")
    compressor = getattr(memory, "compressor", None)
    if compressor is not None:
        guard(compressor.inner_compressor, "compress_prompt")
    for name in ("get_all", "search", "update", "delete", "insert", "exists"):
        if hasattr(memory.embedding_retriever, name):
            guard(memory.embedding_retriever, name)
    return failures


@contextmanager
def opened_memory(args, store, collection, *, construction=False):
    from openai import OpenAI
    import lightmem.memory.lightmem as core
    # Upstream globals otherwise make topic numbering depend on prior questions.
    core.GLOBAL_TOPIC_IDX = 0
    core.GLOBAL_LAST_SUMMARY_TIME = None
    config = memory_config(args, store, collection)
    if not construction:
        # Retrieval and update never invoke these models. Avoid loading unused
        # BERT weights every time an already constructed store is reopened.
        config.update(pre_compress=False, topic_segment=False, precomp_topic_shared=False)
    memory = core.LightMemory.from_config(config)
    memory.shortmem_buffer_manager.max_tokens = args.th
    assert memory.shortmem_buffer_manager.max_tokens == args.th
    assert memory.config.messages_use == "user_only"
    if construction:
        assert memory.compressor.config.compress_config["rate"] == args.r
    assert memory.embedding_retriever.on_disk is True
    # Disable hidden SDK retries, and use normal TLS validation instead of the
    # upstream manager's httpx.Client(verify=False). The model settings stay intact.
    old_client = memory.manager.client
    memory.manager.client = OpenAI(max_retries=0, timeout=args.timeout)
    old_client.close()
    failures = capture_failures(memory)
    # Upstream does not consume executor.map iterators, hiding worker exceptions.
    # Replace only its module reference, preserving the successful task ordering.
    class CheckedExecutor(concurrent.futures.ThreadPoolExecutor):
        def map(self, *map_args, **map_kwargs):
            return iter(list(super().map(*map_args, **map_kwargs)))

    original_concurrent = core.concurrent
    core.concurrent = SimpleNamespace(futures=SimpleNamespace(ThreadPoolExecutor=CheckedExecutor))
    try:
        yield memory, failures
    finally:
        core.concurrent = original_concurrent
        memory.embedding_retriever.client.close()
        memory.manager.client.close()
        del memory
        gc.collect()


def ensure_clean(failures):
    if failures:
        names = sorted({failure["error_type"] for failure in failures})
        raise InfraFailure("Upstream swallowed operation failures: " + ", ".join(names))


def run_stage(folder, name, config_hash, action, *, mutating=False, assert_healthy=None):
    path = folder / (name + ".json")
    if path.exists():
        existing = read_json(path)
        if existing.get("config_hash") != config_hash:
            raise InfraFailure("Stage configuration hash mismatch")
        if existing.get("status") == "complete":
            return existing
        # No implicit retries: an uncertain API response may already be billed.
        raise InfraFailure(f"{name} previously {existing.get('status')}; inspect its artifact before explicit recovery")
    started = {"stage": name, "status": "in_progress", "started_at": now(),
               "config_hash": config_hash, "mutating": mutating}
    write_json(path, started)
    begin = time.monotonic()
    try:
        from api_meter import stage
        with stage(name):
            result = action()
            if assert_healthy is not None:
                assert_healthy()
        completed = {**started, "status": "complete", "completed_at": now(),
                     "wall_seconds": time.monotonic() - begin, "result": result}
        write_json(path, completed)
        return completed
    except BaseException as error:
        write_json(path, {**started, "status": "infra_failure", "failed_at": now(),
                          "wall_seconds": time.monotonic() - begin,
                          "error_type": type(error).__name__,
                          "recovery": "No automatic replay. Preserve artifacts and API ledger; review before retry."})
        raise


def require_stage(folder, name, config_hash):
    path = folder / (name + ".json")
    if not path.exists():
        raise InfraFailure(f"Prerequisite stage missing: {name}")
    record = read_json(path)
    if record.get("config_hash") != config_hash or record.get("status") != "complete":
        raise InfraFailure(f"Prerequisite stage is not complete: {name}")
    return record


def construct(args, folder, collection, turns, audit):
    store = folder / "pre_store"
    if store.exists():
        raise InfraFailure("Existing pre_store without completion marker; refusing reconstruction")
    with opened_memory(args, store, collection, construction=True) as (memory, failures):
        start = time.monotonic()
        add_calls = 0
        for index, (messages, final) in enumerate(turns):
            result = memory.add_memory(messages=copy.deepcopy(messages),
                                       force_segment=final, force_extract=final)
            ensure_clean(failures)
            add_calls += result.get("api_call_nums", 0)
            write_json(folder / "construct_progress.json", {
                "turns_consumed": index + 1, "total_turns": len(turns),
                "api_call_nums": add_calls, "updated_at": now(),
                "resume_supported": False})
        seconds = time.monotonic() - start
        ensure_clean(failures)
        entries = memory.embedding_retriever.get_all()
        write_json(folder / "pre_entries.json", entries)
        sensory = memory.senmem_buffer_manager
        short_term = memory.shortmem_buffer_manager
        residual = {"sensory_messages": len(sensory.buffer),
                    "sensory_pending_messages": len(sensory.big_buffer),
                    "sensory_user_tokens": sensory.token_count,
                    "short_term_segments": len(short_term.buffer),
                    "short_term_user_tokens": short_term.token_count}
        return {"construction_seconds_excluding_model_init": seconds,
                "entry_count": len(entries), "token_stats": dict(memory.token_stats),
                "effective_r": memory.compressor.config.compress_config["rate"],
                "effective_th": memory.shortmem_buffer_manager.max_tokens,
                "history_audit": audit, "residual_buffers": residual,
                "swallowed_failures": failures}


def qa(args, folder, collection, item, variant):
    with opened_memory(args, folder / f"{variant}_store", collection) as (memory, failures):
        memories = memory.retrieve(item["question"], limit=20)
        ensure_clean(failures)
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content":
                 f"Question time:{item['question_date']} and question:{item['question']}\n"
                 "Please answer the question based on the following memories: " + "\n".join(memories)}]
    # Persist retrieved context before sending the request for independent audit.
    write_json(folder / f"{variant}_retrieval.json", {"question_id": item["question_id"],
                                                       "limit": 20, "memories": memories})
    answer = call_chat(args, messages)
    return {"question_id": item["question_id"], "response": answer,
            "retrieval_count": len(memories), "retrieval_limit": 20}


def call_chat(args, messages):
    from openai import OpenAI
    with OpenAI(max_retries=0, timeout=args.timeout) as client:
        completion = client.chat.completions.create(
            model=args.model, messages=messages, max_tokens=2000,
            temperature=0.0, top_p=0.8, stream=False)
    answer = completion.choices[0].message.content
    if not isinstance(answer, str) or not answer.strip():
        raise InfraFailure("Empty model response")
    return answer


def judge(args, folder, item, variant, config_hash, prompt_function, official_parser):
    answer = require_stage(folder, f"{variant}-qa", config_hash)["result"]["response"]
    prompt = prompt_function(item["question_type"], item["question"], item["answer"],
                             answer, abstention="abs" in item["question_id"])
    raw = call_chat(args, [{"role": "user", "content": prompt}])
    # Preserve upstream score; unexpected judge formatting is a separate failure,
    # not an implicit "incorrect" as in the upstream permissive fallback.
    head = re.match(r"^\s*(yes|no|y|n)\b", raw, re.IGNORECASE)
    result = {"question_id": item["question_id"], "question_type": item["question_type"],
              "response": raw, "judge_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
              "official_parser_correct": bool(official_parser(raw)),
              "valid_yes_no": bool(head)}
    write_json(folder / f"{variant}_judge_response.json", result)
    if not head:
        raise InfraFailure("Judge did not return a valid yes/no response; raw response preserved")
    result["correct"] = bool(official_parser(raw))
    return result


def clone_post(folder):
    source, destination = folder / "pre_store", folder / "post_store"
    if not source.is_dir() or destination.exists():
        raise InfraFailure("Cannot clone missing pre_store or overwrite existing post_store")
    # All Qdrant clients have been closed before this filesystem snapshot.
    shutil.copytree(source, destination)
    return {"source": "pre_store", "destination": "post_store"}


def offline_update(args, folder, collection):
    with opened_memory(args, folder / "post_store", collection) as (memory, failures):
        before = len(memory.embedding_retriever.get_all())
        start = time.monotonic()
        memory.construct_update_queue_all_entries(top_k=20, keep_top_n=10,
                                                  max_workers=args.update_workers)
        ensure_clean(failures)
        memory.offline_update_all_entries(score_threshold=0.8,
                                          max_workers=args.update_workers)
        ensure_clean(failures)
        seconds = time.monotonic() - start
        entries = memory.embedding_retriever.get_all()
        write_json(folder / "post_entries.json", entries)
        return {"offline_update_seconds_excluding_model_init": seconds,
                "entry_count_before": before, "entry_count_after": len(entries),
                "token_stats": dict(memory.token_stats), "score_threshold": 0.8,
                "top_k": 20, "keep_top_n": 10, "max_workers": args.update_workers,
                "swallowed_failures": failures}


def aggregate(root, selected, dataset_size, config_hash, *, dataset_sha256=None):
    if dataset_sha256 is None and (Path(root) / "protocol.json").exists():
        dataset_sha256 = read_json(Path(root) / "protocol.json")["protocol"]["dataset_sha256"]
    results = {"config_hash": config_hash, "dataset_question_count": dataset_size,
               "selected_question_count": len(selected),
               "selected_ids": [item["question_id"] for _, item in selected],
               "subset_is_pilot": len(selected) != dataset_size, "variants": {}}
    for variant in ("pre", "post"):
        correct, judged, excluded, failures, pending, per_type = 0, 0, 0, [], [], {}
        for _, item in selected:
            task = per_type.setdefault(item["question_type"],
                                       {"correct": 0, "judged": 0, "paper_excluded": 0, "target_denominator": 0})
            task["target_denominator"] += 1
        for index, item in selected:
            folder = question_directory(root, item["question_id"])
            receipt_path = paper_exclusion_path(root, item["question_id"])
            if paper_exclusion_for(index, item, dataset_sha256):
                if folder.exists():
                    raise InfraFailure("Paper-excluded identity also has execution artifacts")
                if not receipt_path.exists():
                    pending.append(item["question_id"])
                    continue
                validate_paper_exclusion(read_json(receipt_path), index, item["question_id"], config_hash, dataset_sha256)
                excluded += 1
                per_type[item["question_type"]]["paper_excluded"] += 1
                continue
            if receipt_path.exists():
                raise InfraFailure("Unexpected exclusion receipt for a regular history")
            files = [folder / f"{name}.json" for name in PHASES
                     if name in ({"construct", "pre-qa", "pre-judge"} if variant == "pre"
                                 else {"construct", "clone-post", "offline-update", "post-qa", "post-judge"})]
            failed = [read_json(path)["stage"] for path in files
                      if path.exists() and read_json(path).get("status") != "complete"]
            if failed:
                failures.append({"question_id": item["question_id"], "stages": failed})
                continue
            path = folder / f"{variant}-judge.json"
            if (not path.exists() or read_json(path).get("status") != "complete"
                    or any(not file.exists() for file in files)):
                pending.append(item["question_id"])
                continue
            result = read_json(path)["result"]
            judged += 1
            correct += int(result["correct"])
            task = per_type[item["question_type"]]
            task["judged"] += 1
            task["correct"] += int(result["correct"])
        accounted = judged + excluded
        complete = accounted == len(selected) and not failures
        for task in per_type.values():
            task["accounted"] = task["judged"] + task["paper_excluded"]
            task["accuracy"] = (task["correct"] / task["target_denominator"]
                                if task["accounted"] == task["target_denominator"] else None)
        results["variants"][variant] = {
            "correct": correct, "judged": judged, "actual_judged": judged,
            "paper_excluded": excluded, "accounted": accounted, "scored": accounted,
            "target_denominator": len(selected),
            "complete_selected_coverage": complete,
            "accuracy": correct / len(selected) if complete else None,
            "partial_judged_accuracy": correct / judged if judged else None,
            "infra_failures": failures, "pending_ids": pending, "by_question_type": per_type,
            "full_input_dataset_complete": complete and len(selected) == dataset_size,
            # Executing every row of an arbitrary input file cannot establish
            # that the paper's released dataset/setting has been reproduced.
            "paper_reproduction_complete": False,
            "paper_comparison_requires_frozen_dataset_and_protocol_review": True}
    write_json(Path(root) / "summary.json", results)
    return results


def frozen_protocol(args, selected, dataset_size):
    source_paths = ["src/lightmem/memory/lightmem.py", "src/lightmem/memory/prompts.py",
                    "src/lightmem/factory/memory_manager/openai.py",
                    "src/lightmem/factory/pre_compressor/llmlingua_2.py",
                    "src/lightmem/factory/topic_segmenter/llmlingua_2.py",
                    "src/lightmem/factory/memory_buffer/short_term_memory.py",
                    "src/lightmem/factory/retriever/embeddingretriever/qdrant.py",
                    "experiments/longmemeval/run_lightmem_gpt.py"]
    metadata_names = ("config.json", "tokenizer_config.json", "modules.json",
                      "sentence_bert_config.json", "config_sentence_transformers.json", "1_Pooling/config.json")
    metadata_hashes = {}
    for name, location in (("compressor", args.llmlingua_model), ("embedder", args.embedding_model)):
        location = Path(location)
        metadata_hashes[name] = {relative: sha256_file(location / relative)
                                 for relative in metadata_names if (location / relative).is_file()}
    protocol = {"schema_version": 1, "upstream_commit_target": UPSTREAM_COMMIT,
                "source_hashes": {path: sha256_file(args.vendor / path) for path in source_paths},
                "adapter_sha256": sha256_file(__file__), "dataset_sha256": sha256_file(args.data),
                "dataset_question_count": dataset_size,
                "selection": [{"dataset_index": i, "question_id": row["question_id"]}
                              for i, row in selected],
                "r": args.r, "th": args.th, "model": args.model,
                "llmlingua_model": args.llmlingua_model, "embedding_model": args.embedding_model,
                "local_model_metadata_sha256": metadata_hashes,
                "device": args.device, "messages_use": "user_only", "retrieval_limit": 20,
                "update_score_threshold": 0.8, "update_workers": args.update_workers,
                "queue_top_k": 20, "queue_keep_top_n": 10,
                "qa_judge": {"max_tokens": 2000, "temperature": 0, "top_p": 0.8},
                "memory_manager": {"max_tokens": 16000, "temperature": 0.1, "top_p": 0.1},
                "paper_exclusion_policy": copy.deepcopy(PAPER_EXCLUSION_POLICY),
                "implementation_clarifications": [
                    "Explicit r in compress_config.rate; explicit th on shortmem_buffer_manager.max_tokens",
                    "on_disk=True prevents upstream Qdrant deletion on reopen",
                    "No hidden retries; TLS verification enabled; API failures distinguished from incorrect",
                    "Question and gold answer excluded from history construction arguments",
                    "Preserve upstream final-session flush rule, including unflushed residual buffers when the last session is empty after trimming; record residual counts",
                    "Only the exact frozen file's five paper-declared corrupted IDs receive non-execution receipts and incorrect scores; no fake stages or judges",
                    "Report scheduled-500 and actually constructed-495 efficiency normalizers; excluded measured runtime is null with zero workload contribution",
                    "Official prompt functions extracted without executing experiment top level",
                    "Reset global topic counters independently for every question",
                    "Consume upstream executor.map results to surface worker exceptions",
                    "Do not initialize unused compressor/segmenter when reopening for QA or offline update",
                    "Completed stages reused; incomplete mutating stages require manual reviewed recovery"],
                "status": "protocol_only_not_experimental_results"}
    # Selection is independently frozen for every invocation, allowing a full
    # run to reuse the first pilot question's already completed stages.
    settings = {key: value for key, value in protocol.items() if key != "selection"}
    return protocol, canonical_hash(settings)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--ids", nargs="+", help="Question IDs; comma separators also accepted")
    choice.add_argument("--limit", type=int, help="First N questions in immutable dataset order")
    choice.add_argument("--all-questions", action="store_true", help="Explicitly select every dataset question")
    cli.add_argument("--r", type=float, required=True)
    cli.add_argument("--th", type=int, required=True)
    cli.add_argument("--model", default="gpt-4o-mini-2024-07-18")
    cli.add_argument("--llmlingua-model", required=True)
    cli.add_argument("--embedding-model", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--vendor", type=Path, default=DEFAULT_VENDOR)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--stage", choices=("inspect", "all", "aggregate") + PHASES, default="inspect")
    cli.add_argument("--execute", action="store_true", help="Authorize this explicit, budgeted invocation")
    cli.add_argument("--budget-usd", type=float, help="Nominal API spend ceiling across this output ledger")
    cli.add_argument("--update-workers", type=int, default=5)
    cli.add_argument("--timeout", type=float, default=120)
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    if not 0 < args.r <= 1 or args.th < 1 or args.update_workers < 1:
        raise ValueError("Require 0 < r <= 1, th >= 1, update-workers >= 1")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Timeout must be finite and positive")
    if not (args.ids or args.limit is not None or args.all_questions):
        raise ValueError("Explicit --ids, --limit, or --all-questions is required (no default full run)")
    args.vendor = args.vendor.resolve()
    args.data = args.data.resolve()
    args.output = args.output.resolve()
    data = load_dataset(args.data)
    selected = select_questions(data, args.ids, args.limit)
    protocol, config_hash = frozen_protocol(args, selected, len(data))
    # Validate all selected history before the first model import or API request.
    history = {item["question_id"]: history_turns(item["haystack_sessions"], item["haystack_dates"])
               for index, item in selected
               if not paper_exclusion_for(index, item, protocol["dataset_sha256"])}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path).get("config_hash") != config_hash:
        raise InfraFailure("Output directory belongs to a different frozen protocol; use a new --output")
    write_json(protocol_path, {"config_hash": config_hash, "protocol": protocol})
    selection = {"config_hash": config_hash, "selection": protocol["selection"],
                 "target_denominator": len(selected), "dataset_denominator": len(data)}
    write_json(args.output / "selections" / (canonical_hash(selection) + ".json"), selection)
    if args.stage == "inspect":
        print(json.dumps({"status": "inspection_only", "config_hash": config_hash,
                          "selected_questions": len(selected), "dataset_questions": len(data),
                          "paper_exclusions_planned": len(selected) - len(history)}, sort_keys=True))
        return 0
    if args.stage == "aggregate":
        aggregate(args.output, selected, len(data), config_hash)
        return 0
    if not args.execute or args.budget_usd is None or not math.isfinite(args.budget_usd) or args.budget_usd <= 0:
        raise ValueError("Paid phases require --execute and positive finite --budget-usd")
    if not os.getenv("OPENAI_API_KEY"):
        raise InfraFailure("OPENAI_API_KEY must be present in the environment; do not put it in CLI arguments")
    if os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE"):
        raise InfraFailure("Clear provider routing overrides for the frozen direct OpenAI protocol")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(args.vendor / "src"))
    from api_meter import metered_openai
    prompt_function, official_parser = official_judge_functions(args.vendor)
    phases = PHASES if args.stage == "all" else (args.stage,)
    failed = False
    with metered_openai(args.output / "api_usage.json", args.budget_usd) as meter:
        for index, item in selected:
            folder = question_directory(args.output, item["question_id"])
            try:
                if paper_exclusion_for(index, item, protocol["dataset_sha256"]):
                    record_paper_exclusion(args.output, index, item, config_hash, protocol["dataset_sha256"])
                    meter.assert_healthy()
                    print(json.dumps({"question_id": item["question_id"], "dataset_index": index,
                                      "status": "paper_excluded", "actual_judged": False,
                                      "api_requests": 0}, sort_keys=True), flush=True)
                    continue
                if paper_exclusion_path(args.output, item["question_id"]).exists():
                    raise InfraFailure("A regular history has an unexpected exclusion receipt")
                folder.mkdir(parents=True, exist_ok=True)
                collection = "lme_" + hashlib.sha256(item["question_id"].encode()).hexdigest()[:24]
                turns, audit = history[item["question_id"]]
                for phase in phases:
                    if phase == "construct":
                        action = lambda: construct(args, folder, collection, turns, audit)
                    elif phase in ("pre-qa", "post-qa"):
                        variant = phase.split("-")[0]
                        require_stage(folder, "construct" if variant == "pre" else "offline-update", config_hash)
                        action = lambda: qa(args, folder, collection, item, variant)
                    elif phase in ("pre-judge", "post-judge"):
                        variant = phase.split("-")[0]
                        action = lambda: judge(args, folder, item, variant, config_hash, prompt_function, official_parser)
                    elif phase == "clone-post":
                        require_stage(folder, "construct", config_hash)
                        action = lambda: clone_post(folder)
                    else:
                        require_stage(folder, "clone-post", config_hash)
                        action = lambda: offline_update(args, folder, collection)
                    run_stage(folder, phase, config_hash, action,
                              mutating=phase in ("construct", "clone-post", "offline-update"),
                              assert_healthy=meter.assert_healthy)
                    print(json.dumps({"question_id": item["question_id"], "stage": phase,
                                      "status": "complete"}, sort_keys=True), flush=True)
            except Exception as error:
                failed = True
                # Error messages can contain provider URLs/headers; record type only.
                print(json.dumps({"question_id": item["question_id"], "status": "infra_failure",
                                  "error_type": type(error).__name__}, sort_keys=True), file=sys.stderr, flush=True)
                break  # Conservative: do not spend on the next history after any failure.
            finally:
                aggregate(args.output, selected, len(data), config_hash)
    return 2 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, InfraFailure) as error:
        # Locally constructed validation messages contain no credentials.
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2)
