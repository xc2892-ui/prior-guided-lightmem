#!/usr/bin/env python3
"""Budgeted, resumable GPT-only LoCoMo adapter for the pinned LightMem release.

The default is inspection. Select histories explicitly; paid stages additionally
require --execute and --budget-usd. Each history is built once for all its QA.
Completed QA transactions resume individually; uncertain calls and interrupted
mutating stages are never silently repeated. No SDK/model import or credential
read occurs on module import.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_longmemeval as common

InfraFailure = common.InfraFailure
write_json, read_json = common.write_json, common.read_json
canonical_hash, sha256_file = common.canonical_hash, common.sha256_file
run_stage, require_stage, now = common.run_stage, common.require_stage, common.now
UPSTREAM_COMMIT, DEFAULT_VENDOR = common.UPSTREAM_COMMIT, common.DEFAULT_VENDOR
DATASET_COMMIT = "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"
DATASET_BLOB = "d95b872480b413d935821fdc3c84f8a8f5f29e73"
DATASET_URL = f"https://raw.githubusercontent.com/snap-research/locomo/{DATASET_COMMIT}/data/locomo10.json"
MODEL_REVISIONS = {
    "compressor": "5f0c82792b7ea14c6484e015b6a072009496b7f2",
    "embedder": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}
CATEGORY_COUNTS = {1: 282, 2: 321, 3: 96, 4: 841, 5: 446}
CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
PHASES = ("construct", "snapshot-pre", "clone-post", "offline-update",
          "post-retrieve", "post-qa", "post-judge")
RESUMABLE_PHASES = {"post-retrieve", "post-qa", "post-judge"}
OUTPUT_CAP = 16384  # Engineering adaptation: upstream QA/judge omit an output cap.
_BASE_MEMORY_CONFIG = common.memory_config


def load_dataset(path):
    data = read_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError("LoCoMo data must be a nonempty JSON array")
    seen = set()
    for index, item in enumerate(data):
        if not isinstance(item, dict) or not {"sample_id", "conversation", "qa"} <= item.keys():
            raise ValueError(f"Invalid LoCoMo history at index {index}")
        sid = item["sample_id"]
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError("Missing or duplicate LoCoMo sample_id")
        seen.add(sid)
        if not isinstance(item["conversation"], dict) or not isinstance(item["qa"], list):
            raise ValueError("Invalid conversation/QA container")
        for qa in item["qa"]:
            if not isinstance(qa, dict) or not isinstance(qa.get("question"), str):
                raise ValueError("LoCoMo question must be text")
            if type(qa.get("category")) is not int or qa["category"] not in CATEGORY_COUNTS:
                raise ValueError("LoCoMo categories must be integer labels 1 through 5")
            if qa["category"] in CATEGORIES and "answer" not in qa:
                raise ValueError("Non-adversarial QA lacks an answer")
    return data


def select_histories(data, ids=None, limit=None):
    if ids:
        requested = [sid for token in ids for sid in token.split(",") if sid]
        if len(requested) != len(set(requested)):
            raise ValueError("Duplicate --ids")
        if set(requested) - {item["sample_id"] for item in data}:
            raise ValueError("Unknown LoCoMo sample_id")
        return [(i, row) for i, row in enumerate(data) if row["sample_id"] in set(requested)]
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    return list(enumerate(data))[:limit]


def selected_qa(item, limit=None):
    # Original array indices are stable identities even for duplicate questions.
    result = [(i, qa) for i, qa in enumerate(item["qa"]) if qa["category"] in CATEGORIES]
    return result[:limit]


def history_turns(conversation):
    """Official LoCoMo representation: speech + empty assistant, both speakers.

    Accepts only the conversation object. Gold answers, observations, summaries,
    and evidence annotations cannot enter memory construction through this API.
    """
    speakers = [conversation.get("speaker_a"), conversation.get("speaker_b")]
    if any(not isinstance(s, str) or not s for s in speakers) or speakers[0] == speakers[1]:
        raise InfraFailure("History requires two distinct named speakers")
    keys = sorted((key for key in conversation if re.fullmatch(r"session_\d+", key)),
                  key=lambda key: int(key.split("_")[1]))
    turns, captions = [], 0
    for key in keys:
        session = conversation[key]
        if not isinstance(session, list) or not session:
            raise InfraFailure("Empty/malformed session would defeat the official final flush")
        raw_time = conversation.get(key + "_date_time", "")
        try:
            timestamp = datetime.strptime(raw_time.strip("()"), "%I:%M %p on %d %B, %Y").strftime("%Y-%m-%d %H:%M:%S")
        except (ValueError, TypeError, AttributeError):
            raise InfraFailure("Unsupported LoCoMo session timestamp") from None
        for speech in session:
            if not isinstance(speech, dict) or speech.get("speaker") not in speakers or not isinstance(speech.get("text"), str):
                raise InfraFailure("Malformed speech or unexpected speaker")
            speaker = speech["speaker"]
            content = speech["text"]
            caption = speech.get("blip_caption")
            if caption:
                content += f" (image description: {caption})"
                captions += 1
            fields = {"speaker_id": "speaker_a" if speaker == speakers[0] else "speaker_b",
                      "speaker_name": speaker, "time_stamp": timestamp}
            turns.append(([{"role": "user", "content": content, **fields},
                           {"role": "assistant", "content": "", **fields}], False))
    if not turns:
        raise InfraFailure("Empty history")
    turns[-1] = (turns[-1][0], True)
    return turns, {"sessions": len(keys), "speech_turns": len(turns),
                   "image_captions": captions, "speaker_names": speakers,
                   "official_final_flush_reached": True,
                   "history_sha256": canonical_hash(turns)}


def official_components(vendor, *, retrieval=False):
    """Extract named constants/functions/classes; never execute experiment modules."""
    experiment = Path(vendor) / "experiments/locomo"
    constants = {}
    for filename, names in (("prompts.py", {"METADATA_GENERATE_PROMPT_locomo", "ANSWER_PROMPT"}),
                            ("llm_judge.py", {"ACCURACY_PROMPT"})):
        for node in ast.parse((experiment / filename).read_text()).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in names:
                        constants[target.id] = ast.literal_eval(node.value)
        if names - constants.keys():
            raise InfraFailure("Required pinned LoCoMo prompt missing")
    namespace = {**constants, "datetime": datetime, "List": List, "Dict": Dict,
                 "Any": Any, "Optional": Optional, "logger": logging.getLogger(__name__)}
    definitions = (("retrievers.py", {"format_related_memories"}),
                   ("search_locomo.py", {"build_prompt_with_speaker_memories"}),
                   ("llm_judge.py", {"extract_json"}))
    if retrieval:
        import numpy as np
        namespace["np"] = np
        definitions = (("retrievers.py", {"format_related_memories", "VectorRetriever"}),) + definitions[1:]
    namespace["re"] = re
    for filename, names in definitions:
        tree = ast.parse((experiment / filename).read_text())
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
        if {node.name for node in nodes} != names:
            raise InfraFailure("Required pinned LoCoMo helper missing")
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(experiment / filename), "exec"), namespace)
    return namespace


def memory_config(args, store, collection):
    config = _BASE_MEMORY_CONFIG(args, store, collection)
    # These match add_locomo.py, with effective r/th supplied explicitly.
    config["extraction_mode"] = "flat"
    config["memory_manager"]["configs"].update(temperature=0.1, top_p=0.1, max_tokens=16000)
    return config


def completion_text(completion):
    if not getattr(completion, "choices", None) or len(completion.choices) != 1:
        raise InfraFailure("Expected exactly one completion")
    choice = completion.choices[0]
    if choice.finish_reason == "length":
        raise InfraFailure("Completion reached the output cap; this is an infrastructure failure")
    if choice.finish_reason != "stop":
        raise InfraFailure("Unexpected completion finish reason")
    text = choice.message.content
    if not isinstance(text, str) or not text.strip():
        raise InfraFailure("Empty completion")
    return text


@contextmanager
def opened_memory(args, store, collection, *, construction=False):
    # Reuse only the core initialization/checked-executor/closed-store wrapper.
    # Successful LoCoMo prompts and algorithm parameters remain explicit here.
    original = common.memory_config
    common.memory_config = memory_config
    try:
        with common.opened_memory(args, store, collection, construction=construction) as (memory, failures):
            resource = memory.manager.client.chat.completions
            original_create = resource.create

            def checked_create(*positional, **kwargs):
                response = original_create(*positional, **kwargs)
                completion_text(response)
                return response

            resource.create = checked_create
            assert memory.config.extraction_mode == "flat"
            assert memory.shortmem_buffer_manager.max_tokens == args.th
            assert memory.config.messages_use == "user_only"
            if construction:
                assert memory.compressor.config.compress_config["rate"] == args.r
            yield memory, failures
    finally:
        common.memory_config = original


def history_directory(root, sample_id):
    return common.question_directory(root, sample_id)


def qa_directory(folder, index):
    return Path(folder) / "qa" / f"{index:05d}"


def tree_manifest(path):
    path = Path(path)
    if not path.is_dir():
        raise InfraFailure("Persistent memory store is missing")
    files = {}
    for file in sorted(path.rglob("*")):
        if file.is_symlink():
            raise InfraFailure("Store snapshot contains a symbolic link")
        if file.is_file():
            files[str(file.relative_to(path))] = sha256_file(file)
    if not files:
        raise InfraFailure("Persistent memory store is empty")
    return files


def construct(args, folder, collection, turns, audit, components):
    store = folder / "pre_store"
    if store.exists():
        raise InfraFailure("Existing pre_store cannot be silently rebuilt")
    with opened_memory(args, store, collection, construction=True) as (memory, failures):
        start = time.monotonic()
        for index, (messages, final) in enumerate(turns):
            memory.add_memory(messages=copy.deepcopy(messages),
                              METADATA_GENERATE_PROMPT=components["METADATA_GENERATE_PROMPT_locomo"],
                              force_segment=final, force_extract=final)
            common.ensure_clean(failures)
            write_json(folder / "construct_progress.json", {"turns_consumed": index + 1,
                       "total_turns": len(turns), "resume_supported": False, "updated_at": now()})
        seconds = time.monotonic() - start
        entries = memory.embedding_retriever.get_all()
        common.ensure_clean(failures)
        if not entries:
            raise InfraFailure("Construction produced no entries")
        write_json(folder / "pre_entries.json", entries)
        result = {"entry_count": len(entries), "token_stats": dict(memory.token_stats),
                  "construction_seconds_excluding_model_init": seconds,
                  "effective_r": memory.compressor.config.compress_config["rate"],
                  "effective_th": memory.shortmem_buffer_manager.max_tokens,
                  "history_audit": audit, "swallowed_failures": failures}
    # Return only after the common wrapper has closed the Qdrant client.
    result["pre_entries_sha256"] = sha256_file(folder / "pre_entries.json")
    return result


def snapshot_pre(folder, config_hash):
    construction = require_stage(folder, "construct", config_hash)
    entries_sha = sha256_file(folder / "pre_entries.json")
    if entries_sha != construction["result"]["pre_entries_sha256"]:
        raise InfraFailure("Pre-update entry snapshot changed")
    files = tree_manifest(folder / "pre_store")
    write_json(folder / "pre_store_manifest.json", files)
    return {"file_sha256": files, "pre_entries_sha256": entries_sha}


def clone_post(folder, config_hash):
    frozen = require_stage(folder, "snapshot-pre", config_hash)["result"]["file_sha256"]
    if tree_manifest(folder / "pre_store") != frozen or (folder / "post_store").exists():
        raise InfraFailure("Cannot clone changed pre_store or overwrite post_store")
    shutil.copytree(folder / "pre_store", folder / "post_store")
    if tree_manifest(folder / "post_store") != frozen:
        raise InfraFailure("Post-update clone differs from the closed pre-update store")
    return {"source": "pre_store", "destination": "post_store", "file_sha256": frozen}


def offline_update(args, folder, collection):
    with opened_memory(args, folder / "post_store", collection) as (memory, failures):
        before = len(memory.embedding_retriever.get_all())
        start = time.monotonic()
        memory.construct_update_queue_all_entries(top_k=20, keep_top_n=10, max_workers=args.update_workers)
        common.ensure_clean(failures)
        memory.offline_update_all_entries(score_threshold=0.9, max_workers=args.update_workers)
        common.ensure_clean(failures)
        seconds = time.monotonic() - start
        entries = memory.embedding_retriever.get_all()
        common.ensure_clean(failures)
        if not entries:
            raise InfraFailure("Offline update left an empty memory store")
        write_json(folder / "post_entries.json", entries)
        result = {"entry_count_before": before, "entry_count_after": len(entries),
                  "score_threshold": 0.9, "top_k": 20, "keep_top_n": 10,
                  "max_workers": args.update_workers, "token_stats": dict(memory.token_stats),
                  "offline_update_seconds_excluding_model_init": seconds,
                  "swallowed_failures": failures}
    result["post_entries_sha256"] = sha256_file(folder / "post_entries.json")
    result["file_sha256"] = tree_manifest(folder / "post_store")
    write_json(folder / "post_store_manifest.json", result["file_sha256"])
    return result


def verified_post_entries(folder, config_hash):
    result = require_stage(folder, "offline-update", config_hash)["result"]
    if sha256_file(folder / "post_entries.json") != result["post_entries_sha256"]:
        raise InfraFailure("Post-update entry snapshot changed")
    if tree_manifest(folder / "post_store") != result["file_sha256"]:
        raise InfraFailure("Post-update store changed after offline update")
    entries = read_json(folder / "post_entries.json")
    if len(entries) != result["entry_count_after"] or not entries:
        raise InfraFailure("Incomplete post-update entries")
    for entry in entries:
        vector, payload = entry.get("vector"), entry.get("payload")
        if not isinstance(vector, list) or len(vector) != 384 or not isinstance(payload, dict):
            raise InfraFailure("Missing/invalid memory vectors or payloads")
        if any(not isinstance(n, (int, float)) or not math.isfinite(n) for n in vector):
            raise InfraFailure("Non-finite memory vector")
        if not payload.get("speaker_name") or not isinstance(payload.get("memory"), str):
            raise InfraFailure("Missing memory speaker/text metadata")
    return entries


def make_retriever(args, components):
    from lightmem.factory.text_embedder.huggingface import TextEmbedderHuggingface
    from lightmem.configs.text_embedder.base_config import BaseTextEmbedderConfig
    embedder = TextEmbedderHuggingface(BaseTextEmbedderConfig(
        model=args.embedding_model, embedding_dims=384, model_kwargs={"device": args.device}))
    return components["VectorRetriever"](embedder)


def retrieve_question(qa, entries, retriever, components):
    start = time.monotonic()
    retrieved = retriever.retrieve(entries, qa["question"], limit=60)
    if not retrieved or len(retrieved) != min(60, len(entries)):
        raise InfraFailure("Combined retrieval did not return the expected number of entries")
    speakers = Counter()
    for entry in retrieved:
        if not isinstance(entry.get("score"), (int, float)) or not math.isfinite(entry["score"]):
            raise InfraFailure("Retrieval returned a non-finite similarity score")
        name = entry["payload"]["speaker_name"]
        entry["_retrieved_speaker"] = name
        speakers[name] += 1
    if len(speakers) > 2:
        raise InfraFailure("Retrieved unexpected extra speaker groups")
    prompt = components["build_prompt_with_speaker_memories"](qa["question"], retrieved, enable_summary=False)
    return {"question_sha256": canonical_hash(qa["question"]), "retrieved_entries": retrieved,
            "retrieval_count": len(retrieved), "retrieval_limit": 60,
            "speaker_distribution": dict(speakers), "retrieval_seconds": time.monotonic() - start,
            "messages": [{"role": "system", "content": prompt}],
            "prompt_sha256": canonical_hash(prompt)}


def call_chat(args, messages, *, judge=False):
    from openai import OpenAI
    kwargs = {"model": args.judge_model if judge else args.model, "messages": messages,
              "max_tokens": OUTPUT_CAP, "temperature": 0.0, "stream": False}
    if judge:
        kwargs["response_format"] = {"type": "json_object"}
    with OpenAI(max_retries=0, timeout=args.timeout) as client:
        completion = client.chat.completions.create(**kwargs)
    answer = completion_text(completion)
    return {"response": answer, "request_id": getattr(completion, "_request_id", None),
            "response_model": completion.model, "finish_reason": completion.choices[0].finish_reason,
            "output_cap": OUTPUT_CAP}


def qa_question(args, qa_folder, qa, config_hash):
    retrieval = require_stage(qa_folder, "post-retrieve", config_hash)["result"]
    if retrieval["question_sha256"] != canonical_hash(qa["question"]):
        raise InfraFailure("Retrieved context belongs to a different question")
    result = call_chat(args, retrieval["messages"])
    result["prompt_sha256"] = retrieval["prompt_sha256"]
    return result


def strict_label(raw, extract_json):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate JSON key")
            obj[key] = value
        return obj
    try:
        parsed = json.loads(extract_json(raw), object_pairs_hook=unique)
    except (ValueError, TypeError):
        raise InfraFailure("Judge returned invalid JSON") from None
    if (not isinstance(parsed, dict) or not isinstance(parsed.get("label"), str)
            or parsed["label"] not in {"CORRECT", "WRONG"}):
        raise InfraFailure("Judge label must be exactly CORRECT or WRONG")
    return parsed["label"]


def judge_question(args, qa_folder, qa, config_hash, components):
    generated = require_stage(qa_folder, "post-qa", config_hash)["result"]["response"]
    prompt = components["ACCURACY_PROMPT"].format(question=qa["question"],
                  gold_answer=qa["answer"], generated_answer=generated)
    result = call_chat(args, [{"role": "user", "content": prompt}], judge=True)
    # Save even a malformed judge answer before validation; never silently score it 0.
    write_json(qa_folder / "judge_response.json", result)
    result["label"] = strict_label(result["response"], components["extract_json"])
    result.update(correct=result["label"] == "CORRECT", category=qa["category"],
                  judge_prompt_sha256=canonical_hash(prompt))
    return result


def run_resumable_phase(folder, name, config_hash, qa_items, action, *, assert_healthy):
    """Outer phase can resume; each possibly billed QA retains fail-closed stages."""
    path = folder / (name + ".json")
    indices = [index for index, _ in qa_items]
    previous = read_json(path) if path.exists() else {}
    if previous and previous.get("config_hash") != config_hash:
        raise InfraFailure("QA phase configuration hash mismatch")
    if previous.get("status") == "complete" and previous.get("qa_indices") == indices:
        for index in indices:
            require_stage(qa_directory(folder, index), name, config_hash)
        return previous
    marker = {"stage": name, "status": "in_progress", "config_hash": config_hash,
              "qa_indices": indices, "started_at": previous.get("started_at", now()),
              "resume_policy": "Only completed child transactions reused; incomplete child calls never replayed"}
    write_json(path, marker)
    begin = time.monotonic()
    try:
        for count, (index, qa) in enumerate(qa_items, 1):
            qfolder = qa_directory(folder, index)
            identity = {"qa_index": index, "qa_sha256": canonical_hash(qa), "config_hash": config_hash}
            if (qfolder / "identity.json").exists() and read_json(qfolder / "identity.json") != identity:
                raise InfraFailure("QA identity changed")
            write_json(qfolder / "identity.json", identity)
            run_stage(qfolder, name, config_hash, lambda i=index, q=qa, f=qfolder: action(i, q, f),
                      assert_healthy=assert_healthy)
            write_json(folder / (name + "_progress.json"), {"complete_qa": count,
                       "selected_qa": len(qa_items), "last_qa_index": index, "updated_at": now()})
        assert_healthy()
        record = {**marker, "status": "complete", "completed_at": now(),
                  "wall_seconds_this_invocation": time.monotonic() - begin,
                  "result": {"completed_qa": len(qa_items)}}
        write_json(path, record)
        return record
    except BaseException as error:
        write_json(path, {**marker, "status": "infra_failure", "failed_at": now(),
                         "error_type": type(error).__name__})
        raise


def aggregate(root, selected, data, config_hash, *, qa_limit=None, meter_summary=None, release=False):
    # Offline re-aggregation must not erase the independently settled judge cost.
    if meter_summary is None and (Path(root) / "api_usage.json").exists():
        ledger = read_json(Path(root) / "api_usage.json")
        by_stage, spent, unknown, reserved = {}, 0, 0, 0
        for entry in ledger["entries"]:
            stats = by_stage.setdefault(entry["stage"], {"attempts": 0, "successful_requests": 0,
                "input_tokens": 0, "output_tokens": 0, "actual_usd": 0})
            stats["attempts"] += 1
            if entry["status"] == "success":
                spent += entry["actual_nusd"]
                stats["successful_requests"] += 1
                stats["input_tokens"] += entry["usage"]["prompt_tokens"]
                stats["output_tokens"] += entry["usage"]["completion_tokens"]
                stats["actual_usd"] += entry["actual_nusd"] / 1_000_000_000
            elif entry["status"] == "unknown":
                unknown += entry["reserved_nusd"]
            elif entry["status"] == "in_flight":
                reserved += entry["reserved_nusd"]
        meter_summary = {"spent_usd": spent / 1_000_000_000,
                         "unknown_reserved_usd": unknown / 1_000_000_000,
                         "in_flight_reserved_usd": reserved / 1_000_000_000,
                         "by_stage": by_stage, "read_only_ledger_snapshot": True}
    counts = Counter(qa["category"] for _, item in selected for _, qa in selected_qa(item, qa_limit))
    target, judged, correct = sum(counts.values()), 0, 0
    categories = {str(cat): {"name": name, "target_denominator": counts[cat], "judged": 0, "correct": 0}
                  for cat, name in CATEGORIES.items()}
    pending, failures = [], []
    for _, item in selected:
        folder = history_directory(root, item["sample_id"])
        for name in PHASES:
            stage_file = folder / (name + ".json")
            if stage_file.exists():
                stage = read_json(stage_file)
                if stage.get("config_hash") != config_hash:
                    raise InfraFailure("Aggregate encountered another protocol")
                if stage.get("status") != "complete":
                    failures.append({"sample_id": item["sample_id"], "stage": name, "status": stage.get("status")})
        for index, qa in selected_qa(item, qa_limit):
            qfolder = qa_directory(folder, index)
            path = qfolder / "post-judge.json"
            prerequisites = [folder / (phase + ".json") for phase in PHASES[:4]]
            prerequisites += [qfolder / (phase + ".json") for phase in PHASES[4:]]
            complete = all(p.exists() and read_json(p).get("status") == "complete"
                           and read_json(p).get("config_hash") == config_hash for p in prerequisites)
            if not complete:
                pending.append({"sample_id": item["sample_id"], "qa_index": index})
                continue
            result = read_json(path)["result"]
            if type(result.get("correct")) is not bool or result.get("category") != qa["category"]:
                raise InfraFailure("Invalid persisted judge result")
            judged += 1
            correct += int(result["correct"])
            category = categories[str(qa["category"])]
            category["judged"] += 1
            category["correct"] += int(result["correct"])
    complete = target > 0 and judged == target and not failures
    for category in categories.values():
        n = category["target_denominator"]
        category["accuracy"] = category["correct"] / n if n and category["judged"] == n else None
    full = complete and len(selected) == len(data) and qa_limit is None
    result = {"config_hash": config_hash, "benchmark": "LoCoMo", "variant": "post-update",
              "dataset_histories": len(data), "selected_histories": len(selected),
              "target_denominator": target, "paper_target_denominator": 1540,
              "judged": judged, "correct": correct, "accuracy": correct / target if complete else None,
              "partial_judged_accuracy": correct / judged if judged else None,
              "complete_selected_coverage": complete, "full_input_dataset_complete": full,
              "frozen_official_release": release, "full_frozen_release_coverage": full and release,
              "paper_reproduction_complete": False,
              "paper_comparison_requires_protocol_review": True,
              "subset_is_pilot": not (len(selected) == len(data) and qa_limit is None and release),
              "categories": categories, "infra_failures": failures, "pending_qa": pending,
              "actual_api_usage_including_judge": meter_summary,
              "gpu_cost_included": False}
    write_json(Path(root) / "summary.json", result)
    return result


def frozen_protocol(args, selected, data):
    source_paths = ["src/lightmem/memory/lightmem.py", "src/lightmem/memory/prompts.py",
                    "src/lightmem/memory/utils.py", "src/lightmem/factory/memory_manager/openai.py",
                    "src/lightmem/factory/pre_compressor/llmlingua_2.py",
                    "src/lightmem/factory/topic_segmenter/llmlingua_2.py",
                    "src/lightmem/factory/memory_buffer/short_term_memory.py",
                    "src/lightmem/factory/retriever/embeddingretriever/qdrant.py"]
    source_paths += ["experiments/locomo/" + name for name in
                     ("add_locomo.py", "search_locomo.py", "llm_judge.py", "prompts.py", "retrievers.py")]
    models = {}
    for role, location in (("compressor", args.llmlingua_model), ("embedder", args.embedding_model)):
        path = Path(location)
        files = ["config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt",
                 "special_tokens_map.json", "modules.json", "sentence_bert_config.json",
                 "config_sentence_transformers.json", "1_Pooling/config.json"]
        models[role] = {"local_path": str(path), "requested_revision": MODEL_REVISIONS[role],
                        "metadata_sha256": {name: sha256_file(path / name) for name in files if (path / name).is_file()},
                        "weights_present": (path / "model.safetensors").is_file()}
    raw = args.data.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    categories = Counter(qa["category"] for item in data for qa in item["qa"])
    release = blob == DATASET_BLOB and len(data) == 10 and dict(categories) == CATEGORY_COUNTS
    selection = [{"dataset_index": i, "sample_id": item["sample_id"],
                  "qa_indices": [n for n, _ in selected_qa(item, args.qa_limit)]} for i, item in selected]
    protocol = {"schema_version": 1, "benchmark": "LoCoMo", "upstream_commit_target": UPSTREAM_COMMIT,
                "dataset_sha256": sha256_file(args.data), "dataset_git_blob_sha1": blob,
                "official_dataset_url": DATASET_URL, "frozen_official_release": release,
                "dataset_histories": len(data), "dataset_category_counts": dict(categories),
                "source_hashes": {name: sha256_file(args.vendor / name) for name in source_paths},
                "shared_adapter_sha256": sha256_file(common.__file__), "adapter_sha256": sha256_file(__file__),
                "meter_sha256": sha256_file(Path(__file__).with_name("api_meter.py")),
                "models": models, "device": args.device, "r": args.r, "th": args.th,
                "backbone": args.model, "judge_model": args.judge_model,
                "memory_manager": {"max_tokens": 16000, "temperature": .1, "top_p": .1},
                "qa": {"message_role": "system", "temperature": 0, "max_tokens": OUTPUT_CAP},
                "judge": {"message_role": "user", "temperature": 0, "max_tokens": OUTPUT_CAP,
                          "response_format": {"type": "json_object"}, "labels": ["CORRECT", "WRONG"]},
                "retrieval": {"mode": "combined", "limit": 60, "variant": "post-update", "dims": 384},
                "offline_update": {"score_threshold": .9, "top_k": 20, "keep_top_n": 10,
                                   "max_workers": args.update_workers},
                "messages_use": "user_only", "extraction_mode": "flat", "enable_summary": False,
                "allowed_categories": list(CATEGORIES), "phases": list(PHASES), "selection": selection,
                "implementation_clarifications": [
                    "Original QA/judge omit max_tokens; explicit cap 16384 is a metering adaptation; length finish fails",
                    "Full two-speaker conversation built once per history, reused for all QA, no gold/evidence input",
                    "Official LLMLingua may repeatedly compress long messages below 512 tokens",
                    "Explicit effective r/th; offline threshold .9 differs from LongMemEval .8",
                    "AST extracts official prompts/retrieval helpers without top-level script execution",
                    "Closed-store pre/post clone; validated entry snapshots avoid upstream loader root-path fallback",
                    "Shared initialization wrapper only; explicit LoCoMo flat extraction and prompt",
                    "No hidden retries, no credential CLI/logging, fail on swallowed exceptions",
                    "Completed per-QA transactions reusable; uncertain calls/mutating stages never automatically replayed",
                    "All actual API usage includes judge; memory-construction and QA/judge stages remain separate"],
                "status": "protocol_only_not_experimental_results"}
    return protocol, canonical_hash({key: value for key, value in protocol.items() if key != "selection"})


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--ids", nargs="+", help="History sample IDs, comma separators accepted")
    choice.add_argument("--limit", type=int, help="First N complete histories in dataset order")
    choice.add_argument("--all-histories", action="store_true")
    cli.add_argument("--qa-limit", type=int, help="First N eligible QA per history; pilot only, full history still built")
    cli.add_argument("--r", type=float, required=True)
    cli.add_argument("--th", type=int, required=True)
    cli.add_argument("--model", default="gpt-4o-mini-2024-07-18")
    cli.add_argument("--judge-model", default="gpt-4o-mini-2024-07-18")
    cli.add_argument("--llmlingua-model", required=True)
    cli.add_argument("--embedding-model", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--vendor", type=Path, default=DEFAULT_VENDOR)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--stage", choices=("inspect", "all", "aggregate") + PHASES, default="inspect")
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--budget-usd", type=float, help="Cumulative API ledger ceiling, including judge")
    cli.add_argument("--update-workers", type=int, default=5)
    cli.add_argument("--timeout", type=float, default=120)
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    if not math.isfinite(args.r) or not 0 < args.r <= 1 or args.th < 1 or args.update_workers < 1:
        raise ValueError("Require finite 0 < r <= 1, th >= 1, update-workers >= 1")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or (args.qa_limit is not None and args.qa_limit < 1):
        raise ValueError("Positive timeout/qa-limit required")
    if not (args.ids or args.limit is not None or args.all_histories):
        raise ValueError("Select --ids, --limit, or --all-histories explicitly")
    if args.model not in {"gpt-4o-mini", "gpt-4o-mini-2024-07-18"} or args.judge_model not in {"gpt-4o-mini", "gpt-4o-mini-2024-07-18"}:
        raise ValueError("This metered adapter supports GPT-4o-mini only")
    args.data, args.vendor, args.output = args.data.resolve(), args.vendor.resolve(), args.output.resolve()
    data = load_dataset(args.data)
    selected = select_histories(data, args.ids, args.limit)
    histories = {item["sample_id"]: history_turns(item["conversation"]) for _, item in selected}
    if not any(selected_qa(item, args.qa_limit) for _, item in selected):
        raise ValueError("Selection contains no eligible QA")
    protocol, config_hash = frozen_protocol(args, selected, data)
    path = args.output / "protocol.json"
    if path.exists() and read_json(path).get("config_hash") != config_hash:
        raise InfraFailure("Output belongs to a different frozen protocol; use a new output directory")
    write_json(path, {"config_hash": config_hash, "protocol": protocol})
    selection = {"config_hash": config_hash, "selection": protocol["selection"],
                 "target_denominator": sum(len(selected_qa(item, args.qa_limit)) for _, item in selected)}
    write_json(args.output / "selections" / (canonical_hash(selection) + ".json"), selection)
    if args.stage == "inspect":
        print(json.dumps({"status": "inspection_only", "config_hash": config_hash,
                          "selected_histories": len(selected), "target_denominator": selection["target_denominator"],
                          "frozen_official_release": protocol["frozen_official_release"]}, sort_keys=True))
        return 0
    if args.stage == "aggregate":
        aggregate(args.output, selected, data, config_hash, qa_limit=args.qa_limit,
                  release=protocol["frozen_official_release"])
        return 0
    if not args.execute or args.budget_usd is None or not math.isfinite(args.budget_usd) or args.budget_usd <= 0:
        raise ValueError("Paid stages require --execute and positive finite --budget-usd")
    if not os.getenv("OPENAI_API_KEY"):
        raise InfraFailure("OPENAI_API_KEY required in environment; never pass a key in CLI")
    if any(os.getenv(name) for name in ("OPENROUTER_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE")):
        raise InfraFailure("Clear provider routing overrides for the direct OpenAI protocol")
    sys.path.insert(0, str(args.vendor / "src"))
    from api_meter import metered_openai
    components = official_components(args.vendor)
    phases = PHASES if args.stage == "all" else (args.stage,)
    failed = False
    try:
        with metered_openai(args.output / "api_usage.json", args.budget_usd) as meter:
            meter.assert_healthy()
            for _, item in selected:
                folder = history_directory(args.output, item["sample_id"])
                collection = "locomo_" + hashlib.sha256(item["sample_id"].encode()).hexdigest()[:24]
                turns, audit = histories[item["sample_id"]]
                qa_items = selected_qa(item, args.qa_limit)
                try:
                    for phase in phases:
                        position = PHASES.index(phase)
                        if position:
                            require_stage(folder, PHASES[position - 1], config_hash)
                        if phase == "construct":
                            action = lambda: construct(args, folder, collection, turns, audit, components)
                        elif phase == "snapshot-pre":
                            action = lambda: snapshot_pre(folder, config_hash)
                        elif phase == "clone-post":
                            action = lambda: clone_post(folder, config_hash)
                        elif phase == "offline-update":
                            action = lambda: offline_update(args, folder, collection)
                        else:
                            # Even when all retrieval/QA children are already
                            # complete, never silently accept a changed store.
                            verified_post_entries(folder, config_hash)
                            if phase == "post-retrieve":
                                retriever_cache = []

                                def retrieval_action(index, qa, qfolder):
                                    if not retriever_cache:
                                        entries = verified_post_entries(folder, config_hash)
                                        helpers = official_components(args.vendor, retrieval=True)
                                        retriever_cache.append((entries, make_retriever(args, helpers), helpers))
                                    entries, retriever, helpers = retriever_cache[0]
                                    return retrieve_question(qa, entries, retriever, helpers)
                                per_qa_action = retrieval_action
                            elif phase == "post-qa":
                                per_qa_action = lambda index, qa, qfolder: qa_question(args, qfolder, qa, config_hash)
                            else:
                                per_qa_action = lambda index, qa, qfolder: judge_question(args, qfolder, qa, config_hash, components)
                            run_resumable_phase(folder, phase, config_hash, qa_items, per_qa_action,
                                                assert_healthy=meter.assert_healthy)
                            print(json.dumps({"sample_id": item["sample_id"], "stage": phase, "status": "complete"}), flush=True)
                            continue
                        run_stage(folder, phase, config_hash, action,
                                  mutating=phase in {"construct", "clone-post", "offline-update"},
                                  assert_healthy=meter.assert_healthy)
                        print(json.dumps({"sample_id": item["sample_id"], "stage": phase, "status": "complete"}), flush=True)
                except Exception as error:
                    failed = True
                    print(json.dumps({"sample_id": item["sample_id"], "status": "infra_failure",
                                      "error_type": type(error).__name__}), file=sys.stderr, flush=True)
                    break
                finally:
                    aggregate(args.output, selected, data, config_hash, qa_limit=args.qa_limit,
                              release=protocol["frozen_official_release"], meter_summary=meter.summary())
    except Exception as error:
        print(json.dumps({"status": "infra_failure", "error_type": type(error).__name__}), file=sys.stderr)
        return 2
    return 2 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, InfraFailure) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2)
