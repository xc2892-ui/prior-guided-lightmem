#!/usr/bin/env python3
"""Run the frozen four-history LoCoMo pilot with paired pre/post scoring."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timedelta
import hashlib
import math
import multiprocessing
import os
from pathlib import Path
import sys

import api_meter
from api_global_budget import GlobalBudgetGate, read_summary
from plan1_lightmem import PRIOR_LIMIT, PRIOR_TOKEN_LIMIT, SHORT_PRIOR_INSTRUCTIONS, memory_extraction
import run_locomo as locomo
from run_official_compatible_adapter import CompatibilitySession
from run_plan1 import (
    ARMS, MODEL, REQUEST_TIMEOUT, bind_json, check_active, request_window,
    stage_metrics, try_lock, utc_now, verify_openai_from_pod,
)


PILOT_IDS = ("conv-49", "conv-50", "conv-41", "conv-47")
PILOT_QA = 616
PILOT_TURNS = 2429
DATASET_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
MAX_API_USD = 2
MAX_WALL = timedelta(hours=4)
VARIANTS = ("pre", "post")
QA_STEPS = ("retrieve", "qa", "judge")
BUILD_STAGES = ("construct", "snapshot-pre", "clone-post", "offline-update")


def select_pilot(data):
    indexed = [(i, item, locomo.history_turns(item["conversation"])[1]["speech_turns"])
               for i, item in enumerate(data)]
    ordered = sorted(indexed, key=lambda row: (row[2], row[1]["sample_id"]))

    def selection_key(row):
        return hashlib.sha256(f"locomo-plan1-v1:{row[1]['sample_id']}".encode()).digest()

    strata = (ordered[:3], ordered[3:5], ordered[5:7], ordered[7:])
    if len(ordered) != 10:
        raise locomo.InfraFailure("The pilot requires the frozen ten-history release")
    chosen = [min(group, key=selection_key) for group in strata]
    if (tuple(item["sample_id"] for _, item, _ in chosen) != PILOT_IDS
            or sum(turns for _, _, turns in chosen) != PILOT_TURNS
            or sum(len(locomo.selected_qa(item)) for _, item, _ in chosen) != PILOT_QA):
        raise locomo.InfraFailure("Selection differs from the frozen four-history pilot")
    return [(index, item) for index, item, _ in chosen]


def load_pilot(path):
    if locomo.sha256_file(path) != DATASET_SHA256:
        raise locomo.InfraFailure("LoCoMo data SHA-256 differs from the frozen release")
    data = locomo.load_dataset(path)
    return data, select_pilot(data)


def build_protocol(args, data, selected):
    protocol, _ = locomo.frozen_protocol(args, selected, data)
    if not protocol["frozen_official_release"]:
        raise locomo.InfraFailure("Expected the frozen official LoCoMo release")
    # JSON reads object keys back as strings. Use the persisted form so the
    # same plan can be reopened for execution without changing its identity.
    protocol["dataset_category_counts"] = {str(key): count for key, count in
                                           protocol["dataset_category_counts"].items()}
    source_root = Path(__file__).resolve().parent
    protocol["paired_source_hashes"] = {name: locomo.sha256_file(source_root / name) for name in (
        "run_plan1_locomo.py", "run_plan1.py", "plan1_selection.py", "plan1_lightmem.py",
        "api_global_budget.py", "run_official_compatible_adapter.py",
    )}
    protocol["retrieval"]["variant"] = list(VARIANTS)
    protocol["phases"] = ["construct", "snapshot-pre", *[f"pre-{step}" for step in QA_STEPS],
                          "clone-post", "offline-update", *[f"post-{step}" for step in QA_STEPS]]
    protocol["paired_comparison"] = {
        "arms": list(ARMS), "histories": len(selected), "eligible_qa_per_arm_and_variant": PILOT_QA,
        "candidate_limit": PRIOR_LIMIT, "context_token_limit": PRIOR_TOKEN_LIMIT,
        "instruction_tokens": 56,
        "instruction_sha256": hashlib.sha256(SHORT_PRIOR_INSTRUCTIONS.encode()).hexdigest(),
        "prior_filter": None, "comparison_unit": "history",
        "arm_order": "Alternates over the frozen selection order",
        "source_policy": "Both arms use strict existing Plan 1 batch/source binding",
        "score_policy": "LoCoMo categories 1–4, same original QA indices in both arms and snapshots",
    }
    return protocol


def construct(args, folder, collection, turns, audit, components, arm):
    """Add the Plan 1 hook to the original LoCoMo construction entry point."""
    opened_memory = locomo.opened_memory
    stats = None

    @contextmanager
    def opened_with_extraction(*positional, **keywords):
        nonlocal stats
        with opened_memory(*positional, **keywords) as (memory, failures):
            with memory_extraction(memory, treatment=arm == "plan1",
                                   trace_path=folder / "extraction.jsonl",
                                   instructions=SHORT_PRIOR_INSTRUCTIONS) as stats:
                yield memory, failures

    # A child process owns each pair. The native adapter resets upstream topic IDs.
    locomo.opened_memory = opened_with_extraction
    try:
        result = locomo.construct(args, folder, collection, turns, audit, components)
    finally:
        locomo.opened_memory = opened_memory
    return {**result, "extraction": stats.summary()}


def verified_pre_entries(folder, config_hash):
    construction = locomo.require_stage(folder, "construct", config_hash)["result"]
    snapshot = locomo.require_stage(folder, "snapshot-pre", config_hash)["result"]
    path = folder / "pre_entries.json"
    if (locomo.sha256_file(path) != snapshot["pre_entries_sha256"]
            or construction["pre_entries_sha256"] != snapshot["pre_entries_sha256"]
            or locomo.tree_manifest(folder / "pre_store") != snapshot["file_sha256"]):
        raise locomo.InfraFailure("Pre-update snapshot no longer matches its receipt")
    entries = locomo.read_json(path)
    if not entries or len(entries) != construction["entry_count"]:
        raise locomo.InfraFailure("Incomplete pre-update entries")
    for entry in entries:
        vector, payload = entry.get("vector"), entry.get("payload")
        if (not isinstance(vector, list) or len(vector) != 384
                or any(not isinstance(n, (int, float)) or not math.isfinite(n) for n in vector)
                or not isinstance(payload, dict) or not payload.get("speaker_name")
                or not isinstance(payload.get("memory"), str)):
            raise locomo.InfraFailure("Invalid vector or speaker metadata in pre-update snapshot")
    return entries


def answer_question(args, folder, qa, config_hash, variant):
    if variant == "post":
        return locomo.qa_question(args, folder, qa, config_hash)
    retrieval = locomo.require_stage(folder, "pre-retrieve", config_hash)["result"]
    if retrieval["question_sha256"] != locomo.canonical_hash(qa["question"]):
        raise locomo.InfraFailure("Retrieved context belongs to a different question")
    result = locomo.call_chat(args, retrieval["messages"])
    return {**result, "prompt_sha256": retrieval["prompt_sha256"]}


def judge_question(args, folder, qa, config_hash, components, variant):
    if variant == "post":
        return locomo.judge_question(args, folder, qa, config_hash, components)
    generated = locomo.require_stage(folder, "pre-qa", config_hash)["result"]["response"]
    prompt = components["ACCURACY_PROMPT"].format(question=qa["question"],
                    gold_answer=qa["answer"], generated_answer=generated)
    result = locomo.call_chat(args, [{"role": "user", "content": prompt}], judge=True)
    locomo.write_json(folder / "pre_judge_response.json", result)
    label = locomo.strict_label(result["response"], components["extract_json"])
    return {**result, "label": label, "correct": label == "CORRECT", "category": qa["category"],
            "judge_prompt_sha256": locomo.canonical_hash(prompt)}


def run_scoring(args, folder, config_hash, qa_items, components, variant, assert_healthy):
    load_entries = verified_pre_entries if variant == "pre" else locomo.verified_post_entries
    entries = load_entries(folder, config_hash)
    retriever = locomo.make_retriever(args, components)
    actions = {
        "retrieve": lambda i, qa, qfolder: locomo.retrieve_question(qa, entries, retriever, components),
        "qa": lambda i, qa, qfolder: answer_question(args, qfolder, qa, config_hash, variant),
        "judge": lambda i, qa, qfolder: judge_question(args, qfolder, qa, config_hash, components, variant),
    }
    for step, action in actions.items():
        locomo.run_resumable_phase(folder, f"{variant}-{step}", config_hash, qa_items, action,
                                  assert_healthy=assert_healthy)


def run_arm(args, deadline, arm, config_hash, item, turns, audit, components):
    sample_id = item["sample_id"]
    folder = locomo.history_directory(args.output / arm, sample_id)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    collection = "locomo_" + hashlib.sha256(sample_id.encode()).hexdigest()[:24]
    qa_items = locomo.selected_qa(item)
    with CompatibilitySession(folder, locomo.common, locomo, api_meter, benchmark="locomo",
                              vendor=args.vendor).installed(), request_window(args, deadline):
        with api_meter.metered_openai(folder / "api_usage.json", args.max_api_usd) as meter:
            def stage(name, action):
                check_active(args, deadline)
                locomo.run_stage(folder, name, config_hash, action,
                                 mutating=name != "snapshot-pre", assert_healthy=meter.assert_healthy)

            stage("construct", lambda: construct(args, folder, collection, turns, audit, components, arm))
            stage("snapshot-pre", lambda: locomo.snapshot_pre(folder, config_hash))
            run_scoring(args, folder, config_hash, qa_items, components, "pre", meter.assert_healthy)
            stage("clone-post", lambda: locomo.clone_post(folder, config_hash))
            stage("offline-update", lambda: locomo.offline_update(args, folder, collection))
            run_scoring(args, folder, config_hash, qa_items, components, "post", meter.assert_healthy)


def run_pair(args, deadline, item, turns, audit, position, hashes):
    sys.path.insert(0, str(args.vendor / "src"))
    components = locomo.official_components(args.vendor, retrieval=True)
    arm_order = ARMS if position % 2 == 0 else ARMS[::-1]
    for arm in arm_order:
        check_active(args, deadline)
        run_arm(args, deadline, arm, hashes[arm], item, turns, audit, components)
    return item["sample_id"]


def scored_history(folder, config_hash, qa_items, variant):
    build_stages = BUILD_STAGES[:2] if variant == "pre" else BUILD_STAGES
    phase_names = [f"{variant}-{step}" for step in QA_STEPS]
    for stage in (*build_stages, *phase_names):
        marker = folder / f"{stage}.json"
        if not marker.exists() or locomo.read_json(marker).get("status") != "complete":
            return None
        locomo.require_stage(folder, stage, config_hash)
    indices = [index for index, _ in qa_items]
    for phase in phase_names:
        if locomo.require_stage(folder, phase, config_hash).get("qa_indices") != indices:
            raise locomo.InfraFailure("An evaluated phase differs from the frozen question selection")
    scores = {}
    for index, qa in qa_items:
        qfolder = locomo.qa_directory(folder, index)
        identity = {"qa_index": index, "qa_sha256": locomo.canonical_hash(qa), "config_hash": config_hash}
        if locomo.read_json(qfolder / "identity.json") != identity:
            raise locomo.InfraFailure("Question identity differs from the frozen data")
        retrieval, answer, judgment = [locomo.require_stage(qfolder, phase, config_hash)["result"]
                                       for phase in phase_names]
        if (retrieval["question_sha256"] != locomo.canonical_hash(qa["question"])
                or answer["prompt_sha256"] != retrieval["prompt_sha256"]
                or judgment["category"] != qa["category"] or type(judgment["correct"]) is not bool
                or judgment["label"] != ("CORRECT" if judgment["correct"] else "WRONG")):
            raise locomo.InfraFailure("Paired score lacks a consistent question, prompt, or judgment")
        scores[index] = judgment["correct"]
    return scores


def trial_summary(root, selected, hashes):
    target = sum(len(locomo.selected_qa(item)) for _, item in selected)
    scores = {variant: {arm: {} for arm in ARMS} for variant in VARIANTS}
    arms = {}
    for arm in ARMS:
        totals = defaultdict(lambda: defaultdict(int))
        histories = {}
        for _, item in selected:
            sid = item["sample_id"]
            folder = locomo.history_directory(root / arm, sid)
            usage = defaultdict(lambda: defaultdict(int))
            stage_metrics(folder, usage)
            for stage, values in usage.items():
                for key, value in values.items():
                    totals[stage][key] += value
            qa_items = locomo.selected_qa(item)
            result = {variant: scored_history(folder, hashes[arm], qa_items, variant) for variant in VARIANTS}
            for variant, judgments in result.items():
                if judgments is not None:
                    scores[variant][arm][sid] = judgments
            build_info = {}
            for stage in ("construct", "offline-update"):
                marker = folder / f"{stage}.json"
                if marker.is_file() and locomo.read_json(marker).get("status") == "complete":
                    build_info[stage] = locomo.require_stage(folder, stage, hashes[arm])["result"]
            histories[sid] = {"usage_by_stage": {key: dict(value) for key, value in usage.items()},
                              "build": build_info, "scored": {key: value is not None
                                                               for key, value in result.items()}}
        arms[arm] = {
            "usage_by_stage": {key: dict(value) for key, value in totals.items()}, "histories": histories,
            "build_plus_update_tokens": sum(totals[s][k] for s in ("construct", "offline-update")
                                            for k in ("input_tokens", "output_tokens")),
            "offline_update_calls": totals["offline-update"]["successful_requests"],
        }
    paired = {}
    for variant, group in scores.items():
        histories, categories = {}, defaultdict(list)
        for _, item in selected:
            sid = item["sample_id"]
            if not all(sid in group[arm] for arm in ARMS):
                continue
            rows = []
            for index, qa in locomo.selected_qa(item):
                category = qa["category"]
                row = {"qa_index": index, "category": category,
                       **{arm: group[arm][sid][index] for arm in ARMS}}
                rows.append(row)
                categories[str(category)].append(row)
            histories[sid] = {**pair_counts(rows), "questions": rows}
        paired[variant] = {**pair_counts([row for h in histories.values() for row in h["questions"]]),
                            "target": target, "histories": histories,
                            "by_category": {category: pair_counts(rows) for category, rows in categories.items()}}
    complete = all(result["paired_count"] == target for result in paired.values()) and target > 0
    for arm in arms.values():
        complete &= all(arm["usage_by_stage"].get(f"{variant}-{step}", {}).get("successful_requests") == target
                        for variant in VARIANTS for step in ("qa", "judge"))
    return {"arms": arms, "paired": paired, "complete": complete}


def pair_counts(rows):
    return {"paired_count": len(rows), **{f"{arm}_correct": sum(row[arm] for row in rows) for arm in ARMS},
            "improved": sum(not row["lightmem"] and row["plan1"] for row in rows),
            "regressed": sum(row["lightmem"] and not row["plan1"] for row in rows)}


def publish_summary(args, selected, hashes, ledger, *, final):
    result = trial_summary(args.output, selected, hashes)
    budget = read_summary(ledger)
    probe = defaultdict(lambda: defaultdict(int))
    stage_metrics(args.output / "access-probe", probe)
    stages = [stage for arm in result["arms"].values() for stage in arm["usage_by_stage"].values()]
    stages.extend(probe.values())
    reconciled = (sum(stage.get("actual_nusd", 0) for stage in stages) == round(budget["spent_usd"] * api_meter.NUSD)
                  and sum(stage.get("successful_requests", 0) for stage in stages) == budget["successful_requests"])
    result.update(api_budget=budget, access_probe_usage={key: dict(value) for key, value in probe.items()},
                  provisional=not final, local_ledgers_match_global_usage=reconciled if final else None)
    result["complete"] = (final and result["complete"] and reconciled
                          and not (args.output / "halt.json").exists()
                          and not any(budget[key] for key in ("in_flight_requests", "unknown_requests", "hard_stop_reason")))
    locomo.write_json(args.output / "summary.json", result)
    return result


def run_trial(args, deadline, selected, hashes):
    ledger = args.output / "api_budget.sqlite"
    # An older experiment may have opted into bounded unknown charges. This
    # pilot uses the default policy because it does not replay failed pairs.
    os.environ.pop("HW3_GLOBAL_API_TRANSIENT_UNKNOWN_MAX_NUSD", None)
    os.environ.pop("HW3_GLOBAL_API_TRANSIENT_UNKNOWN_MAX_COUNT", None)
    os.environ.update(HW3_GLOBAL_API_LEDGER=str(ledger), HW3_GLOBAL_API_CAP_USD=str(args.max_api_usd),
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    gate = GlobalBudgetGate(ledger, args.max_api_usd)
    gate.assert_healthy()
    try:
        verify_openai_from_pod(args, deadline, locomo.canonical_hash(hashes))
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            pending = set()
            try:
                for position, (_, item) in enumerate(selected):
                    turns, audit = locomo.history_turns(item["conversation"])
                    pending.add(pool.submit(run_pair, args, deadline, item, turns, audit, position, hashes))
                while pending:
                    check_active(args, deadline)
                    done, remaining = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                    for future in done:
                        print(f"{future.result()} pair complete", flush=True)
                    pending = remaining
                    if done and pending:
                        publish_summary(args, selected, hashes, ledger, final=False)
            except BaseException as error:
                locomo.write_json(args.output / "halt.json", {"stopped_at": locomo.now(),
                                  "error_type": type(error).__name__})
                for future in pending:
                    future.cancel()
                raise
        gate.assert_healthy()
    finally:
        summary = publish_summary(args, selected, hashes, ledger, final=True)
    if not summary["complete"]:
        raise locomo.InfraFailure("Pilot ended without complete, reconciled paired coverage")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "llmlingua-model", "embedding-model", "output"):
        cli.add_argument(f"--{flag}", required=True, type=Path)
    cli.add_argument("--vendor", type=Path, default=locomo.DEFAULT_VENDOR)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--max-api-usd", type=float)
    cli.add_argument("--deadline-utc")
    args = cli.parse_args(argv)
    args.output, args.vendor = args.output.resolve(), args.vendor.resolve()
    args.llmlingua_model, args.embedding_model = (str(path.resolve()) for path in
                                                  (args.llmlingua_model, args.embedding_model))
    for model in (Path(args.llmlingua_model), Path(args.embedding_model)):
        if not (model / "config.json").is_file() or (args.execute and not (model / "model.safetensors").is_file()):
            raise locomo.InfraFailure("Both local model snapshots are required")
    args.r, args.th, args.model, args.judge_model = 0.8, 768, MODEL, MODEL
    args.device, args.update_workers, args.timeout, args.qa_limit = "cuda", 5, REQUEST_TIMEOUT, None
    data, selected = load_pilot(args.data)
    protocol = build_protocol(args, data, selected)
    hashes = {arm: locomo.canonical_hash({"protocol": protocol, "arm": arm}) for arm in ARMS}
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with try_lock(args.output / "controller.lock"):
        bind_json(args.output / "protocol.json", {"protocol": protocol, "arm_config_hashes": hashes})
        if not args.execute:
            print(f"Plan frozen for {len(selected)} paired histories and {PILOT_QA} QA. No requests sent.")
            return 0
        if args.max_api_usd is None or not 0 < args.max_api_usd <= MAX_API_USD:
            raise ValueError(f"Execution requires an explicit API ceiling in (0, {MAX_API_USD}] USD")
        deadline = datetime.fromisoformat(args.deadline_utc or "")
        if deadline.utcoffset() != timedelta(0) or not utc_now() < deadline <= utc_now() + MAX_WALL:
            raise ValueError("Execution requires a UTC deadline within four hours")
        if not os.environ.get("OPENAI_API_KEY") or any(os.environ.get(name) for name in (
                "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY")):
            raise locomo.InfraFailure("A direct OpenAI API key must be set in the process environment")
        check_active(args, deadline)
        bind_json(args.output / "admission.json", {"deadline_utc": deadline.isoformat(),
                                                 "api_ceiling_usd": args.max_api_usd, "workers": args.workers})
        run_trial(args, deadline, selected, hashes)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
        print(f"LoCoMo paired pilot stopped ({type(error).__name__}). Check the local stage receipts.", file=sys.stderr)
        raise SystemExit(2)
