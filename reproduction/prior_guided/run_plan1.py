#!/usr/bin/env python3
"""Run a frozen LightMem versus Plan 1 comparison on one CUDA host."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import copy
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import multiprocessing
import os
from pathlib import Path
import sys
import time

import api_meter
from api_global_budget import GlobalBudgetGate, read_summary
from plan1_selection import load_full_selection, load_pilot_selection
import run_longmemeval as lme
from run_official_compatible_adapter import CompatibilitySession


MODEL = "gpt-4o-mini-2024-07-18"
ARMS = ("lightmem", "plan1")
MAX_API_USD = 3
MAX_WALL = timedelta(hours=4)
FULL_MAX_API_USD = 25
FULL_MAX_WALL = timedelta(hours=30)
REQUEST_TIMEOUT = 300
BACKUP_WINDOW = 16


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--llmlingua-model", type=Path, required=True)
    cli.add_argument("--embedding-model", type=Path, required=True)
    cli.add_argument("--vendor", type=Path, default=lme.DEFAULT_VENDOR)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    cli.add_argument("--full", action="store_true", help="Run the 500-question protocol with the frozen short prompt")
    cli.add_argument("--verified-backup", action="store_true", help="Require off-Pod evidence checkpoints during a full run")
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--max-api-usd", type=float)
    cli.add_argument("--deadline-utc", help="Timezone-aware UTC deadline")
    return cli


def utc_now():
    return datetime.now(timezone.utc)


def try_lock(path):
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise lme.InfraFailure("Another Plan 1 controller owns this output") from None
    return handle


def bind_json(path, value):
    if path.exists():
        if lme.read_json(path) != value:
            raise lme.InfraFailure(f"Frozen {path.name} differs; existing run was preserved")
    else:
        lme.write_json(path, value)


def check_active(args, deadline, *, starting_request=False):
    buffer = timedelta(seconds=args.timeout + 1) if starting_request else timedelta(0)
    if (args.output / "halt.json").exists() or utc_now() + buffer >= deadline:
        raise lme.InfraFailure("Run halted or insufficient time remains for a new request")


@contextmanager
def request_window(args, deadline):
    prepare = api_meter.APIMeter.prepare

    def guarded(meter, resource, positional, kwargs):
        check_active(args, deadline, starting_request=True)
        return prepare(meter, resource, positional, kwargs)

    api_meter.APIMeter.prepare = guarded
    try:
        yield
    finally:
        api_meter.APIMeter.prepare = prepare


def construct(args, folder, collection, turns, audit, arm):
    from plan1_lightmem import PRIOR_INSTRUCTIONS, SHORT_PRIOR_INSTRUCTIONS, memory_extraction

    store = folder / "pre_store"
    if store.exists():
        raise lme.InfraFailure("Construction store already exists without a completion receipt")
    with lme.opened_memory(args, store, collection, construction=True) as (memory, failures):
        start = time.monotonic()
        with memory_extraction(memory, treatment=arm == "plan1",
                               trace_path=folder / "extraction.jsonl",
                               instructions=SHORT_PRIOR_INSTRUCTIONS if args.full else PRIOR_INSTRUCTIONS,
                               prior_filter=getattr(args, "prior_filter", None)) as stats:
            for index, (messages, final) in enumerate(turns):
                memory.add_memory(messages=copy.deepcopy(messages),
                                  force_segment=final, force_extract=final)
                lme.ensure_clean(failures)
                if index % 20 == 0 or index + 1 == len(turns):
                    lme.write_json(folder / "construct_progress.json", {
                        "turns_consumed": index + 1, "total_turns": len(turns),
                        "updated_at": lme.now(),
                    })
        entries = memory.embedding_retriever.get_all()
        lme.ensure_clean(failures)
        lme.write_json(folder / "pre_entries.json", entries)
        return {
            "arm": arm, "entry_count": len(entries), "history_audit": audit,
            "token_stats": dict(memory.token_stats), "extraction": stats.summary(),
            "construction_seconds_excluding_model_init": time.monotonic() - start,
        }


def arm_folder(root, arm, question_id):
    return lme.question_directory(root / arm, question_id)


def run_arm(args, deadline, arm, config_hash, item, turns, audit, judge_functions):
    qid = item["question_id"]
    folder = arm_folder(args.output, arm, qid)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    collection = f"lme_{hashlib.sha256(qid.encode()).hexdigest()[:24]}"
    actions = {
        "construct": lambda: construct(args, folder, collection, turns, audit, arm),
        "pre-qa": lambda: lme.qa(args, folder, collection, item, "pre"),
        "pre-judge": lambda: lme.judge(args, folder, item, "pre", config_hash, *judge_functions),
        "clone-post": lambda: lme.clone_post(folder),
        "offline-update": lambda: lme.offline_update(args, folder, collection),
        "post-qa": lambda: lme.qa(args, folder, collection, item, "post"),
        "post-judge": lambda: lme.judge(args, folder, item, "post", config_hash, *judge_functions),
    }
    with CompatibilitySession(folder, lme, lme, api_meter, benchmark="lme",
                              vendor=args.vendor).installed(), request_window(args, deadline):
        with api_meter.metered_openai(folder / "api_usage.json", args.max_api_usd) as meter:
            for phase, action in actions.items():
                check_active(args, deadline)
                lme.run_stage(folder, phase, config_hash, action,
                              mutating=phase in {"construct", "clone-post", "offline-update"},
                              assert_healthy=meter.assert_healthy)
                print(f"{qid} {arm} {phase} complete", flush=True)


def run_pair(args, deadline, item, turns, audit, position, hashes):
    sys.path.insert(0, str(args.vendor / "src"))
    judge_functions = lme.official_judge_functions(args.vendor)
    arm_order = ARMS if position % 2 == 0 else ARMS[::-1]
    for arm in arm_order:
        check_active(args, deadline)
        run_arm(args, deadline, arm, hashes[arm], item, turns, audit, judge_functions)


def stage_metrics(folder, totals):
    ledger = folder / "api_usage.json"
    if not ledger.exists():
        return
    for entry in lme.read_json(ledger)["entries"]:
        stage = totals[entry["stage"]]
        stage["attempts"] += 1
        if entry["status"] == "success":
            usage = entry["usage"]
            stage["successful_requests"] += 1
            stage["input_tokens"] += usage["prompt_tokens"]
            stage["output_tokens"] += usage["completion_tokens"]
            stage["actual_nusd"] += entry["actual_nusd"]


def verify_openai_from_pod(args, deadline, config_hash):
    from openai import OpenAI

    folder = args.output / "access-probe"

    def probe():
        with OpenAI(max_retries=0, timeout=args.timeout) as client:
            response = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": "Reply with OK."}],
                max_tokens=8, temperature=0, stream=False,
            )
        if response.model != MODEL or not response.choices[0].message.content:
            raise lme.InfraFailure("Model probe returned an unexpected response")
        return {"model": response.model, "request_id": response._request_id}

    with request_window(args, deadline), api_meter.metered_openai(folder / "api_usage.json", args.max_api_usd) as meter:
        lme.run_stage(folder, "access-probe", config_hash, probe, assert_healthy=meter.assert_healthy)


def trial_summary(root, selection, hashes):
    excluded = [row for row in selection if row.get("paper_excluded")]
    eligible = [row for row in selection if not row.get("paper_excluded")]
    qids = [row["question_id"] for row in eligible]
    scores = {variant: {} for variant in ("pre", "post")}
    arms = {}
    for arm in ARMS:
        for row in excluded:
            qid = row["question_id"]
            receipt = lme.paper_exclusion_path(root / arm, qid)
            if arm_folder(root, arm, qid).exists() or not receipt.is_file():
                raise lme.InfraFailure("Missing exclusion receipt or unexpected experiment work for excluded ID")
            lme.validate_paper_exclusion(lme.read_json(receipt), row["dataset_index"], qid, hashes[arm],
                                         lme.PAPER_DATASET_SHA256)
        totals = defaultdict(lambda: defaultdict(int))
        valid = {variant: {} for variant in scores}
        construction, offline, failures, missing_chains = {}, {}, [], []
        for qid in qids:
            folder = arm_folder(root, arm, qid)
            stage_metrics(folder, totals)
            completed = {}
            for name in lme.PHASES:
                mark = folder / f"{name}.json"
                if not mark.is_file():
                    continue
                row = lme.read_json(mark)
                if row.get("config_hash") != hashes[arm] or row.get("stage") != name:
                    raise lme.InfraFailure("Unexpected stage identity")
                if row.get("status") != "complete":
                    failures.append({"question_id": qid, "stage": name, "status": row["status"]})
                    continue
                completed[name] = row["result"]
            if "construct" in completed:
                construction[qid] = completed["construct"]
            if "offline-update" in completed:
                offline[qid] = completed["offline-update"]
            for variant, required in (("pre", lme.PHASES[:3]), ("post", lme.PHASES)):
                if all(name in completed for name in required):
                    result = completed[f"{variant}-judge"]
                    if (result.get("question_id") != qid or type(result.get("correct")) is not bool
                            or result.get("valid_yes_no") is not True):
                        raise lme.InfraFailure("Judge receipt is invalid")
                    valid[variant][qid] = result["correct"]
            if len(completed) != len(lme.PHASES) or not (folder / "api_usage.json").is_file():
                missing_chains.append(qid)
        for variant in scores:
            scores[variant][arm] = valid[variant]
        arms[arm] = {
            "actual_usage_by_stage": {k: dict(v) for k, v in totals.items()},
            "online_plus_offline_tokens": sum(totals[name][key]
                for name in ("construct", "offline-update") for key in ("input_tokens", "output_tokens")),
            "histories_constructed": len(construction), "histories_updated": len(offline),
            "entries_before_update": sum(row["entry_count"] for row in construction.values()),
            "entries_after_update": sum(row["entry_count_after"] for row in offline.values()),
            "construction_seconds": sum(row["construction_seconds_excluding_model_init"]
                                        for row in construction.values()),
            "offline_update_seconds": sum(row["offline_update_seconds_excluding_model_init"]
                                           for row in offline.values()),
            "extraction_diagnostics_by_history": {qid: row["extraction"] for qid, row in construction.items()},
            "failures": failures, "incomplete_chains": missing_chains,
        }
    paired = {}
    for variant, group in scores.items():
        pairs = [{"question_id": qid, "question_type": spec["question_type"],
                  "lightmem_correct": group["lightmem"][qid], "plan1_correct": group["plan1"][qid]}
                 for qid, spec in zip(qids, eligible) if all(qid in group[arm] for arm in ARMS)]
        paired[variant] = {
            "paired_count": len(pairs), "target_count": len(selection), "questions": pairs,
            "arm_judged_counts": {arm: len(group[arm]) for arm in ARMS},
            "lightmem_correct": sum(row["lightmem_correct"] for row in pairs),
            "plan1_correct": sum(row["plan1_correct"] for row in pairs),
            "improved": sum(not row["lightmem_correct"] and row["plan1_correct"] for row in pairs),
            "regressed": sum(row["lightmem_correct"] and not row["plan1_correct"] for row in pairs),
        }
        if excluded:
            paired[variant].update(accounted_count=len(pairs) + len(excluded), paper_excluded_count=len(excluded))
    result = {"arms": arms, "paired": paired,
              "complete": all(x["paired_count"] == len(qids) for x in paired.values())
                          and not any(arm["failures"] or arm["incomplete_chains"] for arm in arms.values())}
    if excluded:
        result["paper_excluded_ids"] = [row["question_id"] for row in excluded]
    return result


def run_trial(args, deadline, tasks, selection, hashes):
    ledger = args.output / "api_budget.sqlite"
    gate = GlobalBudgetGate(ledger, args.max_api_usd)
    gate.assert_healthy()
    os.environ.update(HW3_GLOBAL_API_LEDGER=str(ledger), HW3_GLOBAL_API_CAP_USD=str(args.max_api_usd),
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    halt = args.output / "halt.json"

    def publish_summary(*, final=False):
        result = trial_summary(args.output, selection, hashes)
        result["api_budget"] = read_summary(ledger)
        probe_usage = defaultdict(lambda: defaultdict(int))
        stage_metrics(args.output / "access-probe", probe_usage)
        result["access_probe_usage"] = {k: dict(v) for k, v in probe_usage.items()}
        all_stages = [stage for arm in result["arms"].values() for stage in arm["actual_usage_by_stage"].values()]
        all_stages.extend(probe_usage.values())
        total_nusd = sum(stage.get("actual_nusd", 0) for stage in all_stages)
        total_success = sum(stage.get("successful_requests", 0) for stage in all_stages)
        reconciled = (total_success == result["api_budget"]["successful_requests"]
                      and total_nusd == round(result["api_budget"]["spent_usd"] * api_meter.NUSD))
        result["provisional"] = not final
        result["local_ledgers_match_global_usage"] = reconciled if final else None
        result["complete"] = final and reconciled and result["complete"] and not halt.exists() and not any(
            result["api_budget"][name] for name in ("in_flight_requests", "unknown_requests", "hard_stop_reason"))
        lme.write_json(args.output / "summary.json", result)
        return result

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        active = set()
        admitted_pairs = 0
        verified_pairs = 0
        backup_identity = None

        def fill_slots():
            nonlocal admitted_pairs, verified_pairs, backup_identity
            limit = len(tasks)
            if args.verified_backup:
                receipt = args.output / "backup-ack.json"
                if receipt.is_file():
                    if backup_identity is None:
                        backup_identity = {
                            f"{name}_sha256": lme.sha256_file(args.output / f"{name}.json")
                            for name in ("launch", "protocol")
                        }
                    ack = lme.read_json(receipt)
                    count = ack.get("verified_pairs")
                    if (type(count) is not int or not verified_pairs <= count <= admitted_pairs
                            or any(ack.get(key) != value for key, value in backup_identity.items())):
                        raise lme.InfraFailure("Backup acknowledgement does not match this run")
                    verified_pairs = count
                limit = min(limit, verified_pairs + BACKUP_WINDOW if verified_pairs else 1)
            while len(active) < args.workers and admitted_pairs < limit:
                task = tasks[admitted_pairs]
                active.add(pool.submit(run_pair, args, deadline, *task, hashes))
                admitted_pairs += 1

        try:
            check_active(args, deadline)
            verify_openai_from_pod(args, deadline, lme.canonical_hash(hashes))
            last_summary = time.monotonic()
            finished_pairs = 0
            while finished_pairs < len(tasks):
                check_active(args, deadline)
                fill_slots()
                if not active:
                    time.sleep(5)
                    continue
                done, active = wait(active, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                check_active(args, deadline)
                if done:
                    finished_pairs += len(done)
                    if args.full:
                        lme.write_json(args.output / "progress.json", {
                            "complete_pairs": finished_pairs, "target_pairs": len(tasks), "updated_at": lme.now(),
                        })
                    if not args.full or time.monotonic() - last_summary >= 180:
                        publish_summary()
                        last_summary = time.monotonic()
        except BaseException as error:
            lme.write_json(halt, {"stopped_at": lme.now(), "error_type": type(error).__name__})
            for future in active:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            publish_summary(final=True)
            raise
    gate.assert_healthy()
    if not publish_summary(final=True)["complete"]:
        raise lme.InfraFailure("Run ended with incomplete paired coverage")


def main(argv=None):
    args = parser().parse_args(argv)
    if args.verified_backup and not args.full:
        raise ValueError("Verified backup admission is supported for full runs only")
    args.data, args.output, args.vendor = (path.resolve() for path in (args.data, args.output, args.vendor))
    args.llmlingua_model = args.llmlingua_model.resolve()
    args.embedding_model = args.embedding_model.resolve()
    if not all((path / "config.json").is_file() for path in (args.llmlingua_model, args.embedding_model)):
        raise lme.InfraFailure("Both verified local model snapshots are required")
    args.llmlingua_model, args.embedding_model = map(str, (args.llmlingua_model, args.embedding_model))
    args.r, args.th, args.model = 0.6, 256, MODEL
    args.device, args.update_workers, args.timeout = "cuda", 5, REQUEST_TIMEOUT
    select = load_full_selection if args.full else load_pilot_selection
    manifest, selected = select(args.data)
    protocol, _ = lme.frozen_protocol(args, selected, manifest["dataset_history_count"])
    utils = "src/lightmem/memory/utils.py"
    protocol["source_hashes"][utils] = lme.sha256_file(args.vendor / utils)
    source_root = Path(__file__).resolve().parent
    protocol["plan1_sources"] = {name: lme.sha256_file(source_root / name) for name in (
        "run_plan1.py", "plan1_lightmem.py", "plan1_selection.py", "api_meter.py",
        "api_global_budget.py", "run_official_compatible_adapter.py")}
    protocol["plan1"] = {"selection": manifest, "arms": list(ARMS), "workers": args.workers,
                         "candidate_count": 3, "candidate_tokens": 128,
                         "scoring_denominator": len(manifest["selection"]),
                         "scoring_policy": "Known corrupt IDs excluded before stratification; report paired coverage",
                         "pair_order": "Alternate by selected position in original dataset order",
                         "source_policy": "Shared strict batch/source binding and native offline update"}
    if args.full:
        from plan1_lightmem import SHORT_PRIOR_INSTRUCTIONS
        protocol["selection"] = [{k: row[k] for k in ("dataset_index", "question_id")}
                                 for row in manifest["selection"]]
        protocol["plan1"].update(
            scope="full", treatment_instruction_tokens=56,
            treatment_instruction_sha256=hashlib.sha256(SHORT_PRIOR_INSTRUCTIONS.encode()).hexdigest(),
            scoring_policy="Five fixed paper-corrupt histories scored incorrect in both arms without processing",
        )
    if args.verified_backup:
        protocol["plan1"]["verified_backup"] = {"initial_pairs": 1, "maximum_unacknowledged_pairs": BACKUP_WINDOW}
    hashes = {arm: lme.canonical_hash({"protocol": protocol, "arm": arm}) for arm in ARMS}
    tasks = []
    for position, (_, item) in enumerate(selected):
        turns, audit = lme.history_turns(item["haystack_sessions"], item["haystack_dates"])
        tasks.append((item, turns, audit, position))
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with try_lock(args.output / "controller.lock"):
        bind_json(args.output / "protocol.json", {"protocol": protocol, "arm_config_hashes": hashes})
        if not args.execute:
            print(f"Plan frozen for {len(tasks)} paired histories. No requests sent.")
            return 0
        max_api_usd, max_wall = (FULL_MAX_API_USD, FULL_MAX_WALL) if args.full else (MAX_API_USD, MAX_WALL)
        if args.max_api_usd is None or not 0 < args.max_api_usd <= max_api_usd:
            raise ValueError(f"Execution requires an explicit API ceiling in (0, {max_api_usd}] USD")
        deadline = datetime.fromisoformat(args.deadline_utc or "")
        if deadline.utcoffset() != timedelta(0) or not utc_now() < deadline <= utc_now() + max_wall:
            raise ValueError("Execution requires a UTC deadline within the selected scope's wall-time limit")
        if not os.environ.get("OPENAI_API_KEY") or any(os.environ.get(name) for name in (
                "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY")):
            raise lme.InfraFailure("A direct OpenAI API key must be set in the process environment")
        check_active(args, deadline)
        bind_json(args.output / "admission.json", {"deadline_utc": deadline.isoformat(),
                                                 "api_ceiling_usd": args.max_api_usd})
        if args.full:
            for arm in ARMS:
                for row in manifest["selection"]:
                    if row["paper_excluded"]:
                        lme.record_paper_exclusion(args.output / arm, row["dataset_index"], row, hashes[arm],
                                                   manifest["dataset_sha256"])
        run_trial(args, deadline, tasks, manifest["selection"], hashes)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
        # Credential-bearing SDK errors must never be printed by the controller.
        print(f"Plan 1 controller stopped ({type(error).__name__}). Check the protocol and stage receipts.",
              file=sys.stderr)
        raise SystemExit(2)
