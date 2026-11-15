#!/usr/bin/env python3
"""Read-only proof and in-memory JSON views for completed failed-phase histories.

No database is opened, no store is copied, no API is called, and this module
writes no files.  build_imports() is the interface for a reviewed continuation
controller; its caller alone materializes fresh JSON-only import views.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys


CONFIG_ID = "lme-r0p6-th256"
PHASES = ("construct", "pre-qa", "pre-judge", "clone-post", "offline-update", "post-qa", "post-judge")


def load_json(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def timestamp(value):
    if not isinstance(value, str):
        raise RuntimeError("Missing interval timestamp")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset().total_seconds() != 0:
        raise RuntimeError("Expected an aware UTC timestamp")
    return result


def dead(pid):
    if type(pid) is not int or pid <= 1:
        raise RuntimeError("Invalid prior process PID")
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


def empty_totals():
    return {"calls": 0, "input_tokens": 0, "output_tokens": 0,
            "cached_input_tokens": 0, "actual_nusd": 0}


def add_request(totals, entry):
    usage = entry["usage"]
    prompt, completion, cached = (usage["prompt_tokens"], usage["completion_tokens"], usage.get("cached_prompt_tokens", 0))
    if (any(type(n) is not int or n < 0 for n in (prompt, completion, cached, entry["actual_nusd"]))
            or cached > prompt):
        raise RuntimeError("Invalid settled request usage")
    if entry["actual_nusd"] != (prompt - cached) * 150 + cached * 75 + completion * 600:
        raise RuntimeError("Settled nominal cost differs from the frozen text-only tariff")
    totals["calls"] += 1
    totals["input_tokens"] += prompt
    totals["output_tokens"] += completion
    totals["cached_input_tokens"] += cached
    totals["actual_nusd"] += entry["actual_nusd"]


def build_imports(root, old_plan, inputs, base):
    """Return jobs/files_by_job/proof, entirely in memory; never mutate inputs."""
    root = Path(root).resolve()
    engine = Path(old_plan["phase_root"]).resolve()
    if not engine.is_relative_to(root / "artifacts"):
        raise RuntimeError("Old engine is outside the project artifacts")
    if base.canonical_hash({k: v for k, v in old_plan.items() if k != "plan_hash"}) != old_plan["plan_hash"]:
        raise RuntimeError("Old plan hash mismatch")
    state, state_sha = load_json(engine / "status.json")
    if state.get("status") not in base.TERMINAL_FAILURES or state.get("plan_hash") != old_plan["plan_hash"]:
        raise RuntimeError("Import requires the terminally failed matching old engine")
    pids = {state["controller_pid"], *[j["pid"] for j in state["jobs"].values() if j.get("pid")]}
    if not all(dead(pid) for pid in pids):
        raise RuntimeError("Import is forbidden while an old controller/worker remains alive")
    source_checks = {}
    for name, expected in old_plan["source_sha256"].items():
        actual = hashlib.sha256((root / "reproduction" / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError("Old frozen source changed")
        source_checks[name] = actual
    old_jobs = [j for j in old_plan["jobs"] if j["config_id"] == CONFIG_ID]
    if len(old_jobs) != 4:
        raise RuntimeError("Expected exactly four r0.6 shards")

    imported_jobs, files_by_job, job_proofs = [], {}, []
    seen_requests, seen_provider_ids, seen_history_ids = set(), set(), set()
    all_actual = selected_actual = unselected_actual = total_success = selected_success = 0
    complete_count = exclusion_count = 0
    for job in old_jobs:
        source = Path(job["output"]).resolve()
        if not source.is_relative_to(engine / "jobs"):
            raise RuntimeError("Old job output is outside its preserved engine")
        # Independent fixed-identity/judge validation by the frozen collector.
        checked = base.collect_job(job, inputs, require_complete=False)
        protocol, protocol_sha = load_json(source / "protocol.json")
        settings = protocol["protocol"]
        expected_hash = job["adapter_config_hash"]
        if (protocol.get("config_hash") != expected_hash or settings["selection"] != job["selection"]
                or base.canonical_hash({k: v for k, v in settings.items() if k != "selection"}) != expected_hash):
            raise RuntimeError("Old protocol/selection mismatch")
        ledger, ledger_sha = load_json(source / "api_usage.json")
        if ledger.get("version") != 1 or not isinstance(ledger.get("entries"), list):
            raise RuntimeError("Unknown local API ledger schema")
        windows = defaultdict(list)
        complete, exclusions = {}, {}
        stage_data, stage_sha, source_directories = {}, {}, {}
        selection = {item["question_id"]: item for item in job["selection"]}
        for sid in job["expected_ids"]:
            folder = base.lme.question_directory(source, sid)
            idx = selection[sid]["dataset_index"]
            if base.lme.paper_exclusion_for(idx, {"question_id": sid}, job["dataset_sha256"]):
                receipt_path = base.lme.paper_exclusion_path(source, sid)
                if folder.exists():
                    raise RuntimeError("Paper-excluded history has execution artifacts")
                if receipt_path.exists():
                    receipt, digest = load_json(receipt_path)
                    base.lme.validate_paper_exclusion(receipt, idx, sid, expected_hash, job["dataset_sha256"])
                    exclusions[sid] = {"receipt": receipt, "sha256": digest, "path": str(receipt_path)}
                continue
            records, hashes = {}, {}
            for stage in PHASES:
                path = folder / (stage + ".json")
                if not path.exists():
                    continue
                record, digest = load_json(path)
                if record.get("stage") != stage or record.get("config_hash") != expected_hash:
                    raise RuntimeError("Stage identity/config mismatch")
                records[stage], hashes[stage] = record, digest
                end_name = "completed_at" if record.get("status") == "complete" else "failed_at"
                if record.get(end_name):
                    start, end = timestamp(record["started_at"]), timestamp(record[end_name])
                    if end < start:
                        raise RuntimeError("Reversed stage interval")
                    windows[stage].append({"sid": sid, "start": start, "end": end,
                                           "status": record["status"], "path": str(path)})
            if all(records.get(stage, {}).get("status") == "complete" for stage in PHASES):
                if sid in seen_history_ids:
                    raise RuntimeError("Duplicate completed history across shards")
                seen_history_ids.add(sid)
                previous_end = None
                for stage in PHASES:
                    record = records[stage]
                    start, end = timestamp(record["started_at"]), timestamp(record["completed_at"])
                    if previous_end is not None and start < previous_end:
                        raise RuntimeError("Overlapping stages within a completed history")
                    previous_end = end
                judges = {}
                for variant in ("pre", "post"):
                    result = records[variant + "-judge"]["result"]
                    if result.get("question_id") != sid or type(result.get("correct")) is not bool:
                        raise RuntimeError("Completed judge identity/label mismatch")
                    if records[variant + "-qa"]["result"].get("question_id") != sid:
                        raise RuntimeError("Completed QA identity mismatch")
                    judges[variant] = {"question_id": sid, "correct": result["correct"]}
                if any(records[stage]["result"].get("swallowed_failures") != []
                       for stage in ("construct", "offline-update")):
                    raise RuntimeError("Completed memory stage has no clean-interceptor proof")
                complete[sid] = {"judges": judges, "requests": [], "by_stage": {name: empty_totals() for name in PHASES}}
                stage_data[sid], stage_sha[sid], source_directories[sid] = records, hashes, str(folder)
        if len(complete) != checked["histories_complete"] or len(exclusions) != checked["paper_excluded"]:
            raise RuntimeError("Independent completion selection disagrees with frozen collector")
        for stage, intervals in windows.items():
            intervals.sort(key=lambda w: w["start"])
            if any(a["end"] > b["start"] for a, b in zip(intervals, intervals[1:])):
                raise RuntimeError("Same-stage history intervals overlap; attribution is ambiguous")

        selected_entries, unselected_entries = [], []
        source_totals, kept_totals, dropped_totals = empty_totals(), empty_totals(), empty_totals()
        unresolved = []
        for entry in ledger["entries"]:
            identifier = entry.get("id")
            if not isinstance(identifier, str) or identifier in seen_requests:
                raise RuntimeError("Missing/duplicate local request ID")
            seen_requests.add(identifier)
            if entry.get("status") != "success":
                unresolved.append({"id": identifier, "stage": entry.get("stage"), "status": entry.get("status"),
                                   "reserved_nusd": entry.get("reserved_nusd"), "reason": "never imported"})
                continue
            provider = entry.get("request_id")
            if provider:
                if provider in seen_provider_ids:
                    raise RuntimeError("Duplicate provider request ID across source ledger entries")
                seen_provider_ids.add(provider)
            start, end = timestamp(entry["started_at"]), timestamp(entry["ended_at"])
            if end < start or entry.get("stage") not in PHASES:
                raise RuntimeError("Invalid successful request interval/stage")
            matches = [w for w in windows[entry["stage"]] if w["start"] <= start and end <= w["end"]]
            if len(matches) != 1:
                raise RuntimeError("Successful request is cross-period/unassigned/multiply assigned")
            owner = matches[0]
            add_request(source_totals, entry)
            if owner["sid"] in complete:
                if owner["status"] != "complete":
                    raise RuntimeError("Selected request belongs to a failed stage")
                selected_entries.append(copy.deepcopy(entry))
                complete[owner["sid"]]["requests"].append(identifier)
                add_request(complete[owner["sid"]]["by_stage"][entry["stage"]], entry)
                add_request(kept_totals, entry)
            else:
                add_request(dropped_totals, entry)
                unselected_entries.append({"id": identifier, "request_id": provider,
                    "question_id": owner["sid"], "stage": entry["stage"],
                    "started_at": entry["started_at"], "ended_at": entry["ended_at"],
                    "actual_nusd": entry["actual_nusd"], "usage": entry["usage"],
                    "reason": "history lacks all seven complete stages; fee retained in attempt cash ledger"})
        if unresolved:
            raise RuntimeError("Old local ledger has non-success entries; explicit cash review required")

        history_proofs = []
        for sid, result in complete.items():
            by_stage, records = result["by_stage"], stage_data[sid]
            if by_stage["clone-post"]["calls"] != 0 or any(by_stage[name]["calls"] != 1
                    for name in ("pre-qa", "pre-judge", "post-qa", "post-judge")):
                raise RuntimeError("Completed history has wrong clone/QA/judge request coverage")
            for stage, prefix in (("construct", "add_memory"), ("offline-update", "update")):
                stats = records[stage]["result"]["token_stats"]
                if ((stats[prefix + "_calls"], stats[prefix + "_prompt_tokens"], stats[prefix + "_completion_tokens"])
                        != (by_stage[stage]["calls"], by_stage[stage]["input_tokens"], by_stage[stage]["output_tokens"])):
                    raise RuntimeError("Selected stage ledger differs from frozen memory token_stats")
            history_proofs.append({"question_id": sid, "selection": selection[sid],
                "source_directory": source_directories[sid], "stage_sha256": stage_sha[sid],
                "stage_intervals": {stage: {key: records[stage][key] for key in ("started_at", "completed_at")}
                                    for stage in PHASES},
                "judge_identity_and_bool": result["judges"], "selected_request_ids": result["requests"],
                "selected_actual_nusd": sum(v["actual_nusd"] for v in by_stage.values()),
                "by_stage": by_stage,
                "strict_JSON_success_path_evidence": "All seven frozen stages complete, construct/offline swallowed_failures empty; strict response JSON guard therefore did not reject any selected stage."})

        selected_ids = set(complete) | set(exclusions)
        chosen_selection = [copy.deepcopy(e) for e in job["selection"] if e["question_id"] in selected_ids]
        view_protocol = copy.deepcopy(protocol)
        view_protocol["protocol"]["selection"] = chosen_selection
        if base.canonical_hash({k: v for k, v in view_protocol["protocol"].items() if k != "selection"}) != expected_hash:
            raise RuntimeError("Changing only view selection unexpectedly changed frozen configuration hash")
        import_id = job["id"] + "-import-v3"
        imported = copy.deepcopy(job)
        imported.update(id=import_id, output=None, expected_ids=[e["question_id"] for e in chosen_selection],
                        selection=chosen_selection, read_only_import=True, source_job_id=job["id"])
        imported.pop("command", None)
        files = {"protocol.json": view_protocol,
                 "api_usage.json": {**{k: copy.deepcopy(v) for k, v in ledger.items() if k != "entries"}, "entries": selected_entries}}
        for sid in complete:
            basename = base.lme.question_directory(source, sid).name
            for stage in PHASES:
                files[f"questions/{basename}/{stage}.json"] = stage_data[sid][stage]
        for sid, receipt in exclusions.items():
            files["dispositions/" + Path(receipt["path"]).name] = receipt["receipt"]
        files_by_job[import_id] = files
        imported_jobs.append(imported)
        if source_totals["calls"] != kept_totals["calls"] + dropped_totals["calls"] or source_totals["actual_nusd"] != kept_totals["actual_nusd"] + dropped_totals["actual_nusd"]:
            raise RuntimeError("Selected/unselected partition does not conserve requests and costs")
        job_proofs.append({"source_job_id": job["id"], "import_job_id": import_id,
            "source_output": str(source), "protocol_sha256": protocol_sha, "source_ledger_sha256": ledger_sha,
            "config_hash": expected_hash, "completed_history_count": len(complete),
            "paper_excluded_count": len(exclusions), "import_selection": chosen_selection,
            "source_ledger_totals": source_totals, "selected_totals": kept_totals,
            "unselected_totals": dropped_totals, "completed_histories": history_proofs,
            "paper_excluded": [{"question_id": sid, "selection": selection[sid], "receipt_path": r["path"], "receipt_sha256": r["sha256"]} for sid, r in exclusions.items()],
            "unselected_success_requests": unselected_entries, "all_success_requests_assigned_exactly_once": True,
            "cross_period_request_count": 0, "unresolved_entry_count": 0,
            "new_view_must_not_be_executed_or_archived_as_a_store_job": True})
        all_actual += source_totals["actual_nusd"]
        selected_actual += kept_totals["actual_nusd"]
        unselected_actual += dropped_totals["actual_nusd"]
        total_success += source_totals["calls"]
        selected_success += kept_totals["calls"]
        complete_count += len(complete)
        exclusion_count += len(exclusions)
        if load_json(source / "api_usage.json")[1] != ledger_sha or load_json(source / "protocol.json")[1] != protocol_sha:
            raise RuntimeError("Old protocol/ledger changed during read-only proof")
    proof = {"version": 1, "status": "verified_JSON_only_import_spec_not_materialized",
        "old_engine": str(engine), "old_plan_hash": old_plan["plan_hash"], "old_status_sha256": state_sha,
        "frozen_source_sha256": source_checks, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_histories": complete_count, "paper_excluded": exclusion_count,
        "import_accounted_histories": complete_count + exclusion_count,
        "source_success_requests": total_success, "selected_success_requests": selected_success,
        "unselected_success_requests": total_success - selected_success,
        "source_actual_nusd": all_actual, "selected_actual_nusd": selected_actual,
        "unselected_actual_nusd": unselected_actual,
        "selected_actual_usd": selected_actual / 10**9, "unselected_actual_usd": unselected_actual / 10**9,
        "fee_policy": "Full source fee stays in old-attempt cash ledger. Only selected successful request entries enter result-efficiency views; no cash reset and no new charge.",
        "selection_policy": "Every and only seven-stage-complete history, independent of correctness, plus existing validated paper-exclusion receipts.",
        "interval_policy": "Success request starts and ends wholly within exactly one same-stage history interval; all source successes partitioned with zero crossing/ambiguity.",
        "view_policy": "Fresh JSON-only views; preserve frozen config_hash, change selection only, no copied/opened stores; never send import jobs to execution/archive groups.",
        "compatibility_policy": "Legacy config hash does not encode an external shim. New controller must separately record shim source/behavior changes; selected old histories prove only the prior strict successful path.",
        "API_requests_by_audit": 0, "databases_opened_by_audit": 0, "remote_writes_by_audit": 0,
        "jobs": job_proofs}
    return {"jobs": imported_jobs, "files_by_job": files_by_job, "proof": proof}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/hw3-lightmem"))
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--expected-completed", type=int, default=158)
    parser.add_argument("--expected-excluded", type=int, default=2)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    engine = (args.engine or root / "artifacts/openai-first-main-v3/engine").resolve()
    sys.path.insert(0, str(root / "reproduction"))
    base = importlib.import_module("run_openai_phase")
    old_plan, _ = load_json(engine / "plan.json")
    # Collector needs only fixed LME identities here, never full haystacks/gold.
    identities = {e["question_id"]: {"question_id": e["question_id"]}
                  for job in old_plan["jobs"] if job["kind"] == "lme" for e in job["selection"]}
    bundle = build_imports(root, old_plan, {"lme": list(identities.values()), "locomo": []}, base)
    proof = bundle["proof"]
    if proof["completed_histories"] != args.expected_completed or proof["paper_excluded"] != args.expected_excluded:
        raise RuntimeError("Observed import counts differ from the reviewed cohort")
    # CLI is deliberately compact enough for local capture, not the full view
    # payload.  A controller calls build_imports for in-memory materialization.
    print(json.dumps(proof, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "import_proof_rejected", "error_type": type(error).__name__,
                          "reason": str(error)}), file=sys.stderr)
        raise SystemExit(2)
