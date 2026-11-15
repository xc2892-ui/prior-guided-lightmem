#!/usr/bin/env python3
"""Bounded two-history official-script control. Defaults to read-only inspection."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

CAP = .50
PRIOR_PREPARATION_USD = .08065005
IDS = ("e47becba", "118b2229")


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(root, study):
    from prepare_official_comparison import build_artifacts
    source_phase = root / "artifacts/openai-first-main-v2"
    source_plan = read(source_phase / "plan.json")
    if any(sha(root / "reproduction" / name) != expected for name, expected in source_plan["source_sha256"].items()):
        raise RuntimeError("Active frozen scripts changed")
    assets = read(root / "data/assets.verified.json")
    data_path = Path(assets["dataset"]["local_path"])
    data = read(data_path)
    if [row["question_id"] for row in data[:2]] != list(IDS):
        raise RuntimeError("Mechanical fixed sample selection mismatch")
    if study.exists():
        raise RuntimeError("Study directory exists; review required, no replay or budget reset")
    study.mkdir(parents=True)
    base = {"root": str(root), "vendor": str(root / "vendor/LightMem"),
            "model": "gpt-4o-mini-2024-07-18", "r": .5, "th": 256,
            "compressor_path": assets["models"]["compressor"]["local_path"],
            "embedder_path": assets["models"]["embedder"]["local_path"],
            "budget_usd": CAP, "device": "cuda", "timeout": 120}
    tasks = []
    for index, sid in enumerate(IDS):
        fixture = study / "fixtures" / sid
        fixture.mkdir(parents=True)
        original = source_phase / "jobs/lme-r0p5-th256-s0/questions" / (sid + "-" + hashlib.sha256(sid.encode()).hexdigest()[:12])
        if any(read(original / (name + ".json"))["status"] != "complete" for name in
               ("construct", "pre-qa", "pre-judge", "clone-post", "offline-update", "post-qa", "post-judge")):
            raise RuntimeError("Source fixture is not fully complete and closed")
        shutil.copytree(original / "pre_store", fixture / "pre_store")
        shutil.copy2(original / "pre_entries.json", fixture / "pre_entries.json")
        subset = fixture / "data.json"
        write(subset, [data[index]])
        collection = "lme_" + hashlib.sha256(sid.encode()).hexdigest()[:24]
        # Opposite arm ordering across the two fixtures limits simple order effects.
        order = ("official-offline", "wrapper-offline") if index == 0 else ("wrapper-offline", "official-offline")
        for arm in order:
            folder = study / "tasks" / (sid + "-" + arm)
            stores = folder / "collections"
            results = folder / "results"
            results.mkdir(parents=True)
            clone = stores / collection if arm == "official-offline" else folder / "post_store"
            shutil.copytree(fixture / "pre_store", clone)
            config = {**base, "question_id": sid, "data_path": str(subset),
                      "output_dir": str(folder), "results_dir": str(results), "stores_dir": str(stores),
                      "collection_name": collection, "expected_entries_file": str(fixture / "pre_entries.json"),
                      "recording_path": str(folder / "responses.json")}
            config_path = folder / "config.json"
            write(config_path, config)
            if arm == "official-offline":
                generated = folder / "generated"
                generated.mkdir()
                files, manifest = build_artifacts(Path(base["vendor"]), config_path, generated)
                for name, text in files.items():
                    (generated / name).write_text(text)
                command = [sys.executable, "-u", str(root / "reproduction/audits/official_comparison_hooks.py"),
                           "--config", str(config_path), "--script", str(generated / "offline_update.py")]
            else:
                command = [sys.executable, "-u", str(root / "reproduction/audits/comparison_wrapper_worker.py"),
                           "--config", str(config_path), "--mode", "offline-live"]
            tasks.append({"id": folder.name, "arm": arm, "qid": sid, "folder": str(folder), "command": command})
    # Fresh official construction followed by exact-response wrapper replay.
    for index, sid in enumerate(IDS):
        folder = study / "tasks" / (sid + "-official-construct")
        results = folder / "results"
        results.mkdir(parents=True)
        config = {**base, "question_id": sid, "data_path": str(study / "fixtures" / sid / "data.json"),
                  "output_dir": str(folder), "results_dir": str(results),
                  "stores_dir": str(folder / "collections"), "collection_name": sid,
                  "recording_path": str(folder / "responses.json")}
        Path(config["stores_dir"]).mkdir()
        config_path = folder / "config.json"
        write(config_path, config)
        generated = folder / "generated"
        generated.mkdir()
        files, _ = build_artifacts(Path(base["vendor"]), config_path, generated)
        for name, text in files.items():
            (generated / name).write_text(text)
        tasks.append({"id": folder.name, "arm": "official-construct", "qid": sid, "folder": str(folder),
                      "command": [sys.executable, "-u", str(root / "reproduction/audits/official_comparison_hooks.py"),
                                  "--config", str(config_path), "--script", str(generated / "run_lightmem_gpt.py")]})
        replay = study / "tasks" / (sid + "-wrapper-construct-replay")
        replay.mkdir(parents=True)
        replay_config = {**config, "output_dir": str(replay)}
        replay_path = replay / "config.json"
        write(replay_path, replay_config)
        tasks.append({"id": replay.name, "arm": "wrapper-construct-replay", "qid": sid, "folder": str(replay),
                      "command": [sys.executable, "-u", str(root / "reproduction/audits/comparison_wrapper_worker.py"),
                                  "--config", str(replay_path), "--mode", "construct-replay"]})
    plan = {"purpose": "official_script_minimal_configuration_control", "ids": list(IDS),
            "new_API_cap_usd": CAP, "prior_preparation_actual_usd": PRIOR_PREPARATION_USD,
            "preparation_worst_case_usd": PRIOR_PREPARATION_USD + CAP,
            "main_phase_ledger_unchanged": True, "tasks": tasks,
            "limitations": ["Two mechanically selected histories; not a full result reproduction.",
                            "Runtime measured under ongoing4worker background load; order counterbalanced across IDs only.",
                            "Construction response replay is structural, its walltime is not a live API runtime.",
                            "Each history fresh process; cross-history global topic-number drift is not tested by this control."]}
    plan["audit_source_sha256"] = {name: sha(root / "reproduction/audits" / name) for name in
        ("prepare_official_comparison.py", "official_comparison_hooks.py", "comparison_wrapper_worker.py", "run_official_comparison.py")}
    plan["task_config_sha256"] = {task["id"]: sha(Path(task["folder"]) / "config.json") for task in tasks}
    plan["generated_file_sha256"] = {str(p): sha(p) for p in study.glob("tasks/*/generated/*") if p.is_file()}
    plan["frozen_main_source_sha256"] = source_plan["source_sha256"]
    bundle = study / "implementation"
    bundle.mkdir()
    for name in plan["audit_source_sha256"]:
        shutil.copy2(root / "reproduction/audits" / name, bundle / name)
    for name in source_plan["source_sha256"]:
        shutil.copy2(root / "reproduction" / name, bundle / ("frozen-" + name))
    write(study / "plan.json", plan)
    return plan


def summarize(study, plan):
    from official_comparison_hooks import fingerprint
    output = {"offline_pairs": [], "construction_replay_pairs": [], "limitations": plan["limitations"]}
    for sid in IDS:
        official = study / "tasks" / (sid + "-official-offline")
        wrapper = study / "tasks" / (sid + "-wrapper-offline")
        sessions = [read(p / "session.json") for p in (official, wrapper)]
        targets = [read(p / "eligible_targets.json") for p in (official, wrapper)]
        requests = [Counter(c["request_sha256"] for c in s["calls"]) for s in sessions]
        records = [read(official / "official_offline.json"), read(wrapper / "wrapper_result.json")]
        counts = [s["live_API_requests"] for s in sessions]
        if any(target["count"] != count for target, count in zip(targets, counts)):
            raise RuntimeError("An eligible offline target was skipped or a request was repeated")
        output["offline_pairs"].append({
            "question_id": sid, "official_calls": counts[0], "wrapper_calls": counts[1],
            "identical_eligible_target_IDs": targets[0] == targets[1],
            "identical_request_multiset": requests[0] == requests[1],
            "identical_pre_store_fingerprint": read(official / "loaded_pre_proof.json")["entry_fingerprint"] == read(wrapper / "loaded_pre_proof.json")["entry_fingerprint"],
            "official_method_timings": sessions[0]["method_timings"],
            "wrapper_method_timings": sessions[1]["method_timings"],
            "official_queue_workers": 8, "wrapper_queue_workers": 5, "update_workers_both": 5,
            "all_eligible_targets_received_one_request_both": True,
        })
        construction = study / "tasks" / (sid + "-official-construct")
        replay = study / "tasks" / (sid + "-wrapper-construct-replay")
        a, b = [read(p / "pre_entries.json") for p in (construction, replay)]
        output["construction_replay_pairs"].append({
            "question_id": sid, "official_entries": len(a), "wrapper_entries": len(b),
            "identical_full_entries_ignoring_UUID_only": fingerprint(a, ignore_ids=True) == fingerprint(b, ignore_ids=True),
            "official_construct": read(construction / "official_construct.json"),
            "wrapper_replay": read(replay / "wrapper_result.json"),
            "replayed_responses": read(replay / "session.json")["replayed_responses"],
            "live_API_requests_in_replay": read(replay / "session.json")["live_API_requests"],
        })
    output["all_offline_checks_pass"] = all(
        x["identical_eligible_target_IDs"] and x["identical_request_multiset"]
        and x["identical_pre_store_fingerprint"] and x["official_calls"] == x["wrapper_calls"]
        for x in output["offline_pairs"])
    output["all_construction_replays_identical"] = all(x["identical_full_entries_ignoring_UUID_only"]
                                                       for x in output["construction_replay_pairs"])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/hw3-lightmem"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--prior-zero-request-study", type=Path)
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"would_run": list(IDS), "total_comparison_cap_usd": CAP,
                          "preparation_worst_case_usd": CAP + PRIOR_PREPARATION_USD,
                          "API_requests": 0}))
        return
    if args.key_stdin:
        key = sys.stdin.readline().strip()
        if not key.startswith("sk-") or len(key) < 20:
            raise RuntimeError("Protected stdin credential is required")
        os.environ["OPENAI_API_KEY"] = key
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("No credential available")
    root, study = args.root.resolve(), args.study.resolve()
    sys.path.insert(0, str(root / "reproduction"))
    from api_global_budget import GlobalBudgetGate, read_summary
    prior_evidence = None
    if args.prior_zero_request_study:
        prior = args.prior_zero_request_study.resolve()
        prior_state = read(prior / "status.json")
        prior_usage = read_summary(prior / "comparison_api_budget.sqlite")
        if (prior_state["status"] != "failed" or prior_usage["successful_requests"]
                or prior_usage["committed_usd"] or prior_usage["in_flight_requests"]
                or prior_usage["unknown_requests"]):
            raise RuntimeError("Only a verified zero-request failed setup may be replaced here")
        try:
            os.kill(prior_state["controller_pid"], 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError("Previous comparison controller is still alive")
        prior_evidence = {"prior_study": str(prior), "preserved_prior_usage": prior_usage,
                          "reason": "Setup rejected float32 database reload normalization; zero requests confirmed"}
    if CAP + PRIOR_PREPARATION_USD > 1:
        raise RuntimeError("Preparation envelope would be exceeded")
    plan = prepare(root, study)
    if prior_evidence:
        plan["prior_zero_request_failure"] = prior_evidence
        write(study / "plan.json", plan)
    gate = GlobalBudgetGate(study / "comparison_api_budget.sqlite", CAP)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false", "HW3_GLOBAL_API_LEDGER": str(study / "comparison_api_budget.sqlite"),
           "HW3_GLOBAL_API_CAP_USD": str(CAP)}
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY"):
        env.pop(name, None)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "2"
    env["PYTHONPATH"] = os.pathsep.join([str(root / "reproduction/audits"), str(root / "reproduction"), str(root / "vendor/LightMem/src")])
    state = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
             "controller_pid": os.getpid(), "jobs": {}}
    write(study / "status.json", state)
    deadline = time.monotonic() + 1800
    child = None
    try:
        for task in plan["tasks"]:
            if any(sha(root / "reproduction" / name) != expected for name, expected in plan["frozen_main_source_sha256"].items()):
                raise RuntimeError("Active wrapper/budget source changed during comparison")
            if any(sha(root / "reproduction/audits" / name) != expected for name, expected in plan["audit_source_sha256"].items()):
                raise RuntimeError("Reviewed comparison source changed")
            if any(sha(Path(path)) != expected for path, expected in plan["generated_file_sha256"].items()):
                raise RuntimeError("Minimal official copy or diff changed")
            if sha(Path(task["folder"]) / "config.json") != plan["task_config_sha256"][task["id"]]:
                raise RuntimeError("Frozen comparison task configuration changed")
            if time.monotonic() >= deadline:
                raise TimeoutError("Bounded comparison time limit")
            folder = Path(task["folder"])
            state["active_job"] = task["id"]
            state["jobs"][task["id"]] = {"status": "running"}
            write(study / "status.json", state)
            with (folder / "stdout.log").open("ab", buffering=0) as log:
                task_env = {**env, "HW3_COMPARISON_CONFIG": str(folder / "config.json")}
                child = subprocess.Popen(task["command"], cwd=folder, env=task_env, stdout=log,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                child.wait(timeout=max(1, deadline - time.monotonic()))
            if child.returncode != 0 or read(folder / "session.json")["status"] != "complete":
                raise RuntimeError("Comparison child failed; preserved logs/ledger, no automatic retry")
            required = ("official_offline.json" if task["arm"] == "official-offline" else
                        "official_online_complete.json" if task["arm"] == "official-construct" else "wrapper_result.json")
            if not (folder / required).exists():
                raise RuntimeError("Official script swallowed failure; missing completion proof")
            state["jobs"][task["id"]] = {"status": "complete"}
            state["budget"] = read_summary(study / "comparison_api_budget.sqlite")
            write(study / "status.json", state)
            print(json.dumps({"job": task["id"], "status": "complete", "budget": state["budget"]}), flush=True)
            child = None
        results = summarize(study, plan)
        results["actual_API_budget"] = read_summary(study / "comparison_api_budget.sqlite")
        write(study / "results.json", results)
        state["status"] = "complete"
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        state.update(status="failed", error_type=type(exc).__name__,
                     budget=read_summary(study / "comparison_api_budget.sqlite"))
        raise
    finally:
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        write(study / "status.json", state)


if __name__ == "__main__":
    main()
