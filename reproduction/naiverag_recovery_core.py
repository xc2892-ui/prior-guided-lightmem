"""Versioned, evidence-preserving NaiveRAG recovery. Standard-library import.

Completed old histories are references, never rerun. Only closed, hash-checked
construction snapshots may be cloned. A specifically reviewed successful HTTP
answer may be adopted through a sidecar while its old failed marker is retained.
The transient retrieval failure's root cause remains unestablished.
"""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import uuid
import os

OLD_CONFIG = "113b92cb102e5ff5ca7fbc59199d7ee9096a78d17c927839f4ed9a60660a24fc"
OLD_PLAN_SHA = "a00484fd3426f9b012cbef163628a2fc637893b2f98dc18331407112dda959ab"
PRIOR_NUSD = 47443200
CAP_NUSD = 4952556800
ORIGINAL_CAP_NUSD = 5000000000
NEW_REQUESTS = 771
STAGES = ("construct", "retrieve", "qa", "judge")
MODEL = "gpt-4o-mini-2024-07-18"
DATA_SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
BASE_FILES = ("run_naiverag_baseline.py", "launch_naiverag_baseline.py", "run_naiverag_worker.py",
              "naiverag_official.py", "fulltext_official.py", "api_meter.py", "api_global_budget.py")


class RecoveryError(RuntimeError):
    pass


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n"); f.flush(); os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def history_directory(phase, qid):
    return Path(phase) / "histories" / hashlib.sha256(qid.encode()).hexdigest()


def load_base(base_root, expected_sha256):
    """Import only byte-locked private copies, never execute an upstream CLI."""
    folder = Path(base_root) / "reproduction"
    for name in BASE_FILES:
        if name not in expected_sha256 or sha(folder / name) != expected_sha256[name]:
            raise RecoveryError("Frozen seven-source base mismatch")
    names = ("api_global_budget", "api_meter", "naiverag_official", "fulltext_official",
             "run_naiverag_worker", "run_naiverag_baseline")
    saved = {name: sys.modules.pop(name, None) for name in names}
    sys.path.insert(0, str(folder))
    try:
        loaded = {name: importlib.import_module(name) for name in names}
        for name, module in loaded.items():
            if Path(module.__file__).resolve() != (folder / (name + ".py")).resolve():
                raise RecoveryError("Base import escaped the locked copy")
        base = SimpleNamespace(gate=loaded["api_global_budget"], metering=loaded["api_meter"],
            official=loaded["naiverag_official"], benchmark=loaded["fulltext_official"],
            worker=loaded["run_naiverag_worker"], controller=loaded["run_naiverag_baseline"])
        base.controller.modules = lambda _root: (base.official, base.benchmark)
        return base
    finally:
        sys.path.pop(0)
        for name in names:
            sys.modules.pop(name, None)
            if saved[name] is not None:
                sys.modules[name] = saved[name]


def ref(path, phase, job_id, config_hash, origin="old_complete"):
    return {"path": str(Path(path).resolve()), "sha256": sha(path),
        "phase_root": str(Path(phase).resolve()), "job_id": job_id,
        "config_hash": config_hash, "origin": origin}


def resolve(reference):
    if sha(reference["path"]) != reference["sha256"]:
        raise RecoveryError("Immutable stage reference bytes changed")
    return read(reference["path"])


def sqlite_rows(path):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        requests = {r["id"]: dict(r) for r in db.execute("SELECT * FROM requests")}
        meta = dict(db.execute("SELECT * FROM metadata WHERE id=1").fetchone())
    return requests, meta


def settled_http(phase, job_id, qid, stage, rid, expected_messages, *, adoption=False):
    """Verify actual provider bytes against both ledgers, including charged orphans."""
    phase = Path(phase); root = phase / "jobs" / job_id
    request_path = root / "requests" / (rid + ".json.gz")
    response_path = root / "responses" / (rid + ".json")
    with gzip.open(request_path, "rt") as f:
        request = json.load(f)
    response = read(response_path)
    body, raw = request["body"], response["response"]
    for value in (request, response):
        if (value["question_id"], value["stage"], value["local_request_id"]) != (qid, stage, rid):
            raise RecoveryError("Actual HTTP identity mismatch")
    gid = request["global_request_id"]
    if response["global_request_id"] != gid or request["request_sha256"] != canonical(body):
        raise RecoveryError("Raw HTTP hash/global identity mismatch")
    if (body["messages"] != expected_messages or body["model"] != MODEL or body["max_tokens"] != (800 if stage == "qa" else 10)
            or body.get("n", 1) != 1 or body["temperature"] != 0 or body.get("stream", False) is not False):
        raise RecoveryError("Actual HTTP differs from unchanged scientific protocol")
    if len(raw["choices"]) != 1 or raw["model"] != MODEL:
        raise RecoveryError("Actual SDK completion/model mismatch")
    choice = raw["choices"][0]; text = choice["message"]["content"]
    if not isinstance(text, str) or not text.strip() or choice["finish_reason"] not in ("stop", "length"):
        raise RecoveryError("No reusable actual nonempty provider answer")
    if not adoption and response.get("settlement_succeeded") is not True:
        raise RecoveryError("Ordinary completed stage lacks successful settlement audit")
    if response.get("response_sha256") != canonical(raw):
        raise RecoveryError("Actual response bytes changed")
    local = read(root / "api_usage.json")
    entries = [e for e in local["entries"] if e["id"] == rid]
    if len(entries) != 1:
        raise RecoveryError("Missing or duplicated actual local fee entry")
    paid = entries[0]
    usage = raw["usage"]; cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    numeric = {"prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"], "cached_prompt_tokens": cached}
    if any(type(n) is not int or n < 0 for n in numeric.values()) or cached > usage["prompt_tokens"]:
        raise RecoveryError("Invalid actual token usage")
    actual = (usage["prompt_tokens"] - cached) * 150 + cached * 75 + usage["completion_tokens"] * 600
    globals_, _ = sqlite_rows(phase / "global_api_budget.sqlite")
    global_row = globals_.get(gid)
    if (paid["status"] != "success" or paid["stage"] != stage or paid["usage"] != numeric
            or paid["actual_nusd"] != actual or paid["response_model"] != MODEL
            or paid["request_id"] != response["provider_request_id"] or not global_row
            or global_row["status"] != "success" or global_row["actual_nusd"] != actual
            or json.loads(global_row["usage_json"]) != numeric or global_row["stage"] != stage
            or global_row["run_tag"] != str(root.absolute()) or global_row["model"] != paid["model"]
            or global_row["owner_pid"] != paid["owner_pid"] or global_row["owner_host"] != paid["owner_host"]):
        raise RecoveryError("Actual SDK/local/global fee proof mismatch")
    return {"question_id": qid, "stage": stage, "local_request_id": rid, "global_request_id": gid,
        "text": text.strip(), "finish_reason": choice["finish_reason"], "messages_sha256": canonical(expected_messages),
        "actual_nusd": actual, "usage": numeric, "started_at": paid["started_at"], "ended_at": paid["ended_at"],
        "provider_request_id": response["provider_request_id"],
        "request": {"path": str(request_path), "sha256": sha(request_path)},
        "response": {"path": str(response_path), "sha256": sha(response_path)},
        "local_ledger": {"path": str(root / "api_usage.json"), "sha256": sha(root / "api_usage.json")}}


def verify_construct(reference, item, base):
    record = resolve(reference)
    if (record.get("status") != "complete" or record.get("stage") != "construct"
            or record.get("config_hash") != reference["config_hash"]
            or record.get("question_id") != item["question_id"] or record.get("job_id") != reference["job_id"]):
        raise RecoveryError("Only an actually complete construction can be imported")
    temporary_plan = {"config_hash": reference["config_hash"], "protocol": {"paths": {"phase_root": reference["phase_root"]}}}
    result = record["result"]
    base.controller.verify_snapshot(result["store_snapshot"], Path(reference["phase_root"]))
    base.controller.verify_raw_vectors(temporary_plan, item, result)
    expected = sum(len(session) for session in item["haystack_sessions"])
    if result["raw_message_count"] != expected or result["stored_entry_count"] != expected:
        raise RecoveryError("Closed construction is not one raw entry per complete input message")
    return record


def build_inventory(old_phase, data, base):
    """Deterministic all-history evidence audit. No writes, models or API calls."""
    old_phase = Path(old_phase).resolve(); old_plan_path = old_phase / "plan.json"; old_plan = read(old_plan_path)
    if sha(old_plan_path) != OLD_PLAN_SHA or old_plan["config_hash"] != OLD_CONFIG or canonical(old_plan["protocol"]) != OLD_CONFIG:
        raise RecoveryError("Unexpected stopped generation identity")
    if len(data) != 500 or [x["question_id"] for x in data] != old_plan["protocol"]["dataset"]["question_ids"]:
        raise RecoveryError("Recovery must preserve exact all500 identities/order")
    # This checks all114 fully completed raw/store/template/score chains, while
    # accurately leaving the stopped partial rows incomplete.
    old_summary = base.controller.collect_phase(old_plan, data, require_complete=False, verify_payloads=True)
    rows, meta = sqlite_rows(old_phase / "global_api_budget.sqlite")
    if (len(rows) != 229 or any(r["status"] != "success" for r in rows.values())
            or meta["spent_nusd"] != PRIOR_NUSD or meta["reserved_nusd"] or meta["unknown_nusd"]):
        raise RecoveryError("Old all-attempt fees are unsettled or differ from approved carry")
    locals_ = base.controller.local_ledgers(old_plan)
    all_local = {rid: e for entries in locals_.values() for rid, e in entries.items()}
    if len(all_local) != 229 or any(e["status"] != "success" for e in all_local.values()) or sum(e["actual_nusd"] for e in all_local.values()) != PRIOR_NUSD:
        raise RecoveryError("Old local fee set does not reconcile to the229 successful HTTP requests")
    entries, counts, selected_old, selected_global = [], Counter(), set(), set()
    old_judge = base.benchmark.load_official(old_plan["protocol"]["paths"]["benchmark_root"])
    for index, item in enumerate(data):
        qid = item["question_id"]; folder = history_directory(old_phase, qid)
        job = next(j for j in old_plan["jobs"].values() if index in j["indices"])
        refs = {}; records = {}
        for stage in STAGES:
            path = folder / (stage + ".json")
            if path.exists():
                record = read(path)
                if (record.get("question_id"), record.get("dataset_index"), record.get("config_hash"), record.get("stage")) != (qid, index, OLD_CONFIG, stage):
                    raise RecoveryError("Old stage identity mismatch")
                records[stage] = record
                if record.get("status") == "complete":
                    refs[stage] = ref(path, old_phase, job["job_id"], OLD_CONFIG)
        complete = all(s in refs for s in STAGES)
        if "construct" in refs:
            verify_construct(refs["construct"], item, base)
        mode = "complete_import" if complete else ("partial_clone" if "construct" in refs else "fresh")
        # Partial output is not silently promoted. Only closed construction and
        # the specifically reviewed idx203 retrieval/HTTP answer are reusable.
        selected_refs = refs if complete else ({"construct": refs["construct"]} if "construct" in refs else {})
        adoption = None
        if complete:
            for stage in ("qa", "judge"):
                result = records[stage]["result"]
                messages = records["retrieve"]["result"]["messages"] if stage == "qa" else [{"role": "user", "content":
                    base.benchmark.build_judge_prompt(item, records["qa"]["result"]["text"], official=old_judge)}]
                proof = settled_http(old_phase, job["job_id"], qid, stage, result["local_request_id"], messages)
                if proof["text"] != result["text"] or proof["messages_sha256"] != result["messages_sha256"]:
                    raise RecoveryError("Completed import differs from actual settled HTTP")
                if proof["global_request_id"] in selected_global:
                    raise RecoveryError("Old actual global HTTP ID was selected more than once")
                selected_global.add(proof["global_request_id"])
                selected_old.add(result["local_request_id"])
        if index == 203:
            if qid != "ba358f49" or mode != "partial_clone" or "retrieve" not in refs:
                raise RecoveryError("Reviewed HTTP orphan identity/prerequisites changed")
            failed = records.get("qa", {})
            if failed.get("status") != "infra_failure" or failed.get("error_type") != "MeteringError":
                raise RecoveryError("Known-success adoption requires the specifically reviewed failed-stage evidence")
            selected_refs["retrieve"] = refs["retrieve"]
            matches = []
            for path in (old_phase / "jobs" / job["job_id"] / "responses").glob("*.json"):
                response = read(path)
                if (response.get("question_id"), response.get("stage")) == (qid, "qa"):
                    matches.append(response["local_request_id"])
            if len(matches) != 1:
                raise RecoveryError("Exactly one reviewed known-success HTTP answer required")
            proof = settled_http(old_phase, job["job_id"], qid, "qa", matches[0], records["retrieve"]["result"]["messages"], adoption=True)
            if proof["usage"] != {"prompt_tokens": 815, "completion_tokens": 73, "cached_prompt_tokens": 0} or proof["actual_nusd"] != 166050 or proof["finish_reason"] != "stop":
                raise RecoveryError("Reviewed collateral HTTP proof differs")
            adoption = {"schema_version": 2, "status": "adopted_known_success_http", "question_id": qid,
                "dataset_index": index, "old_config_hash": OLD_CONFIG,
                "old_failed_stage": ref(folder / "qa.json", old_phase, job["job_id"], OLD_CONFIG, "old_failed_stage_preserved"),
                "proof": proof, "reason": "Successful nonempty HTTP answer settled during controller cancellation; only judge remains. Old failed marker is preserved."}
            selected_old.add(proof["local_request_id"])
            if proof["global_request_id"] in selected_global:
                raise RecoveryError("Known HTTP adoption duplicates a completed actual request")
            selected_global.add(proof["global_request_id"])
            counts["qa_adoption"] += 1
        entries.append({"index": index, "question_id": qid, "mode": mode, "stage_refs": selected_refs, "qa_adoption": adoption})
        counts[mode] += 1
    if dict(counts) != {"complete_import": 114, "partial_clone": 8, "fresh": 378, "qa_adoption": 1}:
        # Counter insertion order is immaterial; dict equality remains exact.
        raise RecoveryError("Stopped all500 evidence inventory differs from approved114/8/378/1")
    if selected_old != set(all_local) or selected_global != set(rows):
        raise RecoveryError("Old229 actual HTTP requests are not exactly covered by completed imports plus reviewed adoption")
    counts["expected_new_requests"] = NEW_REQUESTS
    return {"schema_version": 2, "old_phase_root": str(old_phase), "old_config_hash": OLD_CONFIG,
        "old_plan_sha256": sha(old_plan_path), "old_global_ledger_sha256": sha(old_phase / "global_api_budget.sqlite"),
        "old_success_requests": 229, "old_actual_nusd": PRIOR_NUSD,
        "old_local_ledgers": {jid: {"path": str(old_phase / "jobs" / jid / "api_usage.json"),
            "sha256": sha(old_phase / "jobs" / jid / "api_usage.json")} for jid in locals_},
        "counts": dict(counts), "entries": entries,
        "root_cause_status": "Not reproduced in a fresh isolated closed-snapshot process; original root cause is unestablished.",
        "old_complete_correct": old_summary["correct"], "import_selection": "All complete histories selected by execution state, never accuracy."}


def check_sources(plan):
    p = plan["protocol"]; root = Path(p["paths"]["root"])
    if canonical(p) != plan["config_hash"] or canonical({k: v for k, v in plan.items() if k != "plan_hash"}) != plan["plan_hash"]:
        raise RecoveryError("Recovery canonical plan/config hash mismatch")
    for name, expected in {**p["source_sha256"], **p["base_source_sha256"]}.items():
        if (Path(name).name != name or sha(root / "reproduction" / name) != expected
                or sha(Path(p["paths"]["phase_root"]) / "implementation" / name) != expected):
            raise RecoveryError("Frozen recovery/base source changed")
    for key in ("inventory", "adoption"):
        if sha(p["paths"][key + "_file"]) != p[key + "_sha256"]:
            raise RecoveryError("Approved recovery evidence file changed")
    if sha(Path(p["paths"]["old_phase_root"]) / "global_api_budget.sqlite") != p["old_global_ledger_sha256"]:
        raise RecoveryError("Stopped old global ledger changed")
    if sha(Path(p["paths"]["old_phase_root"]) / "plan.json") != OLD_PLAN_SHA:
        raise RecoveryError("Stopped old canonical plan bytes changed")
    for value in read(p["paths"]["inventory_file"])["old_local_ledgers"].values():
        if sha(value["path"]) != value["sha256"]:
            raise RecoveryError("Stopped old local ledger changed")


def verify_plan(plan, data):
    check_sources(plan); p = plan["protocol"]
    if (p["old_config_hash"] != OLD_CONFIG or p["old_plan_sha256"] != OLD_PLAN_SHA
            or len(data) != 500 or p["dataset"]["sha256"] != DATA_SHA
            or [x["question_id"] for x in data] != p["dataset"]["question_ids"]
            or len({x["question_id"] for x in data}) != 500 or p["dataset"]["instances"] != 500
            or sha(p["dataset"]["path"]) != DATA_SHA
            or p["dataset"]["selection"] != [{"dataset_index": i, "question_id": x["question_id"]} for i, x in enumerate(data)]):
        raise RecoveryError("Original scientific cohort identity changed")
    b = p["budget"]
    if (Decimal(str(b["cap_usd"])) != Decimal(CAP_NUSD) / 10**9 or b["prior_actual_nusd"] != PRIOR_NUSD
            or b["original_cap_nusd"] != ORIGINAL_CAP_NUSD or b["expected_new_requests"] != NEW_REQUESTS
            or Path(b["ledger"]).resolve() != (Path(p["paths"]["phase_root"]) / "global_api_budget.sqlite").resolve()):
        raise RecoveryError("Recovery cannot obtain a fresh USD5 allowance")
    inventory = read(p["paths"]["inventory_file"])
    if (len(inventory["entries"]) != 500 or any(e["index"] != i or e["question_id"] != data[i]["question_id"]
            for i, e in enumerate(inventory["entries"]))
            or inventory["old_config_hash"] != OLD_CONFIG or inventory["old_actual_nusd"] != PRIOR_NUSD
            or inventory["old_success_requests"] != 229
            or inventory["counts"] != {"complete_import": 114, "partial_clone": 8, "fresh": 378, "qa_adoption": 1, "expected_new_requests": NEW_REQUESTS}):
        raise RecoveryError("Fixed500 recovery inventory required")
    if p.get("scientific_settings") != read(Path(p["paths"]["old_phase_root"]) / "plan.json")["protocol"]["scientific_settings"]:
        raise RecoveryError("Recovery must preserve all original scientific settings")
    modes = Counter(e["mode"] for e in inventory["entries"])
    if modes != Counter(complete_import=114, partial_clone=8, fresh=378):
        raise RecoveryError("Recovery evidence modes changed")
    expected_jobs = {"q" + f'{e["index"]:05d}' for e in inventory["entries"] if e["mode"] != "complete_import"}
    if set(plan["jobs"]) != expected_jobs:
        raise RecoveryError("Only386 previously incomplete histories may execute")
    for jid, job in plan["jobs"].items():
        index = job["index"]
        if (jid != "q" + f'{index:05d}' or job["job_id"] != jid or job["question_id"] != data[index]["question_id"]
                or inventory["entries"][index]["mode"] == "complete_import"
                or Path(job["selection_file"]).resolve() != (Path(p["paths"]["phase_root"]) / "selections" / (jid + ".json")).resolve()):
            raise RecoveryError("Immutable one-history job partition changed")
    for entry in inventory["entries"]:
        stages = set(entry["stage_refs"])
        expected = set(STAGES) if entry["mode"] == "complete_import" else ({"construct", "retrieve"} if entry["qa_adoption"] else ({"construct"} if entry["mode"] == "partial_clone" else set()))
        if stages != expected or bool(entry["qa_adoption"]) != (entry["index"] == 203):
            raise RecoveryError("Recovery stage reference/adoption scope changed")
    expected_adoptions = {"schema_version": 2, "old_config_hash": OLD_CONFIG, "items": [e["qa_adoption"] for e in inventory["entries"] if e["qa_adoption"]]}
    if read(p["paths"]["adoption_file"]) != expected_adoptions:
        raise RecoveryError("Recovery adoption evidence list changed")
    base = load_base(p["paths"]["old_base_root"], p["base_source_sha256"])
    if p["scientific_settings"] != base.official.SETTINGS:
        raise RecoveryError("Original public adapter settings changed")
    provenance = Path(p["paths"]["dependency_provenance_file"])
    if (sha(provenance) != p["dependency_provenance_file_sha256"] or read(provenance) != p["dependency_provenance"]
            or base.official.dependency_proof() != p["dependency_provenance"]):
        raise RecoveryError("Frozen installed external backend provenance changed")
    if (base.official.source_proof(p["paths"]["official_root"]) != p["official_source_proof"]
            or base.benchmark.audit_sources(p["paths"]["benchmark_root"]) != p["benchmark_source_proof"]):
        raise RecoveryError("Frozen public source proof changed")
    embedding = Path(p["paths"]["embedding_model"]).resolve()
    files = p["embedding_assets"]["file_sha256"]
    if "model.safetensors" not in files:
        raise RecoveryError("Complete frozen local MiniLM assets required")
    for name, expected in files.items():
        asset = (embedding / name).resolve()
        if not asset.is_relative_to(embedding) or sha(asset) != expected:
            raise RecoveryError("Frozen local MiniLM asset changed")
    return inventory


def prepare_inputs(plan):
    """Write explicit reference/adoption sidecars, never counterfeit old stages."""
    p = plan["protocol"]; phase = Path(p["paths"]["phase_root"])
    inventory = read(p["paths"]["inventory_file"])
    for entry in inventory["entries"]:
        if entry["mode"] == "complete_import":
            target = phase / "imports" / (entry["question_id"] + ".json")
            value = {"schema_version": 2, "config_hash": plan["config_hash"], "original_config_reference": OLD_CONFIG, "entry": entry}
            if target.exists() and read(target) != value:
                raise RecoveryError("Existing imported reference differs")
            if not target.exists():
                write(target, value)
        if entry["qa_adoption"]:
            target = phase / "adoptions" / (entry["question_id"] + ".json")
            value = {**entry["qa_adoption"], "recovery_cohort_config_hash": plan["config_hash"]}
            if target.exists() and read(target) != value:
                raise RecoveryError("Existing known-HTTP adoption differs")
            if not target.exists():
                write(target, value)


def stage_source(plan, entry, stage):
    """Resolve old immutable reference, explicit HTTP adoption, or new native stage."""
    p = plan["protocol"]; phase = Path(p["paths"]["phase_root"])
    if stage == "qa" and entry["qa_adoption"]:
        path = phase / "adoptions" / (entry["question_id"] + ".json")
        value = read(path)
        expected = {**entry["qa_adoption"], "recovery_cohort_config_hash": plan["config_hash"]}
        if value != expected:
            raise RecoveryError("Known-success HTTP adoption changed")
        failed = resolve(value["old_failed_stage"])
        if (failed.get("status") != "infra_failure" or failed.get("error_type") != "MeteringError"
                or failed.get("question_id") != "ba358f49" or failed.get("dataset_index") != 203
                or failed.get("stage") != "qa" or failed.get("config_hash") != OLD_CONFIG):
            raise RecoveryError("Preserved failed-stage adoption evidence changed")
        return {"origin": "known_success_http", "record": value, "result": value["proof"],
            "phase_root": p["paths"]["old_phase_root"],
            "job_id": value["old_failed_stage"]["job_id"], "config_hash": OLD_CONFIG}
    if stage in entry["stage_refs"]:
        reference = entry["stage_refs"][stage]; value = resolve(reference)
        if (value.get("status") != "complete" or value.get("stage") != stage
                or value.get("question_id") != entry["question_id"] or value.get("dataset_index") != entry["index"]
                or value.get("config_hash") != OLD_CONFIG or value.get("job_id") != reference["job_id"]):
            raise RecoveryError("Imported stage identity/status mismatch")
        return {"origin": "old_complete", "record": value, "result": value["result"],
            "phase_root": reference["phase_root"], "job_id": reference["job_id"], "config_hash": OLD_CONFIG}
    path = history_directory(phase, entry["question_id"]) / (stage + ".json")
    if not path.exists():
        return None
    value = read(path)
    if (value.get("config_hash"), value.get("question_id"), value.get("dataset_index"), value.get("stage")) != (
            plan["config_hash"], entry["question_id"], entry["index"], stage):
        raise RecoveryError("Native recovery stage identity mismatch")
    job_id = "q" + f'{entry["index"]:05d}'
    if value.get("job_id") != job_id:
        raise RecoveryError("Native stage was not run by its one-history process")
    return {"origin": "new_native", "record": value, "result": value.get("result"),
        "phase_root": str(phase), "job_id": job_id, "config_hash": plan["config_hash"]}


def collect_recovery(plan, data, *, require_complete=False, verify_payloads=False):
    """Fixed500 source-aware scientific and all-attempt billing collector; no SDK."""
    inventory = verify_plan(plan, data); p = plan["protocol"]; phase = Path(p["paths"]["phase_root"])
    base = load_base(p["paths"]["old_base_root"], p["base_source_sha256"])
    op = base.benchmark.load_official(p["paths"]["benchmark_root"]) if verify_payloads else None
    counts = Counter(); missing = []; failures = []; correct = 0; by_type = {}
    selected = {"old": set(), "new": set()}; globals_selected = {"old": set(), "new": set()}
    add_seconds = wall_seconds = clone_seconds = retrieval_seconds = queried_clone_seconds = 0.; stage_origins = Counter()
    actual_folders = {x.name for x in (phase / "histories").iterdir()} if (phase / "histories").exists() else set()
    expected_folders = {history_directory(phase, e["question_id"]).name for e in inventory["entries"] if e["mode"] != "complete_import"}
    if actual_folders - expected_folders:
        raise RecoveryError("Unexpected recovery history folder/import execution")
    for index, (entry, item) in enumerate(zip(inventory["entries"], data)):
        if entry["index"] != index or entry["question_id"] != item["question_id"]:
            raise RecoveryError("Inventory order/identity changed")
        if entry["mode"] == "complete_import":
            value = read(phase / "imports" / (entry["question_id"] + ".json"))
            expected = {"schema_version": 2, "config_hash": plan["config_hash"], "original_config_reference": OLD_CONFIG, "entry": entry}
            if value != expected:
                raise RecoveryError("Explicit complete-history reference changed")
        new_folder = history_directory(phase, entry["question_id"])
        for stage in entry["stage_refs"]:
            if (new_folder / (stage + ".json")).exists():
                raise RecoveryError("Imported stages may not be replaced with native completion markers")
        if entry["qa_adoption"] and (new_folder / "qa.json").exists():
            raise RecoveryError("Adopted HTTP must remain an explicit sidecar, not a fake completed stage")
        sources = {s: stage_source(plan, entry, s) for s in STAGES}
        all_complete = True
        for name, source in sources.items():
            complete = source and (source["origin"] == "known_success_http" or source["record"].get("status") == "complete")
            if complete:
                counts[name] += 1; stage_origins[source["origin"] + ":" + name] += 1
            else:
                all_complete = False
                if source and source["record"].get("status") != "in_progress":
                    failures.append({"question_id": item["question_id"], "stage": name, "status": source["record"].get("status")})
        if not all_complete:
            missing.append(item["question_id"]); continue
        construction = sources["construct"]["result"]
        add = construction["official_total_add_time_seconds"]; wall = construction["construction_wall_seconds"]
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in (add, wall)):
            raise RecoveryError("Invalid measured imported/native runtime")
        add_seconds += add; wall_seconds += wall
        retrieval_wall = sources["retrieve"]["record"]["wall_seconds"]
        if type(retrieval_wall) not in (int, float) or not math.isfinite(retrieval_wall) or retrieval_wall < 0:
            raise RecoveryError("Invalid observed retrieval runtime")
        retrieval_seconds += retrieval_wall
        answer = sources["qa"]["result"]; judged = sources["judge"]["result"]
        if not isinstance(answer["text"], str) or not answer["text"] or type(judged.get("correct")) is not bool:
            raise RecoveryError("Actual answer/boolean judgment missing")
        correct += int(judged["correct"])
        b = by_type.setdefault(item["question_type"], {"target": 0, "judged": 0, "correct": 0})
        b["judged"] += 1; b["correct"] += int(judged["correct"])
        if not verify_payloads:
            continue
        csource = sources["construct"]
        cplan = {"config_hash": csource["config_hash"], "protocol": {"paths": {"phase_root": csource["phase_root"]}}}
        base.controller.verify_snapshot(construction["store_snapshot"], Path(csource["phase_root"]))
        base.controller.verify_raw_vectors(cplan, item, construction)
        if entry["mode"] != "complete_import":
            clone = read(history_directory(phase, item["question_id"]) / "clone.json")
            expected_reference = entry["stage_refs"].get("construct") or ref(history_directory(phase, item["question_id"]) / "construct.json",
                phase, "q" + f'{entry["index"]:05d}', plan["config_hash"], "new_native")
            if (clone.get("status") != "complete" or clone.get("config_hash") != plan["config_hash"]
                    or clone["source_construct_ref"] != expected_reference
                    or clone["source_snapshot"] != construction["store_snapshot"]
                    or clone["query_executed"] != (not bool(entry["qa_adoption"]))):
                raise RecoveryError("Closed-store clone lineage changed")
            source_files = {(r["path"], r["bytes"], r["sha256"]) for r in construction["store_snapshot"]["files"]}
            clone_files = {(r["path"], r["bytes"], r["sha256"]) for r in clone["clone_snapshot_before_retrieval"]["files"]}
            if source_files != clone_files:
                raise RecoveryError("Cloned store did not start with the exact closed source bytes")
            duration = clone["wall_seconds"]
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
                raise RecoveryError("Invalid separately measured clone I/O time")
            if Path(clone["clone_path"]).resolve() != (history_directory(phase, item["question_id"]) / "retrieval-store").resolve():
                raise RecoveryError("Retrieval clone is outside the assigned private history store")
            clone_seconds += duration
            if clone["query_executed"]:
                queried_clone_seconds += duration
        retrieval = sources["retrieve"]["result"]
        if retrieval["top_k"] != 10 or retrieval["question_sha256"] != canonical(item["question"]):
            raise RecoveryError("Unchanged top10 retrieval identity mismatch")
        memories = retrieval["retrieved_memories"]
        if not isinstance(memories, list) or not 1 <= len(memories) <= 10 or retrieval["retrieved_count"] != len(memories):
            raise RecoveryError("Original nonempty top10 result count required")
        with gzip.open(construction["raw_vectors"]["path"], "rt") as handle:
            raw_entries = {str(e["id"]): e for e in json.load(handle)["entries"]}
        ids = set()
        for memory in memories:
            rid = str(memory["metadata"]["id"]); original = raw_entries.get(rid)
            if rid in ids or original is None or memory["content"] != original["memory"]:
                raise RecoveryError("Actual retrieval does not refer to unique original indexed entries")
            ids.add(rid)
            used = {"Time": original.get("timestamp"), "Memory": original.get("memory")}
            if memory["used_content"] != "\n".join(f"{k}: {v}" for k, v in used.items() if v is not None):
                raise RecoveryError("Original NaiveRAG used_content representation changed")
        messages = base.official.build_qa_messages(p["paths"]["official_root"], item["question"], memories)
        if messages != retrieval["messages"] or canonical(messages) != retrieval["messages_sha256"]:
            raise RecoveryError("Official original QA template changed")
        expected_judge = [{"role": "user", "content": base.benchmark.build_judge_prompt(item, answer["text"], official=op)}]
        for name, expected in (("qa", messages), ("judge", expected_judge)):
            source = sources[name]; result = source["result"]
            proof = settled_http(source["phase_root"], source["job_id"], item["question_id"], name,
                result["local_request_id"], expected, adoption=source["origin"] == "known_success_http")
            if proof["text"] != result["text"] or proof["finish_reason"] != result["finish_reason"] or proof["messages_sha256"] != result["messages_sha256"]:
                raise RecoveryError("Stage/adoption does not equal the actual provider output")
            record = source["record"] if source["origin"] != "known_success_http" else resolve(source["record"]["old_failed_stage"])
            end = record.get("completed_at", record.get("failed_at"))
            if not record["started_at"] <= proof["started_at"] <= proof["ended_at"] <= end:
                raise RecoveryError("Actual paid HTTP falls outside its preserved stage interval")
            generation = "new" if source["origin"] == "new_native" else "old"
            if proof["local_request_id"] in selected[generation] or proof["global_request_id"] in globals_selected[generation]:
                raise RecoveryError("Actual HTTP request reused across scientific stages")
            selected[generation].add(proof["local_request_id"]); globals_selected[generation].add(proof["global_request_id"])
        if judged["correct"] != base.benchmark.official_score(judged["text"], official=op):
            raise RecoveryError("Original yes-substring judgment changed")
        if entry["mode"] != "complete_import":
            job_root = phase / "jobs" / ("q" + f'{entry["index"]:05d}')
            runtime = read(job_root / "runtime.json"); job_status = read(job_root / "status.json")
            if (runtime["config_hash"] != plan["config_hash"] or runtime["dependency"] != p["dependency_provenance"]
                    or runtime["source_sha256"] != p["source_sha256"] or runtime["base_source_sha256"] != p["base_source_sha256"]
                    or runtime["embedding_API_requests"] != 0 or job_status["status"] != "complete"
                    or job_status["config_hash"] != plan["config_hash"] or job_status["question_id"] != entry["question_id"]):
                raise RecoveryError("One-history process runtime/source/dependency/completion proof changed")
    for item in data:
        by_type.setdefault(item["question_type"], {"target": 0, "judged": 0, "correct": 0})["target"] += 1
    complete = all(counts[s] == 500 for s in STAGES) and not missing and not failures
    result = {"schema_version": 2, "method": "NaiveRAG", "benchmark": "LongMemEval-S",
        "config_hash": plan["config_hash"], "recovery_cohort_config_hash": plan["config_hash"],
        "original_config_reference": OLD_CONFIG, "original_reference_config_hash": OLD_CONFIG,
        "complete": complete, "target": 500, "final_fixed_denominator": 500,
        "actual_QA": counts["qa"], "actual_judged": counts["judge"], "correct": correct,
        "accounted": 500 - len(missing), "complete_histories": 500 - len(missing), "paper_excluded": 0,
        "paper_accuracy_percent": 61.0, "memory_construction_LLM_calls": 0, "memory_construction_LLM_tokens": 0,
        "accuracy": correct / 500 if complete else None, "accuracy_percent": correct / 5 if complete else None,
        "stage_counts": dict(counts), "stage_origins": dict(stage_origins), "by_question_type": by_type,
        "missing_ids": missing, "infra_failures": failures,
        "official_total_add_time_seconds": add_seconds,
        "official_total_add_time_mean_seconds": add_seconds / 500 if complete else None,
        "construction_wall_seconds": wall_seconds, "construction_wall_mean_seconds": wall_seconds / 500 if complete else None,
        "recovery_clone_wall_seconds_separate": clone_seconds,
        "retrieval_wall_seconds_excluding_recovery_clone": retrieval_seconds,
        "retrieval_wall_seconds_including_recovery_query_clone": retrieval_seconds + queried_clone_seconds,
        "runtime_disclosure": "Mixed original completed construction/114 full histories and new per-history process measurements. Each new query opens an exact verified closed snapshot clone in a fresh history process. Isolation is engineering; root cause unestablished. Clone time is separate, not repeated construction.",
        "strict_raw_and_store_verification": bool(verify_payloads and complete), "model_requests_by_collector": 0}
    if require_complete and not complete:
        raise RecoveryError("Incomplete fixed500 recovery coverage")
    if complete and verify_payloads:
        new_local = {}
        for jid in plan["jobs"]:
            path = phase / "jobs" / jid / "api_usage.json"
            values = read(path)["entries"]
            for value in values:
                if value["id"] in new_local:
                    raise RecoveryError("Duplicate new local HTTP ID")
                new_local[value["id"]] = value
        old_globals, old_meta = sqlite_rows(Path(p["paths"]["old_phase_root"]) / "global_api_budget.sqlite")
        new_globals, new_meta = sqlite_rows(phase / "global_api_budget.sqlite")
        if (len(selected["old"]) != 229 or len(selected["new"]) != NEW_REQUESTS
                or set(new_local) != selected["new"] or set(old_globals) != globals_selected["old"]
                or set(new_globals) != globals_selected["new"]
                or selected["old"] & selected["new"] or globals_selected["old"] & globals_selected["new"]
                or any(e["status"] != "success" for e in new_local.values())
                or any(e["status"] != "success" for e in new_globals.values())):
            raise RecoveryError("Old229 plus new771 actual request sets do not form exactly1000")
        for jid in plan["jobs"]:
            job_root = phase / "jobs" / jid
            expected = {r["id"] for r in read(job_root / "api_usage.json")["entries"]}
            if ({f.name[:-8] for f in (job_root / "requests").glob("*.json.gz")} != expected
                    or {f.stem for f in (job_root / "responses").glob("*.json")} != expected):
                raise RecoveryError("New raw request/response set differs from all actual local HTTP fees")
        spent = sum(e["actual_nusd"] for e in new_local.values())
        if (old_meta["spent_nusd"] != PRIOR_NUSD or old_meta["reserved_nusd"] or old_meta["unknown_nusd"]
                or new_meta["spent_nusd"] != spent or new_meta["reserved_nusd"] or new_meta["unknown_nusd"]
                or new_meta["hard_stop_reason"] or new_meta["cap_nusd"] != CAP_NUSD
                or PRIOR_NUSD + spent > ORIGINAL_CAP_NUSD):
            raise RecoveryError("Cumulative original USD5 envelope/billing reconciliation failed")
        result.update(API_successful_requests=1000, API_actual_nusd=PRIOR_NUSD + spent,
            API_actual_usd=(PRIOR_NUSD + spent) / 10**9,
            all_attempts_API_actual_nusd=PRIOR_NUSD + spent,
            local_global_usage_cost_payload_and_score_chain_verified=True,
            budget_carry={"prior_actual_nusd": PRIOR_NUSD, "new_actual_nusd": spent,
                "new_cap_nusd": CAP_NUSD, "total_actual_nusd": PRIOR_NUSD + spent,
                "original_cap_nusd": ORIGINAL_CAP_NUSD, "old_success_requests": 229,
                "new_success_requests": NEW_REQUESTS})
    return result


def safe_exception(error, phase):
    """No str/repr/locals, provider messages or credentials in diagnostic output."""
    chain, seen = [], set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current)); frames = []
        tb = current.__traceback__
        while tb:
            frames.append({"file": Path(tb.tb_frame.f_code.co_filename).name,
                "function": tb.tb_frame.f_code.co_name, "line": tb.tb_lineno})
            tb = tb.tb_next
        chain.append({"module": type(current).__module__, "type": type(current).__name__, "frames": frames})
        current = current.__cause__ or current.__context__
    return {"phase": phase, "exception_chain": chain}
