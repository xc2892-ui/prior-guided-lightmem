"""Evidence-preserving FullText LoCoMo recovery; stdlib-only import.

The unanswered, previously prepared HTTP request is blocked unless an explicit
separate user-authorization record is bound into a new reviewed plan. Its old
unknown charge is retained even if a fresh attempt is later authorized.
"""
from __future__ import annotations
from collections import Counter
from contextlib import closing
from decimal import Decimal
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import uuid

OLD_CONFIG = "4694bb7a70a801d9dbf2da338fb7ad2c016a39acae7c618432b1ab377f71a122"
OLD_PLAN_SHA = "f7158d42444609e657c4388d1417346eed72d7ca310e27929a14c4af936facc4"
UNKNOWN_QID = "conv-42:43"
UNKNOWN_GLOBAL_ID = "a92da28b831b40e0a8813cefccc9a2d5"
UNKNOWN_LOCAL_ID = "88785aadbe484dbe8f7e2eb467322de9"
OLD_ACTUAL = 366098250
OLD_UNKNOWN = 15124200
OLD_COMMIT = OLD_ACTUAL + OLD_UNKNOWN
CAP = 15000000000 - OLD_COMMIT
DATA_SHA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
NEW_FILES = ("fulltext_locomo_recovery.py", "run_fulltext_locomo_recovery.py")
STAGES = ("retrieve", "qa", "judge")


class RecoveryError(RuntimeError):
    pass


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("x") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def history(phase, sample):
    return Path(phase) / "histories" / hashlib.sha256(sample.encode()).hexdigest()


def qfolder(phase, sample, qa_index):
    return history(phase, sample) / "qas" / f"{qa_index:05d}"


def reference(path, phase, job_id, config_hash):
    return {"path": str(Path(path).absolute()), "sha256": sha(path),
        "phase_root": str(Path(phase).absolute()), "job_id": job_id, "config_hash": config_hash}


def resolve(ref):
    if sha(ref["path"]) != ref["sha256"]:
        raise RecoveryError("Immutable source-stage bytes changed")
    return read(ref["path"])


def sql(path, table):
    if table not in {"requests", "metadata", "pacing"}:
        raise RecoveryError("Unknown readonly evidence table")
    with closing(sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        return [dict(r) for r in db.execute("SELECT * FROM " + table)]


def budget_snapshot(path):
    if not Path(path).exists():
        return {"requests": {}, "metadata": {"spent_nusd": 0, "unknown_nusd": 0,
            "reserved_nusd": 0, "hard_stop_reason": None, "cap_nusd": CAP}}
    with closing(sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row; db.execute("BEGIN")
        rows = {r["id"]: dict(r) for r in db.execute("SELECT * FROM requests")}
        meta = dict(db.execute("SELECT * FROM metadata WHERE id=1").fetchone())
    return {"requests": rows, "metadata": meta}


def load_base(root, expected):
    folder = Path(root) / "reproduction"
    for name, digest in expected.items():
        if Path(name).name != name or sha(folder / name) != digest:
            raise RecoveryError("Frozen original eight-source bytes changed")
    names = ("api_global_budget", "api_meter", "locomo_baselines_official",
        "run_locomo_baseline_worker", "run_locomo_baseline_campaign")
    saved = {n: sys.modules.pop(n, None) for n in names}; sys.path.insert(0, str(folder))
    try:
        modules = {n: importlib.import_module(n) for n in names}
        for name, module in modules.items():
            if Path(module.__file__).absolute() != (folder / (name + ".py")).absolute():
                raise RecoveryError("Original import escaped its locked source directory")
        base = SimpleNamespace(gate=modules[names[0]], meter=modules[names[1]], official=modules[names[2]],
            worker=modules[names[3]], controller=modules[names[4]])
        base.controller.official_module = lambda _root: base.official
        return base
    finally:
        sys.path.pop(0)
        for name in names:
            sys.modules.pop(name, None)
            if saved[name] is not None:
                sys.modules[name] = saved[name]


def local_ledgers(phase, jobs):
    result = {}; all_ids = set()
    for jid in jobs:
        path = Path(phase) / "jobs" / jid / "api_usage.json"
        if not path.exists():
            continue
        values = read(path)["entries"]; rows = {v["id"]: v for v in values}
        if len(rows) != len(values) or all_ids.intersection(rows):
            raise RecoveryError("Duplicate local HTTP identifier")
        all_ids.update(rows); result[jid] = rows
    return result


def raw_request(phase, jid, rid):
    path = Path(phase) / "jobs" / jid / "requests" / (rid + ".json.gz")
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def verify_paid(base, plan, job, item, qi, stage, marker, messages, ledgers, globals_, local_ids, global_ids):
    values = base.controller.verify_request(plan, job, item, qi, stage, marker, messages, ledgers, local_ids, global_ids)
    phase = Path(plan["protocol"]["paths"]["phase_root"]); rid = marker["result"]["local_request_id"]
    request = raw_request(phase, job["job_id"], rid); gid = request["global_request_id"]
    paid = ledgers[job["job_id"]][rid]; row = globals_[gid]
    if (row["status"] != "success" or row["actual_nusd"] != paid["actual_nusd"]
            or json.loads(row["usage_json"]) != values or row["stage"] != stage
            or row["model"] != paid["model"] or row["owner_pid"] != paid["owner_pid"]
            or row["owner_host"] != paid["owner_host"]
            or row["run_tag"] != str((phase / "jobs" / job["job_id"]).absolute())):
        raise RecoveryError("Actual SDK/local/global request and fee identity mismatch")
    return {**values, "actual_nusd": paid["actual_nusd"], "calls": 1}


def build_inventory(old_plan, data, base):
    """Audit all1540 identities, all484 successes and the single unknown."""
    p = old_plan["protocol"]; phase = Path(p["paths"]["phase_root"])
    if old_plan["config_hash"] != OLD_CONFIG or sha(phase / "plan.json") != OLD_PLAN_SHA:
        raise RecoveryError("Unexpected stopped original FullText cohort")
    if p["dataset"]["sha256"] != DATA_SHA or len(data) != 10:
        raise RecoveryError("Exact original LoCoMo data required")
    globals_ = {r["id"]: r for r in sql(phase / "global_api_budget.sqlite", "requests")}
    meta = sql(phase / "global_api_budget.sqlite", "metadata")[0]
    successful = {k for k, v in globals_.items() if v["status"] == "success"}
    unknowns = [v for v in globals_.values() if v["status"] == "unknown"]
    if (len(globals_) != 485 or len(successful) != 484 or len(unknowns) != 1
            or meta["spent_nusd"] != OLD_ACTUAL or meta["unknown_nusd"] != OLD_UNKNOWN or meta["reserved_nusd"]):
        raise RecoveryError("Approved old484success plus one unknown commitment differs")
    unknown = unknowns[0]
    if (unknown["id"] != UNKNOWN_GLOBAL_ID or unknown["reserved_nusd"] != OLD_UNKNOWN
            or unknown.get("error_type") != "APIConnectionError"):
        raise RecoveryError("Original unknown HTTP identity differs")
    ledgers = local_ledgers(phase, old_plan["jobs"])
    local_all = {rid: row for entries in ledgers.values() for rid, row in entries.items()}
    if len(local_all) != 485:
        raise RecoveryError("All485 original local attempts must be preserved")
    request_map = {}; raw_refs = []; response_refs = []
    for jid, entries in ledgers.items():
        job_root = phase / "jobs" / jid
        if {f.name[:-8] for f in (job_root / "requests").glob("*.json.gz")} != set(entries):
            raise RecoveryError("Original prepare/request evidence set differs")
        expected_responses = {rid for rid, e in entries.items() if e["status"] == "success"}
        if {f.stem for f in (job_root / "responses").glob("*.json")} != expected_responses:
            raise RecoveryError("Unknown must have no response; all successes need raw responses")
        for rid in entries:
            request = raw_request(phase, jid, rid); gid = request["global_request_id"]
            if gid not in globals_ or gid in request_map:
                raise RecoveryError("Original local-global preparation join is not one-to-one")
            request_map[gid] = (jid, rid, request)
            raw_refs.append(reference(job_root / "requests" / (rid + ".json.gz"), phase, jid, OLD_CONFIG))
            if rid in expected_responses:
                response_refs.append(reference(job_root / "responses" / (rid + ".json"), phase, jid, OLD_CONFIG))
    if set(request_map) != set(globals_):
        raise RecoveryError("Original all-attempt global request set not fully explained")
    ujid, urid, urequest = request_map[unknown["id"]]
    if (urequest["question_id"] != UNKNOWN_QID or urequest["stage"] != "qa"
            or urid != UNKNOWN_LOCAL_ID or local_all[urid]["status"] != "unknown"
            or local_all[urid].get("error_type") != "APIConnectionError"
            or local_all[urid]["reserved_nusd"] != OLD_UNKNOWN):
        raise RecoveryError("Unknown is not the reviewed conv-42:43 QA attempt")
    # The original partial collector verifies individual completed payloads and
    # construction snapshots. We additionally reconcile every successful call
    # globally below; its incomplete whole-phase flag is never promoted.
    with base.official.no_network():
        partial = base.controller.collect_phase(old_plan, data, require_complete=False, verify_payloads=True)
    if partial["actual_QA"] != 242 or partial["actual_judged"] != 242:
        raise RecoveryError("Original complete-pair coverage differs from242")
    selected_local, selected_global = set(), set(); entries = []; counts = Counter(); failure_refs = []
    for index, item in enumerate(data):
        jid = f"h{index:02d}"; job = old_plan["jobs"][jid]
        for qi, qa in base.official.selected_qa(item):
            qid = f'{item["sample_id"]}:{qi}'; folder = qfolder(phase, item["sample_id"], qi)
            refs = {}; records = {}
            for stage in STAGES:
                value = base.controller.read_stage(old_plan, job, item, stage, qi)
                if value is not None:
                    records[stage] = value
                    if qid in {UNKNOWN_QID, "conv-30:25", "conv-41:22"}:
                        failure_refs.append(reference(folder / (stage + ".json"), phase, jid, OLD_CONFIG))
                    if value["status"] == "complete":
                        refs[stage] = reference(folder / (stage + ".json"), phase, jid, OLD_CONFIG)
            completed = all(s in refs for s in STAGES)
            if completed:
                for stage in ("qa", "judge"):
                    messages = records["retrieve"]["result"]["messages"] if stage == "qa" else [{"role": "user", "content":
                        base.official.judge_prompt(p["paths"]["official_root"], qa["question"], qa["answer"], records["qa"]["result"]["text"])}]
                    verify_paid(base, old_plan, job, item, qi, stage, records[stage], messages, ledgers, globals_, selected_local, selected_global)
                if records["judge"]["result"]["correct"] != base.official.parse_judge_label(records["judge"]["result"]["text"]):
                    raise RecoveryError("Original completed strict JSON score changed")
                construct_path = history(phase, item["sample_id"]) / "construct.json"
                refs["construct"] = reference(construct_path, phase, jid, OLD_CONFIG)
                mode = "old_complete_import"
            elif qid == UNKNOWN_QID:
                if completed or refs.get("qa") or urequest["body"]["messages"] != records["retrieve"]["result"]["messages"]:
                    raise RecoveryError("Unknown question unexpectedly has a reusable answer")
                mode = "unknown_blocked"; refs = {}
            else:
                if any(v[2]["question_id"] == qid for v in request_map.values()):
                    raise RecoveryError("An unfinished prepared HTTP call cannot be blindly resent")
                mode = "new_never_prepared"; refs = {}
            entries.append({"question_id": qid, "index": index, "sample_id": item["sample_id"],
                "qa_index": qi, "category": qa["category"], "mode": mode, "source_refs": refs})
            counts[mode] += 1
    if dict(counts) != {"old_complete_import": 242, "unknown_blocked": 1, "new_never_prepared": 1297}:
        raise RecoveryError("Approved1540 identity partition differs")
    if selected_global != successful or selected_local != {k for k, v in local_all.items() if v["status"] == "success"}:
        raise RecoveryError("All484 original paid successes must appear exactly once")
    expected_failed = {str(qfolder(phase, sample, qi) / (stage + ".json"))
        for sample, qi in (("conv-30", 25), ("conv-41", 22), ("conv-42", 43)) for stage in ("retrieve", "qa")}
    if {r["path"] for r in failure_refs} != expected_failed:
        raise RecoveryError("All three original retrieval and failed QA markers must be retained")
    for ref in failure_refs:
        value = resolve(ref)
        if value["stage"] == "qa" and value["status"] != "infra_failure":
            raise RecoveryError("Reviewed original failed QA marker differs")
    pacer = sql(phase / "qa_pacer.sqlite", "pacing")[0]
    if pacer["interval_seconds"] != 10 or pacer["admitted"] != 245:
        raise RecoveryError("Reviewed original pacing admission transfer differs")
    identities = [reference(phase / "plan.json", phase, "", OLD_CONFIG),
        reference(phase / "global_api_budget.sqlite", phase, "", OLD_CONFIG),
        reference(phase / "qa_pacer.sqlite", phase, "", OLD_CONFIG)]
    for jid in ledgers:
        identities.append(reference(phase / "jobs" / jid / "api_usage.json", phase, jid, OLD_CONFIG))
    return {"schema_version": 1, "old_config_hash": OLD_CONFIG, "entries": entries, "counts": dict(counts),
        "old_identity_files": identities, "old_raw_request_refs": raw_refs,
        "old_raw_response_refs": response_refs, "old_failed_stage_refs": failure_refs,
        "unknown": {"question_id": UNKNOWN_QID, "global_request_id": unknown["id"], "local_request_id": urid,
            "job_id": ujid, "reserved_nusd": OLD_UNKNOWN, "request": next(r for r in raw_refs if Path(r["path"]).name == urid + ".json.gz"),
            "response_absent": True, "status": "unknown_original_attempt_preserved"},
        "old_actual_nusd": OLD_ACTUAL, "old_unknown_committed_nusd": OLD_UNKNOWN,
        "old_pacer": pacer, "old_pacer_SHA256": sha(phase / "qa_pacer.sqlite"),
        "collateral_never_prepared": [qid for qid in ("conv-30:25", "conv-41:22")
            if not any(t[2]["question_id"] == qid for t in request_map.values())]}


def authorization(path, expected_sha, inventory):
    if path is None:
        return None
    if not expected_sha or sha(path) != expected_sha:
        raise RecoveryError("Explicit reviewed user-authorization SHA required")
    value = read(path)
    if (value.get("status") != "authorized_by_explicit_user_reply" or value.get("question_id") != UNKNOWN_QID
            or value.get("old_unknown_global_request_id") != inventory["unknown"]["global_request_id"]
            or value.get("old_unknown_local_request_id") != inventory["unknown"]["local_request_id"]
            or type(value.get("maximum_new_QA_attempts")) is not int or value["maximum_new_QA_attempts"] != 1
            or type(value.get("maximum_new_judge_attempts")) is not int or value["maximum_new_judge_attempts"] != 1
            or value.get("original_unknown_charge_retained") is not True
            or not isinstance(value.get("user_reply"), str) or not value["user_reply"].strip()):
        raise RecoveryError("No valid exact-question explicit user authorization")
    return {"path": str(Path(path).absolute()), "sha256": expected_sha, "record": value}


def check_sources(plan):
    p = plan["protocol"]; root = Path(p["paths"]["root"])
    if canonical(p) != plan["config_hash"] or canonical({k: v for k, v in plan.items() if k != "plan_hash"}) != plan["plan_hash"]:
        raise RecoveryError("Recovery plan/config canonical hash mismatch")
    for name, digest in {**p["base_source_sha256"], **p["source_sha256"]}.items():
        if sha(root / "reproduction" / name) != digest or sha(Path(p["paths"]["phase_root"]) / "implementation" / name) != digest:
            raise RecoveryError("Frozen original/new implementation changed")
    if sha(p["paths"]["inventory_file"]) != p["inventory_sha256"] or sha(p["paths"]["old_plan"]) != OLD_PLAN_SHA:
        raise RecoveryError("Frozen old evidence inventory changed")
    inventory = read(p["paths"]["inventory_file"])
    for item in inventory["old_identity_files"]:
        if sha(item["path"]) != item["sha256"]:
            raise RecoveryError("Original immutable ledger/pacer/plan bytes changed")
    for item in inventory["old_raw_request_refs"] + inventory["old_raw_response_refs"] + inventory["old_failed_stage_refs"]:
        if sha(item["path"]) != item["sha256"]:
            raise RecoveryError("Original raw request evidence changed")
    for entry in inventory["entries"]:
        for item in entry["source_refs"].values():
            if sha(item["path"]) != item["sha256"]:
                raise RecoveryError("Original complete stage reference changed")
    if p["authorization"] and authorization(p["authorization"]["path"], p["authorization"]["sha256"], inventory) != p["authorization"]:
        raise RecoveryError("Bound explicit user authorization changed")
    if (p["budget"]["old_actual_nusd"], p["budget"]["old_unknown_committed_nusd"], p["budget"]["new_cap_nusd"]) != (OLD_ACTUAL, OLD_UNKNOWN, CAP):
        raise RecoveryError("Original USD15 cumulative commitment cannot be reset")
    if sha(p["dataset"]["path"]) != DATA_SHA or p["scientific_settings"] != read(p["paths"]["old_plan"])["protocol"]["scientific_settings"]:
        raise RecoveryError("Exact original data and scientific settings required")
    base = load_base(root, p["base_source_sha256"])
    dep_path = p["paths"]["dependency_provenance_file"]
    if sha(dep_path) != p["dependency_provenance_file_sha256"] or read(dep_path) != p["dependency_provenance"]:
        raise RecoveryError("Bound dependency provenance file changed")
    if (base.official.source_proof(p["paths"]["official_root"], p["paths"]["snap_root"]) != p["official_source_proof"]
            or base.official.dependency_proof() != p["dependency_provenance"]):
        raise RecoveryError("Public-source or installed dependency provenance changed")
    for name, digest in p["embedding_assets"]["file_sha256"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts or sha(Path(p["paths"]["embedding_model"]) / name) != digest:
            raise RecoveryError("Bound existing public model asset changed")
    data = base.official.load_data(p["dataset"]["path"])
    expected_ids = [(i, item["sample_id"], qi, qa["category"]) for i, item in enumerate(data) for qi, qa in base.official.selected_qa(item)]
    if [(e["index"], e["sample_id"], e["qa_index"], e["category"]) for e in inventory["entries"]] != expected_ids:
        raise RecoveryError("Frozen inventory must contain the exact1540 ordered data identities")
    for entry in inventory["entries"]:
        if entry["question_id"] != f'{entry["sample_id"]}:{entry["qa_index"]}':
            raise RecoveryError("Inventory question identity mismatch")
    phase = Path(p["paths"]["phase_root"])
    if read(phase / "pacer-transfer.json") != p["pacer_transfer"] or read(phase / "preserved-unknown.json") != inventory["unknown"]:
        raise RecoveryError("Explicit pacing/unknown preservation sidecar changed")
    import_files = set()
    for entry in inventory["entries"]:
        if entry["mode"] == "old_complete_import":
            path = phase / "imports" / (hashlib.sha256(entry["question_id"].encode()).hexdigest() + ".json")
            import_files.add(path.name)
            if read(path) != {"schema_version": 1, "recovery_config_hash": plan["config_hash"],
                    "original_reference_config_hash": OLD_CONFIG, "entry": entry}:
                raise RecoveryError("Source-only old complete import changed")
    if {x.name for x in (phase / "imports").iterdir()} != import_files:
        raise RecoveryError("Source-only imports must contain exactly242 original complete pairs")
    expected = [e for e in inventory["entries"] if e["mode"] == "new_never_prepared" or (e["mode"] == "unknown_blocked" and p["authorization"])]
    selected = [(j["index"], qi) for j in plan["jobs"].values() for qi in j["qa_indices"]]
    if selected != [(e["index"], e["qa_index"]) for e in expected] or p["selected_target"] != (1540 if p["authorization"] else 1539):
        raise RecoveryError("Recovery selection cannot replay old pairs or an unauthorized unknown")
    if p["new_QA_target"] != len(expected) or len(selected) != len(set(selected)):
        raise RecoveryError("New QA count/uniqueness differs from the fixed inventory partition")
    for jid, job in plan["jobs"].items():
        if (jid != f'h{job["index"]:02d}' or jid != job["job_id"] or job["sample_id"] != data[job["index"]]["sample_id"]
                or read(job["selection_file"]) != {"schema_version": 1, "config_hash": plan["config_hash"], **job}):
            raise RecoveryError("Explicit per-history subset identity changed")
    return inventory


def source_stage(plan, entry, stage):
    if entry["mode"] == "old_complete_import":
        ref = entry["source_refs"][stage]; value = resolve(ref)
        return value, ref, "old"
    if entry["mode"] == "unknown_blocked" and not plan["protocol"]["authorization"]:
        return None, None, "pending"
    phase = Path(plan["protocol"]["paths"]["phase_root"])
    path = (history(phase, entry["sample_id"]) / "construct.json") if stage == "construct" else qfolder(phase, entry["sample_id"], entry["qa_index"]) / (stage + ".json")
    if not path.exists():
        return None, None, "new"
    record = read(path)
    if (record.get("config_hash") != plan["config_hash"] or record.get("job_id") != f'h{entry["index"]:02d}'
            or record.get("stage") != stage or record.get("sample_id") != entry["sample_id"]
            or record.get("dataset_index") != entry["index"]
            or record.get("question_id") != (entry["sample_id"] if stage == "construct" else entry["question_id"])
            or (stage != "construct" and (record.get("qa_index") != entry["qa_index"] or record.get("category") != entry["category"]))):
        raise RecoveryError("New stage identity changed")
    return record, reference(path, phase, f'h{entry["index"]:02d}', plan["config_hash"]), "new"


def collect_recovery(plan, data, *, require_complete=False, require_selected_complete=False, verify_payloads=False):
    inventory = check_sources(plan); p = plan["protocol"]; phase = Path(p["paths"]["phase_root"])
    base = load_base(p["paths"]["root"], p["base_source_sha256"])
    old_plan = read(p["paths"]["old_plan"]); origins = {"old": old_plan, "new": plan}
    ledgers = {g: local_ledgers(v["protocol"]["paths"]["phase_root"], v["jobs"]) for g, v in origins.items()}
    budgets = {g: budget_snapshot(Path(v["protocol"]["paths"]["phase_root"]) / "global_api_budget.sqlite") for g, v in origins.items()}
    globals_ = {g: v["requests"] for g, v in budgets.items()}
    selected_local = {g: set() for g in origins}; selected_global = {g: set() for g in origins}
    correct = 0; complete_ids = []; missing = []; pending = []; checked_histories = {}; totals = {s: Counter() for s in ("qa", "judge")}
    source_provenance = []; categories = {str(c): {"target_denominator": 0, "judged": 0, "correct": 0} for c in (1, 2, 3, 4)}
    for entry in inventory["entries"]:
        qid = entry["question_id"]
        categories[str(entry["category"])]["target_denominator"] += 1
        if entry["mode"] == "unknown_blocked" and not p["authorization"]:
            pending.append(qid); continue
        found = {s: source_stage(plan, entry, s) for s in ("construct", *STAGES)}
        if not all(v[0] and v[0].get("status") == "complete" for v in found.values()):
            missing.append(qid); continue
        item = data[entry["index"]]; qa = item["qa"][entry["qa_index"]]
        answer = found["qa"][0]["result"]; judge = found["judge"][0]["result"]
        if type(judge.get("correct")) is not bool:
            raise RecoveryError("Actual strict JSON boolean score required")
        correct += int(judge["correct"]); complete_ids.append(qid)
        categories[str(entry["category"])]["judged"] += 1
        categories[str(entry["category"])]["correct"] += int(judge["correct"])
        source_provenance.append({"question_id": qid, "dataset_index": entry["index"], "sample_id": entry["sample_id"],
            "qa_index": entry["qa_index"], "category": entry["category"], "correct": judge["correct"],
            "source_kind": "source_only_old_complete_import" if found["qa"][2] == "old" else "new_native_stage",
            "stage_refs": {s: found[s][1] for s in found},
            "qa_local_request_id": answer["local_request_id"], "judge_local_request_id": judge["local_request_id"]})
        if not verify_payloads:
            continue
        origin = found["qa"][2]; source_plan = origins[origin]; job = source_plan["jobs"][f'h{entry["index"]:02d}']
        ckey = (origin, entry["sample_id"])
        if ckey not in checked_histories:
            with base.official.no_network():
                checked_histories[ckey] = base.controller.verify_construction(source_plan, item, found["construct"][0]["result"], base.official)
        retrieval = found["retrieve"][0]["result"]
        packet = checked_histories[ckey]; memories = retrieval["retrieved_memories"]
        if (len(memories) != 1 or memories[0]["content"] != packet["context"]
                or memories[0]["used_content"] != packet["context"] or retrieval["retrieved_count"] != 1
                or retrieval["top_k"] != -1 or retrieval["question_sha256"] != canonical(qa["question"])
                or memories[0]["metadata"].get("context_sha256") != packet["context_sha256"]):
            raise RecoveryError("FullText retrieval must contain the actual complete verified context packet")
        messages = base.official.build_qa_messages(p["paths"]["official_root"], qa["question"], retrieval["retrieved_memories"])
        if messages != retrieval["messages"] or canonical(messages) != retrieval["messages_sha256"]:
            raise RecoveryError("Original flat QA template differs")
        judge_messages = [{"role": "user", "content": base.official.judge_prompt(p["paths"]["official_root"], qa["question"], qa["answer"], answer["text"])}]
        for stage, payload in (("qa", messages), ("judge", judge_messages)):
            total = verify_paid(base, source_plan, job, item, entry["qa_index"], stage, found[stage][0], payload,
                ledgers[origin], globals_[origin], selected_local[origin], selected_global[origin])
            totals[stage].update(total)
        if judge["correct"] != base.official.parse_judge_label(judge["text"]):
            raise RecoveryError("Original native JSON label score differs")
    available_complete = not missing and len(complete_ids) == p["selected_target"]
    full = available_complete and not pending and len(complete_ids) == 1540
    result = {"schema_version": 1, "method": "FullText", "benchmark": "LoCoMo",
        "config_hash": plan["config_hash"], "recovery_cohort_config_hash": plan["config_hash"], "original_reference_config_hash": OLD_CONFIG,
        "complete": full, "full_complete": full, "available_coverage_complete": available_complete,
        "final_fixed_denominator": 1540, "actual_QA": len(complete_ids), "actual_judged": len(complete_ids),
        "correct": correct, "accuracy": correct / 1540 if full else None,
        "accuracy_percent": 100 * correct / 1540 if full else None,
        "accuracy_on_completed_only": correct / len(complete_ids) if complete_ids else None,
        "pending_user_decision_ids": pending, "missing_ids": missing,
        "completed_question_ids": complete_ids, "source_provenance": source_provenance, "by_category": categories,
        "selected_target": p["selected_target"], "unknown_original_attempt_preserved": True,
        "all_attempts_API_unknown_requests": sum(v["status"] == "unknown" for rows in globals_.values() for v in rows.values()),
        "all_attempts_API_in_flight_requests": sum(v["status"] == "in_flight" for rows in globals_.values() for v in rows.values()),
        "API_successful_requests": sum(v["status"] == "success" for rows in globals_.values() for v in rows.values()),
        "API_actual_nusd": sum(v["metadata"]["spent_nusd"] for v in budgets.values()),
        "API_actual_usd": sum(v["metadata"]["spent_nusd"] for v in budgets.values()) / 10**9,
        "all_attempts_API_committed_nusd": sum(v["metadata"]["spent_nusd"] + v["metadata"]["unknown_nusd"] + v["metadata"]["reserved_nusd"] for v in budgets.values()),
        "all_attempts_API_attempt_records": sum(len(rows) for rows in globals_.values()),
        "budget_snapshot_atomic_with_coverage_markers": False,
        "strict_verified_available_coverage": bool(verify_payloads and available_complete),
        "strict_raw_and_store_verification": bool(verify_payloads and available_complete),
        "raw_API_usage_totals": {s: dict(v) for s, v in totals.items()}, "memory_construction_LLM_calls": 0,
        "memory_construction_LLM_tokens": 0, "model_requests_by_collector": 0,
        "runtime_interpretation": "Old and recovery generations are combined; stage wall includes pacing/IO, network times are SDK-observed, parallel sums are not elapsed/paper-normalized Runtime.",
        "runtime_engineering_changes": "New serial history processes and fresh pure full-context packets; public context/template/model/scoring are unchanged."}
    if require_selected_complete and not available_complete:
        raise RecoveryError("Not all explicitly selected safe questions have completed")
    if require_complete and not full:
        raise RecoveryError("Full1540 remains incomplete until the unknown question is explicitly resolved")
    if verify_payloads and available_complete:
        for jid, job in plan["jobs"].items():
            job_root = phase / "jobs" / jid
            runtime = read(job_root / "runtime.json"); final = read(job_root / "result.json"); status = read(job_root / "status.json")
            if (status.get("status") != "complete" or status.get("config_hash") != plan["config_hash"]
                    or status.get("completed_qa_indices") != job["qa_indices"]
                    or final.get("status") != "complete" or final.get("config_hash") != plan["config_hash"]
                    or final.get("completed_qa_indices") != job["qa_indices"] or final.get("actual_QA") != len(job["qa_indices"])
                    or final.get("actual_judged") != len(job["qa_indices"])
                    or runtime["dependency"] != p["dependency_provenance"] or runtime["official_source_proof"] != p["official_source_proof"]
                    or runtime["source_sha256"] != p["source_sha256"] or runtime["embedding_API_requests"] != 0
                    or runtime["images_downloaded"] != 0
                    or runtime["input_audit_sha256"] != sha(history(phase, job["sample_id"]) / "input-audit.json")):
                raise RecoveryError("Final history process/runtime/source/selection evidence missing")
            ids = set(ledgers["new"].get(jid, {}))
            if ({x.name[:-8] for x in (job_root / "requests").glob("*.json.gz")} != ids
                    or {x.stem for x in (job_root / "responses").glob("*.json")} != ids):
                raise RecoveryError("New raw request/response set differs from all local fee IDs")
        old_success = {k for k, v in globals_["old"].items() if v["status"] == "success"}
        new_local = {rid: v for rows in ledgers["new"].values() for rid, v in rows.items()}
        new_meta = sql(phase / "global_api_budget.sqlite", "metadata")[0]
        expected_new = 2 * (p["selected_target"] - 242)
        if (selected_global["old"] != old_success or len(selected_local["old"]) != 484
                or selected_global["new"] != set(globals_["new"]) or set(new_local) != selected_local["new"]
                or len(new_local) != expected_new or any(v["status"] != "success" for v in new_local.values())
                or selected_global["old"].intersection(selected_global["new"]) or selected_local["old"].intersection(selected_local["new"])):
            raise RecoveryError("Selected old/new successful HTTP sets do not reconcile exactly")
        spent = sum(v["actual_nusd"] for v in new_local.values())
        if (new_meta["spent_nusd"] != spent or new_meta["unknown_nusd"] or new_meta["reserved_nusd"]
                or new_meta["hard_stop_reason"] or new_meta["cap_nusd"] != CAP or OLD_COMMIT + spent > 15000000000):
            raise RecoveryError("Original all-attempt USD15 commitment envelope violated")
        pacer = sql(phase / "qa_pacer.sqlite", "pacing")[0]
        if pacer["interval_seconds"] != 10 or pacer["admitted"] != inventory["old_pacer"]["admitted"] + expected_new // 2:
            raise RecoveryError("Explicit pacing transfer/admission accounting differs")
        result.update(API_successful_requests=484 + expected_new, API_actual_nusd=OLD_ACTUAL + spent,
            API_actual_usd=(OLD_ACTUAL + spent) / 10**9,
            all_attempts_API_attempt_records=485 + expected_new,
            all_attempts_API_committed_nusd=OLD_COMMIT + spent,
            local_global_usage_cost_payload_and_score_chain_verified=True,
            billing_all_attempts_settled=False, QA_pacer=pacer,
            budget_carry={"old_actual_nusd": OLD_ACTUAL, "old_unknown_committed_nusd": OLD_UNKNOWN,
                "old_committed_nusd": OLD_COMMIT, "new_cap_nusd": CAP, "new_actual_nusd": spent,
                "total_known_actual_nusd": OLD_ACTUAL + spent, "total_committed_nusd": OLD_COMMIT + spent,
                "original_cap_nusd": 15000000000})
    return result


def safe_exception(error, phase, question_id=None):
    chain = []; seen = set(); current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current)); frames = []; tb = current.__traceback__
        while tb:
            frames.append({"file": Path(tb.tb_frame.f_code.co_filename).name, "function": tb.tb_frame.f_code.co_name, "line": tb.tb_lineno}); tb = tb.tb_next
        value = {"module": type(current).__module__, "type": type(current).__name__, "frames": frames}
        status = getattr(current, "status_code", None)
        if type(status) is int and 100 <= status <= 599:
            value["HTTP_status"] = status
        rid = getattr(current, "request_id", None)
        if isinstance(rid, str) and rid.startswith("req_") and len(rid) < 150 and all(c.isalnum() or c in "_-" for c in rid):
            value["provider_request_id"] = rid
        chain.append(value); current = current.__cause__ or current.__context__
    return {"phase": phase, "question_id": question_id, "exception_chain": chain}
