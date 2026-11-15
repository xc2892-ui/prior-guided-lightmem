#!/usr/bin/env python3
"""One explicitly authorized FullText QA, after a strict immutable predecessor.

The existing1539-question recovery is never changed or replayed. Preparation
freezes a formula, not an allocation; the third ledger is created only after
the predecessor has exited and its complete actual evidence is verified.
"""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

CORE_SHA = "026112bd30af5d33e501ec51c85cac629c14eba72de6dfdfa7636b7977b00851"
ENGINE_CONFIG = "96c2bb7c0dd3d422b054e85603605ea4921a2f81a80e30030c91f07f1e141c89"
ENGINE_PLAN_SHA = "74cd51e7820317acb09b7fde2a274d649566f8af1e348fa16ef240e680a76943"
AUTH_SHA = "79f97a25dd13060a8c1782e8c3048da0952c2b53cbfc99c0fc963c554ccb3719"
OLD_REQUEST_SHA = "7dc64489a11b4e1aa0064eba3ff993ca0fa64432fdc33cec6ad4b0c82ee8efe4"
BPE_SHA = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
SELF = "complete_fulltext_locomo_once.py"
QID, SAMPLE, INDEX, QA_INDEX, JOB = "conv-42:43", "conv-42", 3, 43, "once-q43"
PHASE_REL = "artifacts/fulltext-locomo-once-v1"
DEADLINE = "2026-11-13T22:46:11Z"
PROTECTIVE_MAX_NUSD = 200000000


class OnceError(RuntimeError):
    pass


def canonical(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def utc():
    return datetime.now(timezone.utc).isoformat()


def timestamp(text):
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None: raise OnceError("Timezone-aware cutoff required")
    return value.timestamp()


def write(path, value, *, once=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("x") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        if once: os.link(temp, path)
        else: os.replace(temp, path)
    finally: temp.unlink(missing_ok=True)


def load_core(root):
    path = Path(root) / "reproduction/fulltext_locomo_recovery.py"
    if sha(path) != CORE_SHA: raise OnceError("Exact frozen1539 recovery core required")
    spec = importlib.util.spec_from_file_location("_unchanged_FullText1539_core", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def validate_authorization(path):
    if sha(path) != AUTH_SHA: raise OnceError("Exact explicit user reply record required")
    value = read(path)
    expected = {"status": "authorized_by_explicit_user_reply", "question_id": QID,
        "old_unknown_global_request_id": "a92da28b831b40e0a8813cefccc9a2d5",
        "old_unknown_local_request_id": "88785aadbe484dbe8f7e2eb467322de9",
        "old_unknown_reserved_nusd": 15124200, "user_reply": "允许这一题尝试一次新请求，保留旧费用",
        "maximum_new_QA_attempts": 1, "maximum_new_judge_attempts": 1,
        "original_unknown_charge_retained": True, "original_all_attempt_cap_nusd": 15000000000,
        "automatic_retries": 0, "existing_1297_plan_must_not_be_modified": True}
    if any(value.get(k) != v or type(value.get(k)) is not type(v) for k, v in expected.items()):
        raise OnceError("Authorization does not permit this exact one fresh QA and judge")
    return value


def setup_environment(root):
    os.environ.update(TIKTOKEN_CACHE_DIR=str(Path(root) / "cache/tiktoken"), USE_GPT4O_CAPTION="0",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false", MEM0_TELEMETRY="false", LITELLM_TELEMETRY="False")


def request_body(stage, messages):
    value = {"model": "gpt-4o-mini-2024-07-18", "messages": messages, "n": 1, "temperature": 0,
        "max_tokens": 800 if stage == "qa" else 256, "stream": False, "service_tier": "default"}
    if stage == "judge": value["response_format"] = {"type": "json_object"}
    return value


def reservation_proof(base, root, item, old_body):
    """Bound both calls before admission using the pinned o200k byte vocabulary.

    A model text of at most800 o200k tokens has JSON-escaped UTF8 byte length
    at most800 times the maximum escaped, replacement-decoded token length.
    Decoding bytes separately can add replacement characters, never remove a
    JSON escape needed by the joined output. BPE count is at most UTF8 bytes.
    These deliberately loose bounds also cover the exact meter's2x/framing
    reserve. This assumes the fixed GPT-4o-mini snapshot uses o200k_base.
    """
    import tiktoken
    cache = Path(root) / "cache/tiktoken/fb374d419588a4632f3f557e76b4b70aebbca790"
    if sha(cache) != BPE_SHA: raise OnceError("Pinned public o200k vocabulary bytes required")
    with base.official.no_network(): enc = tiktoken.get_encoding("o200k_base")
    vocab = enc._mergeable_ranks
    maximum = max(len(json.dumps(token.decode("utf8", errors="replace"), ensure_ascii=False)[1:-1].encode()) for token in vocab)
    digest = hashlib.sha256()
    for token, rank in sorted(vocab.items(), key=lambda pair: pair[1]):
        digest.update(len(token).to_bytes(4, "big") + token + rank.to_bytes(4, "big"))
    resource = SimpleNamespace(_client=SimpleNamespace(base_url="https://api.openai.com/v1"))
    prepared, metadata = base.meter._request_bounds(resource, old_body)
    if canonical(prepared) != OLD_REQUEST_SHA or metadata["reserved_nusd"] != 15124200:
        raise OnceError("Exact original unknown QA payload/reservation differs")
    qa = item["qa"][QA_INDEX]
    empty_judge = request_body("judge", [{"role": "user", "content": base.official.judge_prompt(
        base._official_root, qa["question"], qa["answer"], "")}])
    fixed_bytes = len(json.dumps(empty_judge, ensure_ascii=False, separators=(",", ":")).encode())
    serialized_upper = fixed_bytes + 800 * maximum
    prompt_upper = max(2 * serialized_upper + 512 + 64, serialized_upper + 1024 + 128)
    judge_upper = prompt_upper * 150 + 256 * 600
    total = metadata["reserved_nusd"] + judge_upper
    if total > PROTECTIVE_MAX_NUSD: raise OnceError("Exact conservative two-call bound exceeds protective200M")
    return {"assumption": "Fixed GPT-4o-mini-2024-07-18 text uses pinned o200k_base; <=800 generated tokens.",
        "encoding": "o200k_base", "public_BPE_sha256": BPE_SHA, "vocabulary_entries": len(vocab),
        "vocabulary_ranked_bytes_sha256": digest.hexdigest(), "maximum_JSON_escaped_token_UTF8_bytes": maximum,
        "fixed_judge_body_UTF8_bytes_without_generated_text": fixed_bytes,
        "judge_serialized_UTF8_bytes_upper": serialized_upper, "judge_prompt_tokens_reserved_upper": prompt_upper,
        "QA_reserved_nusd": metadata["reserved_nusd"], "judge_reserved_nusd_upper": judge_upper,
        "required_full_worstcase_reservation_nusd": total, "protective_maximum_nusd": PROTECTIVE_MAX_NUSD}


def build_formula(args):
    root = args.root.absolute(); phase = root / PHASE_REL
    if args.phase_root and args.phase_root.absolute() != phase:
        raise OnceError("The authorization has one fixed successor directory, not arbitrary replay generations")
    engine_phase = args.engine_phase_root.absolute(); engine_file = engine_phase / "plan.json"
    if sha(engine_file) != ENGINE_PLAN_SHA: raise OnceError("Exact active1539 plan required")
    engine = read(engine_file); core = load_core(root); ep = engine["protocol"]
    if root != Path(ep["paths"]["root"]) or engine["config_hash"] != ENGINE_CONFIG or ep["authorization"] is not None or ep["selected_target"] != 1539:
        raise OnceError("Original1297 execution must remain frozen and unauthorized for q43")
    setup_environment(root); core.check_sources(engine)
    base = core.load_base(root, ep["base_source_sha256"]); base._official_root = ep["paths"]["official_root"]
    inventory = read(ep["paths"]["inventory_file"])
    unknown = inventory["unknown"]; old_body = core.raw_request(ep["paths"]["old_phase_root"], unknown["job_id"], unknown["local_request_id"])["body"]
    if canonical(old_body) != OLD_REQUEST_SHA: raise OnceError("Original unknown complete request body differs")
    data = base.official.load_data(ep["dataset"]["path"])
    if data[INDEX]["sample_id"] != SAMPLE: raise OnceError("Frozen original question identity differs")
    validate_authorization(args.authorization)
    with base.official.no_network(): bounds = reservation_proof(base, root, data[INDEX], old_body)
    p = {"schema_version": 1, "method": "FullText", "benchmark": "LoCoMo", "question_id": QID,
        "root": str(root), "phase_root": str(phase), "python": str(args.python.absolute() if args.python else root / ".venv/bin/python"),
        "engine_phase_root": str(engine_phase), "engine_plan_file": str(engine_file), "engine_plan_sha256": ENGINE_PLAN_SHA,
        "engine_config_hash": ENGINE_CONFIG, "authorization_file": str(phase / "user-authorization.json"), "authorization_sha256": AUTH_SHA,
        "original_unknown_request_sha256": OLD_REQUEST_SHA, "original_unknown_reference": unknown,
        "base_source_sha256": {**ep["base_source_sha256"], **ep["source_sha256"]},
        "source_sha256": {SELF: sha(root / "reproduction" / SELF)}, "scientific_settings": ep["scientific_settings"],
        "reservation_proof": bounds,
        "budget_formula": "cap=min(15e9-old_committed381222450-engine.budget_carry.new_actual_nusd,required_full_worstcase_reservation_nusd); require cap>=required and<=200M; no third ledger before strict quiescent predecessor.",
        "deadline_utc": datetime.fromtimestamp(min(timestamp(args.deadline_utc), timestamp(DEADLINE)), timezone.utc).isoformat(),
        "failure_policy": {"maximum_fresh_QA_attempts": 1, "maximum_fresh_judge_attempts": 1, "SDK_retries": 0,
            "automatic_replay": False, "old_unknown_charge_removed": False},
        "engineering_adaptations": ["Separate one-question successor, no modification or replay of the active1297 plan.",
            "Only after genuine1539 strict coverage and quiescence is the exact actual-fee execution binding automatically frozen.",
            "Original pure full-context construct/retrieve/request/Audit/run_stage and public QA/JSON judge are reused.",
            "Original unknown attempt remains unknown forever; new explicit user authorization permits exactly one new QA and one necessary judge."]}
    plan = {"schema_version": 1, "config_hash": canonical(p), "protocol": p}
    plan["plan_hash"] = canonical(plan)
    return plan


def verify_formula(plan):
    p = plan["protocol"]; root = Path(p["root"]); phase = Path(p["phase_root"])
    if canonical(p) != plan["config_hash"] or canonical({k:v for k,v in plan.items() if k != "plan_hash"}) != plan["plan_hash"]:
        raise OnceError("Formula canonical identity changed")
    if phase != root / PHASE_REL or p["question_id"] != QID or p["engine_config_hash"] != ENGINE_CONFIG or p["engine_plan_sha256"] != ENGINE_PLAN_SHA:
        raise OnceError("Exact one-question predecessor/successor identity required")
    if sha(p["engine_plan_file"]) != ENGINE_PLAN_SHA: raise OnceError("Frozen1539 plan bytes changed")
    for name, digest in {**p["base_source_sha256"], **p["source_sha256"]}.items():
        if Path(name).name != name or sha(root / "reproduction" / name) != digest or sha(phase / "implementation" / name) != digest:
            raise OnceError("Frozen11-source implementation changed")
    validate_authorization(p["authorization_file"])
    core = load_core(root); engine = read(p["engine_plan_file"]); core.check_sources(engine)
    if root != Path(engine["protocol"]["paths"]["root"]): raise OnceError("Authorization cannot be consumed through another root")
    if sha(root / "cache/tiktoken/fb374d419588a4632f3f557e76b4b70aebbca790") != BPE_SHA:
        raise OnceError("Pinned public BPE cache changed")
    if p["scientific_settings"] != engine["protocol"]["scientific_settings"] or p["original_unknown_request_sha256"] != OLD_REQUEST_SHA:
        raise OnceError("Public science setting or exact old unknown request changed")
    proof = p["reservation_proof"]
    if (proof["QA_reserved_nusd"] != 15124200 or proof["required_full_worstcase_reservation_nusd"] != proof["QA_reserved_nusd"] + proof["judge_reserved_nusd_upper"]
            or not 0 < proof["required_full_worstcase_reservation_nusd"] <= PROTECTIVE_MAX_NUSD):
        raise OnceError("Pre-approved deterministic two-call reservation proof invalid")
    return core, engine


def freeze_formula(plan, authorization):
    p = plan["protocol"]; phase = Path(p["phase_root"])
    if phase.exists() and any(phase.iterdir()): raise OnceError("Fresh one-use successor phase required")
    for name, digest in {**p["base_source_sha256"], **p["source_sha256"]}.items():
        target = phase / "implementation" / name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(p["root"]) / "reproduction" / name, target)
        if sha(target) != digest: raise OnceError("Source drift while freezing")
    shutil.copyfile(authorization, p["authorization_file"])
    write(phase / "formula-plan.json", plan, once=True); verify_formula(plan)


def dead(pid):
    if type(pid) is not int or pid <= 1: raise OnceError("Known positive process identity required")
    try: os.kill(pid, 0)
    except ProcessLookupError: return True
    except PermissionError: return False
    return False


def closed_sqlite(path):
    path = Path(path)
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise OnceError("Predecessor SQLite is not a reviewed closed source")


def predecessor_proof(plan):
    """None means safely wait; a terminal invalid cohort raises without HTTP."""
    p = plan["protocol"]; phase = Path(p["engine_phase_root"]); status_path = phase / "status.json"
    if not status_path.exists(): return None
    state = read(status_path)
    if state.get("config_hash") != ENGINE_CONFIG: raise OnceError("Unexpected predecessor controller identity")
    if state.get("status") in ("running", "draining_after_failure"): return None
    if state.get("status") != "selected_complete_unknown_question_pending": raise OnceError("Predecessor failed; no admission permitted")
    if state.get("active_jobs") or not dead(state["controller_pid"]): return None
    core, engine = verify_formula(plan); ep = engine["protocol"]
    if set(state.get("jobs", {})) != set(engine["jobs"]) or any(r.get("status") != "complete" or r.get("returncode") != 0 for r in state["jobs"].values()):
        raise OnceError("All exact predecessor subprocesses must have exited successfully")
    refs = [status_path, phase / "results.json", phase / "global_api_budget.sqlite", phase / "qa_pacer.sqlite"]
    for jid, job in engine["jobs"].items():
        f = phase / "jobs" / jid / "status.json"; worker = read(f); refs.append(f)
        if worker.get("status") != "complete" or worker.get("completed_qa_indices") != job["qa_indices"]:
            raise OnceError("Predecessor history did not terminate completely")
        if not dead(worker["pid"]): return None
    for generation in (phase, Path(ep["paths"]["old_phase_root"])):
        for name in ("global_api_budget.sqlite", "qa_pacer.sqlite"): closed_sqlite(generation / name)
    setup_environment(p["root"]); base = core.load_base(p["root"], ep["base_source_sha256"])
    with base.official.no_network():
        actual = core.collect_recovery(engine, base.official.load_data(ep["dataset"]["path"]), require_selected_complete=True, verify_payloads=True)
    saved = read(phase / "results.json")
    if canonical(actual) != canonical(saved): raise OnceError("Actual strict1539 proof differs from saved result")
    checks = {"actual_QA":1539,"actual_judged":1539,"API_successful_requests":3078,"all_attempts_API_attempt_records":3079,
        "all_attempts_API_unknown_requests":1,"all_attempts_API_in_flight_requests":0,"complete":False,
        "available_coverage_complete":True,"strict_raw_and_store_verification":True,
        "local_global_usage_cost_payload_and_score_chain_verified":True,"pending_user_decision_ids":[QID]}
    if any(actual.get(k) != v or type(actual.get(k)) is not type(v) for k,v in checks.items()):
        raise OnceError("Exactly1539 genuine pairs and the preserved unknown are required")
    rows = core.budget_snapshot(phase / "global_api_budget.sqlite")
    if (len(rows["requests"]) != 2594 or any(r["status"] != "success" for r in rows["requests"].values())
            or rows["metadata"]["unknown_nusd"] or rows["metadata"]["reserved_nusd"] or rows["metadata"]["hard_stop_reason"]):
        raise OnceError("The1297 engine must have2594 successes and no uncertainty")
    new_spent = actual["budget_carry"]["new_actual_nusd"]
    if actual["API_actual_nusd"] != 366098250 + new_spent or rows["metadata"]["spent_nusd"] != new_spent:
        raise OnceError("Prior actual fee double-counting detected")
    return {"schema_version":1,"config_hash":ENGINE_CONFIG,"plan_sha256":ENGINE_PLAN_SHA,
        "results_sha256":sha(phase / "results.json"),"strict_result_canonical_sha256":canonical(actual),
        "engine_new_actual_nusd":new_spent,"old_actual_nusd":366098250,"old_unknown_nusd":15124200,
        "old_committed_nusd":381222450,"combined_known_actual_nusd":actual["API_actual_nusd"],
        "pacer":actual["QA_pacer"],"identity_files":[{"path":str(f),"sha256":sha(f)} for f in refs],
        "strict_coverage":actual}


def binding_plan(formula, proof):
    p = formula["protocol"]; required = p["reservation_proof"]["required_full_worstcase_reservation_nusd"]
    remaining = 15000000000 - 381222450 - proof["engine_new_actual_nusd"]
    cap = min(remaining, required)
    if cap < required or cap <= 0 or cap > PROTECTIVE_MAX_NUSD:
        raise OnceError("Remaining original15USD cannot cover both conservative reservations")
    core = load_core(p["root"]); ep = read(p["engine_plan_file"])["protocol"]; phase = Path(p["phase_root"])
    protocol = {"method":"FullText","benchmark":"LoCoMo","paths":{**ep["paths"],"phase_root":str(phase)},
        "dataset":ep["dataset"],"scientific_settings":ep["scientific_settings"],
        "official_source_proof":ep["official_source_proof"],"dependency_provenance":ep["dependency_provenance"],
        "source_sha256":p["source_sha256"],"base_source_sha256":p["base_source_sha256"],
        "formula_config_hash":formula["config_hash"],"formula_plan_sha256":sha(phase / "formula-plan.json"),
        "authorization_sha256":AUTH_SHA,"question_id":QID,"original_unknown_request_sha256":OLD_REQUEST_SHA,
        "factory_validation":{"status":"mechanically_validated_by_independently_reviewed_factory",
            "factory_source_sha256":p["source_sha256"][SELF],"formula_config_hash":formula["config_hash"],
            "checks":["actual strict1539 SDK/context/payload/score/local-global fee proof","predecessor controller and all workers exited successfully",
                "all2594 engine requests settled with zero new unknown/inflight","old15124200unknown retained; exact cumulative15USD formula",
                "closed immutable predecessor status/results/ledger/pacer SHA bindings","no new ledger or API reservation occurred while predecessor active"],
            "future_independent_human_or_agent_actual_readback_review_claimed":False},
        "predecessor_proof":proof,"reservation_proof":p["reservation_proof"],"deadline_utc":p["deadline_utc"],
        "budget":{"cap_nusd":cap,"cap_usd":str(Decimal(cap)/10**9),"ledger":str(phase / "global_api_budget.sqlite"),
            "remaining_original_cap_nusd_before_successor":remaining,"original_cap_nusd":15000000000,
            "additional_API_money_nusd":0,"transferred_from_quiescent_original_allocation":True},
        "old_unknown_permanently_preserved":True}
    job={"job_id":JOB,"index":INDEX,"sample_id":SAMPLE,"qa_indices":[QA_INDEX]}
    plan={"schema_version":1,"config_hash":canonical(protocol),"protocol":protocol,"jobs":{JOB:job}}
    plan["plan_hash"]=canonical(plan); return plan


def verify_binding(formula, execution):
    verify_formula(formula); p=execution["protocol"]
    if canonical(p)!=execution["config_hash"] or canonical({k:v for k,v in execution.items() if k!="plan_hash"})!=execution["plan_hash"]:
        raise OnceError("Actual execution binding changed")
    if binding_plan(formula,p["predecessor_proof"]) != execution:
        raise OnceError("Execution binding is not the exact pre-reviewed deterministic formula")
    for ref in p["predecessor_proof"]["identity_files"]:
        if sha(ref["path"]) != ref["sha256"]: raise OnceError("Quiescent predecessor evidence changed")


def execute_once(formula, execution, on_allocate=None):
    """Single serial history; original public functions, with no whole CLI reuse."""
    verify_binding(formula,execution); p=execution["protocol"]; root=Path(p["paths"]["root"]); phase=Path(p["paths"]["phase_root"])
    core=load_core(root); base=core.load_base(root,read(formula["protocol"]["engine_plan_file"])["protocol"]["base_source_sha256"])
    setup_environment(root)
    for name in ("OPENAI_BASE_URL","OPENAI_API_BASE","OPENAI_LOG"): os.environ.pop(name,None)
    data=base.official.load_data(p["dataset"]["path"]); item=data[INDEX]; qa=item["qa"][QA_INDEX]
    args=SimpleNamespace(method="FullText",root=root,phase_root=phase,job_id=JOB,index=INDEX,
        config_hash=execution["config_hash"],official_root=Path(p["paths"]["official_root"]),snap_root=Path(p["paths"]["snap_root"]),
        deadline_timestamp=timestamp(p["deadline_utc"]))
    job_root=phase/"jobs"/JOB; folder=core.history(phase,SAMPLE)
    if job_root.exists() or folder.exists() or (phase/"once-admission.json").exists(): raise OnceError("One-use attempt cannot be resumed or replayed")
    job_root.mkdir(parents=True); folder.mkdir(parents=True)
    completed=[]; phase_name="initialization"; stopped=[False]
    def status(state,error=None):
        value={"status":state,"config_hash":execution["config_hash"],"job_id":JOB,"sample_id":SAMPLE,"index":INDEX,
            "pid":os.getpid(),"completed_qa_indices":completed,"updated_at":utc()}
        if error: value["safe_error"]=core.safe_exception(error,phase_name,QID)
        write(job_root/"status.json",value)
    old_handlers={s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGINT,signal.SIGALRM)}
    def stop(*_): stopped[0]=True
    def alarm(*_): raise TimeoutError("Absolute compute deadline")
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGALRM,alarm)
    signal.setitimer(signal.ITIMER_REAL,max(.01,args.deadline_timestamp-time.time()))
    try:
        with base.official.no_network(): records=base.official.formatted_history(item,base.official.load_renderer(args.snap_root))
        args.expected_speech_count=len(records); input_path=folder/"input-audit.json"
        write(input_path,{"sample_id":SAMPLE,"config_hash":execution["config_hash"],"speaker_names":[item["conversation"]["speaker_a"],item["conversation"]["speaker_b"]],"records":records},once=True)
        runtime={"dependency":base.official.dependency_proof(),"official_source_proof":base.official.source_proof(args.official_root,args.snap_root),
            "source_sha256":formula["protocol"]["source_sha256"],"embedding_API_requests":0,"images_downloaded":0,"input_audit_sha256":sha(input_path)}
        if runtime["dependency"]!=p["dependency_provenance"] or runtime["official_source_proof"]!=p["official_source_proof"]: raise OnceError("Runtime provenance changed before admission")
        write(job_root/"runtime.json",runtime,once=True)
        os.environ.update(HW3_GLOBAL_API_LEDGER=p["budget"]["ledger"],HW3_GLOBAL_API_CAP_USD=p["budget"]["cap_usd"])
        gate=base.gate.GlobalBudgetGate(p["budget"]["ledger"],p["budget"]["cap_usd"]); gate.assert_healthy()
        if on_allocate is not None:on_allocate()
        with sqlite3.connect(phase/"qa_pacer.sqlite") as db:
            row=p["predecessor_proof"]["pacer"]
            db.execute("CREATE TABLE pacing(id INTEGER PRIMARY KEY CHECK(id=1),next_start REAL NOT NULL,admitted INTEGER NOT NULL,interval_seconds REAL NOT NULL)")
            db.execute("INSERT INTO pacing VALUES(1,?,?,10)",(row["next_start"],row["admitted"]))
        from openai import OpenAI
        key=os.environ.get("OPENAI_API_KEY","")
        if not key.startswith("sk-") or len(key)<20: raise OnceError("Protected project credential required")
        audit=base.worker.Audit(job_root,base.meter); pacer=base.worker.QAPacer(phase/"qa_pacer.sqlite",10)
        with OpenAI(api_key=key,timeout=300,max_retries=0) as client,audit.installed(),base.meter.metered_openai(job_root/"api_usage.json",p["budget"]["cap_usd"]) as meter:
            phase_name="construct";status("running");state={}
            identity={"question_id":SAMPLE,"sample_id":SAMPLE,"dataset_index":INDEX}
            construction=base.worker.run_stage(folder/"construct.json",args,identity,"construct",lambda:base.worker.construct(args,item,None,records,None,folder,state))
            identity={"question_id":QID,"sample_id":SAMPLE,"dataset_index":INDEX,"qa_index":QA_INDEX,"category":qa["category"]}
            qpath=core.qfolder(phase,SAMPLE,QA_INDEX);phase_name="retrieve"
            retrieval=base.worker.run_stage(qpath/"retrieve.json",args,identity,"retrieve",lambda:base.worker.retrieve(args,qa,state["layer"]))
            if canonical(request_body("qa",retrieval["messages"]))!=OLD_REQUEST_SHA: raise OnceError("Fresh source context must recreate the exact old unknown QA body")
            if stopped[0] or time.time()>=args.deadline_timestamp-330: raise TimeoutError("No new admission after stop or compute margin")
            write(phase/"once-admission.json",{"schema_version":1,"authorization_sha256":AUTH_SHA,"config_hash":execution["config_hash"],
                "question_id":QID,"old_request_sha256":OLD_REQUEST_SHA,"fresh_QA_maximum":1,"judge_maximum":1,"admitted_at":utc()},once=True)
            phase_name="qa"
            answer=base.worker.run_stage(qpath/"qa.json",args,identity,"qa",lambda:base.worker.request(args,identity,"qa",retrieval["messages"],client,meter,base.meter,audit,pacer))
            if stopped[0]: raise TimeoutError("Stop requested; no additional judge admission")
            messages=[{"role":"user","content":base.official.judge_prompt(args.official_root,qa["question"],qa["answer"],answer["text"])}]
            resource=SimpleNamespace(_client=SimpleNamespace(base_url="https://api.openai.com/v1"))
            _,bound=base.meter._request_bounds(resource,request_body("judge",messages))
            if bound["reserved_nusd"]>p["reservation_proof"]["judge_reserved_nusd_upper"]: raise OnceError("Actual judge exceeds frozen conservative reserve proof")
            phase_name="judge"
            base.worker.run_stage(qpath/"judge.json",args,identity,"judge",lambda:base.worker.request(args,identity,"judge",messages,client,meter,base.meter,audit,pacer))
            completed.append(QA_INDEX);base.worker.validate_snapshot(construction["store_snapshot"]);meter.assert_healthy();summary=meter.summary()
            if summary["successful_requests"]!=2 or summary["unknown_requests"] or summary["in_flight_requests"]: raise OnceError("Exactly one actual QA and judge are required")
            write(job_root/"result.json",{"status":"complete","config_hash":execution["config_hash"],"sample_id":SAMPLE,"completed_qa_indices":completed,"actual_QA":1,"actual_judged":1,"API":summary},once=True)
            status("complete")
    except BaseException as error:
        try: status("infra_failure",error);write(job_root/"safe-exception.json",core.safe_exception(error,phase_name,QID))
        except Exception: pass
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        for sign,handler in old_handlers.items(): signal.signal(sign,handler)


def collect_combined(formula, *, require_complete=False):
    core,engine=verify_formula(formula);phase=Path(formula["protocol"]["phase_root"])
    if not (phase/"execution-plan.json").exists():
        if any((phase/name).exists() for name in ("jobs","histories","global_api_budget.sqlite","once-admission.json")):
            raise OnceError("Execution artifacts without an immutable binding cannot be reported as unallocated")
        if require_complete:raise OnceError("The quiescent predecessor execution binding does not yet exist")
        return {"complete":False,"status":"waiting_for_predecessor_actual_execution_binding","successor_attempt_records":0,
            "successor_budget_allocated":False,"question_id":QID,"primary_accuracy":None,"old_unknown_preserved":True}
    execution=read(phase/"execution-plan.json");verify_binding(formula,execution);p=execution["protocol"]
    base=core.load_base(p["paths"]["root"],engine["protocol"]["base_source_sha256"]);setup_environment(p["paths"]["root"])
    with base.official.no_network():
        data=base.official.load_data(p["dataset"]["path"])
        prior=core.collect_recovery(engine,data,require_selected_complete=True,verify_payloads=True)
    if canonical(prior)!=p["predecessor_proof"]["strict_result_canonical_sha256"]: raise OnceError("Final1539 predecessor proof changed")
    item=data[INDEX];qa=item["qa"][QA_INDEX];job=execution["jobs"][JOB]
    stages={s:base.controller.read_stage(execution,job,item,s,None if s=="construct" else QA_INDEX) for s in ("construct","retrieve","qa","judge")}
    if not all(r and r.get("status")=="complete" for r in stages.values()):
        if require_complete: raise OnceError("Authorized fresh QA/judge has not genuinely completed")
        return {"complete":False,"actual_QA":1539,"actual_judged":1539,"pending_ids":[QID],
            "new_phase_budget":core.budget_snapshot(phase/"global_api_budget.sqlite")["metadata"] if (phase/"global_api_budget.sqlite").exists() else None,
            "old_unknown_preserved":True}
    with base.official.no_network(): packet=base.controller.verify_construction(execution,item,stages["construct"]["result"],base.official)
    retrieval=stages["retrieve"]["result"];memories=retrieval["retrieved_memories"]
    if (len(memories)!=1 or memories[0]["content"]!=packet["context"] or memories[0]["used_content"]!=packet["context"]
            or memories[0]["metadata"]["context_sha256"]!=packet["context_sha256"] or retrieval["retrieved_count"]!=1 or retrieval["top_k"]!=-1
            or retrieval["question_sha256"]!=canonical(qa["question"])): raise OnceError("Fresh full context packet/retrieval fidelity differs")
    messages=base.official.build_qa_messages(p["paths"]["official_root"],qa["question"],memories)
    if messages!=retrieval["messages"] or canonical(messages)!=retrieval["messages_sha256"] or canonical(request_body("qa",messages))!=OLD_REQUEST_SHA:
        raise OnceError("Exact authorized unknown QA payload changed")
    answer=stages["qa"]["result"];judge=stages["judge"]["result"]
    judge_messages=[{"role":"user","content":base.official.judge_prompt(p["paths"]["official_root"],qa["question"],qa["answer"],answer["text"])}]
    ledgers=core.local_ledgers(phase,{JOB:job});budget=core.budget_snapshot(phase/"global_api_budget.sqlite");local_ids=set();global_ids=set();usage={}
    for stage,payload in (("qa",messages),("judge",judge_messages)):
        usage[stage]=core.verify_paid(base,execution,job,item,QA_INDEX,stage,stages[stage],payload,ledgers,budget["requests"],local_ids,global_ids)
    actual_qa_request=core.raw_request(phase,JOB,answer["local_request_id"])
    if actual_qa_request["request_sha256"]!=OLD_REQUEST_SHA or canonical(actual_qa_request["body"])!=OLD_REQUEST_SHA:
        raise OnceError("Actual newly paid QA body must equal the original unknown request hash")
    local=ledgers[JOB];meta=budget["metadata"];spent=sum(r["actual_nusd"] for r in local.values())
    if (len(local_ids)!=2 or set(local)!=local_ids or set(budget["requests"])!=global_ids or any(r["status"]!="success" for r in local.values())
            or meta["spent_nusd"]!=spent or meta["cap_nusd"]!=p["budget"]["cap_nusd"] or meta["unknown_nusd"] or meta["reserved_nusd"] or meta["hard_stop_reason"]):
        raise OnceError("Successor must reconcile exactly two settled calls within narrowed cap")
    for origin in (Path(engine["protocol"]["paths"]["phase_root"]),Path(engine["protocol"]["paths"]["old_phase_root"])):
        prior_globals=core.budget_snapshot(origin/"global_api_budget.sqlite")["requests"]
        prior_locals={rid for rows in core.local_ledgers(origin,read(origin/"plan.json")["jobs"]).values() for rid in rows}
        if global_ids.intersection(prior_globals) or local_ids.intersection(prior_locals): raise OnceError("A prior HTTP identity cannot become a fresh call")
    job_root=phase/"jobs"/JOB;runtime=read(job_root/"runtime.json");final=read(job_root/"result.json");status=read(job_root/"status.json")
    if (status.get("status")!="complete" or status.get("config_hash")!=execution["config_hash"] or status.get("job_id")!=JOB
            or status.get("sample_id")!=SAMPLE or status.get("index")!=INDEX or status.get("completed_qa_indices")!=[QA_INDEX] or final.get("status")!="complete"
            or final.get("config_hash")!=execution["config_hash"] or final.get("actual_QA")!=1 or final.get("actual_judged")!=1
            or final.get("completed_qa_indices")!=[QA_INDEX] or runtime["dependency"]!=p["dependency_provenance"]
            or runtime["official_source_proof"]!=p["official_source_proof"] or runtime["source_sha256"]!=formula["protocol"]["source_sha256"]
            or runtime["input_audit_sha256"]!=sha(core.history(phase,SAMPLE)/"input-audit.json") or runtime["embedding_API_requests"] or runtime["images_downloaded"]):
        raise OnceError("Successor terminal/source/runtime evidence missing")
    if {x.name[:-8] for x in (job_root/"requests").glob("*.json.gz")}!=local_ids or {x.stem for x in (job_root/"responses").glob("*.json")}!=local_ids:
        raise OnceError("Exact raw request/response set required")
    correct=base.official.parse_judge_label(judge["text"])
    if type(judge.get("correct")) is not bool or judge["correct"]!=correct: raise OnceError("Actual original strict JSON score required")
    pacer=core.sql(phase/"qa_pacer.sqlite","pacing")[0]
    if pacer["interval_seconds"]!=10 or pacer["admitted"]!=1543: raise OnceError("Exact245+1297+1 admission transfer required")
    admission=read(phase/"once-admission.json")
    if (admission["authorization_sha256"]!=AUTH_SHA or admission["question_id"]!=QID or admission["config_hash"]!=execution["config_hash"]
            or admission["old_request_sha256"]!=OLD_REQUEST_SHA or type(admission.get("fresh_QA_maximum")) is not int or admission["fresh_QA_maximum"]!=1
            or type(admission.get("judge_maximum")) is not int or admission["judge_maximum"]!=1):
        raise OnceError("Single-use authorization receipt differs")
    result=deepcopy(prior);result.update(config_hash=execution["config_hash"],recovery_cohort_config_hash=execution["config_hash"],
        predecessor1539_config_hash=ENGINE_CONFIG,formula_config_hash=formula["config_hash"],complete=True,full_complete=True,available_coverage_complete=True,
        actual_QA=1540,actual_judged=1540,selected_target=1540,correct=prior["correct"]+int(correct),pending_user_decision_ids=[],missing_ids=[],
        API_successful_requests=3080,all_attempts_API_attempt_records=3081,API_actual_nusd=prior["API_actual_nusd"]+spent,
        API_actual_usd=(prior["API_actual_nusd"]+spent)/10**9,all_attempts_API_committed_nusd=prior["API_actual_nusd"]+spent+15124200,
        all_attempts_API_unknown_requests=1,all_attempts_API_in_flight_requests=0,billing_all_attempts_settled=False,QA_pacer=pacer,
        original_failed_workflow_relabelled_complete=False,explicit_user_authorization_sha256=AUTH_SHA,
        once_actual_nusd=spent,once_successful_requests=2,strict_all1540_identity_source_payload_and_fee_chain_verified=True)
    result["accuracy"]=result["correct"]/1540;result["accuracy_percent"]=100*result["accuracy"]
    result["accuracy_on_completed_only"]=result["accuracy"]
    result["by_category"][str(qa["category"])]["judged"]+=1;result["by_category"][str(qa["category"])]["correct"]+=int(correct)
    for bucket in result["by_category"].values():bucket["accuracy"]=bucket["correct"]/bucket["target_denominator"]
    refs={s:core.reference((core.history(phase,SAMPLE)/"construct.json") if s=="construct" else core.qfolder(phase,SAMPLE,QA_INDEX)/(s+".json"),phase,JOB,execution["config_hash"]) for s in stages}
    result["source_provenance"].append({"question_id":QID,"dataset_index":INDEX,"sample_id":SAMPLE,"qa_index":QA_INDEX,"category":qa["category"],"correct":correct,
        "source_kind":"once_explicitly_authorized_successor","stage_refs":refs,"qa_local_request_id":answer["local_request_id"],"judge_local_request_id":judge["local_request_id"]})
    result["source_provenance"].sort(key=lambda r:(r["dataset_index"],r["qa_index"]))
    result["completed_question_ids"]=[r["question_id"] for r in result["source_provenance"]]
    expected=[f'{item["sample_id"]}:{qi}' for item in data for qi,_ in base.official.selected_qa(item)]
    if result["completed_question_ids"]!=expected or len(set(expected))!=1540: raise OnceError("Final complete1540 unique identity coverage required")
    for stage in ("qa","judge"):
        result["raw_API_usage_totals"][stage]=dict(Counter(prior["raw_API_usage_totals"][stage])+Counter(usage[stage]))
    engine_actual=p["predecessor_proof"]["engine_new_actual_nusd"]
    result["budget_carry"]={"old_actual_nusd":366098250,"old_unknown_committed_nusd":15124200,"old_committed_nusd":381222450,
        "engine_new_actual_nusd":engine_actual,"successor_cap_nusd":p["budget"]["cap_nusd"],"successor_actual_nusd":spent,
        "total_known_actual_nusd":366098250+engine_actual+spent,"total_committed_nusd":381222450+engine_actual+spent,"original_cap_nusd":15000000000}
    if result["budget_carry"]["total_committed_nusd"]>15000000000: raise OnceError("All three generations must remain within original15USD")
    verify_binding(formula,execution)
    return result


def run(formula):
    p=formula["protocol"];phase=Path(p["phase_root"]);core,engine=verify_formula(formula)
    if any((phase/name).exists() for name in ("status.json","execution-plan.json","jobs","histories","global_api_budget.sqlite","once-admission.json")):
        raise OnceError("Existing successor work cannot be automatically replayed")
    state={"status":"waiting_for_strict1539_predecessor","formula_config_hash":formula["config_hash"],"controller_pid":os.getpid(),
        "started_at":utc(),"actual_new_API_requests":0,"budget_allocated":False,"question_id":QID}
    def save(status=None):
        if status:state["status"]=status
        state["updated_at"]=utc();write(phase/"status.json",state)
    def stop(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        save()
        while True:
            if time.time()>=timestamp(p["deadline_utc"])-330:raise TimeoutError("Successor admission deadline")
            proof=predecessor_proof(formula)
            if proof is not None:break
            save();time.sleep(10)
        execution=binding_plan(formula,proof)
        write(phase/"execution-plan.json",execution,once=True);verify_binding(formula,execution)
        state.update(config_hash=execution["config_hash"],predecessor_results_sha256=proof["results_sha256"],
            successor_cap_nusd=execution["protocol"]["budget"]["cap_nusd"],actual_execution_binding_sha256=sha(phase/"execution-plan.json"))
        save("executing_once_authorized_QA")
        def allocated():state.update(budget_allocated=True);save()
        execute_once(formula,execution,on_allocate=allocated)
        save("verifying_all1540_actual_source_payloads_and_fees")
        result=collect_combined(formula,require_complete=True);write(phase/"results.json",result,once=True)
        state.update(actual_new_API_requests=2,budget_allocated=True,results_sha256=sha(phase/"results.json"));save("complete")
        return 0
    except BaseException as error:
        state["safe_error"]=core.safe_exception(error,"once_controller",QID)
        if (phase/"global_api_budget.sqlite").exists():
            try:
                execution=read(phase/"execution-plan.json");base=core.load_base(p["root"],engine["protocol"]["base_source_sha256"])
                base.gate.GlobalBudgetGate(phase/"global_api_budget.sqlite",execution["protocol"]["budget"]["cap_usd"]).fail(type(error).__name__)
                snapshot=core.budget_snapshot(phase/"global_api_budget.sqlite");rows=snapshot["requests"]
                state.update(budget_allocated=True,budget=snapshot["metadata"],new_attempt_records=len(rows),
                    actual_new_API_requests=sum(r["status"]=="success" for r in rows.values()),
                    new_unknown_requests=sum(r["status"]=="unknown" for r in rows.values()),
                    new_in_flight_requests=sum(r["status"]=="in_flight" for r in rows.values()),
                    actual_new_API_requests_semantics="settled successful requests; unknown attempts reported separately")
            except Exception:pass
        try:save("infra_failure")
        except Exception:pass
        return 2


def launch(args,formula):
    if not args.reviewed_plan_sha256 or sha(args.plan)!=args.reviewed_plan_sha256:raise OnceError("Independently reviewed exact formula-plan SHA required")
    if not args.key_stdin or sys.stdin.isatty():raise OnceError("Protected credential pipe required")
    p=formula["protocol"];phase=Path(p["phase_root"])
    with (phase/"launcher.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if any((phase/name).exists() for name in ("launch-receipt.json","launcher.log","status.json","execution-plan.json","jobs","global_api_budget.sqlite")):
            raise OnceError("This successor authorization cannot be launched twice")
        key=sys.stdin.readline().strip()
        if not key.startswith("sk-") or len(key)<20 or any(c.isspace() for c in key):raise OnceError("Invalid protected credential")
        cmd=[p["python"],"-u",str(Path(p["root"])/"reproduction"/SELF),"--mode","run","--plan",str(args.plan.absolute()),
            "--reviewed-plan-sha256",args.reviewed_plan_sha256,"--execute","--key-stdin"]
        receipt={"status":"launching","formula_config_hash":formula["config_hash"],"reviewed_plan_sha256":args.reviewed_plan_sha256,
            "controller_pid":None,"command":cmd,"created_at":utc(),"key_delivery":"one-use child stdin pipe; never argv/file/log"}
        write(phase/"launch-receipt.json",receipt,once=True)
        env=dict(os.environ);env.pop("OPENAI_API_KEY",None);old=signal.signal(signal.SIGHUP,signal.SIG_IGN)
        try:
            with (phase/"launcher.log").open("xb") as log:
                proc=subprocess.Popen(cmd,cwd=p["root"],env=env,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,text=True)
                receipt["controller_pid"]=proc.pid
                try:proc.stdin.write(key+"\n");proc.stdin.flush();proc.stdin.close()
                except BaseException as error:
                    receipt.update(status="credential_pipe_failed",error_type=type(error).__name__);write(phase/"launch-receipt.json",receipt);raise
        finally:signal.signal(signal.SIGHUP,old)
        receipt.update(status="detached_waiting_no_budget_allocation",launched_at=utc());write(phase/"launch-receipt.json",receipt);return receipt


def parser():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path("/workspace/hw3-locomo-baselines-v2"))
    cli.add_argument("--phase-root",type=Path)
    cli.add_argument("--engine-phase-root",type=Path,default=Path("/workspace/hw3-locomo-baselines-v2/artifacts/fulltext-locomo-recovery-v1"))
    cli.add_argument("--authorization",type=Path);cli.add_argument("--python",type=Path);cli.add_argument("--deadline-utc",default=DEADLINE)
    cli.add_argument("--mode",choices=("inspect","prepare","launch","run","aggregate"),default="inspect")
    cli.add_argument("--plan",type=Path);cli.add_argument("--reviewed-plan-sha256");cli.add_argument("--write-plan",action="store_true")
    cli.add_argument("--execute",action="store_true");cli.add_argument("--key-stdin",action="store_true")
    return cli


def main(argv=None):
    args=parser().parse_args(argv)
    if args.mode in ("inspect","prepare"):
        if args.authorization is None:raise OnceError("Exact explicit user authorization file required")
        plan=build_formula(args)
        if args.mode=="prepare" and args.write_plan:freeze_formula(plan,args.authorization)
        print(json.dumps({"status":"formula_prepared_no_budget_allocation" if args.write_plan else "inspection_only", "config_hash":plan["config_hash"],
            "question_id":QID,"reservation_proof":plan["protocol"]["reservation_proof"],"model_API_requests":0}));return 0
    if args.plan is None:raise OnceError("Explicit frozen formula-plan required")
    plan=read(args.plan);core,_=verify_formula(plan)
    if args.mode=="aggregate":print(json.dumps(collect_combined(plan),sort_keys=True));return 0
    if not args.execute:raise OnceError("Execution requires explicit execute")
    if args.mode=="launch":print(json.dumps(launch(args,plan),sort_keys=True));return 0
    if not args.reviewed_plan_sha256 or sha(args.plan)!=args.reviewed_plan_sha256:raise OnceError("Reviewed exact formula-plan SHA required")
    if args.key_stdin:
        if sys.stdin.isatty():raise OnceError("Protected credential pipe required")
        key=sys.stdin.readline().strip()
        if not key.startswith("sk-") or len(key)<20 or any(c.isspace() for c in key):raise OnceError("Invalid protected credential")
        os.environ["OPENAI_API_KEY"]=key
    if not os.environ.get("OPENAI_API_KEY"):raise OnceError("Protected project credential required")
    phase=Path(plan["protocol"]["phase_root"])
    with (phase/"controller.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return run(plan)


if __name__=="__main__":
    try:raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status":"refused","error_type":type(error).__name__}),file=sys.stderr);raise SystemExit(1)
