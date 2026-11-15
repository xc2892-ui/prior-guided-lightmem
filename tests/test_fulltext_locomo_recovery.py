"""Offline evidence, carry and unknown-request invariants for FullText recovery.

Only temporary fixture artifacts are written. The sole SDK transport used below
is httpx.MockTransport; no real API, embedding, model or remote host is used.
"""
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import gzip
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction"))
core = importlib.import_module("fulltext_locomo_recovery")
official = importlib.import_module("locomo_baselines_official")
worker = importlib.import_module("run_locomo_baseline_worker")
campaign = importlib.import_module("run_locomo_baseline_campaign")
metering = importlib.import_module("api_meter")
global_budget = importlib.import_module("api_global_budget")
runner = importlib.import_module("run_fulltext_locomo_recovery")
PREP = ROOT / "artifacts/reproduction/locomo-baselines-preparation"
ORIGINAL_PLAN = PREP / "recovery/v2-final-review/fulltext-gpt-locomo-v1/plan.json"
VENDOR = ROOT / "vendor/LightMem"


def put_gzip(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as handle: json.dump(value, handle)


class Encoding:
    def encode(self, text, **kwargs): return range((len(text) + 3) // 4)


class EvidenceFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = json.loads((PREP / "locomo10.json").read_text())
        # Keep all actual identities/indices/categories; content is explicit
        # synthetic test data and never a claimed benchmark inference result.
        cls.data = [{"sample_id": item["sample_id"], "qa": [{**qa,
            "question": f"OFFLINE QUESTION {item['sample_id']}:{qi}",
            "answer": "PRIVATE-GOLD-ONLY-FOR-JUDGE"} for qi, qa in enumerate(item["qa"])]}
            for item in raw]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.case = Path(self.tmp.name).resolve()
        self.old = self.case / "stopped-old"; self.old.mkdir()
        self.new = self.case / "recovery"; self.new.mkdir()
        self.old_plan = json.loads(ORIGINAL_PLAN.read_text())
        self.old_plan["protocol"]["paths"]["phase_root"] = str(self.old)
        self.old_plan["protocol"]["paths"]["official_root"] = str(VENDOR)
        core.write(self.old / "plan.json", self.old_plan)
        self.patch_pin = patch.object(core, "OLD_PLAN_SHA", core.sha(self.old / "plan.json"))
        self.patch_pin.start(); self.addCleanup(self.patch_pin.stop)
        self.packet = {"context": "COMPLETE-OFFLINE-HISTORY-CONTEXT",
            "context_sha256": core.canonical("COMPLETE-OFFLINE-HISTORY-CONTEXT")}
        self.memories = [{"content": self.packet["context"], "used_content": self.packet["context"],
            "metadata": {"context_sha256": self.packet["context_sha256"]}}]
        self.identities = [{"question_id": f"{item['sample_id']}:{qi}", "index": index,
            "sample_id": item["sample_id"], "qa_index": qi, "category": qa["category"]}
            for index, item in enumerate(self.data) for qi, qa in official.selected_qa(item)]
        blocked = {core.UNKNOWN_QID, "conv-30:25", "conv-41:22"}
        self.complete = {x["question_id"] for x in self.identities if x["question_id"] not in blocked}
        self.complete = set([x["question_id"] for x in self.identities if x["question_id"] in self.complete][:242])
        self.ledgers = {jid: {} for jid in self.old_plan["jobs"]}
        self.global_rows = []
        first_qa = True
        for entry in self.identities:
            item = self.data[entry["index"]]; qi = entry["qa_index"]; qa = item["qa"][qi]
            jid = f"h{entry['index']:02d}"; folder = core.qfolder(self.old, entry["sample_id"], qi)
            if entry["question_id"] not in self.complete and entry["question_id"] not in blocked: continue
            construct = core.history(self.old, entry["sample_id"]) / "construct.json"
            if not construct.exists(): core.write(construct, {"status": "complete", "result": self.packet})
            messages = official.build_qa_messages(VENDOR, qa["question"], self.memories)
            retrieval = {"messages": messages, "messages_sha256": core.canonical(messages),
                "retrieved_memories": self.memories, "retrieved_count": 1, "top_k": -1,
                "question_sha256": core.canonical(qa["question"])}
            core.write(folder / "retrieve.json", self.marker(entry, "retrieve", retrieval, core.OLD_CONFIG))
            if entry["question_id"] in blocked:
                failed = self.marker(entry, "qa", {}, core.OLD_CONFIG)
                failed.update(status="infra_failure", error_type="APIConnectionError" if entry["question_id"] == core.UNKNOWN_QID else "UnresolvedCharge")
                core.write(folder / "qa.json", failed)
            if entry["question_id"] in {"conv-30:25", "conv-41:22"}: continue
            if entry["question_id"] == core.UNKNOWN_QID:
                rid, gid = core.UNKNOWN_LOCAL_ID, core.UNKNOWN_GLOBAL_ID
                body = self.body("qa", messages)
                put_gzip(self.old / "jobs" / jid / "requests" / (rid + ".json.gz"),
                    {**entry, "stage": "qa", "local_request_id": rid, "global_request_id": gid,
                     "request_sha256": core.canonical(body), "body": body})
                self.ledgers[jid][rid] = {"id": rid, "status": "unknown", "reserved_nusd": core.OLD_UNKNOWN,
                    "error_type": "APIConnectionError"}
                self.global_rows.append({"id": gid, "status": "unknown", "reserved_nusd": core.OLD_UNKNOWN,
                    "actual_nusd": None, "usage_json": None, "stage": "qa", "model": official.MODEL,
                    "owner_pid": 12345, "owner_host": "offline-host", "run_tag": str(self.old / "jobs" / jid),
                    "error_type": "APIConnectionError"})
                continue
            for stage in ("qa", "judge"):
                payload = messages if stage == "qa" else [{"role": "user", "content":
                    official.judge_prompt(VENDOR, qa["question"], qa["answer"], "offline existing answer")}]
                prompt = (11295 if first_qa else 10000) if stage == "qa" else 40
                if stage == "qa": first_qa = False
                self.add_paid(entry, stage, payload, {"prompt_tokens": prompt, "completion_tokens": 5,
                    "cached_prompt_tokens": 0})
        self.ledgers = {j: e for j, e in self.ledgers.items() if e}
        for jid, entries in self.ledgers.items(): core.write(self.old / "jobs" / jid / "api_usage.json", {"entries": list(entries.values())})
        self.write_global(self.old, self.global_rows, core.OLD_ACTUAL, 15_000_000_000, core.OLD_UNKNOWN)
        with sqlite3.connect(self.old / "qa_pacer.sqlite") as db:
            db.execute("CREATE TABLE pacing(id INTEGER PRIMARY KEY,next_start REAL,admitted INTEGER,interval_seconds REAL)")
            db.execute("INSERT INTO pacing VALUES(1,123.25,245,10)")
        self.partial = Mock(return_value={"actual_QA": 242, "actual_judged": 242,
            "complete": False, "strict_raw_and_store_verification": False})
        self.base = SimpleNamespace(official=official, controller=SimpleNamespace(
            verify_request=campaign.verify_request, read_stage=campaign.read_stage,
            collect_phase=self.partial, verify_construction=Mock(return_value=self.packet)))
        self.assertEqual(sum(r["actual_nusd"] or 0 for r in self.global_rows), core.OLD_ACTUAL)

    def marker(self, entry, stage, result, config):
        return {"schema_version": 1, **entry, "dataset_index": entry["index"],
            "job_id": f"h{entry['index']:02d}", "stage": stage, "config_hash": config,
            "status": "complete", "started_at": "2026-01-01T00:00:00Z",
            "completed_at": "2026-01-01T00:00:03Z", "result": result}

    def body(self, stage, messages):
        body = {"model": official.MODEL, "messages": messages, "max_tokens": 800 if stage == "qa" else 256,
            "temperature": 0, "stream": False, "n": 1}
        if stage == "judge": body["response_format"] = {"type": "json_object"}
        return body

    def add_paid(self, entry, stage, messages, usage):
        jid = f"h{entry['index']:02d}"; rid = f"paid-{entry['index']}-{entry['qa_index']}-{stage}"
        gid = "global-" + rid; text = "offline existing answer" if stage == "qa" else '{"label":"WRONG"}'
        actual = usage["prompt_tokens"] * 150 + usage["completion_tokens"] * 600
        result = {"text": text, "local_request_id": rid, "messages_sha256": core.canonical(messages),
            "output_cap": 800 if stage == "qa" else 256, "finish_reason": "stop"}
        if stage == "judge": result["correct"] = False
        core.write(core.qfolder(self.old, entry["sample_id"], entry["qa_index"]) / (stage + ".json"),
            self.marker(entry, stage, result, core.OLD_CONFIG))
        body = self.body(stage, messages); identity = {**entry, "stage": stage, "local_request_id": rid, "global_request_id": gid}
        put_gzip(self.old / "jobs" / jid / "requests" / (rid + ".json.gz"),
            {**identity, "body": body, "request_sha256": core.canonical(body)})
        raw = {"model": official.MODEL, "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
                "prompt_tokens_details": {"cached_tokens": 0}}}
        request_id = "req_" + rid.replace("-", "_")
        core.write(self.old / "jobs" / jid / "responses" / (rid + ".json"), {**identity,
            "response": raw, "response_sha256": core.canonical(raw), "settlement_succeeded": True,
            "provider_request_id": request_id})
        paid = {"id": rid, "status": "success", "usage": usage, "actual_nusd": actual,
            "stage": stage, "model": official.MODEL, "response_model": official.MODEL,
            "owner_pid": 12345, "owner_host": "offline-host", "request_id": request_id,
            "started_at": "2026-01-01T00:00:01Z", "ended_at": "2026-01-01T00:00:02Z"}
        self.ledgers[jid][rid] = paid
        self.global_rows.append({"id": gid, "status": "success", "reserved_nusd": actual,
            "actual_nusd": actual, "usage_json": json.dumps(usage), "stage": stage, "model": official.MODEL,
            "owner_pid": 12345, "owner_host": "offline-host", "run_tag": str(self.old / "jobs" / jid)})

    @staticmethod
    def write_global(phase, rows, spent, cap, unknown=0):
        with sqlite3.connect(Path(phase) / "global_api_budget.sqlite") as db:
            db.execute("CREATE TABLE requests(id TEXT,status TEXT,reserved_nusd INTEGER,actual_nusd INTEGER,usage_json TEXT,stage TEXT,model TEXT,owner_pid INTEGER,owner_host TEXT,run_tag TEXT,error_type TEXT)")
            db.executemany("INSERT INTO requests VALUES(:id,:status,:reserved_nusd,:actual_nusd,:usage_json,:stage,:model,:owner_pid,:owner_host,:run_tag,:error_type)",
                ({**r, "error_type": r.get("error_type")} for r in rows))
            db.execute("CREATE TABLE metadata(id INTEGER PRIMARY KEY,spent_nusd INTEGER,cap_nusd INTEGER,unknown_nusd INTEGER,reserved_nusd INTEGER,hard_stop_reason TEXT)")
            db.execute("INSERT INTO metadata VALUES(1,?,?,?,0,?)", (spent, cap, unknown, "UnknownCharge" if unknown else None))

    def inventory(self): return core.build_inventory(self.old_plan, self.data, self.base)


class OldEvidenceTests(EvidenceFixture):
    def test_all242_paid_pairs_are_imported_even_when_all_scores_wrong_and_unknown_is_untouched(self):
        before = {str(p): core.sha(p) for p in self.old.rglob("*") if p.is_file()}
        inventory = self.inventory()
        self.assertEqual(inventory["counts"], {"old_complete_import": 242, "unknown_blocked": 1, "new_never_prepared": 1297})
        self.assertEqual(len(inventory["old_raw_request_refs"]), 485)
        self.assertEqual(inventory["old_pacer"]["admitted"], 245)
        self.assertEqual(inventory["unknown"]["question_id"], core.UNKNOWN_QID)
        self.assertTrue(inventory["unknown"]["response_absent"])
        self.assertEqual(before, {str(p): core.sha(p) for p in self.old.rglob("*") if p.is_file()})
        self.partial.assert_called_once_with(self.old_plan, self.data, require_complete=False, verify_payloads=True)

    def test_partial_collector_flag_does_not_replace_individual_sdk_local_global_fee_join(self):
        with sqlite3.connect(self.old / "global_api_budget.sqlite") as db:
            db.execute("UPDATE requests SET actual_nusd=actual_nusd+75 WHERE id=?",
                (next(r["id"] for r in self.global_rows if r["status"] == "success"),))
        with self.assertRaisesRegex(core.RecoveryError, "fee identity"):
            self.inventory()

    def test_unknown_authorization_is_absent_by_default_and_cannot_be_a_bare_flag(self):
        inventory = self.inventory()
        self.assertIsNone(core.authorization(None, None, inventory))
        authorization = self.case / "not-a-user-reply.json"
        core.write(authorization, {"approved": True, "allow_unknown_replay": True, "question_id": core.UNKNOWN_QID})
        with self.assertRaises(core.RecoveryError): core.authorization(authorization, None, inventory)
        with self.assertRaises(core.RecoveryError): core.authorization(authorization, core.sha(authorization), inventory)
        plan = {"protocol": {"authorization": None}}
        unknown = next(e for e in inventory["entries"] if e["mode"] == "unknown_blocked")
        self.assertEqual(core.source_stage(plan, unknown, "qa"), (None, None, "pending"))

    def test_binary_identity_pins_budget_and_exact_new_selection_are_verified_before_execution(self):
        inventory = self.inventory(); inventory_file = self.new / "inventory.json"
        core.write(inventory_file, inventory)
        source = self.case / "reproduction/offline_fixture.py"; source.parent.mkdir(); source.write_text("# never executed\n")
        bundled = self.new / "implementation/offline_fixture.py"; bundled.parent.mkdir(); bundled.write_bytes(source.read_bytes())
        data_file = self.case / "fixture-data.json"; core.write(data_file, self.data)
        dependency_file = self.case / "dependency.json"; core.write(dependency_file, {})
        selected = [e for e in inventory["entries"] if e["mode"] == "new_never_prepared"]
        jobs = {}
        for index in range(10):
            chosen = [e for e in selected if e["index"] == index]
            if chosen:
                jid = f"h{index:02d}"
                jobs[jid] = {"index": index, "job_id": jid, "sample_id": self.data[index]["sample_id"],
                    "qa_indices": [e["qa_index"] for e in chosen], "selection_file": str(self.new / "selection" / (jid + ".json"))}
        p = {"paths": {"root": str(self.case), "phase_root": str(self.new), "inventory_file": str(inventory_file),
                "old_plan": str(self.old / "plan.json"), "official_root": str(VENDOR), "snap_root": str(PREP / "upstream-snap"),
                "dependency_provenance_file": str(dependency_file), "embedding_model": str(self.case / "unused-model")},
            "base_source_sha256": {}, "source_sha256": {source.name: core.sha(source)},
            "inventory_sha256": core.sha(inventory_file), "authorization": None,
            "budget": {"old_actual_nusd": core.OLD_ACTUAL, "old_unknown_committed_nusd": core.OLD_UNKNOWN,
                "new_cap_nusd": core.CAP}, "dataset": {"path": str(data_file)},
            "scientific_settings": self.old_plan["protocol"]["scientific_settings"],
            "official_source_proof": {}, "dependency_provenance": {}, "selected_target": 1539, "new_QA_target": 1297,
            "dependency_provenance_file_sha256": core.sha(dependency_file), "embedding_assets": {"file_sha256": {}},
            "pacer_transfer": {"source": str(self.old / "qa_pacer.sqlite"), "sha256": core.sha(self.old / "qa_pacer.sqlite"),
                "row": inventory["old_pacer"]}}
        plan = {"protocol": p, "jobs": jobs}
        def seal():
            plan["config_hash"] = core.canonical(plan["protocol"])
            plan["plan_hash"] = core.canonical({k: v for k, v in plan.items() if k != "plan_hash"})
            core.write(self.new / "pacer-transfer.json", p["pacer_transfer"])
            core.write(self.new / "preserved-unknown.json", inventory["unknown"])
            for entry in inventory["entries"]:
                if entry["mode"] == "old_complete_import":
                    path = self.new / "imports" / (hashlib.sha256(entry["question_id"].encode()).hexdigest() + ".json")
                    core.write(path, {"schema_version": 1, "recovery_config_hash": plan["config_hash"],
                        "original_reference_config_hash": core.OLD_CONFIG, "entry": entry})
            for job in jobs.values(): core.write(job["selection_file"], {"schema_version": 1, "config_hash": plan["config_hash"], **job})
        seal()
        fake = SimpleNamespace(official=SimpleNamespace(source_proof=lambda *args: {}, dependency_proof=lambda: {},
            load_data=lambda *args: self.data, selected_qa=official.selected_qa))
        with patch.object(core, "DATA_SHA", core.sha(data_file)), patch.object(core, "load_base", return_value=fake), \
                patch.object(core, "resolve", side_effect=AssertionError("SQLite identity is bytes, never JSON")):
            self.assertEqual(core.check_sources(plan)["counts"], inventory["counts"])
            p["budget"]["new_cap_nusd"] += 1; seal()
            with self.assertRaisesRegex(core.RecoveryError, "cannot be reset"):
                core.check_sources(plan)
            p["budget"]["new_cap_nusd"] -= 1
            unknown = next(e for e in inventory["entries"] if e["mode"] == "unknown_blocked")
            jid = f"h{unknown['index']:02d}"; jobs[jid]["qa_indices"].append(unknown["qa_index"]); seal()
            with self.assertRaisesRegex(core.RecoveryError, "unauthorized unknown"):
                core.check_sources(plan)

    def test_new_stage_cannot_change_original_index_question_or_category(self):
        entry = next(e for e in self.identities if e["question_id"] not in self.complete and e["question_id"] != core.UNKNOWN_QID)
        entry = {**entry, "mode": "new_never_prepared"}
        plan = {"config_hash": "offline-new", "protocol": {"authorization": None, "paths": {"phase_root": str(self.new)}}}
        path = core.qfolder(self.new, entry["sample_id"], entry["qa_index"]) / "qa.json"
        marker = self.marker(entry, "qa", {"text": "offline answer"}, plan["config_hash"])
        core.write(path, marker)
        self.assertEqual(core.source_stage(plan, entry, "qa")[2], "new")
        for key, value in (("question_id", "other:999"), ("qa_index", 999), ("category", 5), ("dataset_index", 999)):
            with self.subTest(key=key):
                core.write(path, {**marker, key: value})
                with self.assertRaisesRegex(core.RecoveryError, "identity changed"):
                    core.source_stage(plan, entry, "qa")


class PartialCollectorTests(EvidenceFixture):
    def make_recovery(self):
        inventory = self.inventory(); self.new_ledgers = {j: {} for j in self.old_plan["jobs"]}; globals_new = []
        for entry in inventory["entries"]:
            if entry["mode"] != "new_never_prepared": continue
            jid = f"h{entry['index']:02d}"
            for stage in ("qa", "judge"):
                rid = f"new-{entry['index']}-{entry['qa_index']}-{stage}"; gid = "g-" + rid
                self.new_ledgers[jid][rid] = {"id": rid, "status": "success", "actual_nusd": 16200}
                globals_new.append({"id": gid, "status": "success", "reserved_nusd": 16200, "actual_nusd": 16200,
                    "usage_json": '{}', "stage": stage, "model": official.MODEL,
                    "owner_pid": 54321, "owner_host": "offline-host", "run_tag": str(self.new / "jobs" / jid)})
        self.new_ledgers = {j: v for j, v in self.new_ledgers.items() if v}
        self.write_global(self.new, globals_new, 2594 * 16200, core.CAP)
        with sqlite3.connect(self.new / "qa_pacer.sqlite") as db:
            db.execute("CREATE TABLE pacing(id INTEGER PRIMARY KEY,next_start REAL,admitted INTEGER,interval_seconds REAL)")
            db.execute("INSERT INTO pacing VALUES(1,999,1542,10)")
        jobs = {}
        for jid, original in self.old_plan["jobs"].items():
            chosen = [e["qa_index"] for e in inventory["entries"]
                if e["index"] == original["index"] and e["mode"] == "new_never_prepared"]
            if chosen: jobs[jid] = {**original, "qa_indices": chosen}
        plan = {"config_hash": "offline-new-cohort", "protocol": {"authorization": None,
            "selected_target": 1539, "base_source_sha256": {}, "source_sha256": {},
            "dependency_provenance": {}, "official_source_proof": {}, "paths": {"root": str(self.case),
                "old_plan": str(self.old / "plan.json"), "phase_root": str(self.new), "official_root": str(VENDOR)}},
            "jobs": jobs}
        for jid, job in jobs.items():
            job_root = self.new / "jobs" / jid
            audit_input = core.history(self.new, job["sample_id"]) / "input-audit.json"
            core.write(audit_input, {"offline_fixture": True})
            core.write(job_root / "runtime.json", {"dependency": {}, "official_source_proof": {},
                "source_sha256": {}, "embedding_API_requests": 0, "images_downloaded": 0,
                "input_audit_sha256": core.sha(audit_input)})
            final = {"status": "complete", "config_hash": plan["config_hash"],
                "completed_qa_indices": job["qa_indices"], "actual_QA": len(job["qa_indices"]),
                "actual_judged": len(job["qa_indices"])}
            core.write(job_root / "result.json", final); core.write(job_root / "status.json", final)
            # New-call set accounting is a double in this aggregate test;
            # full SDK/raw/global pricing is exercised separately below.
            for rid in self.new_ledgers[jid]:
                for subdir, suffix in (("requests", ".json.gz"), ("responses", ".json")):
                    path = job_root / subdir / (rid + suffix)
                    path.parent.mkdir(exist_ok=True); path.write_bytes(b"OFFLINE SET-MEMBERSHIP DOUBLE")
        real_paid = core.verify_paid
        def stage(plan, entry, name):
            if entry["mode"] == "old_complete_import":
                ref = entry["source_refs"][name]; return core.resolve(ref), ref, "old"
            if entry["mode"] == "unknown_blocked": return None, None, "pending"
            qa = self.data[entry["index"]]["qa"][entry["qa_index"]]
            if name == "construct": result = self.packet
            elif name == "retrieve":
                memories = deepcopy(self.memories)
                if getattr(self, "truncate", False): memories[0]["used_content"] = "SHORT"
                messages = official.build_qa_messages(VENDOR, qa["question"], memories)
                result = {"retrieved_memories": memories, "retrieved_count": 1, "top_k": -1,
                    "question_sha256": core.canonical(qa["question"]), "messages": messages,
                    "messages_sha256": core.canonical(messages)}
            else:
                result = {"text": "offline new answer" if name == "qa" else '{"label":"WRONG"}',
                    "local_request_id": f"new-{entry['index']}-{entry['qa_index']}-{name}", "correct": False}
            return self.marker(entry, name, result, plan["config_hash"]), {}, "new"
        def paid(base, source_plan, job, item, qi, name, marker, messages, ledgers, globals_, lids, gids):
            if source_plan is self.old_plan or source_plan["config_hash"] == core.OLD_CONFIG:
                return real_paid(base, source_plan, job, item, qi, name, marker, messages, ledgers, globals_, lids, gids)
            rid = marker["result"]["local_request_id"]; lids.add(rid); gids.add("g-" + rid)
            self.assertNotIn("PRIVATE-GOLD", json.dumps(messages)) if name == "qa" else None
            return {"calls": 1, "actual_nusd": 16200, "prompt_tokens": 100, "completion_tokens": 2, "cached_prompt_tokens": 0}
        self.patches = [patch.object(core, "check_sources", return_value=inventory),
            patch.object(core, "load_base", return_value=self.base), patch.object(core, "source_stage", side_effect=stage),
            patch.object(core, "local_ledgers", side_effect=lambda phase, jobs: self.ledgers if Path(phase) == self.old else self.new_ledgers),
            patch.object(core, "verify_paid", side_effect=paid)]
        return plan

    def test_default1539_keeps_full_denominator_unknown_charge_and_actual_pacer_admission_carry(self):
        plan = self.make_recovery()
        with self.patches[0], self.patches[1], self.patches[2], self.patches[3], self.patches[4]:
            result = core.collect_recovery(plan, self.data, require_selected_complete=True, verify_payloads=True)
            self.assertFalse(result["complete"]); self.assertFalse(result["full_complete"])
            self.assertTrue(result["available_coverage_complete"])
            self.assertEqual((result["actual_QA"], result["actual_judged"], result["API_successful_requests"]), (1539, 1539, 3078))
            self.assertEqual(result["final_fixed_denominator"], 1540)
            self.assertIsNone(result["accuracy"]); self.assertIsNone(result["accuracy_percent"])
            self.assertEqual(result["pending_user_decision_ids"], [core.UNKNOWN_QID])
            self.assertFalse(result["billing_all_attempts_settled"])
            self.assertEqual(result["budget_carry"]["old_committed_nusd"], 381222450)
            self.assertEqual(result["budget_carry"]["new_cap_nusd"] + 381222450, 15_000_000_000)
            self.assertEqual(result["QA_pacer"]["admitted"], 245 + 1297)
            with self.assertRaisesRegex(core.RecoveryError, "Full1540"):
                core.collect_recovery(plan, self.data, require_complete=True, verify_payloads=True)
            first_job = next(iter(plan["jobs"]))
            path = self.new / "jobs" / first_job / "status.json"
            broken = core.read(path); broken["status"] = "infra_failure"; core.write(path, broken)
            with self.assertRaisesRegex(core.RecoveryError, "Final history process/runtime"):
                core.collect_recovery(plan, self.data, require_selected_complete=True, verify_payloads=True)

    def test_self_consistent_shortened_context_does_not_pass_strict_fulltext_verification(self):
        plan = self.make_recovery(); self.truncate = True
        with self.patches[0], self.patches[1], self.patches[2], self.patches[3], self.patches[4]:
            with self.assertRaisesRegex(core.RecoveryError, "complete verified context"):
                core.collect_recovery(plan, self.data, require_selected_complete=True, verify_payloads=True)


class TransportAndDiagnosticTests(unittest.TestCase):
    def test_bounded_drain_handles_dead_leader_stubborn_group_and_save_failure(self):
        class Clock:
            wall = 1000.; mono = 10.
            def sleep(self, seconds):
                self.wall += seconds; self.mono += seconds
                self_check.assertIs(handlers[runner.signal.SIGTERM], runner.signal.SIG_IGN)
                self_check.assertIs(handlers[runner.signal.SIGINT], runner.signal.SIG_IGN)
        class Process:
            def __init__(self, pid, code=None): self.pid = pid; self.code = code; self.waits = []
            def poll(self): return self.code
            def wait(self, timeout):
                self.waits.append(timeout)
                if self.code is None: raise AssertionError("must not serially wait for stubborn process")
                return self.code
        self_check = self; clock = Clock()
        processes = [Process(1001, 1), Process(1002), Process(1003)]
        handles = [io.BytesIO() for _ in processes]
        active = {f"h{i:02d}": (p, h) for i, (p, h) in enumerate(zip(processes, handles))}
        original = {runner.signal.SIGTERM: object(), runner.signal.SIGINT: object()}
        handlers = dict(original); sent = []
        def handler(sig, value):
            old = handlers.get(sig); handlers[sig] = value; return old
        def killpg(pid, sig):
            sent.append((pid, sig))
            if sig == runner.signal.SIGKILL and pid == 1002: processes[1].code = -9
        with patch.object(runner.time, "time", side_effect=lambda: clock.wall), \
                patch.object(runner.time, "monotonic", side_effect=lambda: clock.mono), \
                patch.object(runner.time, "sleep", side_effect=clock.sleep), \
                patch.object(runner.signal, "getsignal", side_effect=lambda sig: handlers[sig]), \
                patch.object(runner.signal, "signal", side_effect=handler), \
                patch.object(runner.os, "killpg", side_effect=killpg):
            save = Mock(side_effect=OSError("offline status IO failure"))
            result = runner.stop_and_drain(active, 1003., save, drain_seconds=330)
        self.assertLessEqual(clock.wall, 1003.03)
        self.assertEqual(sent, [(p.pid, sig) for sig in (runner.signal.SIGTERM, runner.signal.SIGKILL) for p in processes])
        self.assertEqual(handlers, original); self.assertTrue(all(h.closed for h in handles))
        self.assertTrue(save.called)
        self.assertEqual([p.waits for p in processes], [[0], [0], []])
        self.assertEqual([x["alive_after_bounded_cleanup"] for x in result], [False, False, True])

    def test_detached_launch_requires_exact_reviewed_sha_and_pipe_without_persisting_key(self):
        self.assertEqual(runner.parser().parse_args([]).mode, "inspect")
        self.assertFalse(runner.parser().parse_args([]).execute)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve(); phase = root / "phase"; phase.mkdir()
            plan = {"config_hash": "offline-reviewed", "protocol": {"paths": {
                "root": str(root), "phase_root": str(phase), "python": "OFFLINE-PYTHON"}}}
            path = root / "plan.json"; core.write(path, plan)
            args = SimpleNamespace(plan=path, reviewed_plan_sha256=None, key_stdin=False)
            with patch.object(runner.subprocess, "Popen", side_effect=AssertionError("not authorized to spawn")):
                for value in (None, "0" * 64):
                    args.reviewed_plan_sha256 = value
                    with self.assertRaises(core.RecoveryError): runner.launch(args, plan)
                args.reviewed_plan_sha256 = core.sha(path)
                with self.assertRaisesRegex(core.RecoveryError, "credential stdin pipe"):
                    runner.launch(args, plan)
            key = "sk-OFFLINE-TEST-SECRET-NOT-REAL"; delivered = []
            process = SimpleNamespace(pid=123456, stdin=SimpleNamespace(write=delivered.append, flush=lambda: None, close=lambda: None))
            args.key_stdin = True
            with patch.object(runner.sys, "stdin", io.StringIO(key + "\n")), \
                    patch.object(runner.signal, "signal"), patch.dict(os.environ, {"OPENAI_API_KEY": key}), \
                    patch.object(runner.subprocess, "Popen", return_value=process) as spawn:
                result = runner.launch(args, plan)
            self.assertEqual(result["status"], "detached"); self.assertEqual(delivered, [key + "\n"])
            self.assertNotIn(key, json.dumps(result)); self.assertNotIn(key, str(spawn.call_args.args))
            self.assertNotIn("OPENAI_API_KEY", spawn.call_args.kwargs["env"])
            self.assertNotIn(key, (phase / "launch-receipt.json").read_text())
            self.assertEqual((phase / "launcher.log").read_bytes(), b"")
            with self.assertRaisesRegex(core.RecoveryError, "automatically replayed"):
                with patch.object(runner.sys, "stdin", io.StringIO(key + "\n")):
                    runner.launch(args, plan)

    def test_read_only_sql_snapshot_sees_committed_wal_without_immutable_stale_read(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).resolve() / "live-fixture.sqlite"
            with sqlite3.connect(path) as writer:
                writer.execute("PRAGMA journal_mode=WAL")
                writer.execute("CREATE TABLE metadata(value TEXT)"); writer.commit()
                writer.execute("INSERT INTO metadata VALUES('committed WAL row')"); writer.commit()
                self.assertTrue(Path(str(path) + "-wal").exists())
                self.assertEqual(core.sql(path, "metadata"), [{"value": "committed WAL row"}])

    def test_actual_mock_sdk_settles_once_with_caps_and_inherited_pacer_without_gold_in_qa(self):
        from openai import OpenAI
        with tempfile.TemporaryDirectory() as folder:
            phase = Path(folder).resolve(); job = phase / "jobs/h00"; job.mkdir(parents=True)
            requests = []
            def respond(request):
                body = json.loads(request.content); requests.append(body)
                text = '{"label":"CORRECT"}' if body["max_tokens"] == 256 else "offline answer"
                return httpx.Response(200, json={"id": f"chatcmpl-{len(requests)}", "object": "chat.completion",
                    "created": 1, "model": official.MODEL, "choices": [{"index": 0,
                    "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                        "prompt_tokens_details": {"cached_tokens": 0}}}, headers={"x-request-id": f"req_offline_{len(requests)}"})
            env = {"HW3_GLOBAL_API_LEDGER": str(phase / "global_api_budget.sqlite"),
                "HW3_GLOBAL_API_CAP_USD": str(core.CAP / 10**9)}
            args = SimpleNamespace(deadline_timestamp=time.time() + 10000)
            client = OpenAI(api_key="sk-OFFLINE-TEST-NOT-REAL", max_retries=0, timeout=300,
                http_client=httpx.Client(transport=httpx.MockTransport(respond)))
            pacer = worker.QAPacer(phase / "qa_pacer.sqlite", 10)
            with sqlite3.connect(pacer.path) as db: db.execute("UPDATE pacing SET admitted=245,next_start=0 WHERE id=1")
            identity = {"question_id": "fixture:1", "sample_id": "fixture", "qa_index": 1}
            audit = worker.Audit(job, metering)
            with patch.dict(os.environ, env), patch("tiktoken.get_encoding", return_value=Encoding()), \
                    metering.metered_openai(job / "api_usage.json", core.CAP / 10**9) as meter, audit.installed():
                qa_messages = [{"role": "system", "content": "FULL OFFLINE CONTEXT"}, {"role": "user", "content": "OFFLINE QUESTION"}]
                qa = worker.request(args, identity, "qa", qa_messages, client, meter, metering, audit, pacer)
                judge = worker.request(args, identity, "judge", [{"role": "user", "content": "PRIVATE-GOLD JUDGE ONLY"}],
                    client, meter, metering, audit, pacer)
                self.assertTrue(judge["correct"]); self.assertEqual(meter.summary()["successful_requests"], 2)
                self.assertEqual(meter.summary()["spent_usd"], 32400 / 10**9)
                self.assertNotIn("PRIVATE-GOLD", json.dumps(requests[0]))
                self.assertEqual([x["max_tokens"] for x in requests], [800, 256])
                self.assertEqual(requests[1]["response_format"], {"type": "json_object"})
                self.assertEqual(qa["output_cap"], 800)
            client.close()
            summary = global_budget.read_summary(phase / "global_api_budget.sqlite")
            self.assertEqual(summary["successful_requests"], 2)
            self.assertEqual(summary["budget_usd"], core.CAP / 10**9)
            self.assertEqual(core.sql(pacer.path, "pacing")[0]["admitted"], 246)
            self.assertEqual(len(list((job / "responses").glob("*.json"))), 2)

    def test_pacer_inherits_exact_reviewed_row_and_cannot_be_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve(); old = root / "old.sqlite"; new = root / "new"; new.mkdir()
            with sqlite3.connect(old) as db:
                db.execute("CREATE TABLE pacing(id INTEGER PRIMARY KEY,next_start REAL,admitted INTEGER,interval_seconds REAL)")
                db.execute("INSERT INTO pacing VALUES(1,987654.125,245,10)")
            before = core.sha(old)
            plan = {"protocol": {"paths": {"phase_root": str(new)},
                "pacer_transfer": {"source": str(old), "sha256": before,
                    "row": core.sql(old, "pacing")[0]}}}
            runner.initialize_pacer(plan)
            self.assertEqual(core.sql(new / "qa_pacer.sqlite", "pacing"), core.sql(old, "pacing"))
            self.assertEqual(core.sha(old), before)
            with self.assertRaisesRegex(core.RecoveryError, "silently reused or reset"):
                runner.initialize_pacer(plan)

    def test_safe_diagnostics_keep_types_frames_and_request_id_but_never_exception_text_or_secrets(self):
        try:
            try: raise ValueError("sk-OFFLINE-SECRET and PRIVATE-GOLD")
            except ValueError as cause:
                error = RuntimeError("Authorization Bearer sk-OFFLINE-SECRET")
                error.request_id = "req_offline_safe"
                raise error from cause
        except RuntimeError as error:
            proof = core.safe_exception(error, "qa", core.UNKNOWN_QID)
        encoded = json.dumps(proof)
        self.assertNotIn("sk-OFFLINE-SECRET", encoded); self.assertNotIn("PRIVATE-GOLD", encoded)
        self.assertIn("req_offline_safe", encoded)
        self.assertEqual([x["type"] for x in proof["exception_chain"]], ["RuntimeError", "ValueError"])


if __name__ == "__main__":
    unittest.main()
