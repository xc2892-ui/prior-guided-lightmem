"""Temporary, zero-network tests for the explicitly authorized final QA.

The predecessor's reviewed strict collector is a boundary double. The fresh
QA/judge use the real original pure renderer, SDK, audit and both fee ledgers,
with httpx.MockTransport as the only transport. No model/embedding is loaded.
"""
from collections import Counter
from contextlib import ExitStack, nullcontext
from copy import deepcopy
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction"))
once = importlib.import_module("complete_fulltext_locomo_once")
core = importlib.import_module("fulltext_locomo_recovery")
official = importlib.import_module("locomo_baselines_official")
worker = importlib.import_module("run_locomo_baseline_worker")
campaign = importlib.import_module("run_locomo_baseline_campaign")
metering = importlib.import_module("api_meter")
gate = importlib.import_module("api_global_budget")
PREP = ROOT / "artifacts/reproduction/locomo-baselines-preparation"
AUTH = ROOT / "artifacts/reproduction/locomo-fulltext-once-v1/user-authorization.json"
VENDOR = ROOT / "vendor/LightMem"
SNAP = PREP / "upstream-snap"


class Encoding:
    def encode(self, text, **kwargs): return range((len(text) + 3) // 4)


def sqlite_budget(path, count, spent, cap, *, unknown=0):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    base, remainder = divmod(spent, count)
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE requests(id TEXT,status TEXT,actual_nusd INTEGER,reserved_nusd INTEGER)")
        db.executemany("INSERT INTO requests VALUES(?,'success',?,0)",
            ((f"fixture-{path.parent.name}-{i}", base + (i < remainder)) for i in range(count)))
        if unknown: db.execute("INSERT INTO requests VALUES('preserved-original-unknown','unknown',NULL,?)", (unknown,))
        db.execute("CREATE TABLE metadata(id INTEGER PRIMARY KEY,spent_nusd INTEGER,cap_nusd INTEGER,unknown_nusd INTEGER,reserved_nusd INTEGER,hard_stop_reason TEXT)")
        db.execute("INSERT INTO metadata VALUES(1,?,?,?,0,?)", (spent, cap, unknown, "UnknownCharge" if unknown else None))


class OnceFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.phase = self.root / once.PHASE_REL; self.phase.mkdir(parents=True)
        self.engine_phase = self.root / "engine"; self.engine_phase.mkdir()
        self.old_phase = self.root / "old-original"; self.old_phase.mkdir()
        cached = self.root / "cache/tiktoken/fb374d419588a4632f3f557e76b4b70aebbca790"
        cached.parent.mkdir(parents=True)
        shutil.copyfile(PREP / "tokenizer-cache" / cached.name, cached)
        raw = json.loads((PREP / "locomo10.json").read_text())
        conversation = {"speaker_a": "Alice", "speaker_b": "Bob",
            "session_1_date_time": "1:00 pm on 1 May, 2023", "session_1": [
                {"speaker": "Alice", "dia_id": "D1:1", "text": "EARLY HISTORY", "blip_caption": "OFFLINE CAPTION"},
                {"speaker": "Bob", "dia_id": "D1:2", "text": "LATER HISTORY"}]}
        self.data = [{"sample_id": item["sample_id"], "conversation": deepcopy(conversation),
            "qa": [{**qa, "question": f"OFFLINE QUESTION {item['sample_id']}:{qi}",
                "answer": "PRIVATE-GOLD-JUDGE-ONLY"} for qi, qa in enumerate(item["qa"])]} for item in raw]
        self.identities = [{"question_id": f"{item['sample_id']}:{qi}", "dataset_index": i,
            "sample_id": item["sample_id"], "qa_index": qi, "category": qa["category"],
            "correct": False, "qa_local_request_id": f"prior-qa-{i}-{qi}",
            "judge_local_request_id": f"prior-judge-{i}-{qi}"}
            for i, item in enumerate(self.data) for qi, qa in official.selected_qa(item)]
        prior_ids = [x for x in self.identities if x["question_id"] != once.QID]
        self.engine_spent = 2594 * 16200
        categories = Counter(str(x["category"]) for x in self.identities)
        judged = Counter(str(x["category"]) for x in prior_ids)
        self.prior = {"config_hash": once.ENGINE_CONFIG, "complete": False, "full_complete": False,
            "available_coverage_complete": True, "actual_QA": 1539, "actual_judged": 1539,
            "API_successful_requests": 3078, "all_attempts_API_attempt_records": 3079,
            "all_attempts_API_unknown_requests": 1, "all_attempts_API_in_flight_requests": 0,
            "strict_raw_and_store_verification": True,
            "local_global_usage_cost_payload_and_score_chain_verified": True,
            "pending_user_decision_ids": [once.QID], "correct": 0, "final_fixed_denominator": 1540,
            "source_provenance": prior_ids,
            "by_category": {c: {"target_denominator": n, "judged": judged[c], "correct": 0,
                "accuracy": 0.0 if n == judged[c] else None} for c, n in categories.items()},
            "raw_API_usage_totals": {stage: {"calls": 1539, "prompt_tokens": 153900,
                "completion_tokens": 3078, "cached_prompt_tokens": 0} for stage in ("qa", "judge")},
            "API_actual_nusd": 366098250 + self.engine_spent,
            "budget_carry": {"new_actual_nusd": self.engine_spent},
            "QA_pacer": {"id": 1, "next_start": 0., "admitted": 1542, "interval_seconds": 10.}}
        self.dataset = self.root / "fixture-data.json"; once.write(self.dataset, self.data)
        self.engine = {"config_hash": once.ENGINE_CONFIG, "jobs": {"h01": {"qa_indices": [0, 1]}},
            "protocol": {"paths": {"root": str(self.root), "phase_root": str(self.engine_phase),
                "old_phase_root": str(self.old_phase), "official_root": str(VENDOR), "snap_root": str(SNAP),
                "embedding_model": str(self.root / "unused-no-model")},
                "dataset": {"path": str(self.dataset)}, "base_source_sha256": {},
                "scientific_settings": official.settings("FullText"), "dependency_provenance": {}, "official_source_proof": {}}}
        self.engine_file = self.engine_phase / "plan.json"; once.write(self.engine_file, self.engine)
        once.write(self.old_phase / "plan.json", {"jobs": {}})
        once.write(self.engine_phase / "results.json", self.prior)
        once.write(self.engine_phase / "status.json", {"config_hash": once.ENGINE_CONFIG,
            "status": "selected_complete_unknown_question_pending", "active_jobs": [], "controller_pid": 987654,
            "jobs": {"h01": {"status": "complete", "returncode": 0}}})
        once.write(self.engine_phase / "jobs/h01/status.json", {"status": "complete", "completed_qa_indices": [0, 1], "pid": 987655})
        sqlite_budget(self.engine_phase / "global_api_budget.sqlite", 2594, self.engine_spent, core.CAP)
        sqlite_budget(self.old_phase / "global_api_budget.sqlite", 484, 366098250, 15_000_000_000, unknown=15124200)
        for phase, admitted in ((self.engine_phase, 1542), (self.old_phase, 245)):
            with sqlite3.connect(phase / "qa_pacer.sqlite") as db:
                db.execute("CREATE TABLE pacing(id INTEGER PRIMARY KEY,next_start REAL,admitted INTEGER,interval_seconds REAL)")
                db.execute("INSERT INTO pacing VALUES(1,0,?,10)", (admitted,))
        shutil.copyfile(AUTH, self.phase / "user-authorization.json")
        self.stack.enter_context(patch.dict(os.environ, {"OPENAI_API_KEY": "sk-OFFLINE-TEST-KEY-NOT-REAL"}))
        self.stack.enter_context(patch("tiktoken.get_encoding", return_value=Encoding()))
        self.stack.enter_context(patch.object(official, "load_data", return_value=self.data))
        self.stack.enter_context(patch.object(official, "dependency_proof", return_value={}))
        self.stack.enter_context(patch.object(official, "source_proof", return_value={}))
        self.base = SimpleNamespace(official=official, worker=worker, controller=campaign, meter=metering, gate=gate)
        self.stack.enter_context(patch.object(core, "load_base", return_value=self.base))
        self.stack.enter_context(patch.object(core, "check_sources", return_value={}))
        self.collector = self.stack.enter_context(patch.object(core, "collect_recovery", side_effect=lambda *a, **kw: deepcopy(self.prior)))
        self.stack.enter_context(patch.object(once, "load_core", return_value=core))
        self.stack.enter_context(patch.object(once, "ENGINE_PLAN_SHA", once.sha(self.engine_file)))
        self.stack.enter_context(patch.object(once, "dead", return_value=True))
        item = self.data[once.INDEX]
        packet = official.render_full_context(item, SNAP, Encoding())
        memories = [{"content": packet["context"], "used_content": packet["context"], "metadata": {"context_sha256": packet["context_sha256"]}}]
        messages = official.build_qa_messages(VENDOR, item["qa"][once.QA_INDEX]["question"], memories)
        self.old_body = once.request_body("qa", messages)
        self.stack.enter_context(patch.object(once, "OLD_REQUEST_SHA", once.canonical(self.old_body)))
        source = self.root / "reproduction" / once.SELF; source.parent.mkdir(); shutil.copyfile(ROOT / "reproduction" / once.SELF, source)
        bundle = self.phase / "implementation" / once.SELF; bundle.parent.mkdir(); shutil.copyfile(source, bundle)
        p = {"root": str(self.root), "phase_root": str(self.phase), "python": sys.executable,
            "question_id": once.QID, "engine_phase_root": str(self.engine_phase), "engine_plan_file": str(self.engine_file),
            "engine_plan_sha256": once.ENGINE_PLAN_SHA, "engine_config_hash": once.ENGINE_CONFIG,
            "authorization_file": str(self.phase / "user-authorization.json"), "authorization_sha256": once.AUTH_SHA,
            "original_unknown_request_sha256": once.OLD_REQUEST_SHA, "base_source_sha256": {},
            "source_sha256": {once.SELF: once.sha(source)}, "scientific_settings": self.engine["protocol"]["scientific_settings"],
            "reservation_proof": {"QA_reserved_nusd": 15124200, "judge_reserved_nusd_upper": 20000000,
                "required_full_worstcase_reservation_nusd": 35124200}, "deadline_utc": "2099-01-01T00:00:00Z"}
        self.formula = {"schema_version": 1, "protocol": p}; self.seal_formula()
        self.requests = []; self.fail_qa = False
        original_client = httpx.Client.__init__
        def initialize(client, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(self.respond)
            return original_client(client, *args, **kwargs)
        self.stack.enter_context(patch.object(httpx.Client, "__init__", initialize))
        self.stack.enter_context(patch.object(once.signal, "signal"))
        self.stack.enter_context(patch.object(once.signal, "setitimer"))

    def seal_formula(self):
        self.formula["config_hash"] = once.canonical(self.formula["protocol"])
        self.formula["plan_hash"] = once.canonical({k: v for k, v in self.formula.items() if k != "plan_hash"})
        once.write(self.phase / "formula-plan.json", self.formula)

    def respond(self, request):
        body = json.loads(request.content); self.requests.append(body)
        if self.fail_qa: raise httpx.ConnectError("OFFLINE provider text sk-SHOULD-NEVER-LEAK", request=request)
        text = "offline answer" if body["max_tokens"] == 800 else '{"label":"CORRECT"}'
        cached = 10 if body["max_tokens"] == 800 else 0
        return httpx.Response(200, json={"id": f"chatcmpl-offline-{len(self.requests)}", "object": "chat.completion", "created": 1,
            "model": official.MODEL, "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                "prompt_tokens_details": {"cached_tokens": cached}}}, headers={"x-request-id": f"req_offline_once_{len(self.requests)}"})


class OnceCompletionTests(OnceFixture):
    def test_actual_authorization_sha_full_request_ids_reply_and_one_attempt_limit_are_bound(self):
        record = once.validate_authorization(self.phase / "user-authorization.json")
        self.assertEqual(record["user_reply"], "允许这一题尝试一次新请求，保留旧费用")
        self.assertEqual(len(record["old_unknown_global_request_id"]), 32)
        self.assertEqual(record["maximum_new_QA_attempts"], 1)
        self.assertIn("request_user_input_async", record["source_question_item_id"])
        changed = self.phase / "tampered-auth.json"; once.write(changed, {**record, "maximum_new_QA_attempts": 2})
        with self.assertRaises(once.OnceError): once.validate_authorization(changed)
        altered = deepcopy(self.formula); altered["protocol"]["phase_root"] = str(self.root / "other-output")
        altered["config_hash"] = once.canonical(altered["protocol"]); altered["plan_hash"] = once.canonical({k: v for k, v in altered.items() if k != "plan_hash"})
        with self.assertRaisesRegex(once.OnceError, "successor identity"):
            once.verify_formula(altered)

    def test_active_engine_light_wait_reads_no_strict_payload_and_creates_no_third_ledger(self):
        once.write(self.engine_phase / "status.json", {"config_hash": once.ENGINE_CONFIG, "status": "running"})
        waiting = once.collect_combined(self.formula)
        self.assertFalse(waiting["complete"]); self.assertFalse(waiting["successor_budget_allocated"])
        self.assertIsNone(waiting["primary_accuracy"])
        with patch.object(once, "verify_formula", side_effect=AssertionError("active wait must be light")), \
                patch.object(gate, "GlobalBudgetGate", side_effect=AssertionError("must not allocate")):
            self.assertIsNone(once.predecessor_proof(self.formula))
        self.assertFalse((self.phase / "global_api_budget.sqlite").exists())
        with patch.object(once, "verify_formula", return_value=(core, self.engine)), \
                patch.object(once, "predecessor_proof", return_value=None), \
                patch.object(once.time, "sleep", side_effect=KeyboardInterrupt), \
                patch.object(gate, "GlobalBudgetGate", side_effect=AssertionError("must not allocate")):
            self.assertEqual(once.run(self.formula), 2)
        self.assertFalse((self.phase / "execution-plan.json").exists())
        self.assertFalse((self.phase / "global_api_budget.sqlite").exists())
        self.assertFalse(once.read(self.phase / "status.json")["budget_allocated"])
        self.collector.assert_not_called()

    def test_terminal_strict1539_2594_settlement_and_quiescence_are_required_before_binding(self):
        with patch.object(once, "dead", return_value=False): self.assertIsNone(once.predecessor_proof(self.formula))
        proof = once.predecessor_proof(self.formula)
        self.assertEqual(proof["old_unknown_nusd"], 15124200)
        self.assertEqual(proof["engine_new_actual_nusd"], self.engine_spent)
        self.collector.assert_called_with(self.engine, self.data, require_selected_complete=True, verify_payloads=True)
        with sqlite3.connect(self.engine_phase / "global_api_budget.sqlite") as db: db.execute("UPDATE metadata SET reserved_nusd=1")
        with self.assertRaisesRegex(once.OnceError, "no uncertainty"):
            once.predecessor_proof(self.formula)
        with sqlite3.connect(self.engine_phase / "global_api_budget.sqlite") as db: db.execute("UPDATE metadata SET reserved_nusd=0")
        self.prior["actual_judged"] = 1538; once.write(self.engine_phase / "results.json", self.prior)
        with self.assertRaisesRegex(once.OnceError, "Exactly1539"):
            once.predecessor_proof(self.formula)

    def test_cap_uses_actual_spend_and_retains_old_unknown_with_both_worstcase_reservations(self):
        proof = once.predecessor_proof(self.formula)
        execution = once.binding_plan(self.formula, proof)
        budget = execution["protocol"]["budget"]
        self.assertEqual(budget["cap_nusd"], 35124200)
        self.assertEqual(budget["remaining_original_cap_nusd_before_successor"], 15_000_000_000 - 381222450 - self.engine_spent)
        self.assertFalse((self.phase / "global_api_budget.sqlite").exists())
        for remaining in (35124199, 0, -1):
            short = {**proof, "engine_new_actual_nusd": 15_000_000_000 - 381222450 - remaining}
            with self.assertRaisesRegex(once.OnceError, "cannot cover"):
                once.binding_plan(self.formula, short)

    def test_real_pinned_public_o200k_vocabulary_proves_both_call_reservation_bound_without_allocation(self):
        import tiktoken.registry
        once.setup_environment(self.root)
        with official.no_network(): encoding = tiktoken.registry.get_encoding("o200k_base")
        base = SimpleNamespace(official=official, _official_root=VENDOR,
            meter=SimpleNamespace(_request_bounds=Mock(return_value=(self.old_body, {"reserved_nusd": 15124200}))))
        with patch("tiktoken.get_encoding", return_value=encoding), \
                patch.object(gate, "GlobalBudgetGate", side_effect=AssertionError("proof must not allocate")):
            proof = once.reservation_proof(base, self.root, self.data[once.INDEX], self.old_body)
        self.assertEqual(proof["public_BPE_sha256"], once.BPE_SHA)
        self.assertEqual(proof["vocabulary_entries"], 199998)
        self.assertEqual(proof["QA_reserved_nusd"], 15124200)
        self.assertEqual(proof["required_full_worstcase_reservation_nusd"],
            15124200 + proof["judge_reserved_nusd_upper"])
        self.assertLessEqual(proof["required_full_worstcase_reservation_nusd"], 200000000)
        self.assertGreater(proof["judge_reserved_nusd_upper"], 256 * 600)
        self.assertFalse((self.phase / "global_api_budget.sqlite").exists())

    def test_real_two_call_mock_sdk_native_audit_combines_all1540_and_preserves_one_original_unknown(self):
        self.assertEqual(once.run(self.formula), 0)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[0], self.old_body)
        self.assertNotIn("PRIVATE-GOLD", json.dumps(self.requests[0]))
        self.assertEqual([r["max_tokens"] for r in self.requests], [800, 256])
        self.assertEqual(self.requests[1]["response_format"], {"type": "json_object"})
        result = once.read(self.phase / "results.json")
        self.assertTrue(result["complete"]); self.assertTrue(result["full_complete"])
        self.assertEqual((result["actual_QA"], result["actual_judged"], result["API_successful_requests"]), (1540, 1540, 3080))
        self.assertEqual(result["all_attempts_API_attempt_records"], 3081)
        self.assertEqual(result["all_attempts_API_unknown_requests"], 1)
        self.assertFalse(result["billing_all_attempts_settled"])
        self.assertEqual(result["once_actual_nusd"], 31650)
        self.assertEqual(result["API_actual_nusd"], 366098250 + self.engine_spent + 31650)
        self.assertEqual(result["all_attempts_API_committed_nusd"], result["API_actual_nusd"] + 15124200)
        self.assertEqual(len(result["completed_question_ids"]), len(set(result["completed_question_ids"])))
        self.assertEqual(result["QA_pacer"]["admitted"], 1543)
        self.assertEqual(result["correct"], 1); self.assertAlmostEqual(result["accuracy"], 1 / 1540)
        self.assertEqual(sum(v["judged"] for v in result["by_category"].values()), 1540)
        for bucket in result["by_category"].values(): self.assertEqual(bucket["accuracy"], bucket["correct"] / bucket["target_denominator"])
        before = len(self.requests)
        with self.assertRaisesRegex(once.OnceError, "automatically replayed"):
            once.run(self.formula)
        self.assertEqual(len(self.requests), before)

    def test_unknown_failure_has_zero_retries_preserves_attempt_and_reports_allocation_truthfully(self):
        self.fail_qa = True
        self.assertEqual(once.run(self.formula), 2)
        self.assertEqual(len(self.requests), 1)
        state = once.read(self.phase / "status.json")
        self.assertTrue(state["budget_allocated"]); self.assertEqual(state["actual_new_API_requests"], 0)
        self.assertEqual(state["new_unknown_requests"], 1)
        diagnostic = (self.phase / "jobs" / once.JOB / "safe-exception.json").read_text()
        self.assertNotIn("SHOULD-NEVER-LEAK", diagnostic)
        self.assertNotIn("PRIVATE-GOLD", diagnostic)
        self.assertFalse((self.phase / "results.json").exists())
        with self.assertRaises(once.OnceError): once.run(self.formula)
        self.assertEqual(len(self.requests), 1)

    def test_wrong_old_request_body_refuses_before_any_http_and_deadline_arms_are_cleared(self):
        proof = once.predecessor_proof(self.formula); execution = once.binding_plan(self.formula, proof)
        once.write(self.phase / "execution-plan.json", execution)
        native = worker.retrieve
        def tamper(*args, **kwargs):
            result = native(*args, **kwargs); result["messages"][-1]["content"] += " ALTERED"
            return result
        with patch.object(worker, "retrieve", side_effect=tamper), patch.object(once.signal, "setitimer") as timer:
            with self.assertRaisesRegex(once.OnceError, "exact old unknown QA body"):
                once.execute_once(self.formula, execution)
        self.assertEqual(self.requests, [])
        self.assertEqual(timer.call_args.args, (once.signal.ITIMER_REAL, 0))
        self.assertFalse((self.phase / "once-admission.json").exists())

    def test_detached_launch_needs_reviewed_sha_pipe_and_no_prior_attempt_then_keeps_key_out_of_artifacts(self):
        path = self.phase / "formula-plan.json"
        args = SimpleNamespace(plan=path, reviewed_plan_sha256=None, key_stdin=False)
        with patch.object(once.subprocess, "Popen", side_effect=AssertionError("must not launch")):
            with self.assertRaises(once.OnceError): once.launch(args, self.formula)
            args.reviewed_plan_sha256 = once.sha(path)
            with self.assertRaises(once.OnceError): once.launch(args, self.formula)
        key = "sk-OFFLINE-PIPE-ONLY-NOT-REAL"; received = []
        process = SimpleNamespace(pid=987657, stdin=SimpleNamespace(write=received.append, flush=lambda: None, close=lambda: None))
        args.key_stdin = True
        with patch.object(once.sys, "stdin", io.StringIO(key + "\n")), patch.object(once.subprocess, "Popen", return_value=process) as spawn:
            receipt = once.launch(args, self.formula)
        self.assertEqual(received, [key + "\n"])
        self.assertNotIn(key, json.dumps(receipt)); self.assertNotIn("OPENAI_API_KEY", spawn.call_args.kwargs["env"])
        self.assertNotIn(key, str(spawn.call_args.args)); self.assertEqual((self.phase / "launcher.log").read_bytes(), b"")
        self.assertFalse((self.phase / "global_api_budget.sqlite").exists())
        with patch.object(once.sys, "stdin", io.StringIO(key + "\n")):
            with self.assertRaisesRegex(once.OnceError, "launched twice"):
                once.launch(args, self.formula)


if __name__ == "__main__":
    unittest.main()
