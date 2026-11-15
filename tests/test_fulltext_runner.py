"""Offline FullText runner tests: every SDK HTTP client uses MockTransport."""
from contextlib import redirect_stdout
import copy
import gzip
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from datetime import datetime

import httpx
from openai import OpenAI


SOURCE = Path(__file__).resolve().parents[1] / "reproduction"
sys.path.insert(0, str(SOURCE))
runner = importlib.import_module("run_fulltext_baseline")
metering = importlib.import_module("api_meter")
global_gate = importlib.import_module("api_global_budget")


class Encoding:
    def encode(self, text, **kwargs):
        return list(text)

    def decode(self, tokens, **kwargs):
        return "".join(tokens)


def row(index):
    return {"question_id": f"offline-{index:03d}", "question_type": "single-session-user",
            "question": f"What was item {index}?", "question_date": "2023/05/21 (Sun) 00:00",
            "answer": "PRIVATE-GOLD-CANARY", "answer_session_ids": ["PRIVATE-EVIDENCE-CANARY"],
            "haystack_session_ids": ["session-0"], "haystack_dates": ["2023/05/20 (Sat) 00:00"],
            "haystack_sessions": [[{"role": "user", "content": "My item was blue.", "has_answer": True},
                                    {"role": "assistant", "content": "I remember."}]]}


class FullTextRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.official = runner.official.load_official()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.project = self.root / "project"
        self.project.mkdir()
        self.phase = self.project / "artifacts/fulltext-offline"
        self.proof = self.root / "preflight.json"
        self.main_gate = self.root / "MAIN-MUST-NOT-BE-OPENED.sqlite"
        self.data = [row(index) for index in range(500)]
        self.protocol = {"source_sha256": {}, "test": "offline-fixed500"}
        self.config_hash = runner.canonical(self.protocol)
        self.args = SimpleNamespace(root=self.project, phase_root=self.phase, preflight_file=self.proof,
                                    key_stdin=True, mode="pilot")
        self.requests = []
        self.key = "sk-OFFLINE-DUMMY-KEY-NOT-A-CREDENTIAL"
        self.env = patch.dict(os.environ, {"HW3_GLOBAL_API_LEDGER": str(self.main_gate),
                                         "HW3_GLOBAL_API_CAP_USD": "49"})
        self.env.start(); self.addCleanup(self.env.stop)
        self.encoder = patch("tiktoken.get_encoding", return_value=Encoding())
        self.encoder.start(); self.addCleanup(self.encoder.stop)
        # Preserve the official score expression, but reuse the already verified AST.
        self.score = patch.object(runner.official, "official_score", side_effect=lambda text, **kw: self.official.score_parser(text))
        self.score.start(); self.addCleanup(self.score.stop)
        rows = []
        for i, item in enumerate(self.data):
            messages, _ = runner.messages_and_count(item, Encoding(), self.official)
            rows.append({"dataset_index": i, "question_id": item["question_id"],
                         "request_messages_sha256": runner.canonical(messages)})
        runner.write(self.proof, {"status": "zero_API_preflight", "config_hash": self.config_hash, "rows": rows})
        original = httpx.Client.__init__
        test = self
        def initialize(client, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(test.handle)
            return original(client, *args, **kwargs)
        self.transport = patch.object(httpx.Client, "__init__", initialize)
        self.transport.start(); self.addCleanup(self.transport.stop)

    def handle(self, request):
        value = json.loads(request.content)
        self.requests.append(value)
        text = "yes" if value["max_tokens"] == 10 else "blue"
        return httpx.Response(200, json={"id": f"chatcmpl-offline-{len(self.requests)}", "object": "chat.completion", "created": 1,
            "model": runner.MODEL, "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                      "prompt_tokens_details": {"cached_tokens": 0}}},
            headers={"x-request-id": f"req-offline-{len(self.requests)}", "x-ratelimit-remaining-tokens": "999999"})

    def execute(self, *, mode=None, config_hash=None):
        if mode:
            self.args.mode = mode
        with patch.object(sys, "stdin", io.StringIO(self.key + "\n")), patch.object(runner.time, "sleep") as sleep, redirect_stdout(io.StringIO()):
            runner.execute(self.args, self.data, self.protocol, config_hash or self.config_hash, self.official)
            return sleep

    def test_meter_prepare_and_settle_forward_exactly_once_and_close_both_ledgers(self):
        self.phase.mkdir(parents=True)
        os.environ["HW3_GLOBAL_API_LEDGER"] = str(self.phase / "global.sqlite")
        os.environ["HW3_GLOBAL_API_CAP_USD"] = "15"
        calls = {"prepare": 0, "settle": 0}
        old_prepare, old_settle = metering.APIMeter.prepare, metering.APIMeter.settle
        def prepare(instance, *args, **kwargs):
            calls["prepare"] += 1
            return old_prepare(instance, *args, **kwargs)
        def settle(instance, *args, **kwargs):
            calls["settle"] += 1
            return old_settle(instance, *args, **kwargs)
        audit = runner.Audit(self.phase, metering)
        audit.current = (self.data[0]["question_id"], "qa")
        messages, _ = runner.messages_and_count(self.data[0], Encoding(), self.official)
        with patch.object(metering.APIMeter, "prepare", prepare), patch.object(metering.APIMeter, "settle", settle):
            with OpenAI(api_key=self.key, max_retries=0) as client, audit.installed(), metering.metered_openai(self.phase / "api_usage.json", 15) as meter:
                with metering.stage("qa"):
                    client.chat.completions.create(model=runner.MODEL, messages=messages, max_tokens=800, stream=False)
                meter.assert_healthy()
        self.assertEqual(calls, {"prepare": 1, "settle": 1})
        self.assertEqual(len(self.requests), 1)
        summary = global_gate.read_summary(self.phase / "global.sqlite")
        self.assertEqual(summary["successful_requests"], 1)
        self.assertEqual(summary["in_flight_requests"], 0)
        self.assertEqual(summary["unknown_requests"], 0)
        identifier = runner.read(self.phase / "api_usage.json")["entries"][0]["id"]
        with gzip.open(self.phase / "requests" / (identifier + ".json.gz"), "rt") as stream:
            raw = stream.read(); record = json.loads(raw)
        self.assertEqual(record["request_sha256"], runner.canonical(record["body"]))
        self.assertNotIn(self.key, raw)
        self.assertNotIn("PRIVATE-GOLD-CANARY", raw)
        self.assertNotIn("PRIVATE-EVIDENCE-CANARY", raw)
        self.assertNotIn("has_answer", raw)

    def test_pilot_has_six_calls_safe_pacing_and_separate_fifteen_dollar_gate(self):
        sleep = self.execute()
        self.assertEqual(len(self.requests), 6)
        self.assertEqual([x["max_tokens"] for x in self.requests], [800, 10] * 3)
        self.assertTrue(all(x["stream"] is False and x["n"] == 1 for x in self.requests))
        self.assertFalse(self.main_gate.exists())
        summary = global_gate.read_summary(self.phase / "global_api_budget.sqlite")
        self.assertEqual(summary["budget_usd"], 15)
        self.assertEqual(summary["successful_requests"], 6)
        self.assertEqual(summary["unknown_requests"], 0)
        self.assertEqual(runner.read(self.phase / "status.json")["status"], "pilot_complete")
        self.assertEqual(runner.read(self.phase / "results.json")["actual_judged"], 3)
        self.assertGreaterEqual(len(sleep.call_args_list), 2)
        self.assertTrue(any(19 <= call.args[0] <= 20 for call in sleep.call_args_list))

    def test_protocol_mismatch_and_in_progress_stage_refuse_without_new_request(self):
        self.execute()
        with self.assertRaises(RuntimeError):
            self.execute(mode="run", config_hash="different")
        self.assertEqual(len(self.requests), 6)
        item = self.data[3]
        runner.write(runner.question(self.phase, item["question_id"]) / "qa.json", {
            "question_id": item["question_id"], "dataset_index": 3,
            "config_hash": self.config_hash, "stage": "qa", "status": "in_progress"})
        with self.assertRaises(RuntimeError):
            self.execute(mode="run")
        self.assertEqual(len(self.requests), 6)

    def test_pilot_resume_to_exact_five_hundred_ids_one_thousand_paid_calls(self):
        self.execute()
        self.execute(mode="run")
        result = runner.read(self.phase / "results.json")
        self.assertTrue(result["complete"])
        self.assertEqual((result["actual_QA"], result["actual_judged"], result["accounted"]), (500, 500, 500))
        self.assertEqual(len(self.requests), 1000)
        self.assertEqual(len(result["selected_request_ids"]), 1000)
        local = runner.read(self.phase / "api_usage.json")["entries"]
        summary = global_gate.read_summary(self.phase / "global_api_budget.sqlite")
        self.assertEqual(summary["successful_requests"], 1000)
        self.assertEqual(summary["in_flight_requests"], 0)
        self.assertEqual(summary["unknown_requests"], 0)
        self.assertAlmostEqual(sum(x["actual_nusd"] for x in local) / 10**9, summary["spent_usd"])
        self.assertFalse(self.main_gate.exists())
        self.assertEqual(runner.read(self.phase / "status.json")["status"], "complete")
        with self.assertRaises(RuntimeError):
            self.execute(mode="run")
        self.assertEqual(len(self.requests), 1000)

    def test_completed_result_must_keep_raw_request_evidence(self):
        self.execute()
        rid = runner.read(runner.question(self.phase, self.data[0]["question_id"]) / "qa.json")["local_request_id"]
        (self.phase / "requests" / (rid + ".json.gz")).unlink()
        with self.assertRaises((RuntimeError, OSError)):
            runner.aggregate(self.phase, self.data, self.config_hash)

    def test_completed_stage_text_must_match_original_sdk_response(self):
        self.execute()
        path = runner.question(self.phase, self.data[0]["question_id"]) / "qa.json"
        record = runner.read(path); record["text"] = "ALTERED-ANSWER"
        runner.write(path, record)
        with self.assertRaises(RuntimeError):
            runner.aggregate(self.phase, self.data, self.config_hash)

    def test_audit_io_failure_keeps_identified_unknown_without_sending(self):
        with patch.object(runner.gzip, "GzipFile", side_effect=OSError("offline audit failure")):
            with self.assertRaises(metering.MeteringError):
                self.execute()
        self.assertEqual(self.requests, [])
        summary = global_gate.read_summary(self.phase / "global_api_budget.sqlite")
        self.assertEqual((summary["successful_requests"], summary["in_flight_requests"], summary["unknown_requests"]), (0, 0, 1))
        self.assertGreater(summary["unknown_reserved_usd"], 0)
        entries = runner.read(self.phase / "api_usage.json")["entries"]
        self.assertEqual(entries[0]["status"], "unknown")
        self.assertEqual(runner.read(self.phase / "status.json")["status"], "infra_failure")
        self.assertFalse(self.main_gate.exists())

    def test_transport_timeout_has_one_attempt_unknown_and_no_blind_resume(self):
        attempts = []
        def failing(request):
            attempts.append(request)
            raise httpx.ReadTimeout("PRIVATE-TRANSPORT-ERROR " + self.key, request=request)
        self.handle = failing
        with self.assertRaises(metering.MeteringError) as caught:
            self.execute()
        self.assertEqual(len(attempts), 1)
        self.assertNotIn(self.key, str(caught.exception))
        summary = global_gate.read_summary(self.phase / "global_api_budget.sqlite")
        self.assertEqual(summary["unknown_requests"], 1)
        self.assertIsNotNone(summary["hard_stop_reason"])
        with self.assertRaises(RuntimeError):
            self.execute(mode="run")
        self.assertEqual(len(attempts), 1)
        self.assertFalse(self.main_gate.exists())

    def test_http_hook_keeps_only_allowed_rate_headers(self):
        original = self.handle
        def annotated(request):
            response = original(request)
            response.headers["authorization"] = "Bearer " + self.key
            response.headers["set-cookie"] = "PRIVATE-COOKIE-CANARY"
            response.headers["x-private-key"] = self.key
            return response
        self.handle = annotated
        self.execute()
        records = list((self.phase / "headers").glob("*.json"))
        self.assertEqual(len(records), 6)
        for path in records:
            raw = path.read_text()
            self.assertNotIn(self.key, raw)
            self.assertNotIn("PRIVATE-COOKIE-CANARY", raw)
            record = json.loads(raw)
            self.assertEqual(set(record["headers"]), {"x-request-id", "x-ratelimit-remaining-tokens"})

    def test_deadline_is_rechecked_after_pacing_sleep_before_next_send(self):
        cutoff = datetime.fromisoformat(runner.DEADLINE).timestamp()
        clock = [cutoff - 340]
        def sleep(seconds):
            clock[0] += float(seconds) + 20  # Scheduling delay crosses the safe start boundary.
        with patch.object(sys, "stdin", io.StringIO(self.key + "\n")), \
                patch.object(runner.time, "time", side_effect=lambda: clock[0]), \
                patch.object(runner.time, "sleep", side_effect=sleep), redirect_stdout(io.StringIO()):
            with self.assertRaises(TimeoutError):
                runner.execute(self.args, self.data, self.protocol, self.config_hash, self.official)
        self.assertEqual(len(self.requests), 2)  # One completed QA/judge, no late second QA.
        self.assertFalse((runner.question(self.phase, self.data[1]["question_id"]) / "qa.json").exists())
        summary = global_gate.read_summary(self.phase / "global_api_budget.sqlite")
        self.assertEqual(summary["successful_requests"], 2)
        self.assertEqual(summary["unknown_requests"], 0)


if __name__ == "__main__":
    unittest.main()
