"""Portable entry-point safety tests. No models, datasets, or live HTTP."""
from contextlib import nullcontext, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("public_baseline", ROOT / "scripts/run_baseline.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class Encoding:
    def encode(self, value, **kwargs):
        return list(value)

    def decode(self, tokens, **kwargs):
        return "".join(tokens)


class Tests(unittest.TestCase):
    def args(self, directory, **changes):
        result = dict(execute=True, max_usd=1, deadline_utc="2099-01-01T00:00:00Z",
            output=Path(directory) / "fresh", benchmark="locomo", method="fulltext")
        result.update(changes)
        return SimpleNamespace(**result)

    def test_history_limit_keeps_all_eligible_categories_and_stable_ids(self):
        rows = [{"sample_id": "conv-a", "qa": [{"category": x} for x in [1, 5, 2, 3, 4]]},
                {"sample_id": "conv-b", "qa": [{"category": 4}]}]
        histories, selection = runner.selected(rows, "locomo", 1)
        self.assertEqual(len(histories), 1)
        self.assertEqual(selection[0]["question_ids"], ["conv-a:0", "conv-a:2", "conv-a:3", "conv-a:4"])
        with self.assertRaises(ValueError):
            runner.selected(rows, "locomo", 0)

    def test_lme_no_compressor_exclusions_and_duplicate_rejection(self):
        rows = [{"question_id": str(i)} for i in range(500)]
        _, selection = runner.selected(rows, "lme")
        self.assertEqual(len(selection), 500)
        with self.assertRaises(ValueError):
            runner.selected([{"question_id": "same"}, {"question_id": "same"}], "lme")

    def test_spending_deadline_and_fresh_output_required_before_side_effects(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test"}, clear=True):
            args = self.args(directory)
            runner.admission(args, now=0)
            for changes in ({"execute": False}, {"max_usd": 0}, {"max_usd": float("inf")},
                            {"deadline_utc": "1970-01-01T00:00:00Z"}, {"deadline_utc": None}):
                with self.assertRaises(ValueError):
                    runner.admission(self.args(directory, **changes), now=0)
            args.output.mkdir()
            with self.assertRaises(ValueError):
                runner.admission(args)

    def test_provider_override_and_missing_key_refused(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                runner.admission(self.args(directory), now=0)
            os.environ.update(OPENAI_API_KEY="offline", OPENAI_BASE_URL="https://invalid.example")
            with self.assertRaises(ValueError):
                runner.admission(self.args(directory), now=0)

    def test_planning_does_not_create_output_or_import_sdk(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "never-created"
            with patch.object(runner, "plan", return_value=({"target_QA": 1}, [], [])), \
                 patch.object(runner, "execute", side_effect=AssertionError("must not execute")), redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(runner.main(["--method", "fulltext", "--benchmark", "lme", "--data", str(output / "data"), "--output", str(output)]), 0)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "plan_only_no_API_no_models")
            self.assertFalse(output.exists())

    def test_actual_request_uses_original_caps_json_judge_zero_retries(self):
        calls = []
        audit = SimpleNamespace(current=None, last_response_id=None)
        def create(**kwargs):
            calls.append(kwargs)
            audit.last_response_id = "settled-real-mock"
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"label":"CORRECT"}'))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        meter = SimpleNamespace(assert_healthy=lambda: None)
        metering = SimpleNamespace(stage=lambda name: nullcontext())
        args = SimpleNamespace(benchmark="locomo", deadline_utc="2099-01-01T00:00:00Z")
        result = runner.request(args, "conv:1", "judge", [{"role":"user","content":"judge"}], client,
            meter, metering, audit, Encoding(), runner.Pacer(0))
        self.assertEqual(calls[0]["max_tokens"], 256)
        self.assertEqual(calls[0]["response_format"], {"type": "json_object"})
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["local_request_id"], "settled-real-mock")
        self.assertIsNone(audit.current)

    def test_no_retry_or_fabricated_result_on_transport_failure(self):
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            raise ConnectionError("offline fixture")
        audit = SimpleNamespace(current=None, last_response_id=None)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        args = SimpleNamespace(benchmark="lme", deadline_utc="2099-01-01T00:00:00Z")
        with self.assertRaises(ConnectionError):
            runner.request(args, "q", "qa", [{"role":"user","content":"question"}], client,
                SimpleNamespace(assert_healthy=lambda:None), SimpleNamespace(stage=lambda name:nullcontext()),
                audit, Encoding(), runner.Pacer(0))
        self.assertEqual(len(calls), 1)
        self.assertIsNone(audit.current)

    def test_oversized_prompt_never_reaches_transport(self):
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw:self.fail("HTTP reached"))))
        args = SimpleNamespace(benchmark="lme", deadline_utc="2099-01-01T00:00:00Z")
        with self.assertRaises(RuntimeError):
            runner.request(args, "q", "qa", [{"role":"user","content":"x" * 128000}], client,
                SimpleNamespace(assert_healthy=lambda:None), SimpleNamespace(stage=lambda name:nullcontext()),
                SimpleNamespace(), Encoding(), runner.Pacer(0))

    def test_cumulative_environment_restored_without_reusing_old_ledger(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"HW3_GLOBAL_API_LEDGER":"old-ledger", "USE_GPT4O_CAPTION":"1"}, clear=True):
            args = self.args(directory)
            with runner.environment(args):
                self.assertEqual(os.environ["HW3_GLOBAL_API_LEDGER"], str(args.output / "global_api_budget.sqlite"))
                self.assertEqual(os.environ["USE_GPT4O_CAPTION"], "0")
            self.assertEqual(os.environ["HW3_GLOBAL_API_LEDGER"], "old-ledger")
            self.assertNotIn("HW3_GLOBAL_API_CAP_USD", os.environ)
            self.assertEqual(os.environ["USE_GPT4O_CAPTION"], "1")

    def test_plan_records_verified_embedding_assets_and_rejects_wrong_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            args, row, _ = self.sdk_fixture(directory)
            args.method, args.limit, args.embedder = "naiverag", 1, Path(directory) / "fake-embedding"
            args.data = Path(directory) / "synthetic-dataset.json"
            rows = [{**row, "question_id": f"offline-{i}"} for i in range(500)]
            args.data.write_text(json.dumps(rows))
            original_sha = runner.sha
            expected = {"repo_id":"sentence-transformers/all-MiniLM-L6-v2", "revision":"frozen",
                "file_sha256":{"model.safetensors":"verified-fixture"}}
            def checked(path, role):
                self.assertEqual(path, args.embedder)
                self.assertEqual(role, "embedder")
                return expected
            with patch.object(runner, "sha", side_effect=lambda path: runner.LME_SHA if Path(path) == args.data else original_sha(path)), \
                    patch.dict(sys.modules, {"public_assets":SimpleNamespace(validate_model=checked)}):
                p, _, _ = runner.plan(args)
                self.assertEqual(p["embedding_assets"], expected)
            with patch.object(runner, "sha", side_effect=lambda path: runner.LME_SHA if Path(path) == args.data else original_sha(path)), \
                    patch.dict(sys.modules, {"public_assets":SimpleNamespace(validate_model=lambda *args: (_ for _ in ()).throw(ValueError("wrong-model")))}):
                with self.assertRaisesRegex(ValueError, "wrong-model"):
                    runner.plan(args)

    def sdk_fixture(self, directory):
        args = self.args(directory, benchmark="lme", vendor=ROOT / "vendor/LightMem",
            longmemeval_source=ROOT / "artifacts/fulltext-sources/LongMemEval-9e0b455f4ef0e2ab8f2e582289761153549043fc",
            snap_source=ROOT / "vendor/locomo", embedder=None)
        row = {"question_id":"offline-q", "question_type":"single-session-user", "question":"What did I buy?",
            "answer":"apples", "question_date":"2023/05/21 (Sun) 00:00",
            "haystack_session_ids":["s1"], "haystack_dates":["2023/05/20 (Sat) 00:00"],
            "haystack_sessions":[[{"role":"user","content":"I bought apples."},
                {"role":"assistant","content":"Understood."}]]}
        plan = {"config_hash":"offline-config", "target_QA":1, "dataset_full_QA":500,
            "selection":[{"question_ids":["offline-q"]}]}
        return args, row, plan

    def test_complete_actual_sdk_mock_chain_preserves_qa_judge_and_fees(self):
        import httpx
        from openai import OpenAI as RealOpenAI
        calls = []
        def handler(request):
            body = json.loads(request.content)
            calls.append(body)
            text = "apples" if len(calls) == 1 else "yes"
            return httpx.Response(200, json={"id":"mock-"+str(len(calls)), "object":"chat.completion",
                "created":1, "model":runner.MODEL,
                "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":text}}],
                "usage":{"prompt_tokens":100,"completion_tokens":1,"total_tokens":101,
                    "prompt_tokens_details":{"cached_tokens":0}}})
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OPENAI_API_KEY":"sk-offline-no-network"}, clear=True):
            args, row, plan = self.sdk_fixture(directory)
            def factory(**kwargs):
                return RealOpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
            with patch("openai.OpenAI", factory), patch("tiktoken.get_encoding", return_value=Encoding()), \
                    patch.object(runner.Pacer, "wait", return_value=0), redirect_stdout(io.StringIO()):
                runner.execute(args, plan, [row], [row])
            result = json.loads((args.output / "results.json").read_text())
            self.assertEqual(len(calls), 2)
            self.assertEqual(result["actual_QA"], 1)
            self.assertEqual(result["actual_judged"], 1)
            self.assertEqual(result["correct"], 1)
            self.assertFalse(result["full_benchmark_complete"])
            self.assertEqual(result["API"]["successful_requests"], 2)
            self.assertEqual(len(list((args.output / "requests").glob("*.json.gz"))), 2)
            self.assertEqual(len(list((args.output / "responses").glob("*.json"))), 2)
            self.assertEqual([call["max_tokens"] for call in calls], [800, 10])
            self.assertNotIn("apples", calls[0]["messages"][0]["content"].split("Question:")[-1])

    def test_sdk_connection_error_keeps_unknown_one_attempt_and_no_final_score(self):
        import httpx
        from openai import OpenAI as RealOpenAI
        calls = []
        def handler(request):
            calls.append(request)
            raise httpx.ConnectError("offline fixture", request=request)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OPENAI_API_KEY":"sk-offline-no-network"}, clear=True):
            args, row, plan = self.sdk_fixture(directory)
            def factory(**kwargs):
                return RealOpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
            with patch("openai.OpenAI", factory), patch("tiktoken.get_encoding", return_value=Encoding()), \
                    patch.object(runner.Pacer, "wait", return_value=0), redirect_stdout(io.StringIO()):
                with self.assertRaises(Exception):
                    runner.execute(args, plan, [row], [row])
            self.assertEqual(len(calls), 1)
            status = json.loads((args.output / "status.json").read_text())
            self.assertEqual(status["status"], "infra_failure")
            self.assertIsNone(status["primary_accuracy"])
            self.assertFalse((args.output / "results.json").exists())
            ledger = json.loads((args.output / "api_usage.json").read_text())
            self.assertEqual(len(ledger["entries"]), 1)
            self.assertEqual(ledger["entries"][0]["status"], "unknown")
            self.assertGreater(ledger["entries"][0]["reserved_nusd"], 0)


if __name__ == "__main__":
    unittest.main()
