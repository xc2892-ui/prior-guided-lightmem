"""Offline tests: HTTPX MockTransport never contacts OpenAI or another host."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import asyncio
import io
import json
import multiprocessing
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI, OpenAI

from reproduction.api_meter import (
    BudgetExceeded, MeteringError, UnresolvedCharge, _Ledger, metered_openai, stage,
)


class _Encoding:
    def encode(self, text, **kwargs):
        return list(text.encode())


def _response(prompt=100, cached=20, output=10, usage=True):
    value = {
        "id": "chatcmpl-offline", "object": "chat.completion", "created": 1,
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "test"}, "finish_reason": "stop"}],
    }
    if usage:
        value["usage"] = {"prompt_tokens": prompt, "completion_tokens": output,
                          "total_tokens": prompt + output,
                          "prompt_tokens_details": {"cached_tokens": cached}}
    return httpx.Response(200, json=value, headers={"x-request-id": "req-offline"})


def _reserve_process(path, ready, start, results, finish):
    ledger = _Ledger(Path(path), .001)
    ready.put(True)
    start.wait(10)
    try:
        ledger.reserve({"stage": "process", "model": "gpt-4o-mini", "reserved_nusd": 600000})
        results.put("reserved")
    except MeteringError as exc:
        results.put(type(exc).__name__)
    finally:
        finish.wait(10)


class APIMeterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "usage.json"
        # Counting uses synthetic encoding too; no tokenizer download is possible.
        self.encoding_patch = patch("tiktoken.get_encoding", return_value=_Encoding())
        self.encoding_patch.start()
        self.addCleanup(self.encoding_patch.stop)
        self.calls = []

    def client(self, handler=None, **options):
        def default(request):
            self.calls.append(request)
            return _response()
        client = OpenAI(api_key="sk-offline-dummy-key", max_retries=5,
                        http_client=httpx.Client(transport=httpx.MockTransport(handler or default)), **options)
        self.addCleanup(client.close)
        return client

    def create(self, client, **options):
        return client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "PRIVATE-PROMPT-CANARY"}],
            max_tokens=16, **options)

    def test_actual_usage_cached_discount_stage_and_cumulative_resume(self):
        client = self.client()  # Client exists before patch, as in vendor code.
        for _ in range(2):
            with metered_openai(self.path, .01) as meter:
                with stage("memory_construction"):
                    self.create(client)
                meter.assert_healthy()
        summary = meter.summary()
        self.assertAlmostEqual(summary["spent_usd"], 2 * .0000195)
        self.assertEqual(summary["successful_requests"], 2)
        self.assertEqual(summary["in_flight_requests"], 0)
        self.assertEqual(summary["by_stage"]["memory_construction"]["input_tokens"], 200)
        raw = self.path.read_text()
        self.assertNotIn("PRIVATE-PROMPT-CANARY", raw)
        self.assertNotIn("sk-offline-dummy-key", raw)
        data = json.loads(raw)
        self.assertEqual(data["entries"][0]["request_id"], "req-offline")
        self.assertEqual(data["entries"][0]["sdk_retries"], 0)
        self.assertGreater(data["entries"][0]["reserved_nusd"], data["entries"][0]["actual_nusd"])
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        # Normal context teardown restores the unpatched class method.
        self.create(client)
        self.assertEqual(len(json.loads(self.path.read_text())["entries"]), 2)

    def test_concurrent_threads_cannot_spend_inflight_reservation_twice(self):
        entered, release = threading.Event(), threading.Event()
        def handler(request):
            self.calls.append(request)
            entered.set()
            self.assertTrue(release.wait(5))
            return _response()
        client = self.client(handler)
        with self.assertRaises(MeteringError):
            with metered_openai(self.path, .0004) as meter:
                with stage("offline_update"):
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        pending = pool.submit(self.create, client)
                        try:
                            self.assertTrue(entered.wait(5))
                            with self.assertRaises(BudgetExceeded):
                                self.create(client)
                        finally:
                            release.set()
                        pending.result(timeout=5)
                self.assertIsNotNone(meter.hard_stop_reason)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(meter.summary()["successful_requests"], 1)
        entry = json.loads(self.path.read_text())["entries"][0]
        self.assertEqual(entry["stage"], "offline_update")

    def test_sdk_retries_disabled_timeout_unknown_sticky_and_no_secret_logging(self):
        def handler(request):
            self.calls.append(request)
            raise httpx.ReadTimeout("PRIVATE-ERROR-CANARY sk-offline-dummy-key", request=request)
        client = self.client(handler)
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            with self.assertRaises(MeteringError):
                with metered_openai(self.path, .01) as meter:
                    with self.assertRaises(MeteringError) as caught:
                        self.create(client)
                    self.assertNotIn("CANARY", str(caught.exception))
                    with self.assertRaises(MeteringError):
                        self.create(client)
        self.assertEqual(len(self.calls), 1)  # Original client's retries=5 did not apply.
        self.assertEqual(meter.summary()["unknown_requests"], 1)
        self.assertGreater(meter.summary()["unknown_reserved_usd"], 0)
        self.assertNotIn("CANARY", output.getvalue() + self.path.read_text())
        self.assertNotIn("sk-offline-dummy-key", output.getvalue() + self.path.read_text())
        with self.assertRaises(UnresolvedCharge):
            with metered_openai(self.path, .02):
                self.create(client)
        self.assertEqual(len(self.calls), 1)

    def test_missing_usage_is_not_treated_as_free(self):
        client = self.client(lambda request: _response(usage=False))
        with self.assertRaises(MeteringError):
            with metered_openai(self.path, .01) as meter:
                self.create(client)
        self.assertEqual(meter.summary()["unknown_requests"], 1)
        self.assertEqual(meter.summary()["spent_usd"], 0)
        self.assertGreater(meter.summary()["committed_usd"], 0)

    def test_actual_cost_above_bound_is_committed_before_hard_stop(self):
        client = self.client(lambda request: _response(prompt=50000, cached=0, output=16))
        with self.assertRaises(MeteringError):
            with metered_openai(self.path, .01) as meter:
                self.create(client)
        entry = json.loads(self.path.read_text())["entries"][0]
        self.assertTrue(entry["reservation_exceeded"])
        self.assertEqual(entry["status"], "success")
        self.assertAlmostEqual(meter.summary()["spent_usd"], .0075096)

    def test_unsupported_requests_rejected_before_send(self):
        cases = [
            {"model": "gpt-4o"}, {"stream": True}, {"extra_body": {"model": "gpt-4o"}},
            {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "dummy"}}]}]},
            {"max_tokens": None}, {"service_tier": "priority"},
        ]
        client = self.client()
        for index, overrides in enumerate(cases):
            args = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "x"}], "max_tokens": 16}
            args.update(overrides)
            with self.subTest(case=index), self.assertRaises(MeteringError):
                with metered_openai(self.path.with_name(f"case-{index}.json"), .01):
                    client.chat.completions.create(**args)
        self.assertEqual(self.calls, [])

    def test_nonofficial_endpoint_rejected_before_send(self):
        client = self.client(base_url="https://offline.invalid/v1")
        with self.assertRaises(MeteringError):
            with metered_openai(self.path, .01):
                self.create(client)
        self.assertEqual(self.calls, [])

    def test_corrupt_ledger_fails_closed_instead_of_resetting_spend(self):
        self.path.write_text('{"version":1,"budget_nusd":1000,"entries":[{"status":"mistyped"}]}')
        client = self.client()
        with self.assertRaises(MeteringError):
            with metered_openai(self.path, .01):
                self.create(client)
        self.assertEqual(self.calls, [])
        self.assertIn("mistyped", self.path.read_text())

    def test_dead_process_inflight_recovers_as_unknown_not_free(self):
        ledger = _Ledger(self.path, .01)
        ledger.reserve({"stage": "memory", "model": "gpt-4o-mini", "reserved_nusd": 100000})
        with ledger.transaction() as data:
            data["entries"][0]["owner_pid"] = 2_000_000_000
            data["entries"][0]["owner_host"] = socket.gethostname()
        with self.assertRaises(UnresolvedCharge):
            with metered_openai(self.path, .01) as meter:
                pass
        self.assertAlmostEqual(meter.summary()["unknown_reserved_usd"], .0001)

    def test_multiple_processes_share_atomic_budget(self):
        ctx = multiprocessing.get_context("spawn")
        ready, results = ctx.Queue(), ctx.Queue()
        start, finish = ctx.Event(), ctx.Event()
        processes = [ctx.Process(target=_reserve_process, args=(str(self.path), ready, start, results, finish)) for _ in range(2)]
        try:
            for process in processes:
                process.start()
            for _ in processes:
                self.assertTrue(ready.get(timeout=10))
            start.set()
            outcomes = sorted(results.get(timeout=10) for _ in processes)
            self.assertEqual(outcomes, ["BudgetExceeded", "reserved"])
        finally:
            finish.set()
            for process in processes:
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
        self.assertTrue(all(process.exitcode == 0 for process in processes))
        self.assertEqual(len(json.loads(self.path.read_text())["entries"]), 1)

    def test_async_client_usage_and_stage(self):
        async def exercise():
            async def handler(request):
                self.calls.append(request)
                return _response()
            async with AsyncOpenAI(api_key="sk-offline-dummy-key", max_retries=5,
                                   http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))) as client:
                with metered_openai(self.path, .01) as meter:
                    with stage("judge"):
                        await client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}], max_tokens=16)
                    meter.assert_healthy()
                return meter.summary()
        summary = asyncio.run(exercise())
        self.assertEqual(summary["successful_requests"], 1)
        self.assertAlmostEqual(summary["spent_usd"], .0000195)
        self.assertEqual(summary["by_stage"]["judge"]["successful_requests"], 1)


if __name__ == "__main__":
    unittest.main()
