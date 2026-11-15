"""Offline shared-budget tests: SQLite plus HTTPX MockTransport, never network."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

from reproduction.api_global_budget import GlobalBudgetGate, GlobalBudgetError, GlobalBudgetExceeded, read_summary, main
from reproduction.api_meter import MeteringError, BudgetExceeded, metered_openai, stage


def _reserve_worker(path, ready, start, result, finish):
    gate = GlobalBudgetGate(path, .001)
    ready.put(True)
    start.wait(10)
    try:
        gate.reserve(run_tag="worker", stage="construct", reserved_nusd=600000)
        result.put("reserved")
    except GlobalBudgetExceeded:
        result.put("denied")
    finally:
        finish.wait(10)


class _Encoding:
    def encode(self, text, **kwargs):
        return list(text.encode())


def _response(*, usage=True, prompt=100, cached=20, output=10):
    result = {"id": "offline", "object": "chat.completion", "created": 1,
              "model": "gpt-4o-mini-2024-07-18", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
    if usage:
        result["usage"] = {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output,
                           "prompt_tokens_details": {"cached_tokens": cached}}
    return httpx.Response(200, json=result)


class GlobalBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "global.sqlite"
        self.env = patch.dict(os.environ, {"HW3_GLOBAL_API_LEDGER": str(self.path), "HW3_GLOBAL_API_CAP_USD": ".01"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.encoding = patch("tiktoken.get_encoding", return_value=_Encoding())
        self.encoding.start()
        self.addCleanup(self.encoding.stop)
        self.calls = []

    def gate(self, cap=.01):
        return GlobalBudgetGate(self.path, cap)

    def reserve(self, gate, amount=100000):
        return gate.reserve(run_tag="run-A", stage="construct", model="gpt-4o-mini", reserved_nusd=amount)

    def client(self, handler=None):
        def default(request):
            self.calls.append(request)
            return _response()
        client = OpenAI(api_key="sk-DUMMY-KEY-CANARY", http_client=httpx.Client(transport=httpx.MockTransport(handler or default)))
        self.addCleanup(client.close)
        return client

    def create(self, client):
        return client.chat.completions.create(model="gpt-4o-mini", max_tokens=16,
            messages=[{"role": "user", "content": "PRIVATE-PROMPT-CANARY"}])

    def test_cumulative_cost_survives_new_context_cap_cannot_increase(self):
        gate = self.gate()
        identifier = self.reserve(gate)
        gate.settle(identifier, 19500, {"prompt_tokens": 100, "completion_tokens": 10, "cached_prompt_tokens": 20})
        gate.settle(identifier, 19500)  # Idempotent actual settlement.
        resumed = self.gate(50)
        self.assertAlmostEqual(resumed.summary()["spent_usd"], .0000195)
        self.assertEqual(resumed.summary()["budget_usd"], .01)
        lowered = self.gate(.005)
        self.assertEqual(lowered.summary()["budget_usd"], .005)
        self.assertAlmostEqual(lowered.summary()["spent_usd"], .0000195)

    def test_cancel_pre_send_releases_only_reserved_cost_and_is_idempotent(self):
        gate = self.gate()
        identifier = self.reserve(gate)
        gate.cancel(identifier)
        gate.cancel(identifier)
        self.assertEqual(gate.summary()["committed_usd"], 0)
        self.assertEqual(gate.summary()["cancelled_requests"], 1)
        gate.assert_healthy()
        next_id = self.reserve(gate)
        gate.unknown(next_id)
        with self.assertRaises(GlobalBudgetError):
            gate.cancel(next_id)
        self.assertGreater(gate.summary()["unknown_reserved_usd"], 0)

    def test_unknown_and_worker_failure_stop_other_existing_contexts(self):
        first, second = self.gate(), self.gate()
        identifier = self.reserve(first)
        second.assert_healthy()  # Another live worker's reservation is allowed.
        first.unknown(identifier, "APITimeoutError")
        with self.assertRaises(GlobalBudgetError):
            second.assert_healthy()
        with self.assertRaises(GlobalBudgetError):
            self.reserve(second)
        self.assertEqual(second.summary()["unknown_requests"], 1)

    def test_dead_owner_is_reported_readonly_then_persisted_unknown(self):
        gate = self.gate()
        self.reserve(gate)
        with sqlite3.connect(self.path) as connection:
            connection.execute("UPDATE requests SET owner_pid=2000000000")
        before = self.path.read_bytes()
        summary = read_summary(self.path)
        self.assertEqual(summary["stale_in_flight_requests"], 1)
        self.assertEqual(before, self.path.read_bytes())
        with self.assertRaises(GlobalBudgetError):
            gate.assert_healthy()
        after = gate.summary()
        self.assertEqual(after["unknown_requests"], 1)
        self.assertEqual(after["in_flight_requests"], 0)
        self.assertAlmostEqual(after["unknown_reserved_usd"], .0001)

    def test_above_reservation_actual_is_recorded_before_global_stop(self):
        gate = self.gate()
        identifier = self.reserve(gate)
        with self.assertRaises(GlobalBudgetError):
            gate.settle(identifier, 200000)
        summary = gate.summary()
        self.assertAlmostEqual(summary["spent_usd"], .0002)
        self.assertEqual(summary["in_flight_requests"], 0)
        self.assertEqual(summary["hard_stop_reason"], "ReservationExceeded")

    def test_parallel_processes_cannot_double_spend_global_reservations(self):
        ctx = multiprocessing.get_context("spawn")
        ready, result = ctx.Queue(), ctx.Queue()
        start, finish = ctx.Event(), ctx.Event()
        workers = [ctx.Process(target=_reserve_worker, args=(str(self.path), ready, start, result, finish)) for _ in range(2)]
        try:
            for worker in workers:
                worker.start()
            for _ in workers:
                self.assertTrue(ready.get(timeout=10))
            start.set()
            self.assertEqual(sorted(result.get(timeout=10) for _ in workers), ["denied", "reserved"])
        finally:
            finish.set()
            for worker in workers:
                worker.join(timeout=10)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=5)
        self.assertTrue(all(worker.exitcode == 0 for worker in workers))
        summary = read_summary(self.path)
        self.assertAlmostEqual(summary["committed_usd"], .0006)
        self.assertEqual(summary["hard_stop_reason"], "BudgetExceeded")

    def test_multiple_thread_connections_commit_actual_without_lost_updates(self):
        gate = self.gate(50)
        def execute(index):
            identifier = gate.reserve(run_tag=f"run-{index}", stage="judge", reserved_nusd=100000)
            gate.settle(identifier, 1000)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(execute, range(40)))
        summary = gate.summary()
        self.assertEqual(summary["successful_requests"], 40)
        self.assertAlmostEqual(summary["spent_usd"], .00004)
        self.assertEqual(summary["in_flight_requests"], 0)

    def test_meter_two_output_ledgers_share_actual_spend_and_no_private_data(self):
        client = self.client()
        for name in ("lme-worker1", "locomo-worker2"):
            local = self.root / name / "api_usage.json"
            with metered_openai(local, 50) as meter:
                with stage("judge"):
                    self.create(client)
                meter.assert_healthy()
            self.assertEqual(meter.summary()["successful_requests"], 1)
        summary = read_summary(self.path)
        self.assertEqual(summary["successful_requests"], 2)
        self.assertAlmostEqual(summary["spent_usd"], .000039)
        with sqlite3.connect(self.path) as connection:
            rows = connection.execute("SELECT run_tag,stage FROM requests").fetchall()
            self.assertEqual({row[1] for row in rows}, {"judge"})
            self.assertEqual(len({row[0] for row in rows}), 2)
            self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone()[0], "delete")
        raw = self.path.read_bytes()
        self.assertNotIn(b"PRIVATE-PROMPT-CANARY", raw)
        self.assertNotIn(b"sk-DUMMY-KEY-CANARY", raw)

    def test_local_pre_send_denial_cancels_global_reservation(self):
        client = self.client()
        with self.assertRaises(BudgetExceeded):
            with metered_openai(self.root / "local.json", .000001):
                self.create(client)
        summary = read_summary(self.path)
        self.assertEqual(summary["committed_usd"], 0)
        self.assertEqual(summary["cancelled_requests"], 1)
        self.assertEqual(self.calls, [])

    def test_global_denial_prevents_transport_and_other_stage_success(self):
        os.environ["HW3_GLOBAL_API_CAP_USD"] = ".000001"
        client = self.client()
        with self.assertRaises(BudgetExceeded):
            with metered_openai(self.root / "local.json", 50):
                self.create(client)
        self.assertEqual(self.calls, [])
        with self.assertRaises(MeteringError):
            with metered_openai(self.root / "other.json", 50) as meter:
                meter.assert_healthy()

    def test_missing_usage_retains_both_reservations_and_stops_further_calls(self):
        client = self.client(lambda request: _response(usage=False))
        with self.assertRaises(MeteringError):
            with metered_openai(self.root / "local.json", 50) as meter:
                self.create(client)
        self.assertEqual(meter.summary()["unknown_requests"], 1)
        summary = read_summary(self.path)
        self.assertEqual(summary["unknown_requests"], 1)
        self.assertGreater(summary["unknown_reserved_usd"], 0)
        with self.assertRaises(MeteringError):
            with metered_openai(self.root / "other.json", 50):
                pass

    def test_global_actual_not_lost_when_local_settlement_fails(self):
        client = self.client()
        with self.assertRaises(MeteringError):
            with metered_openai(self.root / "local.json", 50) as meter:
                with patch.object(meter.ledger, "settle", side_effect=MeteringError("offline local failure")):
                    self.create(client)
        summary = read_summary(self.path)
        self.assertEqual(summary["successful_requests"], 1)
        self.assertAlmostEqual(summary["spent_usd"], .0000195)
        self.assertEqual(meter.summary()["unknown_requests"], 1)
        self.assertIsNotNone(summary["hard_stop_reason"])

    def test_both_actual_ledgers_commit_above_reservation_before_raising(self):
        client = self.client(lambda request: _response(prompt=50000, cached=0, output=16))
        with self.assertRaises(MeteringError):
            with metered_openai(self.root / "local.json", 50) as meter:
                self.create(client)
        self.assertAlmostEqual(read_summary(self.path)["spent_usd"], .0075096)
        self.assertAlmostEqual(meter.summary()["spent_usd"], .0075096)

    def test_environment_must_be_paired_and_unset_preserves_old_behavior(self):
        os.environ.pop("HW3_GLOBAL_API_CAP_USD")
        with self.assertRaises(GlobalBudgetError):
            GlobalBudgetGate.from_environment()
        os.environ.pop("HW3_GLOBAL_API_LEDGER")
        self.assertIsNone(GlobalBudgetGate.from_environment())
        client = self.client()
        with metered_openai(self.root / "local.json", .01) as meter:
            self.assertIsNone(meter.global_gate)
            self.create(client)
        self.assertFalse(self.path.exists())

    def test_summary_cli_is_read_only_and_missing_file_not_created(self):
        self.gate()
        before = self.path.read_bytes()
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["--ledger", str(self.path), "--summary"]), 0)
        self.assertEqual(before, self.path.read_bytes())
        self.assertIsInstance(json.loads(output.getvalue()), dict)
        missing = self.root / "missing.sqlite"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--ledger", str(missing), "--summary"]), 1)
        self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
