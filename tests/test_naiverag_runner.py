"""Offline NaiveRAG invariants; no model, GPU, real transport or credentials.

The official classes are exercised against an in-memory mem0 double. Network
requests in runner tests use the real SDK with httpx.MockTransport only.
"""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from datetime import datetime
import ast
import gzip
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import httpx


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction"))
official = importlib.import_module("naiverag_official")
worker = importlib.import_module("run_naiverag_worker")
controller = importlib.import_module("run_naiverag_baseline")
metering = importlib.import_module("api_meter")
gate_module = importlib.import_module("api_global_budget")
OFFICIAL_ROOT = ROOT / "vendor/LightMem"


def row(index=0):
    return {"question_id": f"offline-{index:03d}", "question_type": "single-session-user",
        "question": f"What item did I mention at index {index}?",
        "question_date": "2023/05/21 (Sun) 00:00", "answer": "PRIVATE-GOLD-CANARY",
        "answer_session_ids": ["PRIVATE-EVIDENCE-CANARY"],
        # Reverse dates prove that the official stable chronological conversion
        # runs; two roles and duplicate content prove multiset fidelity.
        "haystack_session_ids": ["later", "earlier", "empty"],
        "haystack_dates": ["2023/05/20 (Sat) 00:00", "2023/05/19 (Fri) 00:00", "2023/05/18 (Thu) 00:00"],
        "haystack_sessions": [[{"role": "user", "content": "blue", "has_answer": True},
                                {"role": "assistant", "content": "blue", "has_answer": False}],
                               [{"role": "assistant", "content": "Earlier reply."}], []]}


class FakeMemory:
    """No model initialization or inference; preserves mem0's public envelope."""
    created = []

    @classmethod
    def from_config(cls, config):
        backend = cls()
        backend.config_dict = deepcopy(config)
        backend.entries, backend.adds = [], []
        backend.collection_name = config["vector_store"]["config"]["collection_name"]
        backend.closed = []
        backend.vector_store = SimpleNamespace(client=SimpleNamespace(close=lambda: backend.closed.append("vectors")))
        backend._telemetry_vector_store = SimpleNamespace(client=SimpleNamespace(close=lambda: backend.closed.append("telemetry")))
        backend.db = SimpleNamespace(close=lambda: backend.closed.append("history"))
        cls.created.append(backend)
        return backend

    def add(self, *, messages, user_id, infer, metadata):
        if infer is not False:
            raise AssertionError("Unexpected memory LLM inference")
        self.adds.append({"messages": deepcopy(messages), "user_id": user_id,
                          "infer": infer, "metadata": deepcopy(metadata)})
        for message in messages:
            self.entries.append({"id": f"point-{len(self.entries)}", "memory": message["content"],
                                 "metadata": deepcopy(metadata)})

    def get_all(self, *, user_id, limit):
        return {"results": deepcopy(self.entries[:limit])}

    def search(self, *, query, user_id, limit):
        return {"results": deepcopy(self.entries[:limit])}


def fake_dependency():
    source = str(Path(__file__).resolve())
    digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    return {"mem0ai_version": "1.0.2", "mem0_package_root": str(Path(source).parent),
            "mem0_source_sha256": {"memory/main.py": digest},
            "external_python_files": {source: digest},
            "memory_class_source_path": source, "memory_class_source_sha256": digest,
            "package_versions": {"pydantic": "offline"}}


class FakeProgress:
    def __init__(self, *args, **kwargs):
        self.completed = 0

    def update(self, count):
        self.completed += count

    def close(self):
        pass


@contextmanager
def fake_runtime():
    main = ModuleType("mem0.memory.main")
    main.Memory = FakeMemory
    modules = {"mem0": ModuleType("mem0"), "mem0.memory": ModuleType("mem0.memory"),
               "mem0.memory.main": main}
    FakeMemory.created = []
    with patch.dict(sys.modules, modules), \
            patch.object(official.importlib.metadata, "version", side_effect=lambda name: "1.0.2" if name == "mem0ai" else "offline"), \
            patch.object(official, "dependency_proof", side_effect=fake_dependency), \
            official.no_network():
        runtime = official.load_runtime(OFFICIAL_ROOT)
        runtime.namespace["tqdm"] = FakeProgress
        yield runtime


class Encoding:
    def encode(self, text, **kwargs):
        return list(text)


class CampaignFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.project = self.root / "isolated-naiverag"
        self.sources = self.project / "reproduction"
        self.sources.mkdir(parents=True)
        for name in controller.SOURCE_FILES:
            shutil.copyfile(ROOT / "reproduction" / name, self.sources / name)
        self.phase = self.project / "artifacts/phase"
        self.embedding = self.project / "weights"
        self.embedding.mkdir()
        (self.embedding / "model.safetensors").write_bytes(b"OFFLINE-NOT-MODEL")
        (self.embedding / "config.json").write_text('{"offline_fixture": true}')
        self.data = [row(i) for i in range(500)]
        self.data_path = self.root / "data.json"
        self.data_path.write_text(json.dumps(self.data))
        self.benchmark_root = ROOT / "artifacts/fulltext-sources/LongMemEval-9e0b455f4ef0e2ab8f2e582289761153549043fc"
        self.dependency_proof = self.project / "artifacts/dependency-provenance.json"
        self.dependency_proof.parent.mkdir(parents=True)
        self.dependency_proof.write_text(json.dumps(fake_dependency()))
        self.dependency_patch = patch.object(official, "dependency_proof", side_effect=fake_dependency)
        self.dependency_patch.start(); self.addCleanup(self.dependency_patch.stop)
        self.args = SimpleNamespace(root=self.project, phase_root=self.phase, data=self.data_path,
            official_root=OFFICIAL_ROOT, benchmark_root=self.benchmark_root,
            dependency_proof=self.dependency_proof,
            embedding_model=self.embedding, python=Path(sys.executable),
            deadline_utc="2026-11-13T22:46:11Z", mode="pilot", pilot_review_sha256=None)
        with patch.object(controller, "load_data", return_value=self.data), \
                patch.object(official, "dependency_proof", side_effect=fake_dependency):
            self.plan, _ = controller.build_plan(self.args)

    def freeze(self):
        controller.freeze_plan(self.plan)

    def worker_args(self, job_id):
        job = self.plan["jobs"][job_id]
        return SimpleNamespace(**{**vars(self.args), "job_id": job_id, "indices": job["indices"],
            "device": "cuda", "top_k": 10, "model": official.MODEL,
            "execute": True,
            "config_hash": self.plan["config_hash"], "plan": self.phase / "plan.json",
            "selection_file": Path(job["selection_file"]), "api_cap_usd": 5,
            "deadline_timestamp": datetime.fromisoformat(self.args.deadline_utc.replace("Z", "+00:00")).timestamp()})


class NaiveRAGControllerTests(CampaignFixture):
    def test_read_only_plan_exactly_partitions_all500_and_reuses_fixed_first3(self):
        self.assertFalse(self.phase.exists())
        self.assertEqual(self.plan["jobs"]["pilot"]["indices"], [0, 1, 2])
        jobs = self.plan["jobs"]
        indices = [i for job in jobs.values() for i in job["indices"]]
        self.assertEqual(sorted(indices), list(range(500)))
        self.assertEqual(len(set(indices)), 500)
        self.assertEqual(len(jobs), 9)
        self.assertEqual(sum(len(j["indices"]) for j in jobs.values() if j["mode"] == "full"), 497)
        self.assertEqual(self.plan["protocol"]["scientific_settings"]["paper_exclusions"], [])
        self.assertEqual(self.plan["protocol"]["budget"]["cap_usd"], 5)
        commands = [controller.worker_command(self.plan, job) for job in jobs.values()]
        for command in commands:
            self.assertEqual(command[command.index("--api-cap-usd") + 1], "5")
            self.assertEqual(command[command.index("--data") + 1], str(self.data_path))
            self.assertNotIn("--key", command)

    def test_source_drift_and_selection_tampering_are_rejected_before_spawn(self):
        self.freeze()
        runtime = controller.Controller(self.args, self.plan, self.data, gate_module)
        selected = Path(self.plan["jobs"]["pilot"]["selection_file"])
        record = controller.read(selected); record["indices"] = [4, 5, 6]
        controller.write(selected, record)
        with patch.object(controller.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(controller.CampaignError, "selection_changed"):
                runtime.spawn(self.plan["jobs"]["pilot"])
        popen.assert_not_called()
        controller.write(selected, controller.selection(self.plan, self.plan["jobs"]["pilot"]))
        source = self.sources / "run_naiverag_worker.py"
        source.write_text(source.read_text() + "\n# unreviewed change\n")
        with patch.object(controller.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(controller.CampaignError, "source_changed"):
                runtime.spawn(self.plan["jobs"]["pilot"])
        popen.assert_not_called()

    def test_failed_running_unknown_and_complete_campaigns_never_automatically_replay(self):
        self.freeze()
        for state in ("infra_failure", "running", "unknown", "complete", "timed_out"):
            with self.subTest(state=state):
                controller.write(self.phase / "status.json", {"config_hash": self.plan["config_hash"],
                    "plan_hash": self.plan["plan_hash"], "status": state})
                with self.assertRaises(controller.CampaignError):
                    controller.Controller(self.args, self.plan, self.data, gate_module)
        self.assertFalse((self.phase / "global_api_budget.sqlite").exists())

    def test_worker_plan_rejects_wrong_shared_cap_source_data_or_embedding_without_inference(self):
        self.freeze()
        args = self.worker_args("pilot")
        ledger = self.phase / "global_api_budget.sqlite"
        old_sha = worker.sha
        def checksum(path):
            return official.DATA_SHA256 if Path(path).resolve() == self.data_path.resolve() else old_sha(path)
        with patch.dict(os.environ, {"HW3_GLOBAL_API_LEDGER": str(ledger), "HW3_GLOBAL_API_CAP_USD": "5"}), \
                patch.object(official, "dependency_proof", side_effect=fake_dependency), \
                patch.object(worker, "sha", side_effect=checksum):
            plan, selected = worker.verify_plan(args)
            self.assertEqual([r["dataset_index"] for r in selected], [0, 1, 2])
            self.assertEqual(plan, self.plan)
            os.environ["HW3_GLOBAL_API_CAP_USD"] = "49"
            with self.assertRaisesRegex(RuntimeError, "USD5"):
                worker.verify_plan(args)
            os.environ["HW3_GLOBAL_API_CAP_USD"] = "5"
            (self.embedding / "config.json").write_text('{"changed": true}')
            with self.assertRaisesRegex(RuntimeError, "embedding asset checksum"):
                worker.verify_plan(args)

    def test_incomplete_coverage_has_no_accuracy_and_keeps500_denominator(self):
        result = controller.collect_phase(self.plan, self.data)
        self.assertEqual(result["final_fixed_denominator"], 500)
        self.assertEqual(result["paper_excluded"], 0)
        self.assertEqual(len(result["missing_ids"]), 500)
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["actual_judged"], 0)
        with self.assertRaisesRegex(controller.CampaignError, "incomplete_fixed_coverage"):
            controller.collect_phase(self.plan, self.data, require_complete=True)
        self.assertFalse(self.phase.exists())

    def test_worker_snapshot_schema_matches_independent_controller_and_detects_modified_bytes(self):
        snapshot = self.phase / "histories/q/store-snapshot"
        snapshot.mkdir(parents=True)
        (snapshot / "db.sqlite").write_bytes(b"OFFLINE-SNAPSHOT")
        manifest = worker.file_manifest(snapshot)
        controller.verify_snapshot(manifest, self.phase)
        worker.validate_snapshot(manifest)
        (snapshot / "db.sqlite").write_bytes(b"MODIFIED")
        with self.assertRaises(RuntimeError):
            worker.validate_snapshot(manifest)
        with self.assertRaises(controller.CampaignError):
            controller.verify_snapshot(manifest, self.phase)

    def test_in_progress_or_failed_stage_refuses_replay_without_action_or_secret_logging(self):
        self.phase.mkdir(parents=True)
        args = self.worker_args("pilot")
        identity = {"dataset_index": 0, "question_id": self.data[0]["question_id"]}
        secret = "sk-OFFLINE-PRIVATE-CANARY-IS-NOT-A-CREDENTIAL"
        def fail():
            raise ValueError("input_value includes " + secret)
        with self.assertRaises(ValueError):
            worker.stage_record(args, identity, "construct", fail)
        path = worker.history_directory(self.phase, identity["question_id"]) / "construct.json"
        record = worker.read(path)
        self.assertEqual(record["status"], "infra_failure")
        self.assertNotIn(secret, path.read_text())
        self.assertEqual(record["error_type"], "ValueError")
        action = unittest.mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "No automatic replay"):
            worker.stage_record(args, identity, "construct", action)
        action.assert_not_called()

    def test_controller_closes_admission_330_seconds_before_deadline_without_worker_launch(self):
        self.freeze()
        runtime = controller.Controller(self.args, self.plan, self.data, gate_module)
        with patch.object(controller.time, "time", return_value=runtime.deadline - 329), \
                patch.object(controller.subprocess, "Popen") as popen:
            self.assertEqual(runtime.run(), 2)
        popen.assert_not_called()
        self.assertEqual(controller.read(self.phase / "status.json")["status"], "timed_out")
        self.assertEqual(gate_module.read_summary(self.phase / "global_api_budget.sqlite")["successful_requests"], 0)

    def test_new_root_cannot_redirect_phase_to_old_campaign_and_dependency_drift_refuses(self):
        changed = SimpleNamespace(**vars(self.args))
        changed.phase_root = Path("/workspace/hw3-lightmem/artifacts/old-main-must-not-change")
        with self.assertRaisesRegex(controller.CampaignError, "separate_NaiveRAG_root_required"):
            controller.build_plan(changed)
        self.freeze()
        record = controller.read(self.dependency_proof)
        record["memory_class_source_sha256"] = "unreviewed-backend"
        controller.write(self.dependency_proof, record)
        with self.assertRaises(controller.CampaignError):
            controller.check_sources(self.plan)

    def test_drain_closes_shared_admission_then_allows330seconds_before_killing_groups(self):
        clock, events = [100.], []
        process = SimpleNamespace(pid=98765, done=False)
        process.poll = lambda: 1 if process.done else None
        process.wait = lambda: 1
        handle = io.StringIO()
        def fail(reason):
            events.append(("gate_closed", clock[0]))
        def sleep(seconds):
            clock[0] += max(float(seconds), 1.)
        def killpg(pid, sig):
            events.append((sig, clock[0]))
            process.done = True
        with patch.object(controller.time, "time", side_effect=lambda: clock[0]), \
                patch.object(controller.time, "sleep", side_effect=sleep), \
                patch.object(controller.os, "killpg", side_effect=killpg):
            controller.stop_and_drain({"worker": (process, handle)}, SimpleNamespace(fail=fail), 1000, drain_seconds=330)
        self.assertEqual(events[0], ("gate_closed", 100.))
        term = next(t for sig, t in events if sig == controller.signal.SIGTERM)
        self.assertGreaterEqual(term, 428.)
        self.assertLessEqual(term, 431.)
        self.assertTrue(handle.closed)
        self.assertIn(controller.signal.SIGKILL, [sig for sig, _ in events])

    def test_failed_leader_remains_in_group_cleanup_and_retains_infra_status(self):
        self.freeze()
        runtime = controller.Controller(self.args, self.plan, self.data, gate_module)
        process = SimpleNamespace(pid=98765, poll=lambda: 17)
        handle = io.StringIO()
        seen = []
        def spawn(job):
            runtime.active[job["job_id"]] = (process, handle)
            runtime.state["jobs"][job["job_id"]] = {"status": "running", "pid": process.pid}
        def drain(active, *args, **kwargs):
            seen.extend(active)
            handle.close()
        with patch.object(runtime, "spawn", side_effect=spawn), \
                patch.object(controller, "stop_and_drain", side_effect=drain), \
                patch.object(controller.time, "sleep"):
            self.assertEqual(runtime.run(), 2)
        self.assertEqual(seen, ["pilot"])
        state = controller.read(self.phase / "status.json")
        self.assertEqual(state["jobs"]["pilot"]["status"], "infra_failure")
        self.assertEqual(state["jobs"]["pilot"]["returncode"], 17)


class NaiveRAGBillingTests(CampaignFixture):
    def setUp(self):
        super().setUp()
        self.freeze()
        self.key = "sk-OFFLINE-DUMMY-KEY-NOT-A-CREDENTIAL"
        self.requests = []
        self.timeouts = []
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": self.key,
            "HW3_GLOBAL_API_LEDGER": str(self.phase / "global_api_budget.sqlite"),
            "HW3_GLOBAL_API_CAP_USD": "5"})
        self.env.start(); self.addCleanup(self.env.stop)
        self.encoder = patch("tiktoken.get_encoding", return_value=Encoding())
        self.encoder.start(); self.addCleanup(self.encoder.stop)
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
        self.timeouts.append(request.extensions.get("timeout"))
        return httpx.Response(200, json={"id": f"chatcmpl-offline-{len(self.requests)}", "object": "chat.completion", "created": 1,
            "model": official.MODEL, "choices": [{"index": 0, "message": {"role": "assistant", "content": "yes" if value["max_tokens"] == 10 else "blue"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                      "prompt_tokens_details": {"cached_tokens": 0}}},
            headers={"x-request-id": f"req-offline-{len(self.requests)}"})

    def construct(self, args, identity, trajectory, runtime, job_root):
        folder = worker.history_directory(args.phase_root, identity["question_id"])
        store = folder / "store-snapshot"
        store.mkdir()
        (store / "store.bin").write_bytes(b"OFFLINE-RAW-INDEX")
        count = sum(len(session) for session in trajectory)
        entries = [{"id": f"point-{i}", "memory": message.content,
                    "metadata": {"raw_role": message.role, "timestamp": session.get_string_timestamp()}}
                   for i, (session, message) in enumerate((s, m) for s in trajectory for m in s)]
        vectors = [{"id": entry["id"], "vector": [0.] * 384, "payload": {"data": entry["memory"]}} for entry in entries]
        raw_path = folder / "raw-vectors.json.gz"
        worker.write_gzip(raw_path, {"question_id": identity["question_id"], "config_hash": args.config_hash,
                                    "entries": entries, "vectors": vectors})
        return {"raw_message_count": count, "stored_entry_count": count,
            "exact_content_role_timestamp_match": True,
            "official_total_add_time_seconds": 0.01, "construction_wall_seconds": 0.02,
            "store_snapshot": worker.file_manifest(store),
            "raw_vectors": {"path": str(raw_path), "bytes": raw_path.stat().st_size, "sha256": worker.sha(raw_path)}}

    def retrieve(self, args, identity, question, runtime, construction):
        retrieved = [{"used_content": "Memory: blue", "content": "blue", "metadata": {"raw_role": "user"}}]
        messages = official.build_qa_messages(OFFICIAL_ROOT, question, retrieved)
        return {"retrieved_memories": retrieved, "retrieved_count": 1, "top_k": 10,
                "question_sha256": worker.canonical(question), "messages": messages,
                "messages_sha256": worker.canonical(messages)}

    def execute(self, job_id):
        args = self.worker_args(job_id)
        selected = controller.selection(self.plan, self.plan["jobs"][job_id])["selection"]
        with fake_runtime() as runtime, patch.object(worker.official, "load_runtime", return_value=runtime), \
                patch.object(worker, "construct_history", side_effect=self.construct), \
                patch.object(worker, "retrieve_history", side_effect=self.retrieve), \
                patch.object(worker.signal, "signal"), patch.object(worker.signal, "setitimer"), \
                redirect_stdout(io.StringIO()):
            worker.execute(args, self.plan, selected)

    def test_actual_sdk_pilot_six_calls_caps_timeout_and_every_fee_settled_once(self):
        calls = {"prepare": 0, "settle": 0}
        old_prepare, old_settle = metering.APIMeter.prepare, metering.APIMeter.settle
        def prepare(instance, *args, **kwargs):
            calls["prepare"] += 1
            return old_prepare(instance, *args, **kwargs)
        def settle(instance, *args, **kwargs):
            calls["settle"] += 1
            return old_settle(instance, *args, **kwargs)
        with patch.object(metering.APIMeter, "prepare", prepare), patch.object(metering.APIMeter, "settle", settle):
            self.execute("pilot")
        self.assertEqual(calls, {"prepare": 6, "settle": 6})
        self.assertEqual([r["max_tokens"] for r in self.requests], [800, 10] * 3)
        self.assertTrue(all(r["model"] == official.MODEL and r["temperature"] == 0 and r["n"] == 1 and r["stream"] is False for r in self.requests))
        self.assertTrue(all(set(t.values()) == {300} for t in self.timeouts))
        for body in self.requests[::2]:
            text = json.dumps(body)
            self.assertNotIn("PRIVATE-GOLD", text)
            self.assertNotIn("PRIVATE-EVIDENCE", text)
            self.assertNotIn("has_answer", text)
        result = controller.collect_phase(self.plan, self.data, mode="pilot", require_complete=True, verify_payloads=True)
        self.assertEqual((result["actual_QA"], result["actual_judged"], result["paper_excluded"]), (3, 3, 0))
        self.assertEqual(result["API_successful_requests"], 6)
        self.assertTrue(result["local_global_usage_cost_payload_and_score_chain_verified"])
        summary = gate_module.read_summary(self.phase / "global_api_budget.sqlite")
        self.assertEqual((summary["budget_usd"], summary["successful_requests"], summary["unknown_requests"]), (5, 6, 0))
        for path in (self.phase / "jobs/pilot").rglob("*.json"):
            self.assertNotIn(self.key, path.read_text())

    def test_pilot_then_remaining497_share_gate_exact500_judgments1000_requests_without_replay(self):
        self.execute("pilot")
        pilot_spent = gate_module.read_summary(self.phase / "global_api_budget.sqlite")["spent_usd"]
        for jid, job in self.plan["jobs"].items():
            if job["mode"] == "full":
                self.execute(jid)
        result = controller.collect_phase(self.plan, self.data, require_complete=True, verify_payloads=True)
        self.assertEqual((result["actual_QA"], result["actual_judged"], result["accounted"]), (500, 500, 500))
        self.assertEqual(result["final_fixed_denominator"], 500)
        self.assertEqual(result["paper_excluded"], 0)
        self.assertEqual(result["API_successful_requests"], 1000)
        self.assertEqual(len(self.requests), 1000)
        summary = gate_module.read_summary(self.phase / "global_api_budget.sqlite")
        self.assertEqual(summary["successful_requests"], 1000)
        self.assertGreater(summary["spent_usd"], pilot_spent)
        self.assertEqual(summary["budget_usd"], 5)
        self.assertAlmostEqual(summary["spent_usd"], result["API_actual_usd"])
        with self.assertRaisesRegex(RuntimeError, "Existing worker artifacts"):
            self.execute("pilot")
        self.assertEqual(len(self.requests), 1000)

    def test_timeout_has_one_attempt_carries_unknown_reservation_and_refuses_replay(self):
        attempted = []
        def timeout(request):
            attempted.append(request)
            raise httpx.ReadTimeout("PRIVATE exception " + self.key, request=request)
        self.handle = timeout
        with self.assertRaises(metering.MeteringError) as caught:
            self.execute("pilot")
        self.assertEqual(len(attempted), 1)
        self.assertNotIn(self.key, str(caught.exception))
        summary = gate_module.read_summary(self.phase / "global_api_budget.sqlite")
        self.assertEqual(summary["unknown_requests"], 1)
        self.assertGreater(summary["unknown_reserved_usd"], 0)
        with self.assertRaises(RuntimeError):
            self.execute("pilot")
        self.assertEqual(len(attempted), 1)
        self.assertEqual(gate_module.read_summary(self.phase / "global_api_budget.sqlite")["unknown_reserved_usd"], summary["unknown_reserved_usd"])
        status = (self.phase / "jobs/pilot/status.json").read_text()
        self.assertNotIn(self.key, status)
        self.assertEqual(json.loads(status)["status"], "infra_failure")

    def test_settled_stage_and_raw_artifact_tampering_is_rejected_by_independent_collector(self):
        self.execute("pilot")
        folder = worker.history_directory(self.phase, self.data[0]["question_id"])
        qa_path = folder / "qa.json"
        qa = worker.read(qa_path)
        qa["result"]["text"] = "ALTERED-QA-TEXT"
        worker.write(qa_path, qa)
        with self.assertRaises(controller.CampaignError):
            controller.collect_phase(self.plan, self.data, mode="pilot", require_complete=True, verify_payloads=True)

    def test_local_memory_stage_cannot_accidentally_send_LLM_call(self):
        from openai import OpenAI
        job_root = self.phase / "jobs/direct"
        job_root.mkdir(parents=True)
        audit = worker.Audit(job_root, metering)
        audit.current = (self.data[0]["question_id"], "construct")
        with self.assertRaises(Exception):
            with OpenAI(api_key=self.key, timeout=300, max_retries=0) as client, audit.installed(), \
                    metering.metered_openai(job_root / "api_usage.json", 5):
                client.chat.completions.create(model=official.MODEL, messages=[{"role": "user", "content": "forbidden"}], max_tokens=800)
        self.assertEqual(self.requests, [])
        self.assertEqual(gate_module.read_summary(self.phase / "global_api_budget.sqlite")["successful_requests"], 0)

    def test_other_workers_committed_spend_exhausts_same5dollar_cap_before_transport(self):
        gate = gate_module.GlobalBudgetGate(self.phase / "global_api_budget.sqlite", 5)
        rid = gate.reserve(run_tag="prior-pilot", stage="qa", reserved_nusd=5_000_000_000, model=official.MODEL)
        gate.settle(rid, 5_000_000_000)
        with self.assertRaises(metering.MeteringError):
            self.execute("pilot")
        self.assertEqual(self.requests, [])
        summary = gate_module.read_summary(self.phase / "global_api_budget.sqlite")
        self.assertEqual(summary["spent_usd"], 5)
        self.assertEqual(summary["budget_usd"], 5)


class OfficialNaiveRAGTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def dataset(self, runtime, rows=None):
        path = self.root / "data.json"
        path.write_text(json.dumps(rows or [row()]))
        return runtime.Dataset.read_raw_data(str(path))

    def test_source_proof_locks_original_ast_and_rejects_source_or_manifest_drift(self):
        proof = official.source_proof(OFFICIAL_ROOT)
        self.assertEqual(proof["commit"], "09b57f75d82cc90148b8c14ab258f2a49a3fae21")
        self.assertIn("memory_construction.py:memory_construction", proof["extracted_definitions"])
        clone = self.root / "vendor"
        for relative in official.LOCKED_FILES:
            target = official.toolkit_root(clone) / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(official.toolkit_root(OFFICIAL_ROOT) / relative, target)
        source = official.toolkit_root(clone) / "memory_construction.py"
        source.write_text(source.read_text() + "\n# UNREVIEWED CHANGE\n")
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            official.source_proof(clone)

    def test_runtime_import_does_not_construct_any_model_or_memory(self):
        with fake_runtime() as runtime:
            self.assertEqual(FakeMemory.created, [])
            self.assertEqual(runtime.dependency["mem0ai_version"], "1.0.2")
            self.assertEqual(runtime.dependency["memory_class_source_sha256"],
                             hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def test_external_backend_version_is_explicitly_locked(self):
        with patch.object(official.importlib.metadata, "version", return_value="unreviewed"):
            with self.assertRaisesRegex(RuntimeError, "1.0.2"):
                official.load_runtime(OFFICIAL_ROOT)
        self.assertEqual(official.SETTINGS["paper_exclusions"], [])
        self.assertEqual(official.SETTINGS["construction_infer"], False)

    def test_external_distribution_proof_hashes_actual_package_files_without_import(self):
        paths = [Path("mem0/memory/main.py"), Path("mem0/embeddings/huggingface.py")]
        for relative in paths:
            destination = self.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text("# OFFLINE DISTRIBUTION FIXTURE\n")
        distribution = SimpleNamespace(version="1.0.2", files=paths,
                                       locate_file=lambda name: self.root / name)
        with patch.object(official.importlib.metadata, "distribution", return_value=distribution), \
                patch.object(official.importlib.metadata, "version", return_value="offline"):
            proof = official.dependency_proof()
        self.assertEqual(set(proof["mem0_source_sha256"]), {"memory/main.py", "embeddings/huggingface.py"})
        self.assertEqual(proof["memory_class_source_sha256"], hashlib.sha256((self.root / paths[0]).read_bytes()).hexdigest())
        self.assertEqual(set(proof["external_python_files"]), {str((self.root / p).resolve()) for p in paths})

    def test_imported_Memory_class_must_match_frozen_distribution_not_shadowed_package(self):
        with fake_runtime() as runtime:
            wrong = fake_dependency(); wrong["memory_class_source_sha256"] = "unreviewed"
            with patch.object(official, "dependency_proof", return_value=wrong):
                with self.assertRaisesRegex(RuntimeError, "locked external mem0"):
                    official.load_runtime(OFFICIAL_ROOT)

    def test_QA_uses_exact_original_template_ranking_and_only_used_content(self):
        retrievals = [{"used_content": "Time: 2023-05-20T00:00:00\nMemory: ranked-first",
                       "answer": "PRIVATE-GOLD-CANARY", "metadata": {"has_answer": True}},
                      {"used_content": "Memory: ranked-second", "memory": "PRIVATE-EVIDENCE-CANARY"}]
        before = deepcopy(retrievals)
        messages = official.build_qa_messages(OFFICIAL_ROOT, "Which item?", retrievals)
        self.assertEqual(messages, [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Question: Which item?\nPlease answer the question based on the following memories:\n"
             "### Memory 1:\nTime: 2023-05-20T00:00:00\nMemory: ranked-first\n\n### Memory 2:\nMemory: ranked-second"}])
        self.assertEqual(retrievals, before)
        self.assertNotIn("PRIVATE-", json.dumps(messages))
        self.assertNotIn("has_answer", json.dumps(messages))
        self.assertNotIn("Question Timestamp", json.dumps(messages))
        for wrong in (None, "", 12):
            with self.subTest(wrong=wrong), self.assertRaises(AssertionError):
                official.build_qa_messages(OFFICIAL_ROOT, "Which item?", [{"used_content": wrong}])

    def test_all_five_compressor_problem_ids_are_kept_by_official_dataset(self):
        ids = ["e831120c", "ef66a6e5", "gpt4_7ddcf75f", "gpt4_78cf46a3", "4d6b87c8"]
        rows = [dict(row(i), question_id=sid) for i, sid in enumerate(ids)]
        with fake_runtime() as runtime:
            dataset = self.dataset(runtime, rows)
        self.assertEqual([pairs[0].metadata["id"] for _, pairs in dataset], ids)

    def test_official_conversion_keeps_all_roles_dates_and_only_raw_history_fields(self):
        original = row(); before = deepcopy(original)
        with fake_runtime() as runtime:
            trajectory, pairs = self.dataset(runtime, [original])[0]
        self.assertEqual(original, before)
        self.assertEqual([s.get_string_timestamp() for s in trajectory],
                         ["2023-05-19T00:00:00", "2023-05-20T00:00:00"])
        self.assertEqual([(m.role, m.content) for s in trajectory for m in s],
                         [("assistant", "Earlier reply."), ("user", "blue"), ("assistant", "blue")])
        history = repr(official.expected_raw(trajectory))
        self.assertNotIn("PRIVATE-GOLD", history)
        self.assertNotIn("PRIVATE-EVIDENCE", history)
        self.assertNotIn("has_answer", history)
        self.assertEqual(pairs[0].answer_list, ("PRIVATE-GOLD-CANARY",))

    def test_original_layer_only_raw_local_embedding_and_infer_false(self):
        with fake_runtime() as runtime:
            config = runtime.Config(**official.config(self.root / "local-weights"))
            config = config.model_copy(update={"user_id": "qid", "collection_name": "qid", "save_dir": str(self.root / "store")})
            layer = runtime.Layer(config)
            layer.add_message({"role": "assistant", "content": "raw content"}, timestamp="2023-05-20T00:00:00")
        backend = FakeMemory.created[-1]
        self.assertEqual(backend.config_dict["embedder"]["provider"], "huggingface")
        self.assertEqual(backend.config_dict["embedder"]["config"]["embedding_dims"], 384)
        self.assertEqual(backend.config_dict["embedder"]["config"]["model_kwargs"], {"device": "cuda"})
        self.assertEqual(backend.adds, [{"messages": [{"role": "user", "content": "raw content"}],
            "user_id": "qid", "infer": False,
            "metadata": {"raw_role": "assistant", "timestamp": "2023-05-20T00:00:00"}}])

    def test_original_construction_really_feeds_every_message_and_preserves_sleep(self):
        with fake_runtime() as runtime:
            trajectory, _ = self.dataset(runtime)[0]
            old_cwd = Path.cwd()
            try:
                os.chdir(self.root)
                with patch.object(official.time, "sleep") as sleep, redirect_stdout(io.StringIO()):
                    result = runtime.construct("NaiveRAG", "qid", trajectory,
                        config=official.config(self.root / "weights"), rerun=True, dataset_type="LongMemEval")
            finally:
                os.chdir(old_cwd)
            backend = FakeMemory.created[-1]
            fidelity = official.validate_raw_entries(backend.entries, trajectory)
        self.assertEqual(len(backend.adds), 3)
        self.assertEqual([call.args for call in sleep.call_args_list], [(0.2,)] * 3)
        self.assertEqual(fidelity["raw_message_count"], 3)
        self.assertTrue(fidelity["exact_content_role_timestamp_match"])
        self.assertEqual(backend.closed, ["vectors"])
        self.assertIn("total_add_time", result)

    def test_fidelity_catches_duplicate_dropped_role_changed_or_timestamp_changed_messages(self):
        with fake_runtime() as runtime:
            trajectory, _ = self.dataset(runtime)[0]
        entries = [{"memory": content, "metadata": {"raw_role": role, "timestamp": timestamp}}
                   for (content, role, timestamp), count in official.expected_raw(trajectory).items()
                   for _ in range(count)]
        self.assertEqual(official.validate_raw_entries(entries, trajectory)["stored_entry_count"], 3)
        mutations = [entries[:-1], entries + [entries[-1]], deepcopy(entries), deepcopy(entries)]
        mutations[2][0]["metadata"]["raw_role"] = "user"
        mutations[3][0]["metadata"]["timestamp"] = "wrong"
        for changed in mutations:
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                official.validate_raw_entries(changed, trajectory)

    def test_closed_store_snapshot_requires_exact_finite_384_vectors_and_no_unread_page(self):
        def layer(points, offset=None):
            return SimpleNamespace(memory_layer=SimpleNamespace(collection_name="qid", vector_store=SimpleNamespace(
                client=SimpleNamespace(scroll=lambda **kwargs: (points, offset)))))
        def point(vector):
            return SimpleNamespace(model_dump=lambda **kwargs: {"id": "point", "vector": vector, "payload": {"data": "raw"}})
        self.assertEqual(len(official.vector_rows(layer([point([0.] * 384)]), 1)), 1)
        for points, offset in [([], None), ([point([0.] * 384)], "next"),
                               ([point([0.] * 383)], None), ([point([float("nan")] * 384)], None)]:
            with self.subTest(offset=offset), self.assertRaises(RuntimeError):
                official.vector_rows(layer(points, offset), 1)

    def test_backend_close_releases_main_telemetry_and_history_handles(self):
        backend = FakeMemory.from_config({"vector_store": {"config": {"collection_name": "qid"}}})
        official.close_layer(SimpleNamespace(memory_layer=backend))
        self.assertEqual(backend.closed, ["vectors", "telemetry", "history"])

    def test_no_network_blocks_connections_and_restores_original_functions_after_error(self):
        originals = socket.socket.connect, socket.socket.connect_ex, socket.create_connection
        with self.assertRaisesRegex(RuntimeError, "Network forbidden"):
            with official.no_network():
                socket.create_connection(("must-never-connect.invalid", 443))
        self.assertEqual((socket.socket.connect, socket.socket.connect_ex, socket.create_connection), originals)


if __name__ == "__main__":
    unittest.main()
