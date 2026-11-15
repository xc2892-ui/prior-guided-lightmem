"""Offline protocol tests for the two LoCoMo baselines.

Every transport is an httpx.MockTransport. The local model backend is a tiny
in-memory double; tokenizer doubles test formatting/overflow, not model fit.
"""
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from datetime import datetime
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import socket
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction"))
official = importlib.import_module("locomo_baselines_official")
worker = importlib.import_module("run_locomo_baseline_worker")
metering = importlib.import_module("api_meter")
gate = importlib.import_module("api_global_budget")
campaign = importlib.import_module("run_locomo_baseline_campaign")
VENDOR = ROOT / "vendor/LightMem"
PREP = ROOT / "artifacts/reproduction/locomo-baselines-preparation"
SNAP = PREP / "upstream-snap"
DATA = PREP / "locomo10.json"


class Encoding:
    # O(1) length counting keeps whole-conversation formatting tests cheap.
    # Real o200k fit is checked separately by the zero-API preflight artifact.
    def encode(self, text, **kwargs):
        return range((len(text) + 3) // 4)


def tiny_item():
    return {"sample_id": "fixture-conv", "conversation": {"speaker_a": "Alice", "speaker_b": "Bob",
        "session_1_date_time": "1:00 pm on 1 May, 2023",
        "session_1": [{"speaker": "Alice", "dia_id": "D1:1", "text": "EARLY_FIRST"},
                      {"speaker": "Bob", "dia_id": "D1:2", "text": "EARLY_LAST", "blip_caption": "BLIP_CANARY"}],
        "session_2_date_time": "2:00 pm on 2 May, 2023",
        "session_2": [{"speaker": "Bob", "dia_id": "D2:1", "text": "LATE_FIRST"},
                      {"speaker": "Alice", "dia_id": "D2:2", "text": "LATE_LAST"}]},
        "qa": [{"question": "Which item?", "answer": "PRIVATE-GOLD-CANARY", "evidence": ["PRIVATE-EVIDENCE"], "category": 1},
               {"question": "Forbidden adversarial", "answer": "PRIVATE-ADVERSARIAL", "category": 5}],
        "observation": {"PRIVATE-OBSERVATION": True}, "session_summary": {"PRIVATE-SUMMARY": True}}


class Progress:
    def __init__(self, *args, **kwargs): pass
    def update(self, count): pass
    def close(self): pass


class FakeMemory:
    stores = {}
    created = []
    @classmethod
    def from_config(cls, config):
        obj = cls()
        obj.collection_name = config["vector_store"]["config"]["collection_name"]
        obj.path = Path(config["vector_store"]["config"]["path"]).resolve()
        obj.path.mkdir(parents=True, exist_ok=True)
        (obj.path / "offline-store.txt").write_text("OFFLINE MODEL DOUBLE\n")
        obj.entries = cls.stores.setdefault(str(obj.path), [])
        obj.search_limits = []
        obj.vector_store = SimpleNamespace(client=SimpleNamespace(close=lambda: None, scroll=obj.scroll))
        obj._telemetry_vector_store = SimpleNamespace(client=SimpleNamespace(close=lambda: None))
        obj.db = SimpleNamespace(close=lambda: None)
        cls.created.append(obj)
        return obj
    def add(self, *, messages, user_id, infer, metadata):
        if infer is not False: raise AssertionError("Memory model inference was attempted")
        for m in messages:
            self.entries.append({"id": f"id-{len(self.entries)}", "memory": m["content"],
                "metadata": deepcopy(metadata), "role": "user", "user_id": user_id})
    def get_all(self, *, user_id, limit): return {"results": deepcopy(self.entries[:limit])}
    def search(self, *, query, user_id, limit):
        self.search_limits.append(limit)
        result = deepcopy(self.entries[:limit])
        for i, r in enumerate(result): r["score"] = 1 - i / 1000
        return {"results": result}
    def scroll(self, **kwargs):
        points = []
        for e in self.entries:
            value = {"id": e["id"], "vector": [0.] * 384,
                "payload": {**e["metadata"], "data": e["memory"], "role": "user", "user_id": e["user_id"]}}
            points.append(SimpleNamespace(model_dump=lambda value=value, **kw: value))
        return points, None


def token_counter(*args, **kwargs): return 1
class SelectTokenizerResponse(dict): pass


def predecessor_protocol(root, method):
    """Synthetic prerequisite fixture, never written to a real campaign."""
    required = 500 if method == "NaiveRAG" else 1540
    source = Path(root) / (method + "-OFFLINE-predecessor-result.json")
    receipt_path = Path(root) / (method + "-OFFLINE-predecessor-receipt.json")
    requirement = {"kind": "LME-S-NaiveRAG" if method == "NaiveRAG" else "LoCoMo-NaiveRAG",
        "required_config_hash": "OFFLINE-FIXTURE-PREDECESSOR", "required_QA": required,
        "required_requests": 2 * required, "completion_receipt": str(receipt_path)}
    completion = {"config_hash": requirement["required_config_hash"], "complete": True,
        "strict_raw_and_store_verification": True, "local_global_usage_cost_payload_and_score_chain_verified": True,
        "actual_QA": required, "actual_judged": required, "API_successful_requests": 2 * required}
    if not source.exists(): worker.write(source, completion)
    receipt = {"schema_version": 1, "kind": requirement["kind"], "config_hash": requirement["required_config_hash"],
        "verification": "strict_raw_store_source_ledger_chain", "completion": completion,
        "completion_sha256": worker.canonical(completion), "source_results_file": str(source),
        "source_results_sha256": worker.sha(source)}
    if not receipt_path.exists(): worker.write(receipt_path, receipt)
    return requirement


@contextmanager
def fake_runtime():
    """Compile real official definitions with only external backend imports stubbed."""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp).resolve() / "external_stub.py"
        source.write_text("# Explicit offline dependency fixture\n")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        dependency = {"mem0ai_version": "1.0.2", "memory_class_source_path": str(source),
            "memory_class_source_sha256": digest, "external_python_files": {str(source): digest},
            "package_versions": {}, "litellm_version": "1.75.9"}
        main = ModuleType("mem0.memory.main"); main.Memory = FakeMemory
        llm = ModuleType("litellm"); llm.token_counter = token_counter; llm.encoding = Encoding()
        llm_types = ModuleType("litellm.types.utils"); llm_types.SelectTokenizerResponse = SelectTokenizerResponse
        tokenizer = ModuleType("tokenizers"); tokenizer.Tokenizer = type("Tokenizer", (), {})
        modules = {"mem0": ModuleType("mem0"), "mem0.memory": ModuleType("mem0.memory"), "mem0.memory.main": main,
            "litellm": llm, "litellm.types": ModuleType("litellm.types"), "litellm.types.utils": llm_types,
            "tokenizers": tokenizer}
        original_getfile = official.inspect.getfile
        def getfile(value):
            return str(source) if value in (FakeMemory, token_counter, SelectTokenizerResponse) else original_getfile(value)
        FakeMemory.stores, FakeMemory.created = {}, []
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {"USE_GPT4O_CAPTION": "0"}), \
                patch.object(official.importlib.metadata, "version", side_effect=lambda n: "1.0.2" if n == "mem0ai" else "offline"), \
                patch.object(official, "dependency_proof", return_value=dependency), \
                patch.object(official.inspect, "getfile", side_effect=getfile), official.no_network():
            runtime = official.load_runtime(VENDOR, SNAP)
            runtime.namespace["tqdm"] = Progress
            yield runtime


class LoCoMoSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = official.load_data(DATA)
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def test_frozen_all10_categories1540_and_pilot0_remain_exact_without_adversarial_leak(self):
        self.assertEqual(len(self.data), 10)
        self.assertEqual(Counter(q["category"] for i in self.data for q in i["qa"]), official.CATEGORY_COUNTS)
        selected = [(i["sample_id"], j) for i in self.data for j, _ in official.selected_qa(i)]
        self.assertEqual(len(selected), len(set(selected)))
        self.assertEqual(len(selected), 1540)
        self.assertEqual(len(official.selected_qa(self.data[0])), 152)
        for method in ("NaiveRAG", "FullText"):
            self.assertEqual(official.settings(method)["QA_denominator"], 1540)
            self.assertEqual(official.settings(method)["paper_exclusions"], [])

    def test_single_speech_original_renderer_preserves_all5882_speakers_dates_captions_without_gold(self):
        renderer = official.load_renderer(SNAP, Encoding())
        records = [r for item in self.data for r in official.formatted_history(item, renderer)]
        self.assertEqual(len(records), 5882)
        self.assertEqual(sum(bool(r["blip_caption"]) for r in records), 1226)
        for r in records:
            self.assertIn(r["speaker"] + ' said, "' + r["raw_text"] + '"', r["rendered_content"])
            self.assertIn("DATE: " + r["raw_date"], r["rendered_content"])
            if r["BLIP_present"]: self.assertIn(str(r["blip_caption"]), r["rendered_content"])
        item = tiny_item(); before = deepcopy(item)
        result = official.formatted_history(item, renderer)
        self.assertEqual(item, before)
        self.assertNotIn("PRIVATE-", json.dumps(result))

    def test_whole_original_FullText_keeps_reverse_sessions_original_turn_order_all_messages_no_extra_models(self):
        item = tiny_item(); before = deepcopy(item)
        packet = official.render_full_context(item, SNAP, Encoding())
        text = packet["context"]
        self.assertLess(text.index("LATE_FIRST"), text.index("EARLY_FIRST"))
        self.assertLess(text.index("EARLY_FIRST"), text.index("EARLY_LAST"))
        self.assertLess(text.index("LATE_FIRST"), text.index("LATE_LAST"))
        self.assertIn("BLIP_CANARY", text)
        self.assertEqual(text.count("DATE: "), 2)
        self.assertEqual(packet["full_context_packets"], 1)
        self.assertEqual(packet["stored_speech_count"], 4)
        self.assertTrue(packet["no_truncation"])
        self.assertEqual(packet["context_sha256"], packet["reference_unbounded_sha256"])
        self.assertNotIn("PRIVATE-", text)
        self.assertEqual(item, before)
        total = sum(official.render_full_context(item, SNAP, Encoding())["raw_message_count"] for item in self.data)
        self.assertEqual(total, 5882)

    def test_single_and_whole_overflow_fail_instead_of_silently_truncating(self):
        huge = type("HugeEncoding", (), {"encode": lambda self, text: range(128000)})()
        renderer = official.load_renderer(SNAP, huge)
        with self.assertRaisesRegex(RuntimeError, "dropped/truncated"):
            renderer({"speaker": "Alice", "text": "cannot-fit"}, "date")
        with self.assertRaisesRegex(RuntimeError, "truncated"):
            official.render_full_context(tiny_item(), SNAP, huge)

    def test_actual_official_LoCoMo_Pydantic_conversion_and_preprocessor_do_not_drop_speeches(self):
        item = tiny_item(); path = self.root / "data.json"; path.write_text(json.dumps([item]))
        renderer = official.load_renderer(SNAP, Encoding())
        records = official.formatted_history(item, renderer)
        with fake_runtime() as runtime:
            trajectory, _ = runtime.Dataset.read_raw_data(str(path))[0]
            callback = official.preprocessor(records)
            output = [callback(message, session) for session in trajectory for message in session]
        self.assertEqual(len(output), 4)
        self.assertEqual([r["content"] for r in output], [r["rendered_content"] for r in records])
        self.assertEqual(Counter(callback.seen), Counter(r["dia_id"] for r in records))
        self.assertEqual([r["name"] for r in output], ["Alice", "Bob", "Bob", "Alice"])
        self.assertIn("BLIP_CANARY", output[1]["content"])  # Caption survives even without img_url.

    def test_native_flat_QA_and_JSON_judge_keep_gold_only_in_judge(self):
        item = tiny_item(); packet = official.render_full_context(item, SNAP, Encoding())
        retrieval = [{"used_content": packet["context"], "answer": "PRIVATE-GOLD-CANARY"}]
        messages = official.build_qa_messages(VENDOR, item["qa"][0]["question"], retrieval)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn(packet["context"], messages[1]["content"])
        self.assertNotIn("PRIVATE-", json.dumps(messages))
        judge = official.judge_prompt(VENDOR, "Which item?", "PRIVATE-GOLD-CANARY", "actual answer")
        self.assertIn("PRIVATE-GOLD-CANARY", judge)
        self.assertIn("actual answer", judge)
        self.assertIn("CORRECT", judge)
        self.assertTrue(official.parse_judge_label('{"label":"CORRECT"}'))
        self.assertFalse(official.parse_judge_label('{"label":"WRONG"}'))
        for bad in ('yes', '{"label":"incorrect"}', '{"label":true}', '{"label":[]}', '[]', '{}',
                    '{"label":"WRONG","label":"CORRECT"}'):
            with self.subTest(bad=bad), self.assertRaises((RuntimeError, ValueError)):
                official.parse_judge_label(bad)

    def test_FullText_construct_and_retrieve_are_pure_one_packet_all_text_without_incremental_sleep(self):
        item = tiny_item(); renderer = official.load_renderer(SNAP, Encoding())
        records = official.formatted_history(item, renderer)
        args = SimpleNamespace(method="FullText", snap_root=SNAP, official_root=VENDOR,
                               config_hash="fixture", expected_speech_count=4)
        folder = self.root / "history"; folder.mkdir(); state = {}
        original = official.render_full_context
        with patch.object(official, "render_full_context", side_effect=lambda item, snap: original(item, snap, Encoding())), \
                patch.object(official, "load_runtime", side_effect=AssertionError("FullText must not load model backend")), \
                patch.object(worker.time, "sleep", side_effect=AssertionError("No artificial FullText sleep")), official.no_network():
            result = worker.construct(args, item, None, records, None, folder, state)
            retrieved = worker.retrieve(args, item["qa"][0], state["layer"])
        self.assertEqual(result["stored_entry_count"], 1)
        self.assertEqual(result["stored_speech_count"], 4)
        self.assertEqual(result["sleep_seconds_scheduled"], 0)
        self.assertIsNone(result["official_total_add_time_seconds"])
        self.assertEqual(retrieved["retrieved_count"], 1)
        self.assertEqual(retrieved["top_k"], -1)
        self.assertEqual(retrieved["retrieved_memories"][0]["used_content"], state["layer"]["context"])
        worker.validate_snapshot(result["store_snapshot"])

    def test_official_NaiveRAG_construct_hook_preserves_every_speech_sleep_and_top60(self):
        item = tiny_item(); path = self.root / "data.json"; path.write_text(json.dumps([item]))
        renderer = official.load_renderer(SNAP, Encoding()); records = official.formatted_history(item, renderer)
        folder = self.root / "history"; folder.mkdir()
        args = SimpleNamespace(method="NaiveRAG", index=0, embedding_model=self.root / "weights", config_hash="fixture",
                               deadline_timestamp=10**12, official_root=VENDOR)
        with fake_runtime() as runtime:
            trajectory, _ = runtime.Dataset.read_raw_data(str(path))[0]
            with patch.object(worker.time, "sleep") as sleep:
                result = worker.construct(args, item, trajectory, records, runtime, folder, {})
            cfg = official.config("NaiveRAG", args.embedding_model)
            cfg.update(user_id=result["user_id"], save_dir=result["store_path"])
            layer = runtime.Layers["NaiveRAG"](runtime.Configs["NaiveRAG"](**cfg))
            worker.retrieve(args, item["qa"][0], layer)
            self.assertEqual(layer.memory_layer.search_limits, [60])
        self.assertEqual([c.args for c in sleep.call_args_list], [(0.2,)] * 4)
        self.assertEqual(result["raw_message_count"], result["stored_entry_count"])
        self.assertTrue(result["exact_rendered_content_match"])
        worker.validate_snapshot(result["store_snapshot"])


class LoCoMoTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.data = official.load_data(DATA)
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.requests = []
        self.plans = {}
        self.key = "sk-OFFLINE-FAKE-KEY-NOT-A-REAL-CREDENTIAL"
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": self.key})
        self.env.start(); self.addCleanup(self.env.stop)
        self.encoder = patch("tiktoken.get_encoding", return_value=Encoding())
        self.encoder.start(); self.addCleanup(self.encoder.stop)
        original = httpx.Client.__init__
        test = self
        def initialize(client, *pos, **kwargs):
            kwargs["transport"] = httpx.MockTransport(test.handle)
            return original(client, *pos, **kwargs)
        self.transport = patch.object(httpx.Client, "__init__", initialize)
        self.transport.start(); self.addCleanup(self.transport.stop)

    def handle(self, request):
        body = json.loads(request.content); self.requests.append(body)
        text = '{"label":"CORRECT"}' if body["max_tokens"] == 256 else "offline answer"
        return httpx.Response(200, json={"id": f"chatcmpl-fixture-{len(self.requests)}", "object": "chat.completion", "created": 1,
            "model": official.MODEL, "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                      "prompt_tokens_details": {"cached_tokens": 0}}},
            headers={"x-request-id": f"req-fixture-{len(self.requests)}"})

    def args(self, method, index=0):
        phase = self.root / method
        return SimpleNamespace(method=method, root=self.root, phase_root=phase, data=DATA,
            index=index, job_id=f"h{index:02d}", config_hash="fixture-config-" + method,
            deadline_utc="2099-01-01T00:00:00Z", api_cap_usd=official.CAPS[method],
            snap_root=SNAP, official_root=VENDOR, embedding_model=self.root / "weights")

    def execute(self, method, *, index=0):
        args = self.args(method, index)
        os.environ.update(HW3_GLOBAL_API_LEDGER=str(args.phase_root / "global_api_budget.sqlite"),
                          HW3_GLOBAL_API_CAP_USD=str(official.CAPS[method]))
        job = {"job_id": args.job_id, "index": index, "sample_id": self.data[index]["sample_id"],
               "qa_indices": [i for i, _ in official.selected_qa(self.data[index])]}
        def fast_admission(pacer, deadline):
            # Actual shared schema/counter, but no wall-clock wait in MockSDK tests.
            with sqlite3.connect(pacer.path) as db:
                db.execute("UPDATE pacing SET admitted=admitted+1 WHERE id=1")
            return 0
        with fake_runtime() as runtime, patch.object(official, "load_runtime", return_value=runtime) as load_runtime, \
                patch.object(worker.QAPacer, "wait", fast_admission), \
                patch.object(worker.time, "sleep"), patch.object(worker.signal, "signal"), \
                patch.object(worker.signal, "setitimer"), redirect_stdout(io.StringIO()):
            plan = {"config_hash": args.config_hash,
                "protocol": {"method": method, "scientific_settings": official.settings(method),
                    "paths": {"phase_root": str(args.phase_root), "root": str(args.root),
                              "official_root": str(VENDOR), "snap_root": str(SNAP)},
                    "budget": {"ledger": str(args.phase_root / "global_api_budget.sqlite"), "cap_usd": official.CAPS[method]},
                    "dependency_provenance": runtime.dependency, "official_source_proof": runtime.source_proof,
                    "comparison_limitations": [], "prerequisite": predecessor_protocol(self.root, method)},
                "jobs": {f"h{i:02d}": {"job_id": f"h{i:02d}", "index": i, "sample_id": item["sample_id"],
                         "qa_indices": [j for j, _ in official.selected_qa(item)]} for i, item in enumerate(self.data)}}
            self.plans[method] = plan
            worker.execute(args, plan, job)
            if method == "FullText": load_runtime.assert_not_called()
            # Source/dependency byte freezes are separately tested with a real
            # frozen plan below. This SDK fixture uses synthetic config names.
            with patch.object(campaign, "check_sources"):
                strict = campaign.collect_phase(plan, self.data, mode="pilot", require_complete=True, verify_payloads=True)
            self.assertTrue(strict["strict_raw_and_store_verification"])
            self.assertTrue(strict["local_global_usage_cost_payload_and_score_chain_verified"])
        return args

    def test_both_real_SDK_mock_pilots_cover_all152_QA_and304_calls_each_shared5_or15cap(self):
        old_prepare, old_settle = metering.APIMeter.prepare, metering.APIMeter.settle
        forwarding = Counter()
        def prepare(instance, *args, **kwargs):
            forwarding["prepare"] += 1
            return old_prepare(instance, *args, **kwargs)
        def settle(instance, *args, **kwargs):
            forwarding["settle"] += 1
            return old_settle(instance, *args, **kwargs)
        for method in ("NaiveRAG", "FullText"):
            with self.subTest(method=method), patch.object(metering.APIMeter, "prepare", prepare), patch.object(metering.APIMeter, "settle", settle):
                before = len(self.requests); args = self.execute(method)
                self.assertEqual(len(self.requests) - before, 304)
                job_root = args.phase_root / "jobs/h00"
                result = worker.read(job_root / "result.json")
                self.assertEqual((result["actual_QA"], result["actual_judged"]), (152, 152))
                self.assertEqual(result["completed_qa_indices"], [i for i, _ in official.selected_qa(self.data[0])])
                ledger = worker.read(job_root / "api_usage.json")["entries"]
                summary = gate.read_summary(args.phase_root / "global_api_budget.sqlite")
                self.assertEqual((summary["successful_requests"], summary["unknown_requests"], summary["in_flight_requests"]), (304, 0, 0))
                self.assertEqual(summary["budget_usd"], official.CAPS[method])
                self.assertAlmostEqual(summary["spent_usd"], sum(r["actual_nusd"] for r in ledger) / 1e9)
                self.assertEqual(Counter(r["stage"] for r in ledger), {"qa": 152, "judge": 152})
                self.assertEqual(len(list((job_root / "responses").glob("*.json"))), 304)
                self.assertEqual(len(list((job_root / "requests").glob("*.json.gz"))), 304)
                folder = worker.history_directory(args.phase_root, self.data[0]["sample_id"])
                self.assertEqual(len(list((folder / "qas").iterdir())), 152)
                for i, qa in official.selected_qa(self.data[0]):
                    qfolder = folder / "qas" / f"{i:05d}"
                    retrieved = worker.read(qfolder / "retrieve.json")["result"]
                    self.assertEqual(retrieved["retrieved_count"], 60 if method == "NaiveRAG" else 1)
                    self.assertEqual(worker.read(qfolder / "judge.json")["result"]["correct"], True)
                with self.assertRaisesRegex(RuntimeError, "Existing job artifacts"):
                    self.execute(method)
                self.assertEqual(len(self.requests) - before, 304)
        self.assertEqual(forwarding, {"prepare": 608, "settle": 608})
        for body in self.requests:
            self.assertEqual((body["model"], body["n"], body["temperature"], body["stream"]), (official.MODEL, 1, 0, False))
            self.assertIn(body["max_tokens"], (800, 256))
            if body["max_tokens"] == 256:
                self.assertEqual(body["response_format"], {"type": "json_object"})
                self.assertEqual([m["role"] for m in body["messages"]], ["user"])
            else:
                self.assertNotIn("response_format", body)
                self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])

    def test_unknown_timeout_one_attempt_is_carried_and_existing_history_cannot_replay(self):
        attempts = []
        def fail(request):
            attempts.append(request)
            raise httpx.ReadTimeout("PRIVATE EXCEPTION " + self.key, request=request)
        self.handle = fail
        with self.assertRaises(metering.MeteringError) as caught: self.execute("FullText")
        self.assertNotIn(self.key, str(caught.exception)); self.assertEqual(len(attempts), 1)
        summary = gate.read_summary(self.args("FullText").phase_root / "global_api_budget.sqlite")
        self.assertEqual(summary["unknown_requests"], 1); self.assertGreater(summary["unknown_reserved_usd"], 0)
        with self.assertRaises(RuntimeError): self.execute("FullText")
        self.assertEqual(len(attempts), 1)
        path = self.args("FullText").phase_root / "jobs/h00/status.json"
        self.assertNotIn(self.key, path.read_text())
        self.assertEqual(worker.read(path)["status"], "infra_failure")

    def test_invalid_JSON_judge_keeps_both_real_mock_charges_and_fails_without_false_label(self):
        original = self.handle
        def bad_judge(request):
            response = original(request)
            if json.loads(request.content)["max_tokens"] == 256:
                body = json.loads(response.content)
                body["choices"][0]["message"]["content"] = '{"label":"MAYBE"}'
                return httpx.Response(200, json=body, headers=response.headers)
            return response
        self.handle = bad_judge
        with self.assertRaises(RuntimeError): self.execute("FullText")
        self.assertEqual(len(self.requests), 2)
        args = self.args("FullText")
        summary = gate.read_summary(args.phase_root / "global_api_budget.sqlite")
        self.assertEqual((summary["successful_requests"], summary["unknown_requests"]), (2, 0))
        folder = worker.history_directory(args.phase_root, self.data[0]["sample_id"])
        qa_index = official.selected_qa(self.data[0])[0][0]
        record = worker.read(folder / "qas" / f"{qa_index:05d}" / "judge.json")
        self.assertEqual(record["status"], "infra_failure")
        self.assertNotIn("result", record)


class LoCoMoPacingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_distinct_worker_objects_and_pilot_full_share_same_SQLite_start_interval(self):
        clock = [1000.]
        interval = 10
        one = worker.QAPacer(self.root / "pacing.sqlite", interval)
        two = worker.QAPacer(self.root / "pacing.sqlite", interval)
        def sleep(seconds): clock[0] += max(.001, seconds)
        with patch.object(worker.time, "time", side_effect=lambda: clock[0]), \
                patch.object(worker.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(worker.time, "sleep", side_effect=sleep):
            one.wait(10000); first = clock[0]
            two.wait(10000); second = clock[0]
            worker.QAPacer(self.root / "pacing.sqlite", interval).wait(10000); third = clock[0]
        self.assertGreaterEqual(second - first, interval)
        self.assertGreaterEqual(third - second, interval)

    def test_pacer_rechecks_deadline_after_wait_instead_of_late_API_admission(self):
        clock = [1000.]
        pacer = worker.QAPacer(self.root / "pacing.sqlite", 15)
        def sleep(seconds): clock[0] += 20
        with patch.object(worker.time, "time", side_effect=lambda: clock[0]), \
                patch.object(worker.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(worker.time, "sleep", side_effect=sleep):
            pacer.wait(1320)
            with self.assertRaises(TimeoutError): pacer.wait(1320)

    def test_predecessor_full_coverage_and_settled_billing_are_required_not_an_accuracy_threshold(self):
        for method in ("NaiveRAG", "FullText"):
            requirement = predecessor_protocol(self.root, method)
            protocol = {"prerequisite": requirement}
            self.assertEqual(worker.validate_prerequisite(protocol)["kind"], requirement["kind"])
            source = Path(worker.read(requirement["completion_receipt"])["source_results_file"])
            result = worker.read(source); result["actual_judged"] -= 1
            worker.write(source, result)
            with self.assertRaisesRegex(RuntimeError, "bytes changed"):
                worker.validate_prerequisite(protocol)


class LoCoMoCampaignTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve() / "new-project"
        (self.root / "reproduction").mkdir(parents=True)
        for name in campaign.SOURCE_FILES:
            shutil.copyfile(ROOT / "reproduction" / name, self.root / "reproduction" / name)
        self.backend = fake_runtime(); self.runtime = self.backend.__enter__()
        self.addCleanup(lambda: self.backend.__exit__(None, None, None))
        dep_path = self.root / "artifacts/dependencies.json"
        worker.write(dep_path, self.runtime.dependency)
        embedding = self.root / "weights"; embedding.mkdir()
        (embedding / "model.safetensors").write_bytes(b"OFFLINE-NOT-MODEL")
        self.args = SimpleNamespace(root=self.root, workflow_root=self.root / "artifacts/workflow", data=DATA,
            official_root=VENDOR, snap_root=SNAP, embedding_model=embedding, dependency_proof=dep_path,
            python=Path(sys.executable), lme_phase_root=self.root / "LME-MUST-NOT-RUN",
            deadline_utc="2099-01-01T00:00:00Z", mode="run")
        self.workflow, self.plans, self.data = campaign.build_workflow(self.args)

    def test_read_only_pair_plan_exact1540_per_method3080_calls_and_no_pilot_repetition(self):
        self.assertFalse(self.args.workflow_root.exists())
        self.assertEqual(self.workflow["new_cumulative_API_caps_usd"], 20)
        self.assertEqual(self.workflow["sequence"][0], "LME-S-NaiveRAG-strict500")
        for method, plan in self.plans.items():
            jobs = plan["jobs"]
            ids = [(j["sample_id"], q) for j in jobs.values() for q in j["qa_indices"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(ids), 1540)
            self.assertEqual(len(jobs["h00"]["qa_indices"]), 152)
            self.assertEqual(sum(len(j["qa_indices"]) for j in jobs.values() if j["mode"] == "full"), 1388)
            self.assertEqual(plan["protocol"]["budget"]["cap_usd"], 5 if method == "NaiveRAG" else 15)
            self.assertEqual(plan["protocol"]["pilot_policy"]["accuracy_threshold"], None)
            result = campaign.collect_phase(plan, self.data)
            self.assertEqual(result["final_fixed_denominator"], 1540)
            self.assertIsNone(result["accuracy"])
            self.assertEqual(len(result["missing_ids"]), 1540)

    def test_all6_source_and_embedding_hashes_refuse_drift_and_old_roots(self):
        campaign.freeze_workflow(self.workflow, self.plans)
        for plan in self.plans.values(): campaign.check_sources(plan)
        model = self.args.embedding_model / "model.safetensors"
        model.write_bytes(b"UNREVIEWED-WEIGHTS")
        with self.assertRaisesRegex(campaign.CampaignError, "embedding_asset_changed"):
            campaign.check_sources(self.plans["NaiveRAG"])
        changed = SimpleNamespace(**vars(self.args)); changed.root = Path("/workspace/hw3-naiverag-lme")
        with self.assertRaisesRegex(campaign.CampaignError, "isolated"):
            campaign.build_plan(changed, "NaiveRAG")

    def test_mechanical_pilot_acceptance_uses_integrity_and_actual_coverage_not_accuracy(self):
        plan = self.plans["NaiveRAG"]
        valid = {"config_hash": plan["config_hash"], "complete": True,
            "strict_raw_and_store_verification": True, "local_global_usage_cost_payload_and_score_chain_verified": True,
            "actual_QA": 152, "actual_judged": 152, "API_successful_requests": 304, "correct": 0, "accuracy": 0.0}
        with patch.object(campaign, "collect_phase", return_value=valid):
            review, _ = campaign.mechanical_pilot_review(plan, self.data)
        self.assertEqual(review["status"], "reviewed_passed")
        self.assertIs(review["acceptance_uses_accuracy"], False)
        valid["actual_judged"] = 151
        with patch.object(campaign, "collect_phase", return_value=valid), self.assertRaises(campaign.CampaignError):
            campaign.mechanical_pilot_review(plan, self.data)

    def test_existing_workflow_execution_and_failed_LME_prerequisite_block_new_admissions(self):
        campaign.freeze_workflow(self.workflow, self.plans)
        worker.write(self.args.workflow_root / "status.json", {"status": "unknown"})
        with self.assertRaisesRegex(campaign.CampaignError, "no_automatic_replay"):
            campaign.Controller(self.args, self.workflow, self.plans, self.data, gate)
        worker.write(self.args.lme_phase_root / "status.json", {"status": "infra_failure", "config_hash": campaign.LME_CONFIG})
        with patch.object(campaign.subprocess, "run") as spawn, self.assertRaisesRegex(campaign.CampaignError, "failed_no_new_admissions"):
            campaign.verify_lme_predecessor(self.workflow)
        spawn.assert_not_called()

    def test_automatic_sequence_waits_for_LME_then_reviews_each_whole_pilot_before_remaining9(self):
        campaign.freeze_workflow(self.workflow, self.plans)
        runtime = campaign.Controller(self.args, self.workflow, self.plans, self.data, gate)
        events = []
        def jobs(plan, jobs):
            mode = "pilot" if jobs[0]["index"] == 0 else "full"
            self.assertEqual([j["index"] for j in jobs], [0] if mode == "pilot" else list(range(1, 10)))
            events.append((plan["protocol"]["method"], mode))
        def completion(plan, target):
            return {"config_hash": plan["config_hash"], "complete": True,
                "strict_raw_and_store_verification": True, "local_global_usage_cost_payload_and_score_chain_verified": True,
                "actual_QA": target, "actual_judged": target, "API_successful_requests": 2 * target,
                "API_actual_usd": 0, "API_actual_nusd": 0, "correct": 0}
        def review(plan, data):
            events.append((plan["protocol"]["method"], "review"))
            return {"status": "reviewed_passed", "acceptance_uses_accuracy": False}, completion(plan, 152)
        with patch.object(campaign, "wait_for_lme", side_effect=lambda *args: events.append(("LME", "strict500"))), \
                patch.object(runtime, "execute_jobs", side_effect=jobs), \
                patch.object(campaign, "mechanical_pilot_review", side_effect=review), \
                patch.object(campaign, "collect_phase", side_effect=lambda plan, data, **kw: completion(plan, 1540)):
            self.assertEqual(runtime.run(), 0)
        self.assertEqual(events, [("LME", "strict500"), ("NaiveRAG", "pilot"), ("NaiveRAG", "review"),
            ("NaiveRAG", "full"), ("FullText", "pilot"), ("FullText", "review"), ("FullText", "full")])
        self.assertTrue(campaign.read(self.args.workflow_root / "results.json")["complete_both_baselines"])

    def test_failed_worker_closes_gate_drains_group_and_blocks_FullText_and_automatic_restart(self):
        campaign.freeze_workflow(self.workflow, self.plans)
        runtime = campaign.Controller(self.args, self.workflow, self.plans, self.data, gate)
        process = SimpleNamespace(pid=98765, poll=lambda: 17, wait=lambda: 17)
        handle = io.StringIO()
        def fail(plan, jobs):
            runtime.active["NaiveRAG:h00"] = (process, handle)
            runtime.state["jobs"]["NaiveRAG:h00"] = {"status": "infra_failure", "returncode": 17}
            raise campaign.CampaignError("offline worker failure")
        with patch.object(campaign, "wait_for_lme"), patch.object(runtime, "execute_jobs", side_effect=fail), \
                patch.object(campaign.os, "killpg") as kill:
            self.assertEqual(runtime.run(), 2)
        self.assertEqual([c.args[1] for c in kill.call_args_list], [campaign.signal.SIGTERM, campaign.signal.SIGKILL])
        self.assertTrue(handle.closed)
        self.assertIsNotNone(gate.read_summary(Path(self.plans["NaiveRAG"]["protocol"]["budget"]["ledger"]))["hard_stop_reason"])
        self.assertFalse(Path(self.plans["FullText"]["protocol"]["budget"]["ledger"]).exists())
        with self.assertRaisesRegex(campaign.CampaignError, "no_automatic_replay"):
            campaign.Controller(self.args, self.workflow, self.plans, self.data, gate)


if __name__ == "__main__":
    unittest.main()
