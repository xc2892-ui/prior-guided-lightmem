"""Offline LoCoMo protocol/recovery tests: no SDK, network, GPU, or credentials."""
import copy
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("locomo_runner", ROOT / "reproduction/run_locomo.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@contextmanager
def no_op_stage(name):
    yield


@contextmanager
def fake_meter(path, budget):
    yield SimpleNamespace(assert_healthy=lambda: None,
                          summary=lambda: {"spent_usd": .012, "by_stage": {"post-judge": {"actual_usd": .002}}})


FAKE_METER = SimpleNamespace(stage=no_op_stage, metered_openai=fake_meter)


def row(sid="conv-test"):
    return {"sample_id": sid,
            "conversation": {"speaker_a": "Alice", "speaker_b": "Bob",
                "session_1_date_time": "1:56 pm on 8 May, 2023",
                "session_1": [{"speaker": "Alice", "text": "A first observation", "blip_caption": "a red tree"},
                              {"speaker": "Bob", "text": "A second observation"}]},
            "observation": "FORBIDDEN_OBSERVATION", "session_summary": "FORBIDDEN_SUMMARY",
            "qa": [{"question": "FORBIDDEN_QUESTION", "answer": "FORBIDDEN_GOLD", "evidence": ["FORBIDDEN_EVIDENCE"], "category": 1},
                   {"question": "Another question", "answer": 2023, "category": 2},
                   {"question": "Adversarial question", "adversarial_answer": "unused", "category": 5}]}


def completion(text="answer", reason="stop"):
    return SimpleNamespace(model="gpt-4o-mini-2024-07-18", _request_id="request-test",
        choices=[SimpleNamespace(finish_reason=reason, message=SimpleNamespace(content=text))])


class LoCoMoRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data.json"
        self.data.write_text(json.dumps([row("a"), row("b")]))
        self.output = self.root / "output"

    def tearDown(self):
        self.temp.cleanup()

    def argv(self, *extra):
        return ["--data", str(self.data), "--r", ".7", "--th", "768",
                "--llmlingua-model", "/fake/compressor", "--embedding-model", "/fake/embedder",
                "--output", str(self.output), *extra]

    def test_full_history_two_speakers_caption_timestamp_flush_no_gold(self):
        item = row()
        original = copy.deepcopy(item)
        turns, audit = runner.history_turns(item["conversation"])
        self.assertEqual(item, original)
        self.assertNotIn("FORBIDDEN", json.dumps(turns))
        self.assertEqual([pair[0][0]["speaker_name"] for pair in turns], ["Alice", "Bob"])
        self.assertIn("(image description: a red tree)", turns[0][0][0]["content"])
        self.assertEqual(turns[0][0][0]["time_stamp"], "2023-05-08 13:56:00")
        self.assertEqual([final for _, final in turns], [False, True])
        self.assertTrue(all(pair[1]["content"] == "" and pair[1]["role"] == "assistant" for pair, _ in turns))
        self.assertEqual(audit["speech_turns"], 2)
        self.assertEqual(audit["image_captions"], 1)

    def test_numeric_session_order_and_empty_final_session_failure(self):
        conv = row()["conversation"]
        conv["session_10"] = [{"speaker": "Alice", "text": "ten"}]
        conv["session_10_date_time"] = conv["session_1_date_time"]
        conv["session_2"] = [{"speaker": "Bob", "text": "two"}]
        conv["session_2_date_time"] = conv["session_1_date_time"]
        turns, _ = runner.history_turns(conv)
        self.assertEqual([p[0]["content"] for p, _ in turns][-2:], ["two", "ten"])
        conv["session_10"] = []
        with self.assertRaises(runner.InfraFailure):
            runner.history_turns(conv)

    def test_adversarial_excluded_selection_explicit_dataset_order(self):
        data = runner.load_dataset(self.data)
        self.assertEqual([i for i, _ in runner.selected_qa(data[0])], [0, 1])
        self.assertEqual([x["sample_id"] for _, x in runner.select_histories(data, ["b,a"])], ["a", "b"])
        for ids in (["missing"], ["a,a"]):
            with self.assertRaises(ValueError):
                runner.select_histories(data, ids)
        with self.assertRaises(ValueError):
            runner.main(self.argv())

    def test_inspect_no_sdk_no_api_and_selection_expands_same_protocol(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(runner.main(self.argv("--limit", "1", "--qa-limit", "1")), 0)
            first = runner.read_json(self.output / "protocol.json")["config_hash"]
            self.assertEqual(runner.main(self.argv("--all-histories")), 0)
        record = runner.read_json(self.output / "protocol.json")
        self.assertEqual(first, record["config_hash"])
        self.assertEqual(len(list((self.output / "selections").glob("*.json"))), 2)
        self.assertFalse(record["protocol"]["frozen_official_release"])
        self.assertFalse((self.output / "api_usage.json").exists())

    def test_config_and_ast_prompts_are_locomo_not_lme_or_structmem(self):
        args = runner.parser().parse_args(self.argv("--limit", "1"))
        cfg = runner.memory_config(args, self.root / "store", "same_speaker_collection")
        self.assertEqual(cfg["extraction_mode"], "flat")
        self.assertEqual(cfg["messages_use"], "user_only")
        self.assertEqual(cfg["pre_compressor"]["configs"]["compress_config"]["rate"], .7)
        self.assertEqual(cfg["memory_manager"]["configs"]["top_p"], .1)
        self.assertNotIn("api_key", json.dumps(cfg))
        helpers = runner.official_components(runner.DEFAULT_VENDOR)
        self.assertIn("image description", helpers["METADATA_GENERATE_PROMPT_locomo"])
        self.assertIn("speaker_1_memories", helpers["ANSWER_PROMPT"])
        self.assertIn("Gold answer:", helpers["ACCURACY_PROMPT"])

    def test_strict_judge_labels_json_duplicates_and_length_fail(self):
        helpers = runner.official_components(runner.DEFAULT_VENDOR)
        extract = helpers["extract_json"]
        self.assertEqual(runner.strict_label('```json\n{"label":"CORRECT"}\n```', extract), "CORRECT")
        self.assertEqual(runner.strict_label('{"label":"WRONG"}', extract), "WRONG")
        for raw in ('yes', '{"label":"correct"}', '{"label":"CORRECT","label":"WRONG"}', '{"label":true}', '{"label":[]}'):
            with self.assertRaises(runner.InfraFailure):
                runner.strict_label(raw, extract)
        self.assertEqual(runner.completion_text(completion()), "answer")
        for response in (completion(reason="length"), completion(reason="content_filter"), completion(text="")):
            with self.assertRaises(runner.InfraFailure):
                runner.completion_text(response)

    def test_explicit_output_caps_and_original_message_roles(self):
        captured = []
        class Client:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
            def create(self, **kwargs):
                captured.append(kwargs)
                return completion('{"label":"CORRECT"}')
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
        args = runner.parser().parse_args(self.argv("--limit", "1"))
        with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=Client)}):
            runner.call_chat(args, [{"role": "system", "content": "official QA"}])
            runner.call_chat(args, [{"role": "user", "content": "official judge"}], judge=True)
        self.assertEqual([call["max_tokens"] for call in captured], [16384, 16384])
        self.assertNotIn("top_p", captured[0])
        self.assertNotIn("response_format", captured[0])
        self.assertEqual(captured[1]["response_format"], {"type": "json_object"})

    def test_clone_closed_snapshot_rejects_changed_store(self):
        folder = self.root / "sample"
        (folder / "pre_store").mkdir(parents=True)
        (folder / "pre_store" / "payload").write_text("original")
        runner.write_json(folder / "pre_entries.json", ["entry"])
        runner.write_json(folder / "construct.json", {"config_hash": "hash", "status": "complete",
            "result": {"pre_entries_sha256": runner.sha256_file(folder / "pre_entries.json")}})
        with patch.dict(sys.modules, {"api_meter": FAKE_METER}):
            runner.run_stage(folder, "snapshot-pre", "hash", lambda: runner.snapshot_pre(folder, "hash"))
        (folder / "pre_store" / "payload").write_text("changed")
        with self.assertRaises(runner.InfraFailure):
            runner.clone_post(folder, "hash")
        (folder / "pre_store" / "payload").write_text("original")
        runner.clone_post(folder, "hash")
        self.assertEqual((folder / "post_store" / "payload").read_text(), "original")
        with self.assertRaises(runner.InfraFailure):
            runner.clone_post(folder, "hash")

    def test_question_resume_completed_child_no_unknown_replay(self):
        folder, calls = self.root / "sample", []
        items = runner.selected_qa(row())
        with patch.dict(sys.modules, {"api_meter": FAKE_METER}):
            runner.run_resumable_phase(folder, "post-qa", "hash", items[:1],
                lambda i, q, f: calls.append(i) or {"response": "answer"}, assert_healthy=lambda: None)
            runner.run_resumable_phase(folder, "post-qa", "hash", items,
                lambda i, q, f: calls.append(i) or {"response": "answer"}, assert_healthy=lambda: None)
            self.assertEqual(calls, [0, 1])
            failed = self.root / "failed"
            def interrupt(i, q, f):
                calls.append("uncertain")
                raise RuntimeError("provider credential must not enter artifacts")
            with self.assertRaises(RuntimeError):
                runner.run_resumable_phase(failed, "post-qa", "hash", items, interrupt, assert_healthy=lambda: None)
            before = list(calls)
            with self.assertRaises(runner.InfraFailure):
                runner.run_resumable_phase(failed, "post-qa", "hash", items, interrupt, assert_healthy=lambda: None)
            self.assertEqual(calls, before)
            self.assertNotIn("credential", json.dumps(runner.read_json(failed / "post-qa.json")))

    def test_exact_full_denominator_is_not_reduced_by_failed_history(self):
        data = [row("a"), row("b")]
        folder = runner.history_directory(self.output, "a")
        runner.write_json(folder / "construct.json", {"config_hash": "hash", "status": "infra_failure"})
        result = runner.aggregate(self.output, list(enumerate(data)), data, "hash")
        self.assertEqual(result["target_denominator"], 4)
        self.assertEqual(result["categories"]["1"]["target_denominator"], 2)
        self.assertEqual(result["judged"], 0)
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["paper_target_denominator"], 1540)
        self.assertEqual(len(result["pending_qa"]), 4)

    def test_full_1540_denominator_and_all_four_categories(self):
        histories = [row(f"conv-{i}") for i in range(10)]
        for item in histories:
            item["qa"] = []
        index = 0
        for category, count in runner.CATEGORY_COUNTS.items():
            for _ in range(count):
                histories[index % 10]["qa"].append({"question": "test", "answer": "test", "category": category})
                index += 1
        result = runner.aggregate(self.output, list(enumerate(histories)), histories, "hash")
        self.assertEqual(result["selected_histories"], 10)
        self.assertEqual(result["target_denominator"], 1540)
        self.assertEqual(len(result["pending_qa"]), 1540)
        self.assertEqual({int(k): v["target_denominator"] for k, v in result["categories"].items()},
                         {1: 282, 2: 321, 3: 96, 4: 841})
        self.assertIsNone(result["accuracy"])

    def test_offline_aggregate_retains_actual_judge_cost_and_unknown_charge(self):
        self.output.mkdir()
        runner.write_json(self.output / "api_usage.json", {"entries": [
            {"stage": "post-qa", "status": "success", "actual_nusd": 1_000_000,
             "usage": {"prompt_tokens": 100, "completion_tokens": 10}},
            {"stage": "post-judge", "status": "success", "actual_nusd": 500_000,
             "usage": {"prompt_tokens": 50, "completion_tokens": 5}},
            {"stage": "post-judge", "status": "unknown", "reserved_nusd": 10_000_000}]})
        data = [row("a")]
        result = runner.aggregate(self.output, list(enumerate(data)), data, "hash")
        usage = result["actual_api_usage_including_judge"]
        self.assertEqual(usage["spent_usd"], .0015)
        self.assertEqual(usage["by_stage"]["post-judge"]["actual_usd"], .0005)
        self.assertEqual(usage["unknown_reserved_usd"], .01)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy not installed")
    def test_official_combined_top60_vector_order_and_system_prompt(self):
        helpers = runner.official_components(runner.DEFAULT_VENDOR, retrieval=True)
        vector = [1.] + [0.] * 383
        embedder = SimpleNamespace(embed=lambda question: vector)
        entries = [{"id": str(i), "vector": [1. - i * .001, i * .001] + [0.] * 382,
                    "payload": {"speaker_name": "Alice" if i % 2 == 0 else "Bob",
                                "memory": f"fact-{i}", "time_stamp": "2023-05-08T13:56:00.000", "weekday": "Mon"}}
                   for i in range(70)]
        result = runner.retrieve_question(row()["qa"][0], entries, helpers["VectorRetriever"](embedder), helpers)
        self.assertEqual(result["retrieval_count"], 60)
        self.assertEqual([entry["id"] for entry in result["retrieved_entries"]], [str(i) for i in range(60)])
        self.assertEqual(result["speaker_distribution"], {"Alice": 30, "Bob": 30})
        self.assertEqual(result["messages"][0]["role"], "system")
        self.assertIn("Memory recorded on: 08 May 2023", result["messages"][0]["content"])
        self.assertNotIn("FORBIDDEN_GOLD", result["messages"][0]["content"])

    def test_open_wrapper_restores_shared_config_and_rejects_length(self):
        args = runner.parser().parse_args(self.argv("--limit", "1"))
        original = runner.common.memory_config
        captures = []
        @contextmanager
        def context(args, store, collection, construction=False):
            captures.append(runner.common.memory_config(args, store, collection))
            resource = SimpleNamespace(create=lambda **kwargs: completion(reason="length"))
            memory = SimpleNamespace(manager=SimpleNamespace(client=SimpleNamespace(chat=SimpleNamespace(completions=resource))),
                config=SimpleNamespace(extraction_mode="flat", messages_use="user_only"),
                shortmem_buffer_manager=SimpleNamespace(max_tokens=768),
                compressor=SimpleNamespace(config=SimpleNamespace(compress_config={"rate": .7})))
            yield memory, []
        with patch.object(runner.common, "opened_memory", context):
            with self.assertRaises(runner.InfraFailure):
                with runner.opened_memory(args, self.root / "store", "collection", construction=True) as (memory, failures):
                    memory.manager.client.chat.completions.create()
        self.assertIs(runner.common.memory_config, original)
        self.assertEqual(captures[0]["extraction_mode"], "flat")

    def test_construction_custom_prompt_shared_history_and_no_rebuild(self):
        args = runner.parser().parse_args(self.argv("--limit", "1"))
        turns, audit = runner.history_turns(row()["conversation"])
        folder, calls = self.root / "construct", []
        closed = []
        @contextmanager
        def memory_context(args, store, collection, construction=False):
            store.mkdir(parents=True)
            (store / "payload").write_text("closed on exit")
            memory = SimpleNamespace(add_memory=lambda **kwargs: calls.append(kwargs), token_stats={},
                embedding_retriever=SimpleNamespace(get_all=lambda: [{"entry": "one"}]),
                compressor=SimpleNamespace(config=SimpleNamespace(compress_config={"rate": .7})),
                shortmem_buffer_manager=SimpleNamespace(max_tokens=768))
            yield memory, []
            closed.append(True)
        with patch.object(runner, "opened_memory", memory_context):
            result = runner.construct(args, folder, "one_collection", turns, audit,
                                      {"METADATA_GENERATE_PROMPT_locomo": "locomo custom"})
            self.assertTrue(closed)
            self.assertEqual(len(calls), 2)
            self.assertEqual([c["force_extract"] for c in calls], [False, True])
            self.assertTrue(all(c["METADATA_GENERATE_PROMPT"] == "locomo custom" for c in calls))
            self.assertNotIn("FORBIDDEN", json.dumps(calls))
            self.assertEqual(result["effective_th"], 768)
            with self.assertRaises(runner.InfraFailure):
                runner.construct(args, folder, "one_collection", turns, audit, {})

    def test_offline_update_threshold_point_nine_and_closed_manifest(self):
        args = runner.parser().parse_args(self.argv("--limit", "1"))
        folder, calls = self.root / "update", []
        (folder / "post_store").mkdir(parents=True)
        (folder / "post_store" / "payload").write_text("post")
        @contextmanager
        def memory_context(*a, **kwargs):
            memory = SimpleNamespace(token_stats={},
                embedding_retriever=SimpleNamespace(get_all=lambda: [{"vector": [1] * 384, "payload": {"memory": "x", "speaker_name": "Alice"}}]),
                construct_update_queue_all_entries=lambda **kw: calls.append(("queue", kw)),
                offline_update_all_entries=lambda **kw: calls.append(("update", kw)))
            yield memory, []
        with patch.object(runner, "opened_memory", memory_context):
            result = runner.offline_update(args, folder, "both_speakers")
        self.assertEqual(calls[0][1]["top_k"], 20)
        self.assertEqual(calls[1][1]["score_threshold"], .9)
        self.assertIn("file_sha256", result)

    def test_full_fake_pipeline_reuses_complete_history_and_qa(self):
        calls = []
        def construct(args, folder, collection, turns, audit, components):
            calls.append("construct")
            (folder / "pre_store").mkdir(parents=True)
            (folder / "pre_store" / "payload").write_text("pre")
            runner.write_json(folder / "pre_entries.json", [{"entry": "fake"}])
            return {"pre_entries_sha256": runner.sha256_file(folder / "pre_entries.json")}
        def update(args, folder, collection):
            calls.append("update")
            return {"entry_count_after": 1}
        def retrieve(qa, entries, retriever, components):
            calls.append("retrieve")
            return {"question_sha256": runner.canonical_hash(qa["question"]), "messages": [{"role": "system", "content": "context"}], "prompt_sha256": "prompt"}
        def chat(args, messages, judge=False):
            calls.append("judge" if judge else "qa")
            return {"response": '{"label":"CORRECT"}' if judge else "answer"}
        argv = self.argv("--limit", "1", "--stage", "all", "--execute", "--budget-usd", "1")
        with patch.dict(sys.modules, {"api_meter": FAKE_METER}), \
             patch.dict("os.environ", {"OPENAI_API_KEY": "unused_fake_test_key"}, clear=True), \
             patch.object(runner, "construct", construct), patch.object(runner, "offline_update", update), \
             patch.object(runner, "verified_post_entries", lambda *a: ["fake entry"]), \
             patch.object(runner, "make_retriever", lambda *a: None), \
             patch.object(runner, "retrieve_question", retrieve), patch.object(runner, "call_chat", chat):
            # Retrieval helpers import numpy only in the real retrieval path.
            original_helpers = runner.official_components
            with patch.object(runner, "official_components", lambda vendor, retrieval=False: original_helpers(vendor)):
                self.assertEqual(runner.main(argv), 0)
                first = list(calls)
                self.assertEqual(runner.main(argv), 0)
                self.assertEqual(calls, first)
        self.assertEqual(calls.count("construct"), 1)
        self.assertEqual(calls.count("qa"), 2)
        self.assertEqual(calls.count("judge"), 2)
        result = runner.read_json(self.output / "summary.json")
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["target_denominator"], 2)
        self.assertFalse(result["paper_reproduction_complete"])
        self.assertEqual(result["actual_api_usage_including_judge"]["spent_usd"], .012)


if __name__ == "__main__":
    unittest.main()
