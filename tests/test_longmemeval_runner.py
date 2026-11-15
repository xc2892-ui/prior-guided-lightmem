"""Offline protocol/recovery tests. No SDK, GPU model, credentials or network."""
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
SPEC = importlib.util.spec_from_file_location("lme_runner", ROOT / "reproduction/run_longmemeval.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@contextmanager
def no_op_stage(name):
    yield


@contextmanager
def fake_meter(path, budget):
    yield SimpleNamespace(assert_healthy=lambda: None)


FAKE_METER = SimpleNamespace(stage=no_op_stage, metered_openai=fake_meter)


def row(qid):
    return {"question_id": qid, "question_type": "single-session-user",
            "question": "FORBIDDEN_QUESTION", "answer": "FORBIDDEN_GOLD",
            "question_date": "2023/05/21 (Sun) 00:00",
            "haystack_sessions": [[{"role": "user", "content": "hello"},
                                    {"role": "assistant", "content": "hi"}]],
            "haystack_dates": ["2023/05/20 (Sat) 00:44"]}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data.json"
        self.data.write_text(json.dumps([row("a"), row("b")] ))
        self.output = self.root / "output"

    def tearDown(self):
        self.temp.cleanup()

    def argv(self, *extra):
        return ["--data", str(self.data), "--r", "0.7", "--th", "512",
                "--llmlingua-model", "/fake/compressor", "--embedding-model", "/fake/embedder",
                "--output", str(self.output), *extra]

    def test_history_excludes_qa_and_does_not_mutate_dataset(self):
        item = row("a")
        item["haystack_sessions"][0][0]["answer"] = "FORBIDDEN_GOLD"
        original = copy.deepcopy(item)
        turns, audit = runner.history_turns(item["haystack_sessions"], item["haystack_dates"])
        self.assertEqual(item, original)
        self.assertNotIn("FORBIDDEN", json.dumps(turns))
        self.assertEqual(turns[-1][1], True)
        self.assertEqual(audit["valid_turns"], 1)

    def test_trim_skip_tail_policy_and_official_unflushed_final_session(self):
        sessions = [[{"role": "system", "content": "x"},
                     {"role": "user", "content": "u"},
                     {"role": "assistant", "content": "a"},
                     {"role": "user", "content": "tail"}]]
        _, audit = runner.history_turns(sessions, ["date"])
        self.assertEqual(audit["trimmed_leading_messages"], 1)
        self.assertEqual(audit["unpaired_tail_messages"], 1)
        turns, audit = runner.history_turns([sessions[0], []], ["d1", "d2"])
        self.assertEqual(len(turns), 1)
        self.assertFalse(turns[0][1])
        self.assertFalse(audit["official_final_flush_reached"])
        turns, audit = runner.history_turns([sessions[0], [{"role": "assistant", "content": "tail"}]], ["d1", "d2"])
        self.assertEqual(len(turns), 1)
        self.assertFalse(audit["official_final_flush_reached"])
        with self.assertRaises(runner.InfraFailure):
            runner.history_turns([[{"role": "assistant", "content": "only"}]], ["date"])

    def test_selection_is_explicit_and_preserves_dataset_order(self):
        data = [row("a"), row("b")]
        self.assertEqual([item["question_id"] for _, item in runner.select_questions(data, ["b,a"])], ["a", "b"])
        with self.assertRaises(ValueError):
            runner.select_questions(data, ["missing"])
        with self.assertRaises(ValueError):
            runner.main(self.argv())

    def test_inspection_and_selection_expansion_reuse_protocol_hash(self):
        self.assertEqual(runner.main(self.argv("--limit", "1")), 0)
        first = runner.read_json(self.output / "protocol.json")["config_hash"]
        self.assertEqual(runner.main(self.argv("--all-questions")), 0)
        self.assertEqual(first, runner.read_json(self.output / "protocol.json")["config_hash"])
        self.assertEqual(len(list((self.output / "selections").glob("*.json"))), 2)
        self.assertFalse((self.output / "api_usage.json").exists())

    def test_invalid_cost_or_missing_execute_cannot_run(self):
        with self.assertRaises(ValueError):
            runner.main(self.argv("--limit", "1", "--stage", "all", "--budget-usd", "1"))

    def test_completed_stage_reused_failed_stage_never_replayed(self):
        calls = []
        with patch.dict(sys.modules, {"api_meter": FAKE_METER}):
            folder = self.root / "stage"
            runner.run_stage(folder, "construct", "hash", lambda: calls.append(1))
            runner.run_stage(folder, "construct", "hash", lambda: calls.append(2))
            self.assertEqual(calls, [1])
            def fail():
                raise RuntimeError("do not include provider exception text in artifacts")
            with self.assertRaises(RuntimeError):
                runner.run_stage(folder, "pre-qa", "hash", fail)
            with self.assertRaises(runner.InfraFailure):
                runner.run_stage(folder, "pre-qa", "hash", lambda: calls.append(3))
            self.assertNotIn("provider", (folder / "pre-qa.json").read_text())
            self.assertEqual(runner.read_json(folder / "pre-qa.json")["status"], "infra_failure")

    def test_meter_health_failure_prevents_stage_completion(self):
        with patch.dict(sys.modules, {"api_meter": FAKE_METER}):
            def unhealthy():
                raise RuntimeError("budget")
            with self.assertRaises(RuntimeError):
                runner.run_stage(self.root, "offline-update", "hash", lambda: {}, assert_healthy=unhealthy)
            self.assertEqual(runner.read_json(self.root / "offline-update.json")["status"], "infra_failure")

    def test_upstream_swallowed_compression_error_is_not_a_success(self):
        def fail(*args, **kwargs):
            raise RuntimeError("simulated GPU failure")
        manager = SimpleNamespace(generate_response=lambda *a, **k: ("{}", {}),
                                  _call_update_llm=lambda *a, **k: {})
        memory = SimpleNamespace(manager=manager, embedding_retriever=SimpleNamespace(),
                                 compressor=SimpleNamespace(inner_compressor=SimpleNamespace(compress_prompt=fail)))
        failures = runner.capture_failures(memory)
        # Mimic upstream compress(), which catches and returns uncompressed text.
        try:
            memory.compressor.inner_compressor.compress_prompt("history")
        except RuntimeError:
            pass
        with self.assertRaises(runner.InfraFailure):
            runner.ensure_clean(failures)

    def test_effective_config_uses_rate_and_persistent_qdrant(self):
        args = runner.parser().parse_args(self.argv("--limit", "1"))
        config = runner.memory_config(args, self.root / "store", "collection")
        self.assertEqual(config["pre_compressor"]["configs"]["compress_config"]["rate"], 0.7)
        self.assertEqual(config["messages_use"], "user_only")
        self.assertTrue(config["embedding_retriever"]["configs"]["on_disk"])
        self.assertNotIn("api_key", json.dumps(config))

    def test_official_prompt_extraction_executes_no_top_level(self):
        prompt, parser = runner.official_judge_functions(runner.DEFAULT_VENDOR)
        self.assertIn("Correct Answer: truth", prompt("single-session-user", "question", "truth", "reply"))
        self.assertTrue(parser("yes"))
        self.assertFalse(parser("no"))

    def test_full_pipeline_with_fake_actions_reuses_completed_history(self):
        calls = []
        def construct(args, folder, collection, turns, audit):
            calls.append("construct")
            store = folder / "pre_store"
            store.mkdir()
            (store / "payload").write_text("frozen")
            return {"entry_count": 1}
        def qa(args, folder, collection, item, variant):
            calls.append(variant + "-qa")
            return {"response": "answer"}
        def update(*args):
            calls.append("update")
            return {}
        def judge(*args):
            calls.append("judge")
            return {"correct": True}
        argv = self.argv("--limit", "1", "--stage", "all", "--execute", "--budget-usd", "1")
        with patch.dict(sys.modules, {"api_meter": FAKE_METER}), \
             patch.dict("os.environ", {"OPENAI_API_KEY": "unused_fake_test_key"}, clear=True), \
             patch.object(runner, "construct", construct), patch.object(runner, "qa", qa), \
             patch.object(runner, "offline_update", update), patch.object(runner, "judge", judge):
            self.assertEqual(runner.main(argv), 0)
            first_calls = list(calls)
            self.assertEqual(runner.main(argv), 0)
            self.assertEqual(calls, first_calls)
        summary = runner.read_json(self.output / "summary.json")
        self.assertEqual(summary["variants"]["pre"]["accuracy"], 1)
        self.assertFalse(summary["variants"]["pre"]["paper_reproduction_complete"])
        self.assertEqual(summary["dataset_question_count"], 2)
        self.assertEqual(summary["selected_question_count"], 1)

    def test_infrastructure_failure_keeps_full_selected_denominator(self):
        selected = list(enumerate([row("a"), row("b")]))
        folder = runner.question_directory(self.output, "a")
        runner.write_json(folder / "construct.json", {"stage": "construct", "status": "infra_failure"})
        summary = runner.aggregate(self.output, selected, 2, "hash")
        pre = summary["variants"]["pre"]
        self.assertEqual(pre["target_denominator"], 2)
        self.assertIsNone(pre["accuracy"])
        self.assertEqual(len(pre["infra_failures"]), 1)
        self.assertEqual(pre["pending_ids"], ["b"])

    def test_paper_policy_only_applies_to_exact_frozen_index_and_id(self):
        sha = runner.PAPER_DATASET_SHA256
        for index, qid in runner.PAPER_CORRUPTED_SAMPLES.items():
            self.assertTrue(runner.paper_exclusion_for(index, {"question_id": qid}, sha))
            self.assertFalse(runner.paper_exclusion_for(index, {"question_id": qid}, "another-release"))
            with self.assertRaises(runner.InfraFailure):
                runner.paper_exclusion_for(index, {"question_id": "different-id"}, sha)
            with self.assertRaises(runner.InfraFailure):
                runner.paper_exclusion_for(index + 1, {"question_id": qid}, sha)

    def test_exclusion_receipt_is_outside_questions_no_fake_stages_and_tamper_fails(self):
        index, qid = 74, runner.PAPER_CORRUPTED_SAMPLES[74]
        receipt = runner.record_paper_exclusion(self.output, index, row(qid), "hash", runner.PAPER_DATASET_SHA256)
        self.assertFalse(runner.question_directory(self.output, qid).exists())
        self.assertEqual(runner.paper_exclusion_path(self.output, qid).parent, self.output / "dispositions")
        self.assertIsNone(receipt["measured_runtime_seconds"]["construct"])
        self.assertEqual(receipt["workload_contribution"]["construction_seconds"], 0)
        self.assertIs(receipt["actual_judged"], False)
        self.assertEqual(runner.record_paper_exclusion(self.output, index, row(qid), "hash", runner.PAPER_DATASET_SHA256), receipt)
        for field, value in (("dataset_index", 73), ("question_id", "wrong"), ("config_hash", "wrong"),
                             ("dataset_sha256", "wrong"), ("api_requests", 1), ("actual_judged", 0)):
            altered = copy.deepcopy(receipt)
            altered[field] = value
            with self.assertRaises(runner.InfraFailure):
                runner.validate_paper_exclusion(altered, index, qid, "hash", runner.PAPER_DATASET_SHA256)
        altered = copy.deepcopy(receipt)
        altered["score"]["post"] = True
        with self.assertRaises(runner.InfraFailure):
            runner.validate_paper_exclusion(altered, index, qid, "hash", runner.PAPER_DATASET_SHA256)
        runner.question_directory(self.output, qid).mkdir(parents=True)
        with self.assertRaises(runner.InfraFailure):
            runner.record_paper_exclusion(self.output, index, row(qid), "hash", runner.PAPER_DATASET_SHA256)

    def test_paper_exclusion_counts_in_denominator_without_a_judge(self):
        qid = runner.PAPER_CORRUPTED_SAMPLES[74]
        excluded = row(qid)
        normal = row("regular")
        runner.record_paper_exclusion(self.output, 74, excluded, "hash", runner.PAPER_DATASET_SHA256)
        folder = runner.question_directory(self.output, "regular")
        for name in runner.PHASES:
            runner.write_json(folder / (name + ".json"), {"stage": name, "status": "complete", "config_hash": "hash",
                              "result": {"correct": True}})
        summary = runner.aggregate(self.output, [(74, excluded), (0, normal)], 500, "hash",
                                   dataset_sha256=runner.PAPER_DATASET_SHA256)
        for variant in ("pre", "post"):
            result = summary["variants"][variant]
            self.assertEqual((result["actual_judged"], result["paper_excluded"], result["accounted"]), (1, 1, 2))
            self.assertEqual(result["target_denominator"], 2)
            self.assertEqual(result["accuracy"], .5)
            self.assertTrue(result["complete_selected_coverage"])
        self.assertFalse(runner.question_directory(self.output, qid).exists())

    def test_only_excluded_history_never_constructs_answers_or_calls_judge(self):
        qid = runner.PAPER_CORRUPTED_SAMPLES[74]
        data = [row(f"regular-{i}") for i in range(75)]
        data[74] = row(qid)
        self.data.write_text(json.dumps(data))
        original_hash = runner.sha256_file
        def frozen_test_hash(path):
            return runner.PAPER_DATASET_SHA256 if Path(path).resolve() == self.data.resolve() else original_hash(path)
        with patch.object(runner, "sha256_file", frozen_test_hash), \
             patch.object(runner, "history_turns", side_effect=AssertionError("excluded history must not be parsed for construction")), \
             patch.object(runner, "construct", side_effect=AssertionError("must not construct")), \
             patch.object(runner, "qa", side_effect=AssertionError("must not answer")), \
             patch.object(runner, "judge", side_effect=AssertionError("must not judge")), \
             patch.dict(sys.modules, {"api_meter": FAKE_METER}), \
             patch.dict("os.environ", {"OPENAI_API_KEY": "unused_fake_test_key"}, clear=True):
            self.assertEqual(runner.main(self.argv("--ids", qid, "--stage", "all", "--execute", "--budget-usd", "1")), 0)
        result = runner.read_json(self.output / "summary.json")["variants"]["post"]
        self.assertEqual((result["actual_judged"], result["paper_excluded"], result["accounted"]), (0, 1, 1))
        self.assertEqual(result["accuracy"], 0)
        self.assertFalse((self.output / "questions").exists())


if __name__ == "__main__":
    unittest.main()
