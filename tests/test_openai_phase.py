"""Offline batch-controller tests. No real worker, model API, or remote access."""
from contextlib import redirect_stdout
from copy import deepcopy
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
SPEC = importlib.util.spec_from_file_location("openai_phase", ROOT / "reproduction/run_openai_phase.py")
controller = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(controller)


def lme_row(i):
    return {"question_id": f"q-{i:03d}", "question_type": "single-session-user", "question": "q",
            "answer": "gold", "question_date": "2023/05/21", "haystack_dates": ["2023/05/20"],
            "haystack_sessions": [[{"role": "user", "content": "history"}, {"role": "assistant", "content": "reply"}]]}


def verified_empty():
    return {"complete": True, "target": 125, "pre_correct": 0, "pre_judged": 125,
            "post_correct": 125, "post_judged": 125, "histories_complete": 125,
            "construction_seconds": 1, "update_seconds": 2,
            "construction_stage_wall_seconds": 11, "update_stage_wall_seconds": 12,
            "missing_ids": [], "usage": {"actual_usd": 0, "unknown_requests": 0, "in_flight_requests": 0, "by_stage": {}}}


class FakeGate:
    GLOBAL_GATE_VERSION = 1

    class GlobalBudgetGate:
        def __init__(self, path, cap):
            self.path = path
        def assert_healthy(self):
            pass

    @staticmethod
    def read_summary(path):
        return {"spent_usd": 0, "budget_usd": 49, "unknown_requests": 0}


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        lme_data = [lme_row(i) for i in range(500)]
        locomo_data = [{"sample_id": f"conv-{i}", "conversation": {}, "qa": []} for i in range(10)]
        n = 0
        for category, count in controller.locomo.CATEGORY_COUNTS.items():
            for _ in range(count):
                locomo_data[n % 10]["qa"].append({"question": f"qa-{n}", "answer": "gold", "category": category})
                n += 1
        lme_path, locomo_path = self.root / "lme.json", self.root / "locomo.json"
        lme_path.write_text(json.dumps(lme_data))
        locomo_path.write_text(json.dumps(locomo_data))
        self.inputs = {"lme_path": str(lme_path), "lme": lme_data, "locomo_path": str(locomo_path),
                       "locomo": locomo_data, "models": {"compressor": "/fake/compressor", "embedder": "/fake/embedder"},
                       "asset_hashes": {"lock": "locked", "assets": "locked", "locomo_assets": "locked"}}
        self.args = controller.parser().parse_args(["--root", str(ROOT), "--phase-root", str(self.root / "phase"),
            "--python", sys.executable, "--workers", "4", "--compute-deadline-utc", "2099-01-02T00:00:00Z",
            "--deadline-utc", "2099-01-02T12:00:00Z"])
        self.args.root, self.args.phase_root = self.args.root.resolve(), self.args.phase_root.resolve()
        self.plan, _ = controller.build_plan(self.args, self.inputs)

    def test_fixed_15_jobs_125_disjoint_shards_and_shared_full_data(self):
        plan = self.plan
        self.assertEqual(len(plan["jobs"]), 15)
        lme_jobs = [job for job in plan["jobs"] if job["kind"] == "lme"]
        self.assertEqual(len(lme_jobs), 12)
        for config in plan["configs"][:3]:
            group = [job for job in lme_jobs if job["config_id"] == config["id"]]
            self.assertEqual([len(job["expected_ids"]) for job in group], [125] * 4)
            self.assertEqual([sid for job in group for sid in job["expected_ids"]], [row["question_id"] for row in self.inputs["lme"]])
            self.assertEqual(len({job["adapter_config_hash"] for job in group}), 1)
            for job in group:
                command = job["command"]
                self.assertEqual(command[command.index("--data") + 1], self.inputs["lme_path"])
                self.assertNotIn("--limit", command)
                self.assertIn("--ids", command)
                self.assertEqual(command[command.index("--budget-usd") + 1], "50")
        for job in plan["jobs"][12:]:
            self.assertEqual(len(job["expected_ids"]), 10)
            self.assertEqual(sum(len(row["qa_indices"]) for row in job["selection"]), 1540)
            self.assertIn("--all-histories", job["command"])
        env = plan["worker_environment"]
        self.assertEqual(env["HW3_GLOBAL_API_CAP_USD"], "49")
        self.assertTrue(env["HW3_GLOBAL_API_LEDGER"].endswith(".sqlite"))
        self.assertEqual(env["OMP_NUM_THREADS"], "2")
        self.assertEqual(env["TOKENIZERS_PARALLELISM"], "false")
        self.assertEqual(len({job["output"] for job in plan["jobs"]}), 15)

    def test_default_plan_is_read_only_and_never_spawns_or_reads_key(self):
        argv = ["--root", str(ROOT), "--phase-root", str(self.args.phase_root), "--python", sys.executable]
        with patch.object(controller, "load_inputs", return_value=self.inputs), \
             patch.object(controller.subprocess, "Popen") as spawn, \
             patch.dict(os.environ, {"OPENAI_API_KEY": "sk-CANARY-NEVER-LOG"}, clear=True), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(controller.main(argv), 0)
        spawn.assert_not_called()
        self.assertNotIn("CANARY", output.getvalue())
        self.assertFalse(self.args.phase_root.exists())

    def test_worker_limits_deadlines_and_execute_are_explicit(self):
        for extra in (["--workers", "5"], ["--wall-hours", "61"], ["--execute"], ["--wall-hours", "nan"]):
            with self.assertRaises(ValueError):
                controller.main(["--phase-root", str(self.root / "x"), *extra])
        with self.assertRaises(ValueError):
            controller.parse_utc("2026-11-14T10:46:11")
        args = deepcopy(self.args)
        args.deadline_utc, args.compute_deadline_utc = "2026-11-14T10:46:11Z", None
        plan, _ = controller.build_plan(args, self.inputs)
        self.assertEqual(plan["compute_deadline_utc"], "2026-11-13T22:46:11+00:00")
        self.assertEqual(plan["wall_hours"], 60)

    def test_missing_global_gate_refuses_without_loading_sdk(self):
        with patch.object(controller.importlib, "import_module", return_value=SimpleNamespace()):
            with self.assertRaises(controller.PhaseError):
                controller.require_global_gate()

    def _write_lme_job(self, *, unknown=False):
        job = deepcopy(self.plan["jobs"][0])
        job["expected_ids"] = ["q-000"]
        job["selection"] = [{"dataset_index": 0, "question_id": "q-000"}]
        output, digest = Path(job["output"]), job["adapter_config_hash"]
        settings_args = controller.lme.parser().parse_args(job["command"][3:])
        protocol, calculated = controller.lme.frozen_protocol(settings_args, [(0, self.inputs["lme"][0])], 500)
        self.assertEqual(calculated, digest)
        controller.write_json(output / "protocol.json", {"config_hash": digest, "protocol": protocol})
        folder = controller.lme.question_directory(output, "q-000")
        for phase in controller.lme.PHASES:
            result = {}
            if phase == "construct":
                result = {"construction_seconds_excluding_model_init": 3}
            elif phase == "offline-update":
                result = {"offline_update_seconds_excluding_model_init": 4}
            elif phase.endswith("judge"):
                result = {"question_id": "q-000", "correct": phase == "post-judge"}
            controller.write_json(folder / (phase + ".json"), {"stage": phase, "config_hash": digest,
                "status": "complete", "wall_seconds": 100, "result": result})
        entries = [{"id": "a", "stage": "construct", "status": "success", "actual_nusd": 10000,
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
                   {"id": "b", "stage": "post-judge", "status": "success", "actual_nusd": 5000,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2}}]
        if unknown:
            entries.append({"id": "u", "stage": "post-qa", "status": "unknown", "reserved_nusd": 999})
        controller.write_json(output / "api_usage.json", {"version": 1, "entries": entries})
        return job, folder

    def test_real_lme_collector_verifies_all_stages_identity_ledger_and_runtime(self):
        job, folder = self._write_lme_job()
        result = controller.collect_job(job, self.inputs, require_complete=True)
        self.assertEqual(result["construction_seconds"], 3)
        self.assertEqual(result["construction_stage_wall_seconds"], 100)
        self.assertEqual(result["update_seconds"], 4)
        self.assertEqual(result["pre_correct"], 0)
        self.assertEqual(result["post_correct"], 1)
        self.assertEqual(result["usage"]["by_stage"]["construct"]["calls"], 1)
        self.assertAlmostEqual(result["usage"]["actual_usd"], .000015)
        record = controller.read_json(folder / "post-judge.json")
        record["result"]["question_id"] = "wrong identity"
        controller.write_json(folder / "post-judge.json", record)
        with self.assertRaises(controller.PhaseError):
            controller.collect_job(job, self.inputs, require_complete=True)

    def test_missing_prerequisite_unknown_or_bad_hash_never_complete(self):
        job, folder = self._write_lme_job(unknown=True)
        with self.assertRaises(controller.PhaseError):
            controller.collect_job(job, self.inputs, require_complete=True)
        (folder / "clone-post.json").unlink()
        result = controller.collect_job(job, self.inputs)
        self.assertEqual(result["post_judged"], 0)
        self.assertFalse(result["complete"])
        record = controller.read_json(folder / "construct.json")
        record["config_hash"] = "different"
        controller.write_json(folder / "construct.json", record)
        with self.assertRaises(controller.PhaseError):
            controller.collect_job(job, self.inputs)

    def test_full_locomo_QA_denominator_and_child_identity_not_silently_dropped(self):
        job = self.plan["jobs"][12]
        output, digest = Path(job["output"]), job["adapter_config_hash"]
        args = controller.locomo.parser().parse_args(job["command"][3:])
        protocol, calculated = controller.locomo.frozen_protocol(args, list(enumerate(self.inputs["locomo"])), self.inputs["locomo"])
        self.assertEqual(calculated, digest)
        controller.write_json(output / "protocol.json", {"config_hash": digest, "protocol": protocol})
        item = self.inputs["locomo"][0]
        folder = controller.lme.question_directory(output, item["sample_id"])
        for phase in controller.locomo.PHASES:
            result = {"construction_seconds_excluding_model_init": 1} if phase == "construct" else ({"offline_update_seconds_excluding_model_init": 2} if phase == "offline-update" else {})
            controller.write_json(folder / (phase + ".json"), {"stage": phase, "status": "complete", "config_hash": digest, "result": result})
        eligible = controller.locomo.selected_qa(item)
        for index, qa in eligible[:2]:
            qfolder = controller.locomo.qa_directory(folder, index)
            controller.write_json(qfolder / "identity.json", {"config_hash": digest, "qa_index": index, "qa_sha256": controller.canonical_hash(qa)})
            for phase in controller.locomo.PHASES[4:]:
                result = {"correct": True, "category": qa["category"]} if phase == "post-judge" else {}
                controller.write_json(qfolder / (phase + ".json"), {"stage": phase, "status": "complete", "config_hash": digest, "result": result})
        controller.write_json(output / "api_usage.json", {"version": 1, "entries": []})
        result = controller.collect_job(job, self.inputs)
        self.assertEqual(result["target"], 1540)
        self.assertEqual(result["post_judged"], 2)
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["missing_ids"]), 10)
        qfolder = controller.locomo.qa_directory(folder, eligible[0][0])
        controller.write_json(qfolder / "identity.json", {"wrong": True})
        with self.assertRaises(controller.PhaseError):
            controller.collect_job(job, self.inputs)

    def test_paper_receipt_accounts_for_identity_without_any_execution_stage(self):
        inputs = deepcopy(self.inputs)
        index, qid = 74, controller.lme.PAPER_CORRUPTED_SAMPLES[74]
        inputs["lme"][index]["question_id"] = qid
        job = deepcopy(self.plan["jobs"][0])
        job.update(expected_ids=[qid], selection=[{"dataset_index": index, "question_id": qid}],
                   dataset_sha256=controller.lme.PAPER_DATASET_SHA256)
        args = controller.lme.parser().parse_args(job["command"][3:])
        protocol, _ = controller.lme.frozen_protocol(args, [(index, inputs["lme"][index])], 500)
        protocol["dataset_sha256"] = controller.lme.PAPER_DATASET_SHA256
        digest = controller.canonical_hash({k: v for k, v in protocol.items() if k != "selection"})
        job["adapter_config_hash"] = digest
        output = Path(job["output"])
        controller.write_json(output / "protocol.json", {"config_hash": digest, "protocol": protocol})
        controller.lme.record_paper_exclusion(output, index, inputs["lme"][index], digest, job["dataset_sha256"])
        controller.write_json(output / "api_usage.json", {"version": 1, "entries": []})
        result = controller.collect_job(job, inputs, require_complete=True)
        self.assertTrue(result["complete"])
        self.assertEqual((result["post_judged"], result["paper_excluded"], result["post_accounted"]), (0, 1, 1))
        self.assertEqual((result["histories_complete"], result["histories_accounted"]), (0, 1))
        self.assertFalse((output / "questions").exists())
        self.assertEqual(result["construction_seconds"], 0)  # workload contribution, not a measurement
        receipt_path = controller.lme.paper_exclusion_path(output, qid)
        receipt = controller.read_json(receipt_path)
        receipt["score"]["post"] = True
        controller.write_json(receipt_path, receipt)
        with self.assertRaises(controller.lme.InfraFailure):
            controller.collect_job(job, inputs, require_complete=True)

    def test_495_actual_judges_plus_5_receipts_keep_500_accuracy_and_two_normalizers(self):
        plan = deepcopy(self.plan)
        for config in plan["configs"][:3]:
            config["dataset_sha256"] = controller.lme.PAPER_DATASET_SHA256
        for job in plan["jobs"]:
            if job["kind"] != "lme":
                continue
            job["dataset_sha256"] = controller.lme.PAPER_DATASET_SHA256
            for position, entry in enumerate(job["selection"]):
                qid = controller.lme.PAPER_CORRUPTED_SAMPLES.get(entry["dataset_index"])
                if qid:
                    entry["question_id"] = qid
                    job["expected_ids"][position] = qid
        def collect(job, inputs):
            value = verified_empty()
            excluded = (sum(entry["dataset_index"] in controller.lme.PAPER_CORRUPTED_SAMPLES for entry in job["selection"])
                        if job["kind"] == "lme" else 0)
            target = 125 if job["kind"] == "lme" else 1540
            actual = target - excluded
            value.update(target=target, pre_judged=actual, post_judged=actual, pre_correct=actual,
                         post_correct=actual, paper_excluded=excluded, pre_accounted=target,
                         post_accounted=target, constructed_histories=actual if job["kind"] == "lme" else 10)
            return value
        with patch.object(controller, "collect_job", collect):
            results = controller.aggregate_plan(plan, self.inputs)
        for row in results["rows"][:6]:
            self.assertEqual((row["actual_judged"], row["paper_excluded"], row["accounted"]), (495, 5, 500))
            self.assertEqual(row["accuracy"], .99)
            self.assertEqual(row["normalizers"], {"scheduled": 500, "constructed": 495})
            seconds = row["memory_metrics_total"]["runtime_seconds"]
            self.assertEqual(row["memory_metrics_per_scheduled_history"]["runtime_seconds"], seconds / 500)
            self.assertEqual(row["memory_metrics_per_constructed_history"]["runtime_seconds"], seconds / 495)

    def test_nine_rows_use_ledger_incremental_offline_fixed_denominators(self):
        def collect(job, inputs):
            n = 125 if job["kind"] == "lme" else 1540
            value = verified_empty()
            value.update(target=n, pre_judged=n, pre_correct=0, post_judged=n, post_correct=n,
                usage={"actual_usd": .03, "unknown_requests": 0, "in_flight_requests": 0, "by_stage": {
                    "construct": {"input_tokens": 100, "output_tokens": 20, "calls": 1, "actual_usd": .01},
                    "offline-update": {"input_tokens": 50, "output_tokens": 5, "calls": 2, "actual_usd": .005},
                    "post-judge": {"input_tokens": 500, "output_tokens": 5, "calls": 99, "actual_usd": .015}}})
            return value
        with patch.object(controller, "collect_job", collect):
            results = controller.aggregate_plan(self.plan, self.inputs)
        self.assertEqual(len(results["rows"]), 9)
        online, offline = results["rows"][:2]
        self.assertEqual(online["target_denominator"], 500)
        self.assertEqual(online["accuracy"], 0)
        self.assertEqual(offline["accuracy"], 1)
        self.assertEqual(online["memory_metrics_total"]["total_tokens"], 480)
        self.assertEqual(offline["memory_metrics_total"]["total_tokens"], 220)
        self.assertEqual(offline["memory_metrics_total"]["runtime_seconds"], 8)
        self.assertEqual(offline["memory_metrics_total"]["calls"], 8)
        self.assertEqual(results["rows"][6]["target_denominator"], 1540)
        self.assertEqual(results["rows"][6]["memory_metrics_total"]["total_tokens"], 175)
        self.assertAlmostEqual(results["actual_API_usd_including_QA_and_judge"], .45)
        self.assertEqual(online["stage_wall_seconds_including_model_init"]["construct"], 44)
        partial = verified_empty()
        partial.update(complete=False, post_judged=1, missing_ids=["q-099"])
        with patch.object(controller, "collect_job", return_value=partial):
            incomplete = controller.aggregate_plan(self.plan, self.inputs)
        self.assertIsNone(incomplete["rows"][0]["accuracy"])
        self.assertEqual(incomplete["rows"][0]["target_denominator"], 500)

    def test_duplicate_shard_ID_or_mixed_config_hash_refused(self):
        plan = deepcopy(self.plan)
        plan["jobs"][1]["expected_ids"][0] = plan["jobs"][0]["expected_ids"][0]
        with patch.object(controller, "collect_job", return_value=verified_empty()):
            with self.assertRaises(controller.PhaseError):
                controller.aggregate_plan(plan, self.inputs)
        plan = deepcopy(self.plan)
        plan["jobs"][0]["adapter_config_hash"] = "different"
        with patch.object(controller, "collect_job", return_value=verified_empty()):
            with self.assertRaises(controller.PhaseError):
                controller.aggregate_plan(plan, self.inputs)

    def fake_popen(self, *, failure=False):
        launched, peak = [], [0]
        class Process:
            def __init__(self, command, **kwargs):
                self.command, self.kwargs = command, kwargs
                self.pid, self.returncode, self.polls = 10000 + len(launched), None, 0
                self.failure = failure and not launched
                launched.append(self)
                peak[0] = max(peak[0], sum(item.returncode is None for item in launched))
            def poll(self):
                self.polls += 1
                if self.polls >= 3:
                    self.returncode = 3 if self.failure else 0
                return self.returncode
            def wait(self):
                self.returncode = 0 if self.returncode is None else self.returncode
                return self.returncode
        return Process, launched, peak

    def scheduler_patches(self):
        return (patch.object(controller, "collect_job", return_value=verified_empty()),
                patch.object(controller, "aggregate_plan", return_value={"rows": [], "actual_API_usd_including_QA_and_judge": 0}),
                patch.object(controller.time, "sleep", return_value=None))

    def test_scheduler_max4_independent_env_groups_archive_and_complete_skip(self):
        process, launched, peak = self.fake_popen()
        a, b, c = self.scheduler_patches()
        with a, b, c, patch.object(controller.subprocess, "Popen", process), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "sk-PRIVATE-CANARY-ENV-ONLY"}, clear=True):
            batch = controller.Controller(self.args, self.plan, self.inputs, FakeGate)
            self.assertEqual(batch.run(), 0)
            first_count = len(launched)
            resumed = controller.Controller(self.args, self.plan, self.inputs, FakeGate)
            self.assertEqual(resumed.run(), 0)
            self.assertEqual(len(launched), first_count)
        self.assertLessEqual(peak[0], 4)
        workers = [item for item in launched if "--prune-stores" not in item.command]
        archives = [item for item in launched if "--prune-stores" in item.command]
        self.assertEqual(len(workers), 15)
        self.assertEqual(len(archives), 12)
        for item in workers:
            self.assertTrue(item.kwargs["start_new_session"])
            self.assertEqual(item.kwargs["cwd"], ROOT)
            self.assertEqual(item.kwargs["env"]["HW3_GLOBAL_API_CAP_USD"], "49")
            self.assertNotIn("PRIVATE-CANARY", json.dumps(item.command))
        persisted = (self.args.phase_root / "plan.json").read_text() + (self.args.phase_root / "status.json").read_text()
        self.assertNotIn("PRIVATE-CANARY", persisted)
        self.assertEqual(controller.read_json(self.args.phase_root / "status.json")["status"], "complete")

    def test_nonzero_stops_other_groups_and_prevents_automatic_replay(self):
        process, launched, peak = self.fake_popen(failure=True)
        stopped = []
        def stop(active):
            stopped.extend(active)
            for child, handle in active.values():
                child.returncode = -15
                handle.close()
        a, b, c = self.scheduler_patches()
        with a, b, c, patch.object(controller.subprocess, "Popen", process), patch.object(controller, "stop_processes", stop):
            batch = controller.Controller(self.args, self.plan, self.inputs, FakeGate)
            self.assertEqual(batch.run(), 2)
            self.assertEqual(len(launched), 4)
            self.assertEqual(len(stopped), 4)
            with self.assertRaises(controller.PhaseError):
                controller.Controller(self.args, self.plan, self.inputs, FakeGate)
        status = controller.read_json(self.args.phase_root / "status.json")
        self.assertEqual(status["status"], "infra_failure")
        self.assertEqual(sum(v["status"] == "cancelled" for v in status["jobs"].values()), 3)

    def test_absolute_deadline_and_first_start_wall_cap_never_reset(self):
        with patch.object(controller.time, "time", return_value=1000), patch.object(controller.time, "monotonic", return_value=10):
            batch = controller.Controller(self.args, self.plan, self.inputs, FakeGate)
            self.assertEqual(batch.state["deadline_unix"], 1000 + 60 * 3600)
            batch.save("phase_complete")
        with patch.object(controller.time, "time", return_value=1100), patch.object(controller.time, "monotonic", return_value=200):
            resumed = controller.Controller(self.args, self.plan, self.inputs, FakeGate)
            self.assertEqual(resumed.state["deadline_unix"], batch.state["deadline_unix"])
            self.assertEqual(resumed.remaining(), 60 * 3600 - 100)
        a, b, c = self.scheduler_patches()
        with a, b, c, patch.object(controller.subprocess, "Popen") as launch:
            resumed.remaining = lambda: -1
            self.assertEqual(resumed.run(), 2)
        launch.assert_not_called()
        self.assertEqual(controller.read_json(self.args.phase_root / "status.json")["status"], "timed_out")

    def test_running_unknown_status_and_changed_plan_are_not_replayed(self):
        batch = controller.Controller(self.args, self.plan, self.inputs, FakeGate)
        batch.state["jobs"][self.plan["jobs"][0]["id"]]["status"] = "running"
        batch.save("running")
        with self.assertRaises(controller.PhaseError):
            controller.Controller(self.args, self.plan, self.inputs, FakeGate)
        changed = deepcopy(self.plan)
        changed["global_api_cap_usd"] = 50
        with self.assertRaises(controller.PhaseError):
            controller.Controller(self.args, changed, self.inputs, FakeGate)

    def test_stop_process_groups_even_when_the_leader_has_already_exited(self):
        handle = io.BytesIO()
        process = SimpleNamespace(pid=987654, poll=lambda: 1, wait=lambda: 1)
        with patch.object(controller.os, "killpg") as kill:
            controller.stop_processes({"failed": (process, handle)})
        self.assertEqual(kill.call_args_list[0].args, (987654, controller.signal.SIGTERM))
        self.assertEqual(kill.call_args_list[1].args, (987654, controller.signal.SIGKILL))
        self.assertTrue(handle.closed)

    def test_archiver_timeout_is_stopped_marked_and_not_replayed(self):
        process, launched, peak = self.fake_popen()
        stopped = []
        def stop(active):
            stopped.extend(active)
            for child, handle in active.values():
                child.returncode = -15
                handle.close()
        batch = controller.Controller(self.args, self.plan, self.inputs, FakeGate)
        for job in batch.state["jobs"].values():
            job["status"] = "complete"
        batch.remaining = lambda: 100 if not launched else -1
        a, b, c = self.scheduler_patches()
        with a, b, c, patch.object(controller.subprocess, "Popen", process), patch.object(controller, "stop_processes", stop):
            self.assertEqual(batch.run(), 2)
        self.assertEqual(len(launched), 1)
        self.assertTrue(stopped[0].startswith("archive-"))
        status = controller.read_json(self.args.phase_root / "status.json")
        self.assertEqual(status["status"], "timed_out")
        self.assertEqual(next(iter(status["archives"].values()))["status"], "timed_out")
        with self.assertRaises(controller.PhaseError):
            controller.Controller(self.args, self.plan, self.inputs, FakeGate)

    def test_longmemeval_then_locomo_reuses_absolute_deadline_and_only_pending_jobs(self):
        process, launched, peak = self.fake_popen()
        a, b, c = self.scheduler_patches()
        with a, b, c, patch.object(controller.subprocess, "Popen", process):
            self.args.phase = "longmemeval"
            first = controller.Controller(self.args, self.plan, self.inputs, FakeGate)
            self.assertEqual(first.run(), 0)
            self.assertEqual(first.state["status"], "phase_complete")
            deadline = first.state["deadline_unix"]
            first_workers = [p for p in launched if "--prune-stores" not in p.command]
            self.assertEqual(len(first_workers), 12)
            self.args.phase = "locomo"
            second = controller.Controller(self.args, self.plan, self.inputs, FakeGate)
            self.assertEqual(second.run(), 0)
            self.assertEqual(second.state["deadline_unix"], deadline)
        self.assertEqual(sum("--prune-stores" not in p.command for p in launched), 15)
        self.assertEqual(second.state["status"], "complete")


if __name__ == "__main__":
    unittest.main()
