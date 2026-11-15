"""Temporary, zero-model/API evidence fixtures for the LoCoMo-only backup gate."""
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "reproduction/audits/prepare_locomo_backup.py"
VERIFIER = ROOT / "reproduction/audits/verify_evidence_archive.py"
PLANS = ROOT / "artifacts/reproduction/locomo-baselines-preparation/recovery/v2-final-review"
spec = importlib.util.spec_from_file_location("locomo_backup_under_test", HELPER)
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)
LME_CONFIG = "5ce30e985a7162ed91a8c9c7a9af6204ebb9cc60659d48087e15438ffbcf7529"


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LoCoMoBackupFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.case = Path(self.tmp.name).resolve()
        self.base = self.case / "workspace"
        self.old = self.base / "locomo-old"; self.new = self.base / "locomo-new"
        self.old_workflow = self.old / "artifacts/old-workflow"
        self.workflow = self.new / "artifacts/new-workflow"
        self.lme_active = self.base / "lme-unselected"
        for p in (self.old_workflow, self.workflow, self.lme_active): p.mkdir(parents=True)
        self.source = self.new / "reproduction/public_fixture.py"
        self.source.parent.mkdir(); self.source.write_bytes(b"# public fixture, never executed\n")
        self.proof = {"prior_actual_nusd": 0, "new_money_authorized_by_recovery": False,
            "same_existing_API_allocation_USD": {"NaiveRAG": 5, "FullText": 15},
            "prior_controller_pids_dead": []}
        self.old_file = self.old_workflow / "workflow.json"
        write_json(self.old_file, {"schema_version": 1, "fixture": "preserved stopped zero-cost predecessor"})
        self.workflow_file = self.workflow / "workflow.json"
        write_json(self.workflow_file, {"workflow_hash": backup.WORKFLOW_HASH,
            "prior_zero_API_allocation_transfer": self.proof})
        self.plan = {
            "schema_version": 1, "kind": "LoCoMo_Baselines_Evidence",
            "shared_helper_sha256": backup.SHARED_SHA,
            "source_base": str(self.base), "allowed_roots": [str(self.old), str(self.new)],
            "excluded_roots": [str(self.lme_active)],
            "trees": [str(self.old_workflow), str(self.workflow)],
            "files": [{"path": str(self.source), "sha256": sha(self.source)}],
            "identity_files": [{"path": str(self.source), "sha256": sha(self.source)}],
            "runtime_python_allowlist": {}, "scientific_identity": {"offline_fixture": True},
            "final_binding": {"strict_final_readback_bound": True, "parent_reviewed": True},
            "workflow_gate": {"workflow_hash": backup.WORKFLOW_HASH,
                "status_file": str(self.workflow / "status.json"),
                "results_file": str(self.workflow / "results.json"),
                "workflow_file": str(self.workflow_file), "workflow_file_sha256": sha(self.workflow_file),
                "require_controller_dead": False},
            "methods": {},
            "old_zero_cost_gate": {"workflow_file": str(self.old_file), "workflow_sha256": sha(self.old_file),
                "frozen_transfer_proof": deepcopy(self.proof), "must_remain_absent": []},
            "prerequisite_gates": []}
        self.results = {}
        method_statuses = {}; workflow_jobs = {}
        for method, config in backup.METHOD_CONFIGS.items():
            basename = "naiverag-gpt-locomo-v1" if method == "NaiveRAG" else "fulltext-gpt-locomo-v1"
            original = json.loads((PLANS / basename / "plan.json").read_text())
            jobs = deepcopy(original["jobs"])
            phase = self.workflow / basename; phase.mkdir()
            cap = (5 if method == "NaiveRAG" else 15) * 10**9
            self.plan["methods"][method] = {"config_hash": config, "cap_nusd": cap,
                "jobs": jobs, "phase_root": str(phase), "actual_nusd": 3080,
                "results_file": str(phase / "results.json")}
            result = {"method": method, "benchmark": "LoCoMo", "config_hash": config,
                "mode": "full", "complete": True, "target_histories": 10, "target": 1540,
                "final_fixed_denominator": 1540, "complete_histories": 10,
                "actual_QA": 1540, "actual_judged": 1540, "API_successful_requests": 3080,
                "strict_raw_and_store_verification": True,
                "local_global_usage_cost_payload_and_score_chain_verified": True,
                "API_actual_nusd": 3080, "API_actual_usd": 0.00000308,
                "excluded_adversarial_QA": 446, "correct": 0, "accuracy": 0.0, "accuracy_percent": 0.0,
                "stage_counts": {"construct": 10, "retrieve": 1540, "qa": 1540, "judge": 1540},
                "missing_ids": [], "infra_failures": [],
                "by_category": {str(c): {"target": n, "judged": n, "correct": 0, "accuracy": 0.0}
                    for c, n in ((1, 282), (2, 321), (3, 96), (4, 841))},
                "memory_construction_LLM_calls": 0, "memory_construction_LLM_tokens": 0}
            self.results[method] = result
            write_json(phase / "results.json", result)
            self.plan["methods"][method]["results_sha256"] = sha(phase / "results.json")
            method_statuses[method] = {"status": "complete", "results_sha256": sha(phase / "results.json")}
            write_json(phase / "status.json", {"status": "complete", "config_hash": config})
            for jid, job in jobs.items():
                write_json(phase / "jobs" / jid / "status.json", {"status": "complete",
                    "config_hash": config, "job_id": jid, "index": job["index"],
                    "sample_id": job["sample_id"], "completed_qa_indices": job["qa_indices"]})
                workflow_jobs[f"{method}:{jid}"] = {"status": "complete", "returncode": 0}
            with sqlite3.connect(phase / "global_api_budget.sqlite") as db:
                db.execute("CREATE TABLE metadata(id INTEGER PRIMARY KEY,spent_nusd INTEGER,reserved_nusd INTEGER,unknown_nusd INTEGER,hard_stop_reason TEXT,cap_nusd INTEGER)")
                db.execute("INSERT INTO metadata VALUES(1,3080,0,0,NULL,?)", (cap,))
                db.execute("CREATE TABLE requests(id TEXT,status TEXT,actual_nusd INTEGER)")
                db.executemany("INSERT INTO requests VALUES(?,'success',1)", ((f"offline-{method}-{i}",) for i in range(3080)))
            with sqlite3.connect(phase / "qa_pacer.sqlite") as db:
                db.execute("CREATE TABLE pacing(id INTEGER PRIMARY KEY,admitted INTEGER,interval_seconds REAL)")
                db.execute("INSERT INTO pacing VALUES(1,1540,?)", (5 if method == "NaiveRAG" else 10,))
            for absent in ("jobs", "histories", "global_api_budget.sqlite", "qa_pacer.sqlite"):
                self.plan["old_zero_cost_gate"]["must_remain_absent"].append(str(self.old_workflow / basename / absent))
        write_json(self.workflow / "status.json", {"status": "complete", "workflow_hash": backup.WORKFLOW_HASH,
            "active_jobs": [], "jobs": workflow_jobs, "methods": method_statuses, "controller_pid": os.getpid()})
        write_json(self.workflow / "results.json", {"status": "complete", "complete_both_baselines": True,
            "workflow_hash": backup.WORKFLOW_HASH, "old_campaign_fees_preserved": True,
            "all_new_cumulative_caps_USD": 20, "methods": method_statuses,
            "new_actual_API_USD": 6160 / 10**9})
        self.plan["workflow_gate"]["results_sha256"] = sha(self.workflow / "results.json")
        predecessor = {"config_hash": LME_CONFIG, "complete": True, "actual_QA": 500,
            "actual_judged": 500, "API_successful_requests": 1000,
            "strict_raw_and_store_verification": True,
            "local_global_usage_cost_payload_and_score_chain_verified": True}
        for name, config, result, target, calls, result_sha in (
            ("lme", LME_CONFIG, predecessor, 500, 1000, "c" * 64),
            ("naiverag-locomo", backup.METHOD_CONFIGS["NaiveRAG"], self.results["NaiveRAG"], 1540, 3080,
                self.plan["methods"]["NaiveRAG"]["results_sha256"])):
            receipt = self.workflow / "prerequisites" / (name + ".json")
            write_json(receipt, {"config_hash": config, "completion": result,
                "completion_sha256": backup.canonical(result), "source_results_sha256": result_sha,
                "verification": "strict_raw_store_source_ledger_chain"})
            self.plan["prerequisite_gates"].append({"path": str(receipt), "config_hash": config,
                "source_results_sha256": result_sha, "QA": target, "requests": calls})
        self.plan_file = self.case / "reviewed-locomo-scope.json"
        write_json(self.plan_file, self.plan); self.plan_sha = sha(self.plan_file)

    def manifest(self):
        return backup.enumerate_sources(self.plan, self.plan_sha)

    def rebind_method_result(self, method):
        entry = self.plan["methods"][method]
        write_json(entry["results_file"], self.results[method])
        entry["results_sha256"] = sha(entry["results_file"])


class LoCoMoBackupTests(LoCoMoBackupFixture):
    def test_completed_zero_accuracy_cohort_packs_only_regular_scope_and_passes_full_crc(self):
        backup.load_plan(self.plan_file, self.plan_sha)
        # A method's terminal snapshot needs its own cohort identity; the full
        # twenty-job requirement belongs to the workflow-wide terminal status.
        for method, entry in self.plan["methods"].items():
            terminal = json.loads((Path(entry["phase_root"]) / "status.json").read_text())
            self.assertEqual(terminal, {"status": "complete", "config_hash": backup.METHOD_CONFIGS[method]})
        manifest = self.manifest()
        self.assertEqual(manifest["symlinks"], [])
        self.assertEqual(manifest["shared_helper_sha256"], backup.SHARED_SHA)
        self.assertEqual(sum(len(m["jobs"]) for m in self.plan["methods"].values()), 20)
        for m in self.plan["methods"].values():
            self.assertEqual(sum(len(j["qa_indices"]) for j in m["jobs"].values()), 1540)
        self.assertFalse(any(str(self.lme_active) in row["source_path"] for row in manifest["files"]))
        stream = io.BytesIO(); receipt = backup.pack_stdout(self.plan, manifest, stream)
        self.assertFalse(receipt["local_archive_verified"])
        archive = self.case / "evidence.tar.gz.part"; archive.write_bytes(stream.getvalue())
        manifest_file = self.case / "manifest.json"; write_json(manifest_file, manifest)
        report = self.case / "verified.json"
        command = [sys.executable, "-I", str(VERIFIER), "--archive", str(archive),
            "--manifest", str(manifest_file), "--report", str(report)]
        run = subprocess.run(command, capture_output=True, timeout=20)
        self.assertEqual(run.returncode, 0, run.stderr.decode())
        proof = json.loads(report.read_text())
        self.assertEqual(proof["verified_regular_files"], manifest["file_count"])
        self.assertEqual(proof["verified_symlinks"], 0)
        self.assertTrue(proof["gzip_integrity_verified"])
        report.unlink(); archive.write_bytes(stream.getvalue()[:-8])
        run = subprocess.run(command, capture_output=True, timeout=20)
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse(report.exists())

    def test_unready_template_inspects_but_refuses_before_source_enumeration(self):
        template = deepcopy(self.plan)
        template["final_binding"] = {"strict_final_readback_bound": False, "parent_reviewed": False}
        template["workflow_gate"]["results_sha256"] = None
        for entry in template["methods"].values(): entry.update(results_sha256=None, actual_nusd=None)
        write_json(self.plan_file, template)
        backup.load_plan(self.plan_file, sha(self.plan_file))
        with patch.object(backup.SHARED, "discover", side_effect=AssertionError("must not enumerate")), \
                patch.object(backup, "hash_regular", side_effect=AssertionError("must not read sources")):
            with self.assertRaisesRegex(backup.ScopeError, "NOT_READY"):
                backup.enumerate_sources(template, "f" * 64)
            with self.assertRaisesRegex(backup.ScopeError, "NOT_READY"):
                backup.pack_stdout(template, {}, io.BytesIO())
        command = [sys.executable, "-I", str(HELPER), "--plan", str(self.plan_file),
            "--plan-sha256", sha(self.plan_file)]
        run = subprocess.run(command, capture_output=True, timeout=20)
        self.assertEqual(run.returncode, 0, run.stderr.decode())
        self.assertFalse(json.loads(run.stdout)["archive_created"])
        run = subprocess.run(command + ["--mode", "enumerate", "--manifest", str(self.case / "forbidden.json")],
            capture_output=True, timeout=20)
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse((self.case / "forbidden.json").exists())

    def test_wrong_cohort_cap_or_partial1540_cannot_be_promoted(self):
        plan = deepcopy(self.plan); plan["methods"]["NaiveRAG"]["config_hash"] = "0" * 64
        with self.assertRaisesRegex(backup.ScopeError, "Wrong config"):
            backup.validate_plan(plan)
        plan = deepcopy(self.plan); plan["methods"]["FullText"]["cap_nusd"] += 1
        with self.assertRaises(backup.ScopeError): backup.validate_plan(plan)
        self.results["FullText"]["actual_judged"] = 1539
        self.rebind_method_result("FullText")
        with self.assertRaisesRegex(backup.ScopeError, "strict1540"):
            self.manifest()

    def test_one_live_job_or_controller_blocks_both_method_backup(self):
        path = self.workflow / "status.json"; status = json.loads(path.read_text())
        status["jobs"]["FullText:h09"]["status"] = "running"; write_json(path, status)
        with self.assertRaisesRegex(backup.ScopeError, "all20"):
            self.manifest()
        status["jobs"]["FullText:h09"]["status"] = "complete"; write_json(path, status)
        phase_status = Path(self.plan["methods"]["NaiveRAG"]["phase_root"]) / "status.json"
        terminal = json.loads(phase_status.read_text())
        phase_status.unlink()
        with self.assertRaises((backup.ScopeError, FileNotFoundError)):
            self.manifest()
        write_json(phase_status, {**terminal, "config_hash": "0" * 64})
        with self.assertRaisesRegex(backup.ScopeError, "terminal complete"):
            self.manifest()
        write_json(phase_status, terminal)
        self.plan["workflow_gate"]["require_controller_dead"] = True
        with self.assertRaisesRegex(backup.ScopeError, "Controller still exists"):
            self.manifest()

    def test_worker_selection_and_pacer_must_cover_exact_1540(self):
        phase = Path(self.plan["methods"]["NaiveRAG"]["phase_root"])
        path = phase / "jobs/h00/status.json"; status = json.loads(path.read_text())
        status["completed_qa_indices"] = status["completed_qa_indices"][:-1]; write_json(path, status)
        with self.assertRaisesRegex(backup.ScopeError, "original QA indices"):
            self.manifest()
        status["completed_qa_indices"] = self.plan["methods"]["NaiveRAG"]["jobs"]["h00"]["qa_indices"]; write_json(path, status)
        with sqlite3.connect(phase / "qa_pacer.sqlite") as db:
            db.execute("UPDATE pacing SET admitted=1539")
        with self.assertRaisesRegex(backup.ScopeError, "pacer"):
            self.manifest()

    def test_inflight_unknown_cap_drift_and_journal_are_fail_closed(self):
        phase = Path(self.plan["methods"]["FullText"]["phase_root"])
        path = phase / "global_api_budget.sqlite"
        for statement in ("UPDATE metadata SET reserved_nusd=1", "UPDATE metadata SET unknown_nusd=1",
                "UPDATE metadata SET cap_nusd=15000000001", "UPDATE requests SET status='in_flight' WHERE id='offline-FullText-0'"):
            with self.subTest(statement=statement):
                with sqlite3.connect(path) as db: db.execute(statement)
                with self.assertRaisesRegex(backup.ScopeError, "in-flight or unknown fees"):
                    self.manifest()
                with sqlite3.connect(path) as db:
                    db.execute("UPDATE metadata SET reserved_nusd=0,unknown_nusd=0,cap_nusd=15000000000")
                    db.execute("UPDATE requests SET status='success'")
        Path(str(path) + "-wal").write_bytes(b"offline unexpected journal")
        with self.assertRaisesRegex(backup.ScopeError, "journal"):
            self.manifest()

    def test_zero_cost_predecessor_cannot_acquire_execution_artifacts(self):
        target = Path(self.plan["old_zero_cost_gate"]["must_remain_absent"][0])
        target.parent.mkdir(parents=True); target.mkdir()
        with self.assertRaisesRegex(backup.ScopeError, "gained execution artifacts"):
            self.manifest()

    def test_true_predecessor_receipt_is_required_and_bound(self):
        missing = deepcopy(self.plan); missing["prerequisite_gates"] = []
        with self.assertRaises(backup.ScopeError): backup.validate_plan(missing)
        path = Path(self.plan["prerequisite_gates"][0]["path"])
        receipt = json.loads(path.read_text()); receipt["completion"]["actual_QA"] = 499
        receipt["completion_sha256"] = backup.canonical(receipt["completion"]); write_json(path, receipt)
        with self.assertRaisesRegex(backup.ScopeError, "predecessor completion"):
            self.manifest()

    def test_symlink_and_late_source_changes_never_become_verified_archives(self):
        manifest = self.manifest()
        late = self.workflow / "late.json"; late.write_text("late evidence")
        with self.assertRaisesRegex(backup.ScopeError, "coverage drift"):
            backup.verify_sources(self.plan, manifest)
        late.unlink()
        target = self.case / "outside.json"; target.write_text("not selected")
        late.symlink_to(target)
        with self.assertRaisesRegex(backup.ScopeError, "Symlink"):
            self.manifest()
        late.unlink(); self.source.write_bytes(b"# substituted frozen source\n")
        with self.assertRaisesRegex(backup.ScopeError, "identity changed"):
            backup.verify_sources(self.plan, manifest)


if __name__ == "__main__":
    unittest.main()
