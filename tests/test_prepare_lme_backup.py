"""Offline backup-scope and byte-verification invariants.

All source files, SQLite fixtures, compressed streams and reports are temporary.
These tests do not inspect experiment payloads, connect remotely or load models.
"""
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
import tarfile
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "reproduction/audits/prepare_lme_backup.py"
VERIFIER = ROOT / "reproduction/audits/verify_evidence_archive.py"
spec = importlib.util.spec_from_file_location("lme_backup_under_test", HELPER)
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


class BackupFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.case = Path(self.tmp.name).resolve()
        self.base = self.case / "workspace"
        self.old = self.base / "lme-old"
        self.new = self.base / "lme-new"
        self.active = self.base / "locomo-active"
        self.old_phase = self.old / "artifacts/phase-old"
        self.new_phase = self.new / "artifacts/phase-new"
        for path in (self.old_phase, self.new_phase, self.active):
            path.mkdir(parents=True)
        self.raw = self.old_phase / "raw-response.json"
        self.raw.write_bytes(b'{"response":"offline already-paid fixture"}\n')
        self.source = self.new / "reproduction/frozen_worker.py"
        self.source.parent.mkdir()
        self.source.write_bytes(b'"""Public frozen fixture; never imported."""\n')
        self.results = self.new_phase / "results.json"
        write_json(self.results, {"config_hash": "a" * 64, "complete": True,
            "actual_QA": 500, "API_successful_requests": 1000})
        self.status = self.new_phase / "status.json"
        write_json(self.status, {"status": "complete", "config_hash": "a" * 64,
            "active_jobs": [], "controller_pid": os.getpid(),
            "jobs": {f"h{i:03}": {"status": "complete"} for i in range(386)}})
        self.plan = {
            "schema_version": 1, "kind": "LME_NaiveRAG_Evidence",
            "source_base": str(self.base),
            "allowed_roots": [str(self.old), str(self.new)],
            "excluded_roots": [str(self.active)],
            "trees": [str(self.old_phase), str(self.new_phase)],
            "files": [{"path": str(self.source), "sha256": digest(self.source),
                "bytes": self.source.stat().st_size}],
            "runtime_python_allowlist": {},
            "identity_files": [{"path": str(self.source), "sha256": digest(self.source)}],
            "completion_gate": {"results_file": str(self.results),
                "result_sha256": digest(self.results),
                "expected_values": {"complete": True, "actual_QA": 500,
                    "API_successful_requests": 1000},
                "status_file": str(self.status), "require_controller_dead": False},
            "ledger_gates": [], "scientific_identity": {"temporary_offline_fixture": True}}
        self.plan_file = self.case / "reviewed-scope.json"
        write_json(self.plan_file, self.plan)
        self.plan_sha = digest(self.plan_file)

    def manifest(self, plan=None):
        return backup.enumerate_sources(plan or self.plan, self.plan_sha)

    def verify_archive(self, compressed, manifest, name="evidence"):
        archive = self.case / (name + ".tar.gz.part")
        archive.write_bytes(compressed)
        manifest_path = self.case / (name + ".manifest.json")
        write_json(manifest_path, manifest)
        report = self.case / (name + ".verified.json")
        run = subprocess.run([sys.executable, "-I", str(VERIFIER), "--archive", str(archive),
            "--manifest", str(manifest_path), "--report", str(report)],
            capture_output=True, timeout=20)
        return run, report


class BackupSafetyTests(BackupFixture):
    def test_exact_scope_regular_byte_pack_and_existing_crc_verifier_roundtrip(self):
        plan = backup.load_plan(self.plan_file, self.plan_sha)
        with self.assertRaises(backup.ScopeError):
            backup.load_plan(self.plan_file, "0" * 64)
        (self.active / "must-not-enter.json").write_bytes(b"active unrelated evidence")
        manifest = self.manifest(plan)
        expected = {self.raw, self.results, self.status, self.source}
        self.assertEqual({Path(row["source_path"]) for row in manifest["files"]}, expected)
        self.assertEqual(manifest["file_count"], 4)
        self.assertEqual(manifest["source_bytes"], sum(p.stat().st_size for p in expected))
        self.assertEqual(manifest["symlinks"], [])
        stream = io.BytesIO()
        receipt = backup.pack_stdout(plan, manifest, stream)
        self.assertEqual(receipt["status"], "stream_completed_source_unchanged")
        self.assertFalse(receipt["local_archive_verified"])
        with tarfile.open(fileobj=io.BytesIO(stream.getvalue()), mode="r:gz") as archive:
            self.assertTrue(all(member.isfile() and not member.islnk() for member in archive))
        run, report = self.verify_archive(stream.getvalue(), manifest)
        self.assertEqual(run.returncode, 0, run.stderr.decode())
        proof = json.loads(report.read_text())
        self.assertEqual(proof["verified_regular_files"], 4)
        self.assertEqual(proof["verified_symlinks"], 0)
        self.assertTrue(proof["gzip_integrity_verified"])
        self.assertEqual(proof["archive_sha256"], hashlib.sha256(stream.getvalue()).hexdigest())

    def test_symlink_file_and_parent_are_refused_without_following_them(self):
        target = self.case / "outside.txt"; target.write_text("not selected")
        leaf = self.old_phase / "linked.txt"; leaf.symlink_to(target)
        with self.assertRaisesRegex(backup.ScopeError, "Symlink"):
            self.manifest()
        leaf.unlink()
        parent = self.old / "linked-parent"; parent.symlink_to(self.case, target_is_directory=True)
        plan = deepcopy(self.plan)
        plan["files"].append({"path": str(parent / "outside.txt")})
        with self.assertRaisesRegex(backup.ScopeError, "Symlink"):
            self.manifest(plan)

    def test_secret_traversal_excluded_and_outside_roots_are_refused(self):
        secret = self.old_phase / ".secrets"; secret.mkdir()
        (secret / "key.json").write_text("offline fake secret")
        with self.assertRaisesRegex(backup.ScopeError, "Secret"):
            self.manifest()
        (secret / "key.json").unlink(); secret.rmdir()
        paths = [str(self.source.parent / ".." / self.source.name),
            str(self.active / "data.json"), str(self.case / "outside.json")]
        for value in paths:
            with self.subTest(path=value):
                plan = deepcopy(self.plan); plan["files"].append({"path": value})
                if value.startswith(str(self.active)):
                    plan["allowed_roots"].append(str(self.active))
                with self.assertRaises(backup.ScopeError):
                    self.manifest(plan)

    def test_duplicate_and_overlapping_scope_definitions_are_refused(self):
        variants = []
        p = deepcopy(self.plan); p["trees"].append(str(self.old_phase)); variants.append(p)
        p = deepcopy(self.plan); p["trees"].append(str(self.old_phase / "child")); variants.append(p)
        p = deepcopy(self.plan); p["files"].append(deepcopy(p["files"][0])); variants.append(p)
        p = deepcopy(self.plan); p["files"].append({"path": str(self.raw)}); variants.append(p)
        for plan in variants:
            with self.subTest(plan=plan["trees"]):
                with self.assertRaises(backup.ScopeError):
                    self.manifest(plan)

    def test_runtime_python_requires_exact_file_and_unchanged_hash(self):
        runtime = self.old / ".venv/lib/python3.11/site-packages/public_fixture.py"
        runtime.parent.mkdir(parents=True); runtime.write_bytes(b"# public runtime fixture\n")
        plan = deepcopy(self.plan)
        plan["files"].append({"path": str(runtime), "sha256": digest(runtime)})
        with self.assertRaisesRegex(backup.ScopeError, "checksum-listed"):
            self.manifest(plan)
        plan["runtime_python_allowlist"] = {str(runtime): digest(runtime)}
        manifest = self.manifest(plan)
        self.assertIn(str(runtime), {row["source_path"] for row in manifest["files"]})
        runtime.write_bytes(b"# substituted runtime fixture\n")
        with self.assertRaises(backup.ScopeError):
            backup.verify_sources(plan, manifest)

    def test_completion_type_status_and_gate_scope_are_verified(self):
        plan = deepcopy(self.plan)
        plan["completion_gate"]["expected_values"]["complete"] = 1
        with self.assertRaisesRegex(backup.ScopeError, "completion/budget"):
            self.manifest(plan)
        status = json.loads(self.status.read_text()); status["jobs"]["h000"]["status"] = "running"
        write_json(self.status, status)
        with self.assertRaisesRegex(backup.ScopeError, "quiescent"):
            self.manifest()
        plan = deepcopy(self.plan); plan["completion_gate"]["results_file"] = str(self.active / "result.json")
        with self.assertRaises(backup.ScopeError):
            self.manifest(plan)

    def test_completed_controller_must_be_exited_when_requested(self):
        plan = deepcopy(self.plan); plan["completion_gate"]["require_controller_dead"] = True
        with self.assertRaisesRegex(backup.ScopeError, "controller.*exited"):
            self.manifest(plan)

    def test_unknown_fee_or_journal_prevents_snapshot(self):
        ledger = self.old_phase / "budget.sqlite"
        with sqlite3.connect(ledger) as db:
            db.execute("CREATE TABLE metadata(id INTEGER PRIMARY KEY,spent_nusd INTEGER,reserved_nusd INTEGER,unknown_nusd INTEGER,hard_stop_reason TEXT,cap_nusd INTEGER)")
            db.execute("INSERT INTO metadata VALUES(1,7,0,0,NULL,50)")
            db.execute("CREATE TABLE requests(id TEXT,status TEXT,actual_nusd INTEGER)")
            db.execute("INSERT INTO requests VALUES('r1','success',7)")
        plan = deepcopy(self.plan); plan["ledger_gates"] = [{"path": str(ledger),
            "success_requests": 1, "actual_nusd": 7, "hard_stop_reason": None, "cap_nusd": 50}]
        self.manifest(plan)
        with sqlite3.connect(ledger) as db: db.execute("UPDATE metadata SET unknown_nusd=5")
        with self.assertRaisesRegex(backup.ScopeError, "settled"):
            self.manifest(plan)
        with sqlite3.connect(ledger) as db: db.execute("UPDATE metadata SET unknown_nusd=0")
        Path(str(ledger) + "-journal").write_bytes(b"offline residual journal")
        with self.assertRaisesRegex(backup.ScopeError, "journal"):
            self.manifest(plan)

    def test_source_set_and_member_name_tamper_are_rejected(self):
        manifest = self.manifest()
        forged = deepcopy(manifest); forged["files"][0]["path"] = "../escape"
        with self.assertRaisesRegex(backup.ScopeError, "archive name"):
            backup.verify_sources(self.plan, forged)
        forged = deepcopy(manifest); forged["source_bytes"] += 1
        with self.assertRaisesRegex(backup.ScopeError, "totals"):
            backup.verify_sources(self.plan, forged)
        forged = deepcopy(manifest); forged["files"].append(deepcopy(forged["files"][0]))
        forged["file_count"] += 1; forged["source_bytes"] += forged["files"][-1]["bytes"]
        with self.assertRaisesRegex(backup.ScopeError, "Duplicate manifest"):
            backup.verify_sources(self.plan, forged)
        added = self.old_phase / "late-result.json"; added.write_bytes(b"new late evidence")
        with self.assertRaisesRegex(backup.ScopeError, "coverage drift"):
            backup.verify_sources(self.plan, manifest)
        added.unlink(); self.raw.write_bytes(b"changed existing evidence")
        with self.assertRaisesRegex(backup.ScopeError, "drift"):
            backup.verify_sources(self.plan, manifest)

    def test_file_mutation_during_hashing_is_refused(self):
        original_fdopen = os.fdopen
        target = self.raw
        class MutatingReader:
            def __init__(self, handle): self.handle = handle; self.changed = False
            def __enter__(self): return self
            def __exit__(self, *args): return self.handle.__exit__(*args)
            def fileno(self): return self.handle.fileno()
            def read(self, count=-1):
                block = self.handle.read(count)
                if not self.changed:
                    self.changed = True
                    with target.open("ab") as writer: writer.write(b" late mutation")
                return block
        with patch.object(backup.os, "fdopen", side_effect=lambda *a, **kw: MutatingReader(original_fdopen(*a, **kw))):
            with self.assertRaisesRegex(backup.ScopeError, "drift"):
                backup.hash_regular(target)

    def test_archive_mid_stream_mutation_fails_and_truncation_does_not_verify(self):
        manifest = self.manifest(); original_addfile = tarfile.TarFile.addfile
        def mutate_after_member(archive, info, fileobj=None):
            result = original_addfile(archive, info, fileobj)
            if info.name == str(self.raw.relative_to(self.base)):
                with self.raw.open("ab") as changed: changed.write(b"changed during pack")
            return result
        with patch.object(backup.tarfile.TarFile, "addfile", new=mutate_after_member):
            with self.assertRaisesRegex(backup.ScopeError, "changed|drift"):
                backup.pack_stdout(self.plan, manifest, io.BytesIO())
        # Re-enumerating is explicit: the failed stream is never promoted.
        manifest = self.manifest(); stream = io.BytesIO()
        backup.pack_stdout(self.plan, manifest, stream)
        run, report = self.verify_archive(stream.getvalue()[:-8], manifest, "truncated")
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse(report.exists())

    def test_output_guards_and_cli_require_manifest_sha_and_explicit_execute(self):
        with self.assertRaises(backup.ScopeError):
            backup.guard_output(self.plan, self.old_phase / "manifest.json")
        existing = self.case / "existing.json"; existing.write_text("preserve")
        with self.assertRaises(backup.ScopeError): backup.guard_output(self.plan, existing)
        manifest = self.manifest(); manifest_path = self.case / "manifest.json"; write_json(manifest_path, manifest)
        command = [sys.executable, "-I", str(HELPER), "--plan", str(self.plan_file),
            "--plan-sha256", self.plan_sha, "--mode", "pack-stdout", "--manifest", str(manifest_path)]
        for suffix in ([], ["--manifest-sha256", digest(manifest_path)]):
            run = subprocess.run(command + suffix, capture_output=True, timeout=20)
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, b"")
            self.assertEqual(json.loads(run.stderr)["status"], "refused")
        self.assertEqual(existing.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
