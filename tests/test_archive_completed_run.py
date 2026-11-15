"""Offline storage safety tests; no models, credentials, network or remote host."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from reproduction import archive_completed_run as archive


CONFIG = "a" * 64


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.question = self.root / "questions" / "test-history"
        self.question.mkdir(parents=True)
        (self.root / "protocol.json").write_text(json.dumps({"config_hash": CONFIG}))
        self.names = archive.LME_STAGES
        self.markers()
        for store in archive.STORES:
            folder = self.question / store
            (folder / "empty").mkdir(parents=True)
            (folder / "db").mkdir()
            (folder / "db" / "chroma.sqlite3").write_bytes((store + "-PRIVATE-CONTENT").encode() * 100)
            (folder / "db" / "zero").write_bytes(b"")
        (self.question / "entries.json").write_text("PRIVATE-ENTRY-CONTENT")
        (self.root / "api_usage.json").write_text("PRIVATE-LEDGER-CONTENT")

    def markers(self, names=None):
        for name in names or self.names:
            (self.question / (name + ".json")).write_text(json.dumps({"stage": name, "status": "complete", "config_hash": CONFIG}))

    def execute(self, *, prune=False):
        return archive.archive_question(self.question, CONFIG, self.names, execute=True, prune=prune)

    def snapshot(self):
        return {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}

    def test_default_dry_run_has_no_writes_and_prints_only_counts(self):
        before = self.snapshot()
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(archive.main(["--run-root", str(self.root)]), 0)
        self.assertEqual(before, self.snapshot())
        summary = json.loads(output.getvalue())
        self.assertTrue(summary["dry_run"])
        self.assertEqual(summary["question_counts"], {"dry_run": 1})
        self.assertNotIn("PRIVATE", output.getvalue())

    def test_archive_verify_prune_restore_roundtrip_and_idempotence(self):
        before = self.snapshot()
        first = self.execute(prune=True)
        self.assertEqual(first["status"], "archived")
        self.assertTrue(first["pruned"])
        self.assertFalse((self.question / "pre_store").exists())
        self.assertFalse((self.question / "post_store").exists())
        self.assertEqual((self.root / "api_usage.json").read_bytes(), before["api_usage.json"])
        for key, value in before.items():
            if "/pre_store/" not in key and "/post_store/" not in key:
                self.assertEqual((self.root / key).read_bytes(), value)
        manifest = archive.verify_question(self.question, CONFIG)
        self.assertEqual(len(manifest["files"]), 4)
        self.assertIn("pre_store/empty", manifest["directories"])
        sidecar = json.loads((self.question / archive.MANIFEST).read_text())
        self.assertEqual(sidecar["config_hash"], CONFIG)
        original_archive = (self.question / archive.ARCHIVE).read_bytes()
        self.assertEqual(self.execute(prune=True)["status"], "already_archived")
        self.assertEqual((self.question / archive.ARCHIVE).read_bytes(), original_archive)
        self.assertEqual(archive.restore_question(self.question, CONFIG)["restored_stores"], 2)
        for key, value in before.items():
            self.assertEqual((self.root / key).read_bytes(), value)
        self.assertEqual(archive.restore_question(self.question, CONFIG)["status"], "already_restored")
        archive.verify_question(self.question, CONFIG)

    def test_archive_contains_only_two_stores_and_manifest(self):
        self.execute()
        with tarfile.open(self.question / archive.ARCHIVE) as handle:
            names = handle.getnames()
            self.assertEqual(names[0], archive.MANIFEST)
            self.assertTrue(all(name == archive.MANIFEST or name.split("/")[0] in archive.STORES for name in names))
            self.assertTrue(all(member.isfile() or member.isdir() for member in handle.getmembers()))
        self.assertTrue((self.question / "entries.json").exists())

    def test_incomplete_missing_or_unknown_hash_never_deletes(self):
        for variant in ("in_progress", "missing", "wrong_hash", "unknown_root_hash"):
            self.markers()
            path = self.question / "post-judge.json"
            if variant == "missing":
                path.unlink()
            elif variant == "in_progress":
                path.write_text(json.dumps({"stage": "post-judge", "status": "in_progress", "config_hash": CONFIG}))
            elif variant == "wrong_hash":
                path.write_text(json.dumps({"stage": "post-judge", "status": "complete", "config_hash": "b" * 64}))
            with self.subTest(variant=variant), self.assertRaises(archive.ArchiveError):
                archive.archive_question(self.question, "unknown" if variant == "unknown_root_hash" else CONFIG, execute=True, prune=True)
            self.assertTrue((self.question / "pre_store" / "db" / "chroma.sqlite3").exists())
            self.assertFalse((self.question / archive.ARCHIVE).exists())

    def test_symlink_store_file_and_stage_are_refused(self):
        targets = [self.question / "pre_store" / "link", self.question / "construct.json"]
        for target in targets:
            self.markers()
            target.unlink(missing_ok=True)
            target.symlink_to(self.question / "entries.json")
            with self.subTest(target=target.name), self.assertRaises(archive.ArchiveError):
                self.execute(prune=True)
            target.unlink()
        self.markers()
        shutil.rmtree(self.question / "post_store")
        (self.question / "post_store").symlink_to(self.question / "pre_store", target_is_directory=True)
        with self.assertRaises(archive.ArchiveError):
            self.execute(prune=True)
        self.assertTrue((self.question / "pre_store").exists())

    def test_forbidden_directories_never_collected(self):
        for name in archive.FORBIDDEN:
            forbidden = self.question / "pre_store" / name
            forbidden.mkdir()
            (forbidden / "do-not-read").write_bytes(b"FORBIDDEN")
            with self.subTest(name=name), self.assertRaises(archive.ArchiveError):
                self.execute(prune=True)
            shutil.rmtree(forbidden)
        self.assertFalse((self.question / archive.ARCHIVE).exists())

    def test_existing_invalid_archive_never_overwritten_and_no_delete(self):
        path = self.question / archive.ARCHIVE
        path.write_bytes(b"existing-invalid")
        with self.assertRaises(archive.ArchiveError):
            self.execute(prune=True)
        self.assertEqual(path.read_bytes(), b"existing-invalid")
        self.assertTrue((self.question / "pre_store").exists())

    def test_tampered_archive_refused_even_if_gzip_still_parses(self):
        self.execute()
        path = self.question / archive.ARCHIVE
        content = bytearray(path.read_bytes())
        content[-1] ^= 1
        path.write_bytes(content)
        with self.assertRaises(archive.ArchiveError):
            self.execute(prune=True)
        self.assertTrue((self.question / "pre_store").exists())

    def test_actual_tar_payload_tampering_caught_when_outer_hash_updated(self):
        self.execute()
        path = self.question / archive.ARCHIVE
        rewritten = self.question / "rewritten.tar.gz"
        with tarfile.open(path, "r:gz") as source, tarfile.open(rewritten, "w:gz") as destination:
            for member in source:
                content = source.extractfile(member).read() if member.isfile() else None
                if member.name.endswith("chroma.sqlite3"):
                    content = b"X" * len(content)
                destination.addfile(member, io.BytesIO(content) if content is not None else None)
        rewritten.replace(path)
        sidecar_path = self.question / archive.MANIFEST
        sidecar = json.loads(sidecar_path.read_text())
        sidecar["archive_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        sidecar_path.write_text(json.dumps(sidecar))
        with self.assertRaises(archive.ArchiveError):
            archive.verify_question(self.question, CONFIG)
        self.assertTrue((self.question / "pre_store").exists())

    def test_unsafe_duplicate_and_symlink_tar_members_are_refused(self):
        self.execute()
        path = self.question / archive.ARCHIVE
        original = path.read_bytes()
        sidecar_path = self.question / archive.MANIFEST
        original_sidecar = json.loads(sidecar_path.read_text())
        for kind in ("traversal", "duplicate", "symlink"):
            path.write_bytes(original)
            rewritten = self.question / "rewritten.tar.gz"
            with tarfile.open(path, "r:gz") as source, tarfile.open(rewritten, "w:gz") as destination:
                for member in source:
                    content = source.extractfile(member).read() if member.isfile() else None
                    destination.addfile(member, io.BytesIO(content) if content is not None else None)
                added = tarfile.TarInfo("../escape" if kind == "traversal" else "post_store/escape")
                if kind == "duplicate":
                    added = tarfile.TarInfo(archive.MANIFEST)
                if kind == "symlink":
                    added.type, added.linkname = tarfile.SYMTYPE, "../../escape"
                destination.addfile(added)
            rewritten.replace(path)
            sidecar = {**original_sidecar, "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            sidecar_path.write_text(json.dumps(sidecar))
            with self.subTest(kind=kind), self.assertRaises(archive.ArchiveError):
                self.execute(prune=True)
            self.assertTrue((self.question / "pre_store").exists())
            self.assertFalse((self.root / "escape").exists())

    def test_truncated_gzip_refused_even_with_updated_outer_digest(self):
        self.execute()
        path = self.question / archive.ARCHIVE
        path.write_bytes(path.read_bytes()[:-8])
        sidecar_path = self.question / archive.MANIFEST
        sidecar = json.loads(sidecar_path.read_text())
        sidecar["archive_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        sidecar_path.write_text(json.dumps(sidecar))
        with self.assertRaises(archive.ArchiveError):
            self.execute(prune=True)
        self.assertTrue((self.question / "post_store").exists())

    def test_changed_source_or_stage_refuses_prune_and_restore(self):
        self.execute()
        original = (self.question / archive.ARCHIVE).read_bytes()
        database = self.question / "pre_store" / "db" / "chroma.sqlite3"
        database.write_bytes(b"CHANGED")
        with self.assertRaises(archive.ArchiveError):
            self.execute(prune=True)
        with self.assertRaises(archive.ArchiveError):
            archive.restore_question(self.question, CONFIG)
        self.assertEqual(database.read_bytes(), b"CHANGED")
        self.assertEqual((self.question / archive.ARCHIVE).read_bytes(), original)

    def test_source_change_during_archive_never_publishes_or_deletes(self):
        original = archive._read_tar
        def changing(*args, **kwargs):
            result = original(*args, **kwargs)
            (self.question / "post_store" / "new-unarchived-file").write_bytes(b"new")
            return result
        with patch.object(archive, "_read_tar", side_effect=changing), self.assertRaises(archive.ArchiveError):
            self.execute(prune=True)
        self.assertTrue((self.question / "post_store" / "new-unarchived-file").exists())
        self.assertFalse((self.question / archive.ARCHIVE).exists())
        self.assertFalse(list(self.question.glob(".stores-*.tmp")))

    def test_source_change_after_quarantine_move_rolls_back_without_delete(self):
        self.execute()
        original = archive._check_sources
        def changing(question, *args, **kwargs):
            if question.name.startswith(".stores-prune-"):
                (question / "pre_store" / "new-file").write_bytes(b"preserve")
            return original(question, *args, **kwargs)
        with patch.object(archive, "_check_sources", side_effect=changing), self.assertRaises(archive.ArchiveError):
            self.execute(prune=True)
        self.assertEqual((self.question / "pre_store" / "new-file").read_bytes(), b"preserve")
        self.assertTrue((self.question / "post_store").exists())
        self.assertFalse(list(self.question.glob(".stores-prune-*")))

    def test_restore_only_missing_directory_never_replaces_existing(self):
        self.execute()
        before = (self.question / "pre_store" / "db" / "chroma.sqlite3").stat().st_ino
        shutil.rmtree(self.question / "post_store")
        self.assertEqual(archive.restore_question(self.question, CONFIG)["restored_stores"], 1)
        self.assertEqual((self.question / "pre_store" / "db" / "chroma.sqlite3").stat().st_ino, before)
        archive.verify_question(self.question, CONFIG)

    def test_stage_fingerprint_change_refuses_existing_archive(self):
        self.execute()
        path = self.question / "construct.json"
        path.write_text(path.read_text() + "\n")
        with self.assertRaises(archive.ArchiveError):
            self.execute(prune=True)
        self.assertTrue((self.question / "pre_store").exists())

    def test_missing_sidecar_after_interrupted_publish_recovers_from_sources(self):
        self.execute()
        (self.question / archive.MANIFEST).unlink()
        self.assertEqual(self.execute(prune=True)["status"], "already_archived")
        archive.verify_question(self.question, CONFIG)

    def test_custom_seven_stage_names_and_cli_verify_restore(self):
        custom = ("construct", "snapshot-pre", "clone-post", "offline-update", "post-retrieve", "post-qa", "post-judge")
        for name in self.names:
            (self.question / (name + ".json")).unlink()
        self.markers(custom)
        self.names = custom
        with redirect_stdout(io.StringIO()):
            self.assertEqual(archive.main(["--run-root", str(self.root), "--stage-names", *custom, "--execute", "--prune-stores"]), 0)
            self.assertEqual(archive.main(["--run-root", str(self.root), "--stage-names", *custom, "--verify"]), 0)
            self.assertEqual(archive.main(["--run-root", str(self.root), "--stage-names", *custom, "--restore"]), 0)
        self.assertTrue((self.question / "pre_store").exists())

    def test_interrupted_quarantine_is_preserved_and_requires_review(self):
        self.execute()
        quarantine = self.question / ".stores-prune-interrupted"
        quarantine.mkdir()
        (quarantine / "preserve").write_bytes(b"unreviewed")
        with self.assertRaises(archive.ArchiveError):
            self.execute(prune=True)
        with self.assertRaises(archive.ArchiveError):
            archive.restore_question(self.question, CONFIG)
        self.assertEqual((quarantine / "preserve").read_bytes(), b"unreviewed")

    def test_prune_needs_explicit_execute(self):
        with self.assertRaises(archive.ArchiveError):
            archive.archive_question(self.question, CONFIG, prune=True)
        self.assertTrue((self.question / "pre_store").exists())


if __name__ == "__main__":
    unittest.main()
