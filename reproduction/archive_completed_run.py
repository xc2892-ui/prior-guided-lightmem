"""Archive completed generated stores without touching experiment evidence.

Default: read-only dry run. Use --execute to create archives, and additionally
--prune-stores to remove verified generated DB directories. --restore restores
only missing stores. Do not run against stores with an active DB writer.
Only run-root/questions/*/{pre_store,post_store} are eligible; no recursive
project search is performed. Stage records, entries and API ledgers are retained.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tarfile
import uuid


LME_STAGES = ("construct", "pre-qa", "pre-judge", "clone-post", "offline-update", "post-qa", "post-judge")
STORES = ("pre_store", "post_store")
ARCHIVE = "stores.tar.gz"
MANIFEST = "stores.manifest.json"
FORBIDDEN = {".secrets", "Ideas", "vendor"}


class ArchiveError(RuntimeError):
    """A safe failure label, without file contents or model responses."""


def _canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode()


def _regular(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        raise ArchiveError("required_file_missing") from None
    if not stat.S_ISREG(info.st_mode):
        raise ArchiveError("symlink_or_special_file_refused")
    return info


def _directory(path):
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ArchiveError("symlink_or_nondirectory_refused")


def _hash_file(path):
    _regular(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path):
    _regular(path)
    try:
        return json.loads(path.read_bytes())
    except (ValueError, UnicodeError):
        raise ArchiveError("invalid_json_metadata") from None


def _safe_parts(path):
    parts = PurePosixPath(path).parts
    if (not parts or path != PurePosixPath(path).as_posix() or path.startswith("/")
            or any(p in {".", "..", *FORBIDDEN} for p in parts) or "\\" in path):
        raise ArchiveError("unsafe_archive_path")
    return parts


def _stages(names):
    names = tuple(names)
    if len(names) != 7 or len(set(names)) != 7 or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) for name in names):
        raise ArchiveError("exactly_seven_safe_stage_names_required")
    return names


def _stage_hashes(question, config_hash, names):
    if not isinstance(config_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", config_hash):
        raise ArchiveError("unknown_config_hash")
    result = {}
    for name in _stages(names):
        path = question / (name + ".json")
        record = _read_json(path)
        if (not isinstance(record, dict) or record.get("stage") != name
                or record.get("status") != "complete" or record.get("config_hash") != config_hash):
            raise ArchiveError("incomplete_or_mismatched_stage")
        result[name] = _hash_file(path)
    return result


def _inventory(question, *, allow_missing=False):
    directories, files, present = [], [], []
    def walk(path, relative):
        _safe_parts(relative)
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            directories.append(relative)
            for child in sorted(path.iterdir()):
                walk(child, relative + "/" + child.name)
        elif stat.S_ISREG(info.st_mode):
            files.append({"path": relative, "size": info.st_size, "sha256": _hash_file(path)})
        else:
            raise ArchiveError("symlink_or_special_file_refused")
    for store in STORES:
        path = question / store
        if not path.exists() and not path.is_symlink():
            if allow_missing:
                continue
            raise ArchiveError("store_missing_without_verified_archive")
        _directory(path)
        present.append(store)
        walk(path, store)
    return {"directories": sorted(directories), "files": sorted(files, key=lambda item: item["path"])}, present


def _manifest(question, config_hash, names):
    hashes = _stage_hashes(question, config_hash, names)
    inventory, _ = _inventory(question)
    return {"version": 1, "config_hash": config_hash, "stage_names": list(names), "stage_sha256": hashes, **inventory}


def _validate_manifest(value, config_hash, hashes, names):
    if (not isinstance(value, dict) or value.get("version") != 1 or value.get("config_hash") != config_hash
            or value.get("stage_names") != list(names) or value.get("stage_sha256") != hashes
            or not isinstance(value.get("files"), list) or not isinstance(value.get("directories"), list)):
        raise ArchiveError("archive_manifest_protocol_mismatch")
    paths = set()
    for directory in value["directories"]:
        if not isinstance(directory, str) or _safe_parts(directory)[0] not in STORES or directory in paths:
            raise ArchiveError("invalid_manifest_directory")
        paths.add(directory)
    if not set(STORES).issubset(paths):
        raise ArchiveError("manifest_missing_store_roots")
    directories = set(paths)
    for item in value["files"]:
        if (not isinstance(item, dict) or not isinstance(item.get("path"), str)
                or _safe_parts(item["path"])[0] not in STORES or item["path"] in paths
                or type(item.get("size")) is not int or item["size"] < 0
                or not isinstance(item.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
            raise ArchiveError("invalid_manifest_file")
        paths.add(item["path"])
    for path in paths:
        parent = PurePosixPath(path).parent.as_posix()
        if parent != "." and parent not in directories:
            raise ArchiveError("manifest_missing_parent_directory")


def _read_tar(path, config_hash, hashes, names, *, expected=None):
    """Read and hash every member; never use extract/extractall."""
    _regular(path)
    try:
        with tarfile.open(path, "r:gz") as archive:
            first = archive.next()
            if first is None or first.name != MANIFEST or not first.isfile() or first.size > 16 * 1024 * 1024:
                raise ArchiveError("archive_manifest_missing_or_invalid")
            manifest = json.loads(archive.extractfile(first).read())
            _validate_manifest(manifest, config_hash, hashes, names)
            if expected is not None and manifest != expected:
                raise ArchiveError("archive_manifest_source_mismatch")
            wanted_files = {item["path"]: item for item in manifest["files"]}
            wanted_dirs = set(manifest["directories"])
            seen = {MANIFEST}
            while (member := archive.next()) is not None:
                name = member.name
                _safe_parts(name)
                if name in seen:
                    raise ArchiveError("duplicate_archive_member")
                seen.add(name)
                if member.isdir() and name in wanted_dirs:
                    continue
                if not member.isfile() or name not in wanted_files or member.size != wanted_files[name]["size"]:
                    raise ArchiveError("unexpected_archive_member")
                digest, total = hashlib.sha256(), 0
                with archive.extractfile(member) as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        total += len(chunk)
                        digest.update(chunk)
                if total != member.size or digest.hexdigest() != wanted_files[name]["sha256"]:
                    raise ArchiveError("archive_file_checksum_mismatch")
            if seen != {MANIFEST, *wanted_dirs, *wanted_files}:
                raise ArchiveError("archive_members_missing")
        # Read through gzip's footer as tar parsing can finish before gzip EOF.
        with gzip.open(path, "rb") as stream:
            while stream.read(1024 * 1024):
                pass
        return manifest
    except (tarfile.TarError, OSError, EOFError, ValueError, UnicodeError):
        raise ArchiveError("invalid_or_truncated_archive") from None


def _check_sources(question, manifest, *, allow_missing):
    inventory, present = _inventory(question, allow_missing=allow_missing)
    wanted = {"directories": [p for p in manifest["directories"] if p.split("/")[0] in present],
              "files": [item for item in manifest["files"] if item["path"].split("/")[0] in present]}
    if inventory != wanted:
        raise ArchiveError("source_changed_from_verified_archive")
    return present


def _fsync_dir(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish(temporary, destination):
    try:
        os.link(temporary, destination)  # Atomic, and never replaces another file.
    except FileExistsError:
        raise ArchiveError("existing_artifact_will_not_be_overwritten") from None
    temporary.unlink()
    _fsync_dir(destination.parent)


@contextmanager
def _lock(question):
    descriptor = os.open(question / ".stores-archive.lock", os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "a+") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ArchiveError("invalid_lock_file")
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _write_archive(question, manifest, config_hash, names):
    temporary = question / (".stores-" + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as raw:
            os.chmod(temporary, 0o600)
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as zipped:
                with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as archive:
                    encoded = _canonical(manifest)
                    info = tarfile.TarInfo(MANIFEST)
                    info.size, info.mode = len(encoded), 0o600
                    archive.addfile(info, io.BytesIO(encoded))
                    for directory in manifest["directories"]:
                        info = tarfile.TarInfo(directory)
                        info.type, info.mode = tarfile.DIRTYPE, 0o700
                        archive.addfile(info)
                    for item in manifest["files"]:
                        info = tarfile.TarInfo(item["path"])
                        info.size, info.mode = item["size"], 0o600
                        with (question / item["path"]).open("rb") as stream:
                            archive.addfile(info, stream)
            raw.flush()
            os.fsync(raw.fileno())
        _read_tar(temporary, config_hash, manifest["stage_sha256"], names, expected=manifest)
        _check_sources(question, manifest, allow_missing=False)
        if _stage_hashes(question, config_hash, names) != manifest["stage_sha256"]:
            raise ArchiveError("stage_changed_during_archive")
        _publish(temporary, question / ARCHIVE)
        sidecar = {**manifest, "archive_sha256": _hash_file(question / ARCHIVE)}
        _write_sidecar(question, sidecar)
    finally:
        temporary.unlink(missing_ok=True)


def _write_sidecar(question, sidecar):
    temporary = question / (".manifest-" + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            os.chmod(temporary, 0o600)
            stream.write(_canonical(sidecar))
            stream.flush()
            os.fsync(stream.fileno())
        _publish(temporary, question / MANIFEST)
    finally:
        temporary.unlink(missing_ok=True)


def verify_question(question, config_hash, names=LME_STAGES):
    """Verify provenance, the external archive digest and every archived byte."""
    _directory(question)
    names = _stages(names)
    hashes = _stage_hashes(question, config_hash, names)
    sidecar = _read_json(question / MANIFEST)
    if not isinstance(sidecar, dict):
        raise ArchiveError("invalid_sidecar_manifest")
    expected = {key: value for key, value in sidecar.items() if key != "archive_sha256"}
    if sidecar.get("archive_sha256") != _hash_file(question / ARCHIVE):
        raise ArchiveError("archive_checksum_mismatch")
    manifest = _read_tar(question / ARCHIVE, config_hash, hashes, names, expected=expected)
    _check_sources(question, manifest, allow_missing=True)
    return manifest


def _prune(question, manifest, config_hash, names):
    # Revalidate immediately before moving only the two generated stores.
    verified = verify_question(question, config_hash, names)
    if verified != manifest:
        raise ArchiveError("archive_changed_before_prune")
    present = _check_sources(question, manifest, allow_missing=True)
    if not present:
        return
    if not shutil.rmtree.avoids_symlink_attacks:
        raise ArchiveError("platform_lacks_safe_tree_deletion")
    quarantine = question / (".stores-prune-" + uuid.uuid4().hex)
    quarantine.mkdir(mode=0o700)
    moved = []
    try:
        for store in present:
            (question / store).rename(quarantine / store)
            moved.append(store)
        _check_sources(quarantine, manifest, allow_missing=True)
    except BaseException:
        for store in reversed(moved):
            if not (question / store).exists() and not (question / store).is_symlink():
                (quarantine / store).rename(question / store)
        if not any(quarantine.iterdir()):
            quarantine.rmdir()
        raise
    # Contents were compared after the move; all unrelated evidence stays put.
    shutil.rmtree(quarantine)
    _fsync_dir(question)


def archive_question(question, config_hash, names=LME_STAGES, *, execute=False, prune=False):
    question, names = Path(question), _stages(names)
    _directory(question)
    if prune and not execute:
        raise ArchiveError("pruning_requires_execute")
    if any(question.glob(".stores-prune-*")):
        raise ArchiveError("interrupted_prune_requires_review")
    if not execute:
        if (question / ARCHIVE).exists() or (question / ARCHIVE).is_symlink():
            manifest = verify_question(question, config_hash, names)
        else:
            if (question / MANIFEST).exists() or (question / MANIFEST).is_symlink():
                raise ArchiveError("orphan_manifest_requires_review")
            manifest = _manifest(question, config_hash, names)
        return {"status": "dry_run", "files": len(manifest["files"]), "source_bytes": sum(x["size"] for x in manifest["files"])}
    with _lock(question):
        if (question / ARCHIVE).exists() or (question / ARCHIVE).is_symlink():
            # Crash between atomic archive and sidecar publication: recover only
            # while both originals can independently corroborate the manifest.
            if not (question / MANIFEST).exists() and not (question / MANIFEST).is_symlink():
                expected = _manifest(question, config_hash, names)
                _read_tar(question / ARCHIVE, config_hash, expected["stage_sha256"], names, expected=expected)
                _write_sidecar(question, {**expected, "archive_sha256": _hash_file(question / ARCHIVE)})
            manifest = verify_question(question, config_hash, names)
            status = "already_archived"
        else:
            if (question / MANIFEST).exists() or (question / MANIFEST).is_symlink():
                raise ArchiveError("orphan_manifest_requires_review")
            manifest = _manifest(question, config_hash, names)
            _write_archive(question, manifest, config_hash, names)
            manifest = verify_question(question, config_hash, names)
            status = "archived"
        if prune:
            _prune(question, manifest, config_hash, names)
        return {"status": status, "pruned": prune, "files": len(manifest["files"]),
                "source_bytes": sum(x["size"] for x in manifest["files"]), "archive_bytes": (question / ARCHIVE).stat().st_size}


def restore_question(question, config_hash, names=LME_STAGES):
    question, names = Path(question), _stages(names)
    _directory(question)
    with _lock(question):
        if any(question.glob(".stores-prune-*")):
            raise ArchiveError("interrupted_prune_requires_review")
        manifest = verify_question(question, config_hash, names)
        present = _check_sources(question, manifest, allow_missing=True)
        missing = set(STORES) - set(present)
        if not missing:
            return {"status": "already_restored", "restored_stores": 0}
        temporary = question / (".stores-restore-" + uuid.uuid4().hex)
        temporary.mkdir(mode=0o700)
        try:
            for directory in manifest["directories"]:
                if directory.split("/")[0] in missing:
                    (temporary / directory).mkdir(mode=0o700, parents=True, exist_ok=True)
            with tarfile.open(question / ARCHIVE, "r:gz") as archive:
                for member in archive:
                    if member.name == MANIFEST or member.name.split("/")[0] not in missing or member.isdir():
                        continue
                    _safe_parts(member.name)
                    if not member.isfile():
                        raise ArchiveError("unsafe_restore_member")
                    with archive.extractfile(member) as source, (temporary / member.name).open("xb") as destination:
                        os.chmod(temporary / member.name, 0o600)
                        shutil.copyfileobj(source, destination)
                        destination.flush()
                        os.fsync(destination.fileno())
            _check_sources(temporary, manifest, allow_missing=True)
            for store in sorted(missing):
                if (question / store).exists() or (question / store).is_symlink():
                    raise ArchiveError("restore_destination_appeared")
                (temporary / store).rename(question / store)
            _fsync_dir(question)
            _check_sources(question, manifest, allow_missing=False)
            return {"status": "restored", "restored_stores": len(missing)}
        finally:
            shutil.rmtree(temporary)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-root", required=True, type=Path)
    cli.add_argument("--stage-names", nargs="+", help="Exactly seven marker basenames; defaults to the seven LME phases")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Create archives; default is dry-run")
    mode.add_argument("--verify", action="store_true", help="Read and verify existing archives")
    mode.add_argument("--restore", action="store_true", help="Restore missing original stores without replacing existing ones")
    cli.add_argument("--prune-stores", action="store_true", help="With --execute only, remove verified generated stores")
    args = cli.parse_args(argv)
    if args.prune_stores and not args.execute:
        cli.error("--prune-stores requires --execute")
    counts, errors = {}, {}
    try:
        root = args.run_root.absolute()
        # Reject symlinked ancestors before resolving, including the supplied root.
        for component in (root, *root.parents):
            if component.is_symlink() or component.name in FORBIDDEN:
                raise ArchiveError("unsafe_run_root")
        _directory(root)
        config = _read_json(root / "protocol.json")
        config_hash = config.get("config_hash") if isinstance(config, dict) else None
        names = _stages(args.stage_names or LME_STAGES)
        if not isinstance(config_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", config_hash):
            raise ArchiveError("unknown_config_hash")
        questions = root / "questions"
        _directory(questions)
        candidates = sorted(questions.iterdir())
        if not candidates:
            raise ArchiveError("no_question_directories")
        for question in candidates:
            try:
                if question.name in FORBIDDEN:
                    raise ArchiveError("forbidden_question_directory")
                _directory(question)
                if args.verify:
                    verify_question(question, config_hash, names)
                    result = {"status": "verified"}
                elif args.restore:
                    result = restore_question(question, config_hash, names)
                else:
                    result = archive_question(question, config_hash, names, execute=args.execute, prune=args.prune_stores)
                counts[result["status"]] = counts.get(result["status"], 0) + 1
            except (ArchiveError, OSError) as exc:
                label = str(exc) if isinstance(exc, ArchiveError) else type(exc).__name__
                errors[label] = errors.get(label, 0) + 1
    except (ArchiveError, OSError) as exc:
        label = str(exc) if isinstance(exc, ArchiveError) else type(exc).__name__
        errors[label] = errors.get(label, 0) + 1
    print(json.dumps({"question_counts": counts, "refusal_counts": errors, "dry_run": not (args.execute or args.restore or args.verify)}, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
