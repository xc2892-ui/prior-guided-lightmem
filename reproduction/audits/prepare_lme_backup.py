#!/usr/bin/env python3
"""Read-only LME evidence enumeration and explicit regular-byte tar streaming.

This helper never starts SSH, inference, pruning, restoration or server control.
Its reviewed JSON scope is required by SHA. Manifest/output files must sit
outside every selected source tree and must never overwrite selected files.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
import stat
import sys
import tarfile
import uuid


class ScopeError(RuntimeError):
    pass


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def safe_absolute(value):
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts or str(path) != value:
        raise ScopeError("Absolute normalized source path required")
    return path


def unsafe_component(path):
    forbidden = {".secrets", ".ssh", ".git", ".env", "Ideas", "__pycache__", "id_rsa", "id_ed25519",
        "runtime-environment.json", "environment-dump.json", "environment.json", "environ.json"}
    return any(p in forbidden or p.endswith((".pem", ".key", ".safetensors", ".gguf", ".onnx", ".pyc"))
        or p.startswith(".env.") or p in {"pytorch_model.bin", "model.safetensors"} for p in path.parts)


def lstat_no_links(path):
    path = safe_absolute(str(path))
    for part in [*reversed(path.parents), path]:
        value = part.lstat()
        if stat.S_ISLNK(value.st_mode):
            raise ScopeError("Symlink source or parent refused")
        if part != path and not stat.S_ISDIR(value.st_mode):
            raise ScopeError("Non-directory source parent refused")
    return value


def check_path(plan, path):
    path = safe_absolute(str(path))
    if unsafe_component(path):
        raise ScopeError("Secret, environment dump, model or excluded source path refused")
    roots = [safe_absolute(r) for r in plan["allowed_roots"]]
    if not any(path.is_relative_to(r) for r in roots):
        raise ScopeError("Source path outside exact allowed roots")
    if any(path.is_relative_to(safe_absolute(r)) for r in plan["excluded_roots"]):
        raise ScopeError("Active or explicitly excluded source root refused")
    base = safe_absolute(plan["source_base"])
    if not path.is_relative_to(base):
        raise ScopeError("Source path outside archive base")
    if ".venv" in path.parts and str(path) not in plan["runtime_python_allowlist"]:
        raise ScopeError("Only explicitly checksum-listed public runtime Python may enter a venv")
    value = lstat_no_links(path)
    if not (stat.S_ISREG(value.st_mode) or stat.S_ISDIR(value.st_mode)):
        raise ScopeError("Only regular files and enumerated directories are permitted")
    return value


def identity(value):
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns]


def hash_regular(path):
    before = lstat_no_links(path)
    if not stat.S_ISREG(before.st_mode):
        raise ScopeError("Expected regular source file")
    h = hashlib.sha256()
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as handle:
        if identity(os.fstat(handle.fileno())) != identity(before):
            raise ScopeError("Source changed before hashing")
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
        after = os.fstat(handle.fileno())
    if identity(before) != identity(after) or identity(before) != identity(lstat_no_links(path)):
        raise ScopeError("Source drift during hashing")
    return h.hexdigest(), before.st_size, identity(before)


def validate_plan(plan):
    if plan.get("schema_version") != 1 or plan.get("kind") != "LME_NaiveRAG_Evidence":
        raise ScopeError("Reviewed LME evidence scope required")
    safe_absolute(plan["source_base"])
    roots = [safe_absolute(p) for p in plan["allowed_roots"]]
    if len(roots) != len(set(roots)) or not roots:
        raise ScopeError("Duplicate or empty allowed roots")
    trees = [safe_absolute(p) for p in plan["trees"]]
    if len(trees) != len(set(trees)) or any(a != b and a.is_relative_to(b) for a in trees for b in trees):
        raise ScopeError("Duplicate or overlapping source trees")
    files = [safe_absolute(row["path"]) for row in plan["files"]]
    if len(files) != len(set(files)):
        raise ScopeError("Duplicate explicit source file")
    if any(path.is_relative_to(tree) for path in files for tree in trees):
        raise ScopeError("Explicit file duplicates a recursively selected source tree")
    for path in [*trees, *files]:
        if unsafe_component(path) or not any(path.is_relative_to(r) for r in roots):
            raise ScopeError("Excluded or out-of-scope selection")
        if any(path.is_relative_to(safe_absolute(r)) for r in plan["excluded_roots"]):
            raise ScopeError("Active or excluded selection")
    for path, digest in plan["runtime_python_allowlist"].items():
        if Path(path).suffix != ".py" or len(digest) != 64 or path not in {str(p) for p in files}:
            raise ScopeError("Runtime Python allowlist must be explicit source files")


def load_plan(path, expected_sha):
    digest, _, _ = hash_regular(Path(path))
    if digest != expected_sha:
        raise ScopeError("Reviewed scope JSON SHA mismatch")
    plan = read_json(path)
    validate_plan(plan)
    return plan


def verify_gates(plan):
    for row in plan["identity_files"]:
        check_path(plan, Path(row["path"]))
        digest, size, _ = hash_regular(Path(row["path"]))
        if digest != row["sha256"] or ("bytes" in row and size != row["bytes"]):
            raise ScopeError("Frozen identity/source proof changed")
    gate = plan["completion_gate"]
    check_path(plan, Path(gate["results_file"]))
    check_path(plan, Path(gate["status_file"]))
    digest, _, _ = hash_regular(Path(gate["results_file"]))
    if digest != gate["result_sha256"]:
        raise ScopeError("Strict completed result SHA changed")
    results = read_json(gate["results_file"])
    for key, expected in gate["expected_values"].items():
        if results.get(key) != expected or type(results.get(key)) is not type(expected):
            raise ScopeError("Strict LME completion/budget identity missing")
    status_value = read_json(gate["status_file"])
    if (status_value.get("status") != "complete" or status_value.get("config_hash") != results["config_hash"]
            or status_value.get("active_jobs") or len(status_value.get("jobs", {})) != 386
            or any(v.get("status") != "complete" for v in status_value["jobs"].values())):
        raise ScopeError("LME source is not a fully completed quiescent history cohort")
    if gate.get("require_controller_dead", True):
        pid = status_value["controller_pid"]
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise ScopeError("Completed LME controller must be confirmed exited")
    for entry in plan["ledger_gates"]:
        path = Path(entry["path"]); check_path(plan, path)
        # Locked API ledgers use DELETE journaling. Never checkpoint or reset.
        if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
            raise ScopeError("Unexpected API ledger journal needs explicit closed-set review")
        with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            db.row_factory = sqlite3.Row
            meta = dict(db.execute("SELECT * FROM metadata WHERE id=1").fetchone())
            rows = [dict(r) for r in db.execute("SELECT * FROM requests")]
        if (len(rows) != entry["success_requests"] or any(r["status"] != "success" for r in rows)
                or sum(r["actual_nusd"] for r in rows) != entry["actual_nusd"]
                or meta["spent_nusd"] != entry["actual_nusd"] or meta["reserved_nusd"] or meta["unknown_nusd"]
                or meta["hard_stop_reason"] != entry["hard_stop_reason"] or meta["cap_nusd"] != entry["cap_nusd"]):
            raise ScopeError("Immutable old/new ledger carry is not fully settled")


def discover(plan):
    validate_plan(plan)
    found = set()
    for value in plan["trees"]:
        root = Path(value)
        if not stat.S_ISDIR(check_path(plan, root).st_mode):
            raise ScopeError("Exact tree root is not a real directory")
        pending = [root]
        while pending:
            folder = pending.pop()
            for entry in sorted(os.scandir(folder), key=lambda e: e.name):
                path = Path(entry.path); value = check_path(plan, path)
                if stat.S_ISDIR(value.st_mode):
                    pending.append(path)
                else:
                    found.add(path)
    for row in plan["files"]:
        path = Path(row["path"])
        if not stat.S_ISREG(check_path(plan, path).st_mode):
            raise ScopeError("Explicit input must be a regular file")
        found.add(path)
    return sorted(found)


def enumerate_sources(plan, plan_sha):
    verify_gates(plan)
    paths = discover(plan); expected = {r["path"]: r for r in plan["files"]}
    files = []
    for path in paths:
        digest, size, snapshot = hash_regular(path)
        row = expected.get(str(path), {})
        if (row.get("sha256", digest) != digest or row.get("bytes", size) != size
                or plan["runtime_python_allowlist"].get(str(path), digest) != digest):
            raise ScopeError("Explicit public/frozen source SHA or size changed")
        member = str(path.relative_to(plan["source_base"]))
        files.append({"path": member, "source_path": str(path), "bytes": size, "sha256": digest,
            "stat_identity": snapshot})
    if not files or len({r["path"] for r in files}) != len(files) or discover(plan) != paths:
        raise ScopeError("Empty/duplicate source set or directory drift")
    verify_gates(plan)
    return {"schema_version": 1, "state": "complete", "scope_plan_sha256": plan_sha,
        "source_root": plan["source_base"], "files": files, "symlinks": [],
        "file_count": len(files), "source_bytes": sum(r["bytes"] for r in files),
        "scientific_identity": plan["scientific_identity"], "model_requests": 0,
        "source_writes": 0, "archive_created": False,
        "scope_semantics": "114 imports are references, not new stores; stopped v1 and known paid203 adoption retained; no LoCoMo execution included."}


def verify_sources(plan, manifest):
    if manifest.get("state") != "complete" or manifest.get("symlinks") != []:
        raise ScopeError("Completed regular-only source manifest required")
    verify_gates(plan)
    rows = manifest["files"]
    if (manifest["file_count"] != len(rows) or manifest["source_bytes"] != sum(r["bytes"] for r in rows)
            or manifest["source_root"] != plan["source_base"] or manifest["scientific_identity"] != plan["scientific_identity"]):
        raise ScopeError("Manifest totals or scientific identity changed")
    if len({r["path"] for r in rows}) != len(rows) or len({r["source_path"] for r in rows}) != len(rows):
        raise ScopeError("Duplicate manifest source or archive member")
    if set(map(str, discover(plan))) != {r["source_path"] for r in rows}:
        raise ScopeError("Manifest source coverage drift")
    for row in rows:
        path = Path(row["source_path"]); check_path(plan, path)
        member = PurePosixPath(row["path"])
        if member.is_absolute() or ".." in member.parts or str(path.relative_to(plan["source_base"])) != row["path"]:
            raise ScopeError("Unsafe manifest archive name")
        digest, size, snapshot = hash_regular(path)
        if (digest, size, snapshot) != (row["sha256"], row["bytes"], row["stat_identity"]):
            raise ScopeError("Source drift after manifest freeze")
        expected = next((r for r in plan["files"] if r["path"] == str(path)), {})
        if expected.get("sha256", digest) != digest or expected.get("bytes", size) != size or plan["runtime_python_allowlist"].get(str(path), digest) != digest:
            raise ScopeError("Frozen explicit source no longer matches the reviewed scope")


def guard_output(plan, path):
    path = safe_absolute(str(Path(path).absolute()))
    if any(path.is_relative_to(Path(tree)) for tree in plan["trees"]) or path in {Path(r["path"]) for r in plan["files"]}:
        raise ScopeError("Output inside selected source refused")
    lstat_no_links(path.parent)
    if path.exists() or path.is_symlink():
        raise ScopeError("Existing output must never be overwritten")


def pack_stdout(plan, manifest, output):
    """Explicit caller-supplied stream; no paths, SSH or transfer is opened here."""
    verify_sources(plan, manifest)
    with gzip.GzipFile(fileobj=output, mode="wb", compresslevel=1, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
            for row in manifest["files"]:
                path = Path(row["source_path"]); check_path(plan, path)
                if identity(lstat_no_links(path)) != row["stat_identity"]:
                    raise ScopeError("Source drift immediately before archive read")
                h = hashlib.sha256(); total = 0
                with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb") as source:
                    class Reader:
                        def read(self, count=-1):
                            nonlocal total
                            block = source.read(count); h.update(block); total += len(block)
                            return block
                    info = tarfile.TarInfo(row["path"]); info.size = row["bytes"]
                    info.mode = 0o600; info.mtime = 0
                    archive.addfile(info, Reader())
                    if source.read(1) or identity(os.fstat(source.fileno())) != row["stat_identity"]:
                        raise ScopeError("Source changed during archive stream")
                if total != row["bytes"] or h.hexdigest() != row["sha256"] or identity(lstat_no_links(path)) != row["stat_identity"]:
                    raise ScopeError("Archive-read source SHA/size drift")
    verify_sources(plan, manifest)
    return {"status": "stream_completed_source_unchanged", "files": len(manifest["files"]),
        "source_bytes": manifest["source_bytes"], "local_archive_verified": False}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True); cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--mode", choices=("inspect", "enumerate", "verify-sources", "pack-stdout"), default="inspect")
    cli.add_argument("--manifest", type=Path); cli.add_argument("--manifest-sha256")
    cli.add_argument("--execute", action="store_true")
    args = cli.parse_args(argv); plan = load_plan(args.plan, args.plan_sha256)
    if args.mode == "inspect":
        print(json.dumps({"status": "scope_inspection_only", "trees": plan["trees"], "explicit_files": len(plan["files"]), "API_requests": 0})); return 0
    if not args.manifest:
        raise ScopeError("Manifest path required")
    if args.mode == "enumerate":
        guard_output(plan, args.manifest)
        value = enumerate_sources(plan, args.plan_sha256)
        with args.manifest.open("x") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False); handle.write("\n")
        print(json.dumps({"status": "source_manifest_complete_no_archive", "manifest_sha256": hash_regular(args.manifest)[0], "files": value["file_count"], "source_bytes": value["source_bytes"]})); return 0
    if not args.manifest_sha256 or hash_regular(args.manifest)[0] != args.manifest_sha256:
        raise ScopeError("Frozen source manifest SHA required")
    manifest = read_json(args.manifest)
    if manifest["scope_plan_sha256"] != args.plan_sha256:
        raise ScopeError("Manifest belongs to a different reviewed scope")
    if args.mode == "verify-sources":
        verify_sources(plan, manifest); print(json.dumps({"status": "sources_unchanged", "archive_verified": False})); return 0
    if not args.execute:
        raise ScopeError("Archive streaming requires explicit execute")
    result = pack_stdout(plan, manifest, sys.stdout.buffer)
    print(json.dumps(result), file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        # No exception repr/provider/credentials/locals in diagnostic output.
        print(json.dumps({"status": "refused", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(1)
