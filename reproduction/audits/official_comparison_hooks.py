#!/usr/bin/env python3
"""External measurements for isolated official-script controls. No algorithm edits."""
from __future__ import annotations
import argparse
from collections import defaultdict, deque
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import threading
import time

CONFIG = {}
_stage_context = None
_phase = "unclassified"
_method_times = {}
_recordings = []
_calls = []
_lock = threading.RLock()
_replay = False


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def fingerprint(entries, *, ignore_ids=False):
    rows = []
    for entry in entries:
        row = dict(entry)
        if ignore_ids:
            row.pop("id", None)
        rows.append(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
    return hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()


def request_body(kwargs):
    # Credentials/headers/client options are deliberately never recorded.
    allowed = {"model", "messages", "temperature", "top_p", "max_tokens",
               "max_completion_tokens", "response_format", "stream", "n", "seed"}
    if set(kwargs) - allowed:
        raise RuntimeError("Unexpected request field in bounded comparison")
    body = dict(kwargs)
    if body.get("stream") is False:
        body.pop("stream")
    return body


def request_key(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def set_stage(name):
    global _stage_context, _phase
    import api_meter
    if _stage_context is not None:
        _stage_context.__exit__(None, None, None)
    _phase = name
    _stage_context = api_meter.stage(name)
    _stage_context.__enter__()


def method_timings_summary():
    return dict(_method_times)


def close_memory(memory):
    memory.embedding_retriever.client.close()
    memory.manager.client.close()


def after_load(memory, collection_name, mode):
    from openai import OpenAI
    old = memory.manager.client
    memory.manager.client = OpenAI(max_retries=0, timeout=120)
    old.close()
    set_stage("construct" if mode == "construct" else "offline-update")
    if mode == "offline":
        _check_pre(memory)


def after_construct(memory, question_id, construction_time):
    entries = memory.embedding_retriever.get_all()
    write_json(Path(CONFIG["output_dir"]) / "pre_entries.json", entries)
    write_json(Path(CONFIG["output_dir"]) / "official_construct.json", {
        "status": "complete", "question_id": question_id,
        "construction_seconds": construction_time, "entry_count": len(entries),
        "token_stats": dict(memory.token_stats),
        "content_fingerprint_without_UUID": fingerprint(entries, ignore_ids=True),
        "effective_r": memory.compressor.config.compress_config["rate"],
        "effective_th": memory.shortmem_buffer_manager.max_tokens,
    })
    set_stage("online-qa-judge")


def after_online(memory, question_id, save_data):
    close_memory(memory)
    write_json(Path(CONFIG["output_dir"]) / "official_online_complete.json",
               {"status": "complete", "question_id": question_id})


def before_offline(memory, collection_name):
    set_stage("offline-update")
    _method_times["outer_started_monotonic"] = time.monotonic()


def after_offline(memory, collection_name):
    _method_times["outer_seconds_including_audit_exports"] = (
        time.monotonic() - _method_times["outer_started_monotonic"])
    entries = memory.embedding_retriever.get_all()
    write_json(Path(CONFIG["output_dir"]) / "post_entries.json", entries)
    write_json(Path(CONFIG["output_dir"]) / "official_offline.json", {
        "status": "complete", "collection_name": collection_name,
        "token_stats": dict(memory.token_stats), "entry_count": len(entries),
        "method_timings": method_timings_summary(),
    })
    close_memory(memory)


def _check_pre(memory):
    entries = memory.embedding_retriever.get_all()
    proof = {"entry_count": len(entries), "entry_fingerprint": fingerprint(entries),
             "collection_name": memory.embedding_retriever.collection_name}
    expected_path = CONFIG.get("expected_entries_file")
    if expected_path:
        expected = json.loads(Path(expected_path).read_text())
        observed_by_id = {str(e["id"]): e for e in entries}
        reference_by_id = {str(e["id"]): e for e in expected}
        if not entries or observed_by_id.keys() != reference_by_id.keys():
            raise RuntimeError("Control opened wrong/empty/changed pre-memory collection")
        maximum_error = 0.0
        for eid, a in observed_by_id.items():
            b = reference_by_id[eid]
            if {k: v for k, v in a.items() if k != "vector"} != {k: v for k, v in b.items() if k != "vector"}:
                raise RuntimeError("Control changed source identity or payload")
            va, vb = a.get("vector"), b.get("vector")
            if not isinstance(va, list) or not isinstance(vb, list) or len(va) != len(vb):
                raise RuntimeError("Missing or mismatched control vectors")
            error = max((abs(x - y) for x, y in zip(va, vb)), default=0)
            if not math.isfinite(error) or error > 1e-6:
                raise RuntimeError("Control vector changed beyond float32 reload tolerance")
            maximum_error = max(maximum_error, error)
        proof.update(reference_entry_fingerprint=fingerprint(expected),
                     identical_IDs_and_nonvector_fields=True,
                     max_vector_absolute_error=maximum_error, vector_reload_tolerance=1e-6)
    write_json(Path(CONFIG["output_dir"]) / "loaded_pre_proof.json", proof)


@contextmanager
def session(config_path, replay=False):
    global CONFIG, _stage_context, _method_times, _recordings, _calls, _replay
    CONFIG = json.loads(Path(config_path).read_text())
    _replay = replay
    _method_times, _recordings, _calls = {}, [], []
    sys.path.insert(0, str(Path(CONFIG["root"]) / "reproduction"))
    from openai.resources.chat.completions import Completions, AsyncCompletions
    from openai.types.chat import ChatCompletion
    import httpx
    import api_meter
    from lightmem.memory.lightmem import LightMemory
    from lightmem.configs.logging.base import LoggingConfig
    # Match the wrapper's external logging configuration on both arms.
    LoggingConfig(level="WARNING", console_enabled=True, file_enabled=False).apply()

    output = Path(CONFIG["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    recording_file = Path(CONFIG["recording_path"])
    if (output / "session.json").exists() or (not replay and recording_file.exists()):
        raise RuntimeError("Existing comparison output requires review; no overwrite or retry")
    cache = defaultdict(deque)
    replay_violations = []
    interceptor_failures = []
    if replay:
        for item in json.loads(recording_file.read_text())["records"]:
            if item["stage"] == "construct":
                cache[item["request_sha256"]].append(item)
    meter_context = None
    meter = None
    if not replay:
        meter_context = api_meter.metered_openai(output / "api_usage.json", CONFIG["budget_usd"])
        meter = meter_context.__enter__()
    original_create = Completions.create
    original_async = AsyncCompletions.create
    original_send = httpx.Client.send
    original_queue = LightMemory.construct_update_queue_all_entries
    original_update = LightMemory.offline_update_all_entries

    def _create(resource, *args, **kwargs):
        if args:
            raise RuntimeError("Comparison permits keyword SDK arguments only")
        body = request_body(kwargs)
        key = request_key(body)
        if replay:
            with _lock:
                if not cache[key]:
                    replay_violations.append(key)
                    write_json(output / "replay_mismatch.json", {
                        "request_sha256": key, "request": body,
                        "available_request_hashes": [k for k, v in cache.items() if v],
                    })
                    raise RuntimeError("Recorded-response cache miss; network forbidden")
                item = cache[key].popleft()
                _calls.append({"stage": _phase, "request_sha256": key,
                               "usage": item["response"]["usage"], "paid": False})
            return ChatCompletion.model_validate(item["response"])
        response = original_create(resource, **kwargs)
        with _lock:
            _recordings.append({"stage": _phase, "request_sha256": key,
                                "request": body, "response": response.model_dump(mode="json")})
            _calls.append({"stage": _phase, "request_sha256": key,
                           "usage": response.usage.model_dump(), "paid": True})
            write_json(recording_file, {"records": _recordings, "includes_credentials": False})
        return response

    def create(resource, *args, **kwargs):
        try:
            return _create(resource, *args, **kwargs)
        except BaseException as exc:
            with _lock:
                interceptor_failures.append(type(exc).__name__)
            if meter is not None:
                meter.fail(exc)
            raise

    async def forbid_async(*args, **kwargs):
        interceptor_failures.append("unexpected_async_API")
        raise RuntimeError("Async API not permitted in this comparison")

    def forbid_network(*args, **kwargs):
        replay_violations.append("unexpected_network_attempt")
        raise RuntimeError("Network is forbidden during exact response replay")

    def queue(memory, *args, **kwargs):
        _check_pre(memory)
        start = time.monotonic()
        result = original_queue(memory, *args, **kwargs)
        _method_times["queue_seconds"] = time.monotonic() - start
        entries = memory.embedding_retriever.get_all()
        if any("update_queue" not in e["payload"] for e in entries):
            raise RuntimeError("Queue construction did not cover every source entry")
        queues = [{"id": e["id"], "update_queue": e["payload"]["update_queue"]} for e in entries]
        eligible = sorted({str(c["id"]) for e in queues for c in e["update_queue"] if c["score"] >= .8})
        write_json(output / "queued_entries.json", queues)
        write_json(output / "eligible_targets.json", {"count": len(eligible), "ids": eligible})
        return result

    def update(memory, *args, **kwargs):
        start = time.monotonic()
        result = original_update(memory, *args, **kwargs)
        _method_times["update_seconds"] = time.monotonic() - start
        _method_times["algorithm_seconds"] = _method_times.get("queue_seconds", 0) + _method_times["update_seconds"]
        return result

    Completions.create, AsyncCompletions.create = create, forbid_async
    LightMemory.construct_update_queue_all_entries = queue
    LightMemory.offline_update_all_entries = update
    if replay:
        httpx.Client.send = forbid_network
    successful = False
    try:
        yield
        if interceptor_failures:
            raise RuntimeError("A swallowed interceptor failure occurred")
        if replay_violations:
            raise RuntimeError("A replay cache/network failure occurred, including swallowed failures")
        if replay and any(cache.values()):
            raise RuntimeError("Not all official construction responses were consumed")
        if meter is not None:
            meter.assert_healthy()
        successful = True
    finally:
        if _stage_context is not None:
            _stage_context.__exit__(None, None, None)
            _stage_context = None
        Completions.create, AsyncCompletions.create = original_create, original_async
        LightMemory.construct_update_queue_all_entries = original_queue
        LightMemory.offline_update_all_entries = original_update
        httpx.Client.send = original_send
        try:
            if meter_context is not None:
                meter_context.__exit__(None if successful else RuntimeError, None, None)
        finally:
            write_json(output / "session.json", {
                "status": "complete" if successful else "failed", "response_replay": replay,
                "live_API_requests": sum(c["paid"] for c in _calls),
                "replayed_responses": sum(not c["paid"] for c in _calls),
                "interceptor_failures": interceptor_failures,
                "calls": _calls, "method_timings": method_timings_summary(),
            })


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--script", type=Path, required=True)
    args = cli.parse_args()
    # Generated official files import this exact session, not a second module.
    sys.modules["official_comparison_hooks"] = sys.modules[__name__]
    with session(args.config):
        runpy.run_path(str(args.script), run_name="__main__")


if __name__ == "__main__":
    main()
