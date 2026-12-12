#!/usr/bin/env python3
"""Traceable external compatibility shim around the frozen HW3 adapters.

Only the added JSON syntax precheck and LoCoMo's length precheck inside an
offline update LLM call are bypassed. The unchanged upstream update method
owns its parse-error -> ignore fallback. Transport, accounting, construction
and vector-store errors remain strict. No request is retried, changed,
synthesized or dropped by this shim.

Usage: run_official_compatible_adapter.py --adapter lme|locomo <adapter args>
The legacy adapter_config_hash does NOT include this file. A separate manifest
and controller-frozen shim hash are required for provenance.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import uuid


UPDATE_CONTEXT = ContextVar("official_compatible_update_context", default=None)
_installation_lock = threading.RLock()
_installed = False


class CompatibilityAuditError(RuntimeError):
    """Safe local failure label; no response or credential in exception text."""


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def json_value(value):
    """Full SDK response serialization; deliberately no repr/default=str."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if callable(getattr(value, "model_dump", None)):
        return json_value(value.model_dump(mode="json"))
    raise CompatibilityAuditError("Unsupported audit serialization type")


def request_body_hash(prepared):
    # HTTP headers/query overrides and credentials are never persisted. The
    # model-input body is hashed only; its plaintext is not written here.
    body = {}
    for key, value in prepared.items():
        if key in {"extra_headers", "extra_query", "timeout", "api_key", "authorization"}:
            continue
        if value is None or (type(value).__module__.startswith("openai")
                             and type(value).__name__ in {"NotGiven", "Omit"}):
            continue
        body[key] = json_value(value)
    return canonical_hash(body)


def atomic_json(path, value, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise CompatibilityAuditError("Existing immutable audit record")
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class CompatibilitySession:
    def __init__(self, output, common, adapter, meter, *, benchmark, vendor=None):
        self.output = Path(output).resolve()
        self.audit_root = self.output / "official_compatibility"
        self.common, self.adapter, self.meter = common, adapter, meter
        self.benchmark, self.vendor = benchmark, Path(vendor) if vendor else None
        self.run_id = uuid.uuid4().hex
        self.lock = threading.RLock()
        self.local = threading.local()
        self.requests = {}
        self.fallbacks = []
        self.active_stage = None
        sources = {"shim": digest(__file__), "longmemeval_adapter": digest(common.__file__),
                   "api_meter": digest(meter.__file__)}
        if adapter is not common:
            sources["locomo_adapter"] = digest(adapter.__file__)
        if self.vendor:
            source = self.vendor / "src/lightmem/factory/memory_manager/openai.py"
            if source.is_file():
                sources["upstream_memory_manager"] = digest(source)
        self.manifest = {
            "version": 1, "benchmark": benchmark, "source_sha256": sources,
            "legacy_adapter_config_hash_covers_this_shim": False,
            "provenance_requirement": "Controller must freeze this shim SHA separately; retain original adapter hashes unchanged.",
            "policy": {
                "changed": "Only offline-update generate_response JSON prevalidation and LoCoMo's length rejection while inside _call_update_llm are bypassed; original upstream method parses/ignores unchanged.",
                "preserved": ["all prompts/model parameters/thresholds", "original API calls and responses", "actual usage and budget settlement", "strict construction JSON check", "strict network/accounting/vector-store failures", "no implicit retries"],
                "locomo_finish_reason_overlay": "Only offline-update inside _call_update_llm allows length as well as stop, with exactly one choice and nonempty text still required; every other stage and finish reason keeps the original strict check.",
                "old_complete_stages": "Old strict-stage success proves no malformed JSON passed that guard; source/protocol identity and whole-history coverage still require controller verification.",
            },
            "response_audit": "Full SDK response payload, finish reasons and usage; no truncation; request body SHA only, no request plaintext/headers/credentials.",
            "runtime_deviation": "Response audit filesystem writes occur after settlement and may add measured stage overhead.",
        }
        self.manifest_hash = canonical_hash(self.manifest)

    def stage_info(self):
        with self.lock:
            return dict(self.active_stage) if self.active_stage else {
                "stage": self.meter._stage_name(), "stage_folder": None,
                "legacy_config_hash": None}

    def record_fallback(self, context, result):
        request_id = context.get("invalid_request_id")
        if not request_id or request_id not in self.requests:
            raise CompatibilityAuditError("Malformed update has no metered response audit")
        if not isinstance(result, dict) or result.get("action") != "ignore" or "usage" not in result:
            raise CompatibilityAuditError("Upstream parse fallback did not return ignore with usage")
        response_file = self.audit_root / "responses" / (request_id + ".json")
        if not response_file.is_file():
            raise CompatibilityAuditError("Malformed response was not durably audited")
        event = {"version": 1, "recorded_at": utc(), **self.stage_info(),
                 "compatibility_manifest_sha256": self.manifest_hash,
                 "local_request_id": request_id,
                 "response_audit_relative_path": str(response_file.relative_to(self.output)),
                 "target_entry_id": context.get("target_entry_id"),
                 "parse_error_type": context["parse_error_type"],
                 "original_upstream_action": "ignore", "usage_retained": json_value(result["usage"]),
                 "new_request_sent_by_fallback": False}
        atomic_json(self.audit_root / "fallbacks" / (request_id + ".json"), event)
        with self.lock:
            self.fallbacks.append(event)

    def compatible_capture(self, memory):
        original_generate = memory.manager.generate_response
        failures = self.original_capture(memory)
        strict_generate = memory.manager.generate_response
        strict_update = memory.manager._call_update_llm

        @functools.wraps(original_generate)
        def generate(*args, **kwargs):
            context = UPDATE_CONTEXT.get()
            eligible = (self.meter._stage_name() == "offline-update" and context is not None
                        and kwargs.get("response_format", {}).get("type") == "json_object")
            if not eligible:
                return strict_generate(*args, **kwargs)
            self.local.last_response_id = None
            try:
                value = original_generate(*args, **kwargs)
            except Exception as error:
                with self.lock:
                    failures.append({"component": "generate_response", "error_type": type(error).__name__})
                raise
            # Observe syntax only. Return the exact object, and let the
            # unchanged upstream _call_update_llm own its try/except fallback.
            if isinstance(value, tuple) and len(value) == 2:
                try:
                    json.loads(value[0])
                except (ValueError, TypeError) as error:
                    context.update(invalid_request_id=getattr(self.local, "last_response_id", None),
                                   parse_error_type=type(error).__name__)
            return value

        @functools.wraps(strict_update)
        def update(*args, **kwargs):
            target = args[1] if len(args) > 1 else kwargs.get("target_entry", {})
            context = {"target_entry_id": target.get("id") if isinstance(target, dict) else None}
            token = UPDATE_CONTEXT.set(context)
            try:
                result = strict_update(*args, **kwargs)
                if context.get("parse_error_type"):
                    self.record_fallback(context, result)
                return result
            finally:
                UPDATE_CONTEXT.reset(token)

        memory.manager.generate_response = generate
        memory.manager._call_update_llm = update
        return failures

    def prepare(self, instance, resource, args, kwargs):
        # Call the original gate/reservation exactly once; never modify the
        # request or its return tuple. It already validates body JSON types.
        result = self.original_prepare(instance, resource, args, kwargs)
        _, prepared, request_id = result
        if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", request_id):
            raise CompatibilityAuditError("Unsafe local request identity")
        record = {"local_request_id": request_id, "prepared_at": utc(),
                  "request_body_sha256": request_body_hash(prepared), **self.stage_info(),
                  "parameters": {key: json_value(prepared[key]) for key in (
                      "model", "max_tokens", "max_completion_tokens", "temperature", "top_p",
                      "response_format", "service_tier") if key in prepared},
                  "inside_official_update": UPDATE_CONTEXT.get() is not None}
        context = UPDATE_CONTEXT.get()
        if context is not None:
            record["target_entry_id"] = context.get("target_entry_id")
        with self.lock:
            if request_id in self.requests:
                raise CompatibilityAuditError("Duplicate metered request identity")
            self.requests[request_id] = record
        return result

    def completion_text(self, response):
        eligible = (self.meter._stage_name() == "offline-update"
                    and UPDATE_CONTEXT.get() is not None)
        if not eligible:
            return self.original_completion_text(response)
        choices = getattr(response, "choices", None)
        if not choices or len(choices) != 1:
            raise self.common.InfraFailure("Expected exactly one completion")
        choice = choices[0]
        if choice.finish_reason not in {"stop", "length"}:
            return self.original_completion_text(response)
        text = choice.message.content
        if not isinstance(text, str) or not text.strip():
            raise self.common.InfraFailure("Empty completion")
        return text

    def settle(self, instance, request_id, response, seconds):
        result = None
        settlement_error = None
        try:
            result = self.original_settle(instance, request_id, response, seconds)
        except BaseException as error:
            settlement_error = error
        # Even a settlement failure must not discard a response/known usage.
        try:
            with self.lock:
                metadata = dict(self.requests[request_id])
            body = json_value(response)
            if not isinstance(body, dict):
                raise CompatibilityAuditError("SDK response body must be an object")
            provider_id = getattr(response, "_request_id", None)
            if isinstance(response, dict):
                provider_id = response.get("_request_id", provider_id)
            record = {"version": 1, "recorded_at": utc(), "request": metadata,
                      "compatibility_manifest_sha256": self.manifest_hash,
                      "provider_request_id": provider_id,
                      "settlement_succeeded": settlement_error is None,
                      "settlement_error_type": type(settlement_error).__name__ if settlement_error else None,
                      "network_elapsed_seconds": seconds,
                      "finish_reasons": [choice.get("finish_reason") for choice in body.get("choices", [])],
                      "usage": body.get("usage"), "complete_sdk_response": body}
            atomic_json(self.audit_root / "responses" / (request_id + ".json"), record)
            with self.lock:
                self.requests[request_id]["response_audited"] = True
            self.local.last_response_id = request_id
        except BaseException:
            if settlement_error is not None:
                raise settlement_error
            raise
        if settlement_error is not None:
            raise settlement_error
        return result

    def run_stage(self, folder, name, config_hash, action, **kwargs):
        existing_complete = False
        marker = Path(folder) / (name + ".json")
        if marker.exists():
            existing_complete = self.common.read_json(marker).get("status") == "complete"
        info = {"stage": name, "stage_folder": str(Path(folder).resolve()),
                "legacy_config_hash": config_hash}
        with self.lock:
            previous = self.active_stage
            self.active_stage = info
            before = len(self.fallbacks)
        try:
            result = self.original_run_stage(folder, name, config_hash, action, **kwargs)
            if not existing_complete:
                with self.lock:
                    events = list(self.fallbacks[before:])
                atomic_json(Path(folder) / "official_compatibility" / (name + ".json"), {
                    "version": 1, "status": "completed_stage_observation", **info,
                    "compatibility_manifest_sha256": self.manifest_hash,
                    "observed_invalid_json_fallback_count": len(events),
                    "fallback_local_request_ids": [event["local_request_id"] for event in events],
                    "legacy_stage_marker_sha256": digest(marker),
                    "legacy_stage_marker_changed_by_shim": False,
                })
            return result
        finally:
            with self.lock:
                self.active_stage = previous

    @contextmanager
    def installed(self):
        global _installed
        with _installation_lock:
            if _installed:
                raise CompatibilityAuditError("Nested compatibility installation refused")
            _installed = True
        try:
            self.audit_root.mkdir(parents=True, exist_ok=True)
            manifest_path = self.audit_root / "compatibility_manifest.json"
            if manifest_path.exists():
                if self.common.read_json(manifest_path) != self.manifest:
                    raise CompatibilityAuditError("Existing external compatibility policy differs")
            else:
                atomic_json(manifest_path, self.manifest)
            self.original_capture = self.common.capture_failures
            self.original_run_stage = self.common.run_stage
            self.original_prepare = self.meter.APIMeter.prepare
            self.original_settle = self.meter.APIMeter.settle
            old_adapter_stage = self.adapter.run_stage
            self.original_completion_text = getattr(self.adapter, "completion_text", None)
            self.common.capture_failures = self.compatible_capture
            self.common.run_stage = self.run_stage
            self.adapter.run_stage = self.run_stage
            if self.original_completion_text is not None:
                self.adapter.completion_text = self.completion_text
            session = self

            def prepare(instance, resource, args, kwargs):
                return session.prepare(instance, resource, args, kwargs)

            def settle(instance, request_id, response, seconds):
                return session.settle(instance, request_id, response, seconds)

            self.meter.APIMeter.prepare = prepare
            self.meter.APIMeter.settle = settle
            error_type = None
            try:
                yield self
            except BaseException as error:
                error_type = type(error).__name__
                raise
            finally:
                self.common.capture_failures = self.original_capture
                self.common.run_stage = self.original_run_stage
                self.adapter.run_stage = old_adapter_stage
                if self.original_completion_text is not None:
                    self.adapter.completion_text = self.original_completion_text
                self.meter.APIMeter.prepare = self.original_prepare
                self.meter.APIMeter.settle = self.original_settle
                with self.lock:
                    pending = [record for record in self.requests.values() if not record.get("response_audited")]
                    count = len(self.requests)
                    fallbacks = len(self.fallbacks)
                atomic_json(self.audit_root / "runs" / (self.run_id + ".json"), {
                    "version": 1, "compatibility_manifest_sha256": self.manifest_hash,
                    "finished_at": utc(), "exception_type": error_type,
                    "prepared_requests": count, "audited_responses": count - len(pending),
                    "official_invalid_json_fallbacks": fallbacks,
                    "preparations_without_audited_response": pending,
                    "missing_response_does_not_imply_zero_charge": True,
                })
        finally:
            with _installation_lock:
                _installed = False


def main(argv=None):
    outer = argparse.ArgumentParser(description=__doc__, add_help=False)
    outer.add_argument("--adapter", choices=("lme", "longmemeval", "locomo"), required=True)
    options, remaining = outer.parse_known_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    common = importlib.import_module("run_longmemeval")
    adapter = common if options.adapter in {"lme", "longmemeval"} else importlib.import_module("run_locomo")
    args = adapter.parser().parse_args(remaining)
    if args.stage in {"inspect", "aggregate"} or not args.execute:
        return adapter.main(remaining)
    meter = importlib.import_module("api_meter")
    with CompatibilitySession(args.output, common, adapter, meter,
                              benchmark="lme" if adapter is common else "locomo",
                              vendor=args.vendor).installed():
        return adapter.main(remaining)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "infra_failure", "error_type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(2)
