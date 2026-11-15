"""No-network error-path controls using the exact upstream update method."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction"))
import api_meter as meter
import run_longmemeval as common
import run_locomo as locomo
import run_official_compatible_adapter as shim


def official_method():
    path = ROOT / "vendor/LightMem/src/lightmem/factory/memory_manager/openai.py"
    nodes = [node for node in ast.walk(ast.parse(path.read_text()))
             if isinstance(node, ast.FunctionDef) and node.name == "_call_update_llm"]
    if len(nodes) != 1:
        raise AssertionError("Expected one exact official update method")
    ns = {"json": json}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["_call_update_llm"]


class FakeResponse:
    def __init__(self, content, finish_reason="stop"):
        self.content = content
        self.finish_reason = finish_reason
        self.choices = [SimpleNamespace(finish_reason=finish_reason,
                                       message=SimpleNamespace(content=content))]
        self._request_id = "provider-request-fixture"

    def model_dump(self, *, mode):
        assert mode == "json"
        return {"id": "completion-fixture", "model": "gpt-4o-mini-2024-07-18",
                "choices": [{"index": 0, "finish_reason": self.finish_reason,
                             "message": {"role": "assistant", "content": self.content}}],
                "usage": {"prompt_tokens": 13, "completion_tokens": 16000,
                          "total_tokens": 16013}}


class FakeManager:
    _call_update_llm = official_method()

    def __init__(self, instance, response, *, api_error=None, locomo_check=False):
        self.instance, self.response = instance, response
        self.api_error, self.locomo_check = api_error, locomo_check

    def generate_response(self, **kwargs):
        if self.api_error:
            raise self.api_error
        _, _, identifier = self.instance.prepare(object(), (), {
            "model": "gpt-4o-mini-2024-07-18", "max_tokens": 16000, **kwargs})
        self.instance.settle(identifier, self.response, .25)
        if self.locomo_check:
            locomo.completion_text(self.response)
        return self.response.content, {"prompt_tokens": 13, "completion_tokens": 16000,
                                       "total_tokens": 16013}


class CompatibleAdapterTests(unittest.TestCase):
    @contextmanager
    def installed(self, *, adapter=common, settlement_error=None):
        with tempfile.TemporaryDirectory() as directory:
            calls = {"prepare": 0, "settle": 0}

            def prepare(instance, resource, args, kwargs):
                calls["prepare"] += 1
                calls["forwarded_kwargs"] = kwargs
                return resource, {**kwargs, "service_tier": "default"}, f"local-{calls['prepare']}"

            def settle(instance, identifier, response, seconds):
                calls["settle"] += 1
                calls["forwarded_response"] = response
                if settlement_error:
                    raise settlement_error
                return "original-settlement-return"

            with patch.object(meter.APIMeter, "prepare", prepare), patch.object(meter.APIMeter, "settle", settle):
                session = shim.CompatibilitySession(Path(directory), common, adapter, meter,
                    benchmark="lme" if adapter is common else "locomo", vendor=ROOT / "vendor/LightMem")
                instance = object.__new__(meter.APIMeter)
                with session.installed():
                    yield session, instance, calls

    @staticmethod
    def memory(instance, response, **kwargs):
        return SimpleNamespace(manager=FakeManager(instance, response, **kwargs),
                               embedding_retriever=SimpleNamespace())

    @staticmethod
    def call_update(memory):
        return memory.manager._call_update_llm("JSON instruction",
            {"id": "target-fixture", "payload": {"memory": "synthetic target"}},
            [{"id": "source-fixture", "payload": {"memory": "synthetic source"}}])

    def test_malformed_update_matches_official_ignore_and_retains_full_response(self):
        # Longer than the real cap to ensure the audit itself never truncates.
        raw = '{"action": "' + "x" * 17001
        response = FakeResponse(raw, "length")
        with self.installed() as (session, instance, calls):
            memory = self.memory(instance, response)
            failures = common.capture_failures(memory)
            folder = session.output / "questions/test"
            folder.mkdir(parents=True)
            result = common.run_stage(folder, "offline-update", "legacy-hash",
                                      lambda: self.call_update(memory))
            self.assertEqual(result["result"]["action"], "ignore")
            self.assertEqual(result["result"]["usage"]["completion_tokens"], 16000)
            self.assertEqual(failures, [])
            self.assertEqual(calls["prepare"], 1)
            self.assertEqual(calls["settle"], 1)
            self.assertIs(calls["forwarded_response"], response)
            record = json.loads((session.audit_root / "responses/local-1.json").read_text())
            self.assertEqual(record["complete_sdk_response"]["choices"][0]["message"]["content"], raw)
            self.assertEqual(record["finish_reasons"], ["length"])
            self.assertEqual(record["usage"]["completion_tokens"], 16000)
            self.assertTrue(record["settlement_succeeded"])
            self.assertEqual(len(record["request"]["request_body_sha256"]), 64)
            evidence = json.loads((folder / "official_compatibility/offline-update.json").read_text())
            self.assertEqual(evidence["observed_invalid_json_fallback_count"], 1)
            self.assertFalse(evidence["legacy_stage_marker_changed_by_shim"])

    def test_valid_update_is_unchanged(self):
        raw = '{"action":"update","new_memory":"exact new memory"}'
        with self.installed() as (session, instance, calls):
            memory = self.memory(instance, FakeResponse(raw))
            failures = common.capture_failures(memory)
            with meter.stage("offline-update"):
                result = self.call_update(memory)
            self.assertEqual(result["action"], "update")
            self.assertEqual(result["new_memory"], "exact new memory")
            self.assertEqual(failures, [])
            self.assertEqual(session.fallbacks, [])
            self.assertEqual(calls["prepare"], calls["settle"])

    def test_construction_json_remains_strict(self):
        with self.installed() as (session, instance, calls):
            memory = self.memory(instance, FakeResponse('{"data":'))
            failures = common.capture_failures(memory)
            with meter.stage("construct"):
                with self.assertRaises(json.JSONDecodeError):
                    memory.manager.generate_response(messages=[{"role": "user", "content": "JSON"}],
                                                     response_format={"type": "json_object"})
            self.assertTrue(any(x["error_type"] == "JSONDecodeError" for x in failures))
            self.assertEqual(session.fallbacks, [])
            self.assertEqual(calls["settle"], 1)

    def test_api_exception_remains_a_failure(self):
        with self.installed() as (session, instance, calls):
            memory = self.memory(instance, FakeResponse('{}'), api_error=ConnectionError("synthetic"))
            failures = common.capture_failures(memory)
            with meter.stage("offline-update"):
                with self.assertRaises(ConnectionError):
                    self.call_update(memory)
            self.assertEqual({x["error_type"] for x in failures}, {"ConnectionError"})
            self.assertEqual(session.fallbacks, [])
            self.assertEqual(calls["prepare"], 0)

    def test_other_json_calls_in_offline_stage_are_still_strict(self):
        with self.installed() as (session, instance, calls):
            memory = self.memory(instance, FakeResponse('{"action":'))
            common.capture_failures(memory)
            with meter.stage("offline-update"):
                with self.assertRaises(json.JSONDecodeError):
                    memory.manager.generate_response(messages=[{"role": "user", "content": "JSON"}],
                                                     response_format={"type": "json_object"})
            self.assertEqual(session.fallbacks, [])

    def test_locomo_length_allowed_only_inside_offline_update(self):
        with self.installed(adapter=locomo) as (session, instance, calls):
            response = FakeResponse('{"action":', "length")
            memory = self.memory(instance, response, locomo_check=True)
            failures = common.capture_failures(memory)
            with meter.stage("offline-update"):
                self.assertEqual(self.call_update(memory)["action"], "ignore")
                with self.assertRaises(common.InfraFailure):
                    locomo.completion_text(response)  # Outside _call_update_llm.
            with meter.stage("construct"):
                with self.assertRaises(common.InfraFailure):
                    locomo.completion_text(response)
            with meter.stage("post-qa"):
                with self.assertRaises(common.InfraFailure):
                    locomo.completion_text(response)
            self.assertEqual(failures, [])
            self.assertEqual(len(session.fallbacks), 1)

    def test_locomo_other_finish_reason_and_empty_text_remain_strict(self):
        for response in (FakeResponse('{}', 'content_filter'), FakeResponse('', 'length')):
            with self.subTest(reason=response.finish_reason, content=response.content):
                with self.installed(adapter=locomo) as (session, instance, calls):
                    memory = self.memory(instance, response, locomo_check=True)
                    failures = common.capture_failures(memory)
                    with meter.stage("offline-update"):
                        with self.assertRaises(common.InfraFailure):
                            self.call_update(memory)
                    self.assertTrue(failures)
                    self.assertEqual(session.fallbacks, [])

    def test_response_is_audited_even_if_original_settlement_raises(self):
        failure = RuntimeError("synthetic ledger failure")
        with self.installed(settlement_error=failure) as (session, instance, calls):
            _, _, identifier = instance.prepare(object(), (), {"model": "gpt-4o-mini-2024-07-18",
                "messages": [{"role": "user", "content": "synthetic"}], "max_tokens": 16000})
            response = FakeResponse('{}')
            with self.assertRaises(RuntimeError) as caught:
                instance.settle(identifier, response, .5)
            self.assertIs(caught.exception, failure)
            self.assertEqual(calls["settle"], 1)
            record = json.loads((session.audit_root / "responses/local-1.json").read_text())
            self.assertFalse(record["settlement_succeeded"])
            self.assertEqual(record["settlement_error_type"], "RuntimeError")

    def test_all_patched_functions_are_restored(self):
        before = (common.capture_failures, common.run_stage, locomo.run_stage,
                  locomo.completion_text, meter.APIMeter.prepare, meter.APIMeter.settle)
        with self.installed(adapter=locomo):
            pass
        after = (common.capture_failures, common.run_stage, locomo.run_stage,
                 locomo.completion_text, meter.APIMeter.prepare, meter.APIMeter.settle)
        for original, restored in zip(before, after):
            self.assertIs(original, restored)

    def test_reused_legacy_complete_marker_is_not_rewritten(self):
        with self.installed() as (session, instance, calls):
            folder = session.output / "questions/reused"
            folder.mkdir(parents=True)
            marker = folder / "offline-update.json"
            common.write_json(marker, {"stage": "offline-update", "status": "complete",
                                      "config_hash": "legacy-hash", "result": {"fixture": True}})
            original = marker.read_bytes()

            def must_not_run():
                raise AssertionError("A reused completed stage was executed")

            result = common.run_stage(folder, "offline-update", "legacy-hash", must_not_run)
            self.assertTrue(result["result"]["fixture"])
            self.assertEqual(original, marker.read_bytes())
            self.assertFalse((folder / "official_compatibility/offline-update.json").exists())
            self.assertEqual(calls["prepare"], 0)

    def test_transport_headers_and_request_plaintext_are_not_persisted(self):
        with self.installed() as (session, instance, calls):
            secret = "synthetic-test-authorization-secret"
            prompt = "synthetic-plaintext-input-not-to-persist"
            _, _, identifier = instance.prepare(object(), (), {
                "model": "gpt-4o-mini-2024-07-18", "max_tokens": 16000,
                "messages": [{"role": "user", "content": prompt}],
                "extra_headers": {"Authorization": secret}})
            instance.settle(identifier, FakeResponse('{}'), .1)
            serialized = (session.audit_root / "responses/local-1.json").read_text()
            self.assertNotIn(secret, serialized)
            self.assertNotIn(prompt, serialized)
            self.assertNotIn("extra_headers", serialized)


if __name__ == "__main__":
    unittest.main()
