"""Offline evidence/carry/replay invariants for the versioned LME recovery.

All checkpoints below are explicit temporary fixtures. No model, embedding,
real transport, remote session or original experiment artifact is modified.
"""
from copy import deepcopy
import gzip
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction"))
core = importlib.import_module("naiverag_recovery_core")
worker = importlib.import_module("run_naiverag_recovery_worker")
controller = importlib.import_module("run_naiverag_recovery")
bridge = importlib.import_module("run_locomo_baseline_campaign_v2")
bridge_launcher = importlib.import_module("launch_locomo_baseline_campaign_v2")
gate = importlib.import_module("api_global_budget")
ORIGINAL_PLAN = ROOT / "artifacts/reproduction/naiverag-gpt-lme-v1/plan.json"


class RecoveryFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.case = Path(self.temp.name).resolve()
        self.old = self.case / "old-phase"; self.old.mkdir()
        shutil.copyfile(ORIGINAL_PLAN, self.old / "plan.json")
        self.old_plan = core.read(self.old / "plan.json")
        ids = self.old_plan["protocol"]["dataset"]["question_ids"]
        self.data = [{"question_id": qid, "question_type": "single-session-user", "question": f"Offline question {i}",
            "answer": "OFFLINE GOLD", "haystack_dates": ["2023/05/20 (Sat) 00:00"],
            "haystack_sessions": [[{"role": "user", "content": "offline raw history"}]]} for i, qid in enumerate(ids)]
        self.complete = set(range(115)) - {16}
        self.partial = {16, 115, 116, 117, 118, 119, 120, 203}
        self.locals = {jid: {} for jid in self.old_plan["jobs"]}
        fee_left = core.PRIOR_NUSD - 166050
        base_fee, extra = divmod(fee_left, 228)
        serial = 0
        for i, item in enumerate(self.data):
            folder = core.history_directory(self.old, item["question_id"])
            if i not in self.complete and i not in self.partial:
                continue
            folder.mkdir(parents=True)
            job = next(j for j in self.old_plan["jobs"].values() if i in j["indices"])
            for stage in core.STAGES if i in self.complete else ("construct", "retrieve", "qa") if i == 203 else ("construct",):
                complete = i in self.complete or stage != "qa"
                messages = [{"role": "user", "content": "OFFLINE-JUDGE" if stage == "judge" else "offline context"}]
                result = {"local_request_id": f"old-{i}-{stage}", "text": "offline answer" if stage == "qa" else "no",
                          "messages_sha256": core.canonical(messages), "finish_reason": "stop", "correct": False} if stage in ("qa", "judge") else {"messages": messages}
                core.write(folder / (stage + ".json"), {"schema_version": 1, "question_id": item["question_id"],
                    "dataset_index": i, "job_id": job["job_id"], "config_hash": core.OLD_CONFIG,
                    "stage": stage, "status": "complete" if complete else "infra_failure",
                    "error_type": None if complete else "MeteringError", "result": result})
                if i in self.complete and stage in ("qa", "judge"):
                    rid = result["local_request_id"]
                    self.locals[job["job_id"]][rid] = {"id": rid, "status": "success", "actual_nusd": base_fee + (serial < extra)}
                    serial += 1
        self.orphan_id = "old-203-qa"
        self.orphan_job = next(j for j in self.old_plan["jobs"].values() if 203 in j["indices"])["job_id"]
        self.locals[self.orphan_job][self.orphan_id] = {"id": self.orphan_id, "status": "success", "actual_nusd": 166050}
        core.write(self.old / "jobs" / self.orphan_job / "responses" / (self.orphan_id + ".json"),
            {"question_id": "ba358f49", "stage": "qa", "local_request_id": self.orphan_id})
        for jid, entries in self.locals.items(): core.write(self.old / "jobs" / jid / "api_usage.json", {"version": 1, "entries": list(entries.values())})
        (self.old / "global_api_budget.sqlite").write_bytes(b"OFFLINE-SQLITE-DOUBLE; not a real checkpoint")
        self.rows = {rid: {"status": "success"} for entries in self.locals.values() for rid in entries}
        self.meta = {"spent_nusd": core.PRIOR_NUSD, "reserved_nusd": 0, "unknown_nusd": 0}
        self.base = SimpleNamespace(controller=SimpleNamespace(
            collect_phase=Mock(return_value={"correct": 0}), local_ledgers=Mock(return_value=self.locals)),
            benchmark=SimpleNamespace(load_official=lambda *a: None, build_judge_prompt=lambda *a, **kw: "OFFLINE-JUDGE"))
        self.proof = {"question_id": "ba358f49", "stage": "qa", "local_request_id": self.orphan_id,
            "global_request_id": self.orphan_id, "text": "existing actual-provider answer", "finish_reason": "stop",
            "usage": {"prompt_tokens": 815, "completion_tokens": 73, "cached_prompt_tokens": 0},
            "actual_nusd": 166050, "messages_sha256": core.canonical([{"role": "user", "content": "offline context"}])}

    def inventory(self):
        def http(phase, job, qid, stage, rid, messages, **kwargs):
            if kwargs.get("adoption"): return deepcopy(self.proof)
            result = core.read(core.history_directory(self.old, qid) / (stage + ".json"))["result"]
            return {"text": result["text"], "messages_sha256": core.canonical(messages), "global_request_id": rid}
        with patch.object(core, "sqlite_rows", return_value=(self.rows, self.meta)), \
                patch.object(core, "verify_construct", side_effect=lambda ref, *args: core.resolve(ref)), \
                patch.object(core, "settled_http", side_effect=http):
            return core.build_inventory(self.old, self.data, self.base)


class RecoveryEvidenceTests(RecoveryFixture):
    def test_inventory_imports_all114_regardless_accuracy_and_only8_closed_constructions(self):
        before = {str(p): core.sha(p) for p in self.old.rglob("*") if p.is_file()}
        inv = self.inventory()
        self.assertEqual(inv["counts"], {"complete_import": 114, "partial_clone": 8, "fresh": 378,
                                       "qa_adoption": 1, "expected_new_requests": 771})
        self.assertEqual({e["index"] for e in inv["entries"] if e["mode"] == "complete_import"}, self.complete)
        self.assertEqual({e["index"] for e in inv["entries"] if e["mode"] == "partial_clone"}, self.partial)
        self.assertEqual(inv["old_complete_correct"], 0)  # Still imports all114.
        self.assertEqual(before, {str(p): core.sha(p) for p in self.old.rglob("*") if p.is_file()})
        self.base.controller.collect_phase.assert_called_once_with(self.old_plan, self.data, require_complete=False, verify_payloads=True)

    def test_unknown_or_inflight_old_cost_and_wrong_orphan_usage_refuse_recovery(self):
        for key in ("reserved_nusd", "unknown_nusd"):
            self.meta[key] = 1
            with self.assertRaisesRegex(core.RecoveryError, "unsettled"):
                self.inventory()
            self.meta[key] = 0
        self.proof["usage"]["completion_tokens"] = 72
        with self.assertRaisesRegex(core.RecoveryError, "collateral HTTP proof differs"):
            self.inventory()

    def test_adoption_is_only_sidecar_old_failed_stage_preserved_and_not_rewritten_complete(self):
        inv = self.inventory(); phase = self.case / "v2"
        inventory_file = phase / "inventory.json"; core.write(inventory_file, inv)
        plan = {"config_hash": "NEW-RECOVERY-COHORT", "protocol": {"paths": {
            "phase_root": str(phase), "old_phase_root": str(self.old), "inventory_file": str(inventory_file)}}}
        old_qa = core.history_directory(self.old, "ba358f49") / "qa.json"; before = old_qa.read_bytes()
        core.prepare_inputs(plan)
        self.assertEqual(len(list((phase / "imports").glob("*.json"))), 114)
        adoption = core.read(phase / "adoptions/ba358f49.json")
        self.assertEqual(adoption["recovery_cohort_config_hash"], "NEW-RECOVERY-COHORT")
        self.assertEqual(adoption["proof"]["actual_nusd"], 166050)
        self.assertEqual(old_qa.read_bytes(), before)
        self.assertEqual(core.read(old_qa)["status"], "infra_failure")
        entry = inv["entries"][203]
        self.assertEqual(core.stage_source(plan, entry, "qa")["origin"], "known_success_http")
        self.assertFalse((core.history_directory(phase, "ba358f49") / "qa.json").exists())
        changed = deepcopy(adoption); changed["proof"]["text"] = "ALTERED"
        core.write(phase / "adoptions/ba358f49.json", changed)
        with self.assertRaisesRegex(core.RecoveryError, "adoption (differs|changed)"):
            core.prepare_inputs(plan)

    def test_finished_import_never_opens_worker_or_existing_work_for_blind_replay(self):
        inv = self.inventory(); phase = self.case / "v2"
        args = SimpleNamespace(index=0, phase_root=phase, job_id="q00000")
        with self.assertRaisesRegex(core.RecoveryError, "must never execute"):
            worker.execute(args, {"protocol": {}}, self.data, inv, None)
        self.assertFalse(phase.exists())
        args.index = 16; args.job_id = "q00016"
        core.history_directory(phase, self.data[16]["question_id"]).mkdir(parents=True)
        with self.assertRaisesRegex(core.RecoveryError, "no automatic replay"):
            worker.execute(args, {"protocol": {}}, self.data, inv, None)

    def test_verify_plan_cannot_restore5dollars_or_erase_old_fees(self):
        inv = self.inventory(); phase = self.case / "v2"
        path = phase / "inventory.json"; core.write(path, inv)
        p = {"old_config_hash": core.OLD_CONFIG, "old_plan_sha256": core.OLD_PLAN_SHA,
            "dataset": {"sha256": core.DATA_SHA, "question_ids": [i["question_id"] for i in self.data], "instances": 500,
                        "path": str(self.case / "data.json"), "selection": [{"dataset_index": i, "question_id": x["question_id"]} for i, x in enumerate(self.data)]},
            "paths": {"inventory_file": str(path), "old_phase_root": str(self.old), "phase_root": str(phase)},
            "budget": {"cap_usd": 4.9525568, "prior_actual_nusd": core.PRIOR_NUSD,
                       "original_cap_nusd": 5_000_000_000, "expected_new_requests": 771,
                       "ledger": str(phase / "global_api_budget.sqlite")},
            "scientific_settings": deepcopy(self.old_plan["protocol"]["scientific_settings"])}
        with patch.object(core, "check_sources"), patch.object(core, "sha", return_value=core.DATA_SHA):
            p["budget"]["cap_usd"] = 5
            with self.assertRaisesRegex(core.RecoveryError, "fresh USD5"):
                core.verify_plan({"protocol": p}, self.data)
            p["budget"]["cap_usd"] = 4.9525568
            p["budget"]["prior_actual_nusd"] = 0
            with self.assertRaisesRegex(core.RecoveryError, "fresh USD5"):
                core.verify_plan({"protocol": p}, self.data)

    def test_203_worker_clones_closed_snapshot_sends_only_one_judge_and_keeps_old_fee_marker(self):
        inv = self.inventory(); base = core.load_base(ROOT, controller.BASE_FILES)
        phase = self.case / "v2"; root = self.case / "new-root"; root.mkdir()
        snapshot = self.old / "closed203"; snapshot.mkdir()
        (snapshot / "config.json").write_text('{"OFFLINE_closed_snapshot": true}')
        entry = inv["entries"][203]
        original = core.resolve(entry["stage_refs"]["construct"])
        original["result"] = {"store_snapshot": base.worker.file_manifest(snapshot),
                              "store_path": str(self.old / "INCOMPLETE-WORK-MUST-NOT-BE-READ")}
        source_path = Path(entry["stage_refs"]["construct"]["path"])
        core.write(source_path, original)
        entry["stage_refs"]["construct"]["sha256"] = core.sha(source_path)
        config = "OFFLINE-NEW-COHORT"
        core.write(phase / "adoptions/ba358f49.json", {**entry["qa_adoption"], "recovery_cohort_config_hash": config})
        old_qa = core.history_directory(self.old, "ba358f49") / "qa.json"; old_bytes = old_qa.read_bytes()
        benchmark_root = ROOT / "artifacts/fulltext-sources/LongMemEval-9e0b455f4ef0e2ab8f2e582289761153549043fc"
        args = SimpleNamespace(root=root, phase_root=phase, job_id="q00203", index=203, config_hash=config,
            deadline_utc="2099-01-01T00:00:00Z", official_root=ROOT / "vendor/LightMem", benchmark_root=benchmark_root)
        plan = {"protocol": {"dependency_provenance": {"offline": True}, "base_source_sha256": controller.BASE_FILES,
                             "source_sha256": {"OFFLINE-fixture": "no-real-source"}}}
        requests = []
        def handler(request):
            body = json.loads(request.content); requests.append(body)
            return httpx.Response(200, json={"id": "chatcmpl-OFFLINE", "object": "chat.completion", "created": 1,
                "model": core.MODEL, "choices": [{"index": 0, "message": {"role": "assistant", "content": "yes"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102}}, headers={"x-request-id": "OFFLINE-new-judge"})
        old_initialize = httpx.Client.__init__
        def initialize(instance, *pos, **kw):
            kw["transport"] = httpx.MockTransport(handler)
            return old_initialize(instance, *pos, **kw)
        import tiktoken
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-OFFLINE-FAKE-KEY-NOT-A-CREDENTIAL",
                "HW3_GLOBAL_API_LEDGER": str(phase / "global_api_budget.sqlite"), "HW3_GLOBAL_API_CAP_USD": "4.9525568"}), \
                patch.object(base.official, "dependency_proof", return_value={"offline": True}), \
                patch.object(base.official, "load_runtime", side_effect=AssertionError("203 must not load a model")) as model, \
                patch.object(base.worker, "retrieve_history", side_effect=AssertionError("203 must not retrieve again")) as retrieval, \
                patch.object(core, "verify_construct", return_value=original), \
                patch.object(httpx.Client, "__init__", initialize), \
                patch.object(tiktoken, "get_encoding", return_value=SimpleNamespace(encode=lambda s, **kw: range(len(s) // 4))), \
                patch.object(worker.signal, "signal"), patch.object(worker.signal, "setitimer"), base.official.no_network():
            worker.execute(args, plan, self.data, inv, base)
        model.assert_not_called(); retrieval.assert_not_called()
        self.assertEqual(len(requests), 1); self.assertEqual(requests[0]["max_tokens"], 10)
        self.assertIn("existing actual-provider answer", requests[0]["messages"][0]["content"])
        folder = core.history_directory(phase, "ba358f49")
        self.assertFalse((folder / "qa.json").exists())
        self.assertFalse((folder / "retrieve.json").exists())
        clone = core.read(folder / "clone.json")
        self.assertTrue((Path(clone["clone_path"]) / "config.json").is_file())
        self.assertNotEqual(Path(clone["clone_path"]), Path(original["result"]["store_path"]))
        self.assertEqual(old_qa.read_bytes(), old_bytes)
        summary = gate.read_summary(phase / "global_api_budget.sqlite")
        self.assertEqual((summary["budget_usd"], summary["successful_requests"], summary["unknown_requests"]), (4.9525568, 1, 0))
        with self.assertRaisesRegex(core.RecoveryError, "no automatic replay"):
            worker.execute(args, plan, self.data, inv, base)
        self.assertEqual(len(requests), 1)


class ActualHTTPProofTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.phase = Path(self.temp.name).resolve(); self.job = "old-job"; self.qid = "ba358f49"
        self.root = self.phase / "jobs" / self.job; self.root.mkdir(parents=True)
        self.messages = [{"role": "user", "content": "OFFLINE original top10 prompt"}]
        self.rid = "OFFLINE-local-request"
        g = gate.GlobalBudgetGate(self.phase / "global_api_budget.sqlite", 5)
        self.gid = g.reserve(run_tag=str(self.root.absolute()), stage="qa", reserved_nusd=200000, model=core.MODEL)
        usage = {"prompt_tokens": 815, "completion_tokens": 73, "cached_prompt_tokens": 0}
        g.settle(self.gid, 166050, usage)
        global_row = core.sqlite_rows(self.phase / "global_api_budget.sqlite")[0][self.gid]
        raw = {"model": core.MODEL, "choices": [{"message": {"content": "Existing nonempty provider text"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 815, "completion_tokens": 73, "total_tokens": 888}}
        body = {"messages": self.messages, "model": core.MODEL, "max_tokens": 800, "temperature": 0, "n": 1, "stream": False}
        identity = {"question_id": self.qid, "stage": "qa", "local_request_id": self.rid, "global_request_id": self.gid}
        request = {**identity, "body": body, "request_sha256": core.canonical(body)}
        response = {**identity, "response": raw, "response_sha256": core.canonical(raw),
                    "settlement_succeeded": False, "settlement_error_type": "MeteringError", "provider_request_id": "OFFLINE-provider-request"}
        (self.root / "requests").mkdir(); (self.root / "responses").mkdir()
        with gzip.open(self.root / "requests" / (self.rid + ".json.gz"), "wt") as f: json.dump(request, f)
        core.write(self.root / "responses" / (self.rid + ".json"), response)
        core.write(self.root / "api_usage.json", {"entries": [{"id": self.rid, "status": "success", "stage": "qa",
            "usage": usage, "actual_nusd": 166050, "response_model": core.MODEL, "model": core.MODEL,
            "owner_pid": global_row["owner_pid"], "owner_host": global_row["owner_host"],
            "started_at": global_row["started_at"], "ended_at": global_row["ended_at"], "request_id": "OFFLINE-provider-request"}]})

    def test_known_success_is_adoptable_only_with_exact_raw_usage_both_settled_ledgers_and_body(self):
        with self.assertRaisesRegex(core.RecoveryError, "successful settlement"):
            core.settled_http(self.phase, self.job, self.qid, "qa", self.rid, self.messages)
        proof = core.settled_http(self.phase, self.job, self.qid, "qa", self.rid, self.messages, adoption=True)
        self.assertEqual((proof["text"], proof["finish_reason"], proof["actual_nusd"]), ("Existing nonempty provider text", "stop", 166050))
        self.assertEqual(proof["usage"], {"prompt_tokens": 815, "completion_tokens": 73, "cached_prompt_tokens": 0})
        with self.assertRaisesRegex(core.RecoveryError, "scientific protocol"):
            core.settled_http(self.phase, self.job, self.qid, "qa", self.rid, [{"role": "user", "content": "ALTERED"}], adoption=True)
        path = self.root / "responses" / (self.rid + ".json")
        response = core.read(path); response["response"]["usage"]["completion_tokens"] = 74
        response["response_sha256"] = core.canonical(response["response"]); core.write(path, response)
        with self.assertRaisesRegex(core.RecoveryError, "fee proof mismatch"):
            core.settled_http(self.phase, self.job, self.qid, "qa", self.rid, self.messages, adoption=True)


class BridgeBudgetTests(unittest.TestCase):
    def value(self):
        return {"config_hash": "NEW-COHORT", "recovery_cohort_config_hash": "NEW-COHORT",
            "original_config_reference": bridge.REFERENCE, "original_reference_config_hash": bridge.REFERENCE,
            "complete": True, "strict_raw_and_store_verification": True,
            "local_global_usage_cost_payload_and_score_chain_verified": True,
            "actual_QA": 500, "actual_judged": 500, "API_successful_requests": 1000,
            "all_attempts_API_actual_nusd": 47443300,
            "budget_carry": {"prior_actual_nusd": 47443200, "new_actual_nusd": 100, "new_cap_nusd": 4952556800,
                "total_actual_nusd": 47443300, "original_cap_nusd": 5000000000,
                "old_success_requests": 229, "new_success_requests": 771}}

    def test_bridge_accepts_only_new_cohort_real500_calls1000_and_permanent_old_budget_carry(self):
        value = self.value(); bridge.validate_recovery_result(value, {"config_hash": "NEW-COHORT"})
        for field, changed in (("config_hash", bridge.REFERENCE), ("actual_judged", 499), ("API_successful_requests", 771),
                               ("original_config_reference", "OTHER")):
            bad = deepcopy(value); bad[field] = changed
            with self.subTest(field=field), self.assertRaises(bridge.BridgeError):
                bridge.validate_recovery_result(bad, {"config_hash": "NEW-COHORT"})
        for field, changed in (("prior_actual_nusd", 0), ("new_cap_nusd", 5000000000), ("old_success_requests", 228),
                               ("new_success_requests", 772), ("total_actual_nusd", 5000000001)):
            bad = deepcopy(value); bad["budget_carry"][field] = changed
            with self.subTest(field=field), self.assertRaises(bridge.BridgeError):
                bridge.validate_recovery_result(bad, {"config_hash": "NEW-COHORT"})

    def test_frozen_LoCoMo6_bytes_unchanged_and_only_two_new_adapter_sources_are_added(self):
        module = bridge.load_base(ROOT)
        self.assertEqual(set(module.SOURCE_FILES), set(bridge.BASE_SHA) | set(bridge.ADAPTER_FILES))
        self.assertIs(module.verify_lme_predecessor, bridge.verify_recovery_predecessor)
        for filename, expected in bridge.BASE_SHA.items(): self.assertEqual(bridge.sha(ROOT / "reproduction" / filename), expected)

    def test_safe_diagnostics_preserve_exception_types_and_frames_without_message_or_credentials(self):
        secret = "sk-OFFLINE-PRIVATE-CANARY-NOT-A-CREDENTIAL"
        try:
            try: raise ValueError("input_value=" + secret)
            except ValueError as inner: raise RuntimeError("provider " + secret) from inner
        except RuntimeError as error:
            value = core.safe_exception(error, "retrieve")
        self.assertEqual([e["type"] for e in value["exception_chain"]], ["RuntimeError", "ValueError"])
        self.assertTrue(all(e["frames"] for e in value["exception_chain"]))
        self.assertNotIn(secret, json.dumps(value)); self.assertNotIn("input_value", json.dumps(value))


if __name__ == "__main__":
    unittest.main()
