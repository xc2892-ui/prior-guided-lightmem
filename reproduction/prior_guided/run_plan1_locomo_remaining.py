#!/usr/bin/env python3
"""Run only the six LoCoMo histories outside the verified four-history pilot."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys

import run_plan1_locomo as pilot


REMAINING_IDS = ("conv-26", "conv-30", "conv-42", "conv-43", "conv-44", "conv-48")
REMAINING_QA = 924
FULL_QA = 1540
MAX_API_USD = 3
PILOT_PROTOCOL_SHA256 = "5781afa2c53a8c8a3d0563031d06ca6a72aa00efa3e83b6d0af87bbdeb4da357"
PILOT_VERIFICATION_SHA256 = "5871bab75044137fc87dd6430838027ca7f5bb7a1cb5230cca9d62890866ed63"
MODEL_WEIGHTS_SHA256 = {
    "compressor": "22b9ecde52fec5c97e8c54a293be768727df95a81c6c8dccb03f262a50c58324",
    "embedder": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
}


def selection_rows(selected):
    return [{"dataset_index": index, "sample_id": item["sample_id"],
             "qa_indices": [qa_index for qa_index, _ in pilot.locomo.selected_qa(item)]}
            for index, item in selected]


def load_remaining(path):
    data, pilot_selected = pilot.load_pilot(path)
    pilot_indices = {index for index, _ in pilot_selected}
    selected = [(index, item) for index, item in enumerate(data) if index not in pilot_indices]
    if (tuple(item["sample_id"] for _, item in selected) != REMAINING_IDS
            or sum(len(row["qa_indices"]) for row in selection_rows(selected)) != REMAINING_QA
            or sum(len(row["qa_indices"]) for row in selection_rows(enumerate(data))) != FULL_QA):
        raise pilot.locomo.InfraFailure("The remaining selection does not complement the verified pilot")
    return data, selected


def science_signature(protocol):
    normalized = deepcopy(protocol)
    for key in ("selection", "continuation_reference", "continuation_source_hashes"):
        normalized.pop(key, None)
    for key in ("histories", "eligible_qa_per_arm_and_variant"):
        normalized["paired_comparison"].pop(key, None)
    for model in normalized["models"].values():
        model.pop("local_path", None)
    return pilot.locomo.canonical_hash(normalized)


def validate_reference(pilot_protocol_path, pilot_verification_path):
    if (pilot.locomo.sha256_file(pilot_protocol_path) != PILOT_PROTOCOL_SHA256
            or pilot.locomo.sha256_file(pilot_verification_path) != PILOT_VERIFICATION_SHA256):
        raise pilot.locomo.InfraFailure("The archived pilot protocol or verification bytes differ")
    old_record = pilot.locomo.read_json(pilot_protocol_path)
    verified = pilot.locomo.read_json(pilot_verification_path)
    if (verified["status"] != "verified" or verified["protocol_sha256"] != PILOT_PROTOCOL_SHA256
            or verified["paired_histories"] != len(pilot.PILOT_IDS)
            or verified["paired_questions_per_snapshot"] != pilot.PILOT_QA
            or verified["verified_qa_requests"] != pilot.PILOT_QA * len(pilot.ARMS) * len(pilot.VARIANTS) * 2):
        raise pilot.locomo.InfraFailure("The previous epoch is not a completed paired pilot")
    reference = {"pilot_protocol_sha256": PILOT_PROTOCOL_SHA256,
                 "pilot_verification_sha256": PILOT_VERIFICATION_SHA256,
                 "pilot_summary_sha256": verified["summary_sha256"],
                 "pilot_sqlite_sha256": verified["sqlite_sha256"],
                 "pilot_deployment_sha256": verified["deployment_sha256"],
                 "science_sha256": science_signature(old_record["protocol"])}
    return old_record, reference


def build_protocol(args, data, selected, old_protocol_record, reference):
    old_protocol = old_protocol_record["protocol"]
    if old_protocol["selection"] != selection_rows(pilot.select_pilot(data)):
        raise pilot.locomo.InfraFailure("The archived pilot selection differs from the pinned dataset")
    prior_indices = {row["dataset_index"] for row in old_protocol["selection"]}
    expected = selection_rows((index, item) for index, item in enumerate(data) if index not in prior_indices)
    if selection_rows(selected) != expected:
        raise pilot.locomo.InfraFailure("The continuation does not select the exact six remaining histories")
    protocol = pilot.build_protocol(args, data, selected)
    protocol["paired_comparison"]["eligible_qa_per_arm_and_variant"] = REMAINING_QA
    if not science_signature(protocol) == reference["science_sha256"] == science_signature(old_protocol):
        raise pilot.locomo.InfraFailure("Continuation scientific settings or source digests differ from the pilot")
    protocol["continuation_reference"] = reference
    protocol["continuation_source_hashes"] = {Path(__file__).name: pilot.locomo.sha256_file(__file__)}
    return protocol


def execution_deadline(args):
    if args.max_api_usd is None or not 0 < args.max_api_usd <= MAX_API_USD:
        raise ValueError("Execution requires an explicit positive API ceiling of at most USD 3")
    deadline = datetime.fromisoformat(args.deadline_utc or "")
    if deadline.utcoffset() != timedelta(0) or not pilot.utc_now() < deadline <= pilot.utc_now() + pilot.MAX_WALL:
        raise ValueError("Execution requires a UTC deadline within four hours")
    if not os.environ.get("OPENAI_API_KEY") or any(os.environ.get(name) for name in (
            "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY")):
        raise pilot.locomo.InfraFailure("A direct OpenAI API key must be set in the process environment")
    return deadline


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "pilot-protocol", "pilot-verification"):
        cli.add_argument(f"--{flag}", required=True, type=Path)
    for flag in ("llmlingua-model", "embedding-model", "output"):
        cli.add_argument(f"--{flag}", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--inspect-selection", action="store_true")
    mode.add_argument("--execute", action="store_true")
    cli.add_argument("--vendor", type=Path, default=pilot.locomo.DEFAULT_VENDOR)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    cli.add_argument("--max-api-usd", type=float)
    cli.add_argument("--deadline-utc")
    args = cli.parse_args(argv)
    data, selected = load_remaining(args.data)
    old_record, reference = validate_reference(args.pilot_protocol, args.pilot_verification)
    if args.inspect_selection:
        print(json.dumps({"selection": selection_rows(selected), "paired_questions_per_snapshot": REMAINING_QA,
                          "full_questions_per_snapshot": FULL_QA, "continuation_reference": reference}, indent=2))
        return 0
    if not all((args.llmlingua_model, args.embedding_model, args.output)):
        cli.error("Planning or execution requires both local model directories and an output directory")
    deadline = execution_deadline(args) if args.execute else None
    args.output, args.vendor = args.output.resolve(), args.vendor.resolve()
    if args.output.is_relative_to(args.pilot_protocol.resolve().parent):
        raise ValueError("Use a separate output directory for the six-history continuation")
    args.llmlingua_model, args.embedding_model = (str(path.resolve()) for path in
                                                  (args.llmlingua_model, args.embedding_model))
    for role, model in (("compressor", args.llmlingua_model), ("embedder", args.embedding_model)):
        model = Path(model)
        if not (model / "config.json").is_file() or not (model / "model.safetensors").is_file():
            raise pilot.locomo.InfraFailure("Both local model snapshots are required")
        if args.execute and pilot.locomo.sha256_file(model / "model.safetensors") != MODEL_WEIGHTS_SHA256[role]:
            raise pilot.locomo.InfraFailure("Local model weight digest differs from the pilot")
    args.r, args.th, args.model, args.judge_model = 0.8, 768, pilot.MODEL, pilot.MODEL
    args.device, args.update_workers, args.timeout, args.qa_limit = "cuda", 5, pilot.REQUEST_TIMEOUT, None
    protocol = build_protocol(args, data, selected, old_record, reference)
    hashes = {arm: pilot.locomo.canonical_hash({"protocol": protocol, "arm": arm}) for arm in pilot.ARMS}
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with pilot.try_lock(args.output / "controller.lock"):
        pilot.bind_json(args.output / "protocol.json", {"protocol": protocol, "arm_config_hashes": hashes})
        if not args.execute:
            print(f"Plan frozen for {len(selected)} remaining histories and {REMAINING_QA} QA. No requests sent.")
            return 0
        pilot.check_active(args, deadline)
        pilot.bind_json(args.output / "admission.json", {"deadline_utc": deadline.isoformat(),
                                                       "api_ceiling_usd": args.max_api_usd, "workers": args.workers})
        pilot.run_trial(args, deadline, selected, hashes)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
        print(f"LoCoMo continuation stopped ({type(error).__name__}). Check the local stage receipts.", file=sys.stderr)
        raise SystemExit(2)
