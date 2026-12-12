#!/usr/bin/env python3
"""Plan or run a fresh paired Prior-Guided LightMem evaluation on LoCoMo."""

import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys

from public_assets import validate_model


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "reproduction" / "prior_guided"), str(ROOT / "reproduction")]
import run_plan1_locomo as paired  # noqa: E402


FULL_QA = 1540
SCOPES = {"smoke": (1, 1, 4), "pilot": (4, 2, 4), "full": (10, 5, 8)}


class UserInputError(ValueError):
    """A local validation message that is safe to print."""


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scope", choices=SCOPES, default="full",
                     help="One complete history, the four-history pilot, or all ten histories")
    cli.add_argument("--data", type=Path, help="Pinned locomo10.json, defaults to data/locomo10.json")
    cli.add_argument("--compressor", "--llmlingua-model", dest="llmlingua_model", type=Path)
    cli.add_argument("--embedder", "--embedding-model", dest="embedding_model", type=Path)
    cli.add_argument("--vendor", type=Path, default=paired.locomo.DEFAULT_VENDOR)
    cli.add_argument("--output", type=Path, help="Fresh run directory, required with --execute")
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    cli.add_argument("--execute", action="store_true", help="Opt in to billable GPU/API execution")
    cli.add_argument("--max-usd", "--max-api-usd", dest="max_api_usd", type=float)
    cli.add_argument("--deadline-utc", help="Future UTC timestamp, e.g. YYYY-MM-DDTHH:MM:SSZ")
    return cli


def select_scope(path, scope):
    data, pilot = paired.load_pilot(path)
    pilot_indices = {index for index, _ in pilot}
    remaining = [(index, item) for index, item in enumerate(data) if index not in pilot_indices]
    # The original two epochs each alternate arm order from position zero.
    # Concatenating the even-length pilot and its complement reproduces that order.
    selected = (pilot + remaining)[:SCOPES[scope][0]]
    questions = sum(len(paired.locomo.selected_qa(item)) for _, item in selected)
    if scope == "full" and questions != FULL_QA:
        raise UserInputError("The full scope must contain all 1,540 eligible questions")
    return data, selected, questions


def execution_deadline(args):
    _, cap, hours = SCOPES[args.scope]
    if args.max_api_usd is None or not 0 < args.max_api_usd <= cap:
        raise UserInputError(f"{args.scope} execution requires a positive --max-usd of at most {cap}")
    if not args.deadline_utc:
        raise UserInputError("Execution requires --deadline-utc")
    try:
        deadline = datetime.fromisoformat(args.deadline_utc)
    except ValueError:
        raise UserInputError("Use an ISO 8601 timestamp for --deadline-utc") from None
    now = paired.utc_now()
    if (deadline.utcoffset() != timedelta(0)
            or not now + timedelta(seconds=paired.REQUEST_TIMEOUT + 1) < deadline <= now + timedelta(hours=hours)):
        raise UserInputError(f"Deadline must be in UTC and between 301 seconds and {hours} hours from now")
    if not os.environ.get("OPENAI_API_KEY"):
        raise UserInputError("Set OPENAI_API_KEY in your environment")
    if any(os.environ.get(name) for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY")):
        raise UserInputError("Clear provider-routing overrides for direct OpenAI access")
    return deadline


def local_model_paths(args, prepared):
    models = prepared.get("models", {})
    for name, role in (("llmlingua_model", "compressor"), ("embedding_model", "embedder")):
        supplied = getattr(args, name) or models.get(role, {}).get("path")
        if not supplied:
            raise UserInputError("Run scripts/prepare.py --benchmark locomo --models all or supply both model paths")
        try:
            verified = validate_model(supplied, role)
        except ValueError:
            raise UserInputError(f"Local {role} does not match the pinned model snapshot") from None
        setattr(args, name, verified["path"])


def result_protocol(args, data, selected, questions):
    args.r, args.th = 0.8, 768
    args.model = args.judge_model = paired.MODEL
    args.device, args.update_workers = "cuda", 5
    args.timeout, args.qa_limit = paired.REQUEST_TIMEOUT, None
    protocol = paired.build_protocol(args, data, selected)
    protocol["meter_sha256"] = paired.locomo.sha256_file(Path(paired.api_meter.__file__))
    protocol["paired_comparison"].update(
        eligible_qa_per_arm_and_variant=questions,
        arm_order="Alternates across the pilot histories followed by the six remaining histories",
    )
    protocol["public_runner"] = {"scope": args.scope, "workers": args.workers,
                                 "sha256": paired.locomo.sha256_file(Path(__file__))}
    hashes = {arm: paired.locomo.canonical_hash({"protocol": protocol, "arm": arm}) for arm in paired.ARMS}
    return protocol, hashes


def main(argv=None):
    args = parser().parse_args(argv)
    manifest = ROOT / "data" / "prepared.json"
    prepared = json.loads(manifest.read_text()) if manifest.is_file() else {}
    data_path = args.data or prepared.get("datasets", {}).get("locomo", {}).get("path")
    args.data = Path(data_path or ROOT / "data" / "locomo10.json").expanduser().resolve()
    if not args.data.is_file():
        raise UserInputError("Run scripts/prepare.py --benchmark locomo or pass --data to the pinned locomo10.json")

    data, selected, questions = select_scope(args.data, args.scope)
    if not args.execute:
        print(json.dumps({
            "scope": args.scope, "model": paired.MODEL, "arms": list(paired.ARMS),
            "snapshots": list(paired.VARIANTS), "history_ids": [item["sample_id"] for _, item in selected],
            "questions_per_arm_and_snapshot": questions, "planned_requests_sent": 0,
        }, indent=2))
        return 0

    if args.output is None or args.output.exists() or args.output.is_symlink():
        raise UserInputError("Execution requires a fresh --output directory")
    deadline = execution_deadline(args)
    local_model_paths(args, prepared)
    args.output = args.output.expanduser().resolve()
    args.vendor = args.vendor.expanduser().resolve()
    protocol, hashes = result_protocol(args, data, selected, questions)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with paired.try_lock(args.output / "controller.lock"):
        paired.bind_json(args.output / "protocol.json", {"protocol": protocol, "arm_config_hashes": hashes})
        paired.bind_json(args.output / "admission.json", {"deadline_utc": deadline.isoformat(),
                         "api_ceiling_usd": args.max_api_usd, "workers": args.workers})
        paired.run_trial(args, deadline, selected, hashes)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except UserInputError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
        print(f"LoCoMo paired run stopped ({type(error).__name__}). Check the local run receipts.", file=sys.stderr)
        raise SystemExit(2)
