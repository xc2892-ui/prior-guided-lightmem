#!/usr/bin/env python3
"""No-API minimal audit of upstream cross-batch source_id/timestamp mapping.

Executes only selected pure definitions and the exact max_source_ids assignment
from the pinned vendor source via AST. Does not import the LightMem package,
load models, open vector stores, change upstream files, or issue requests.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid


class CaptureLogger:
    def __init__(self):
        self.warnings = []
        self.errors = []

    def warning(self, message):
        self.warnings.append(str(message))

    def error(self, message):
        self.errors.append(str(message))


def audit(vendor: Path):
    utils = vendor / "src/lightmem/memory/utils.py"
    core = vendor / "src/lightmem/memory/lightmem.py"
    text = utils.read_text()
    wanted = {"MemoryEntry", "assign_sequence_numbers_with_timestamps",
              "convert_extraction_results_to_memory_entries",
              "_create_memory_entry_from_fact"}
    nodes = [node for node in ast.parse(text).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
    if {node.name for node in nodes} != wanted:
        raise RuntimeError("Upstream pure definitions no longer match this audit")
    namespace = {"__name__": __name__, "dataclass": dataclass, "field": field,
                 "datetime": datetime, "uuid": uuid,
                 "List": List, "Dict": Dict, "Any": Any, "Optional": Optional}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(utils), "exec",
                 dont_inherit=True), namespace)

    # Two API-call batches in a single extraction event. The displayed prompt
    # labels are sequence_number // 2, exactly as OpenaiManager formats them.
    extract_list = []
    for batch_index, date in enumerate(("2026-01-01 00:00", "2026-01-02 00:00")):
        segment = []
        for turn in range(2):
            for role in ("user", "assistant"):
                segment.append({"role": role, "content": f"batch{batch_index} turn{turn}",
                                "session_time": date, "weekday": "Thu"})
        extract_list.append([segment])
    normalized, timestamps, weekdays, speakers, topic_map = namespace[
        "assign_sequence_numbers_with_timestamps"](
            extract_list, topic_id_mapping=[[10], [20]])
    namespace["extract_list"] = normalized
    assignments = [node for node in ast.walk(ast.parse(core.read_text()))
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "max_source_ids"
                           for target in node.targets)]
    if len(assignments) != 1:
        raise RuntimeError("Expected one upstream max_source_ids assignment")
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(core), "exec",
                 dont_inherit=True), namespace)
    max_source_ids = namespace["max_source_ids"]
    displayed_source_ids = [[message["sequence_number"] // 2
                             for segment in batch for message in segment
                             if message["role"] == "user"] for batch in normalized]
    extracted_results = [
        {"cleaned_result": [{"source_id": displayed_source_ids[0][-1],
                             "fact": "Fact from first batch's last user"}]},
        {"cleaned_result": [{"source_id": displayed_source_ids[1][-1],
                             "fact": "Fact from second batch's last user"}]},
    ]
    logger = CaptureLogger()
    kwargs = {"extracted_results": extracted_results, "timestamps_list": timestamps,
              "weekday_list": weekdays, "speaker_list": speakers,
              "topic_id_map": topic_map, "logger": logger}
    actual = namespace["convert_extraction_results_to_memory_entries"](
        **kwargs, max_source_ids=max_source_ids)
    # A diagnostic control only: preserve the same synthetically valid IDs,
    # bypass their per-batch clamp, and execute the original converter again.
    control = namespace["convert_extraction_results_to_memory_entries"](
        **{**kwargs, "logger": CaptureLogger()}, max_source_ids=None)
    expected = [{"source_id": ids[-1], "time_stamp": timestamps[ids[-1] * 2],
                 "topic_id": topic_map[ids[-1] * 2]}
                for ids in displayed_source_ids]
    observed = [{"time_stamp": entry.time_stamp, "topic_id": entry.topic_id,
                 "memory": entry.memory} for entry in actual]
    unclamped = [{"time_stamp": entry.time_stamp, "topic_id": entry.topic_id}
                 for entry in control]
    wrong = [index for index, (a, e) in enumerate(zip(observed, expected))
             if a["time_stamp"] != e["time_stamp"] or a["topic_id"] != e["topic_id"]]
    invalid_logger = CaptureLogger()
    invalid_entries = namespace["convert_extraction_results_to_memory_entries"](
        **{**kwargs, "extracted_results": [
            {"cleaned_result": [{"source_id": 99, "fact": "Actually out-of-range fact"}]}],
           "logger": invalid_logger}, max_source_ids=max_source_ids)
    invalid_control = {
        "source_id": 99,
        "description": "Separate malformed-output case, not the valid-input minimal example above.",
        "observed": [{"time_stamp": e.time_stamp, "float_time_stamp": e.float_time_stamp,
                      "topic_id": e.topic_id} for e in invalid_entries],
        "warnings": invalid_logger.warnings,
        "errors": invalid_logger.errors,
    }
    return {"status": "upstream_cross_batch_id_misclamp_reproduced" if wrong else "not_reproduced",
            "source_sha256": {str(p.relative_to(vendor)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (utils, core)},
            "displayed_source_ids_by_batch": displayed_source_ids,
            "upstream_max_source_ids": max_source_ids, "expected": expected,
            "observed": observed, "without_clamp_control": unclamped,
            "incorrect_batch_indices": wrong, "warnings": logger.warnings,
            "errors": logger.errors,
            "invalid_source_id_control": invalid_control,
            "interpretation": "Upstream globally numbers prompt source IDs across batches, but clamps a local sid variable to each batch's local user count minus one. This minimal valid-input example remaps a later batch's fact to an earlier batch's topic, while timestamp remains correct because the helper rereads the unchanged original source_id. A separate malformed-output case shows that the clamp does not actually protect timestamp indexing: source_id99 yields null timestamps. Neither example by itself proves the running dataset exercised these paths or explains the paper discrepancy; offline queue selection uses vector and timestamp, not topic_id.",
            "api_requests": 0, "frozen_source_modified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path,
                        default=Path(__file__).resolve().parents[2] / "vendor/LightMem")
    args = parser.parse_args()
    print(json.dumps(audit(args.vendor), indent=2))


if __name__ == "__main__":
    main()
