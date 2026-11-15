#!/usr/bin/env python3
"""Read-only numeric audit of upstream source_id clamp warnings in worker logs.

Never emits prompts, facts, timestamps, credentials, or raw question IDs. Events
are reconstructed from globally ordered Topic IDs, not thread print ordering.
Only histories with an explicit completed construct marker are certified.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sys


PROMPT = re.compile(r"^User prompt for API call (\d+):\s*$")
TOPIC = re.compile(r"^--- Topic (-?\d+) ---\s*$")
SOURCE = re.compile(r"^\[\d{4}-\d{2}-\d{2}T[^,\]]+,[^\]]+\]\s*(\d+)\.[^:]+:")
WARNING = re.compile(
    r"LLM returned invalid source_id=(-?\d+) \(valid range: \[0, (-?\d+)\]\) "
    r"in batch (\d+)\..*?Auto-corrected to source_id=(-?\d+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class Prompt:
    line: int
    api_index: int
    topics: list[int] = field(default_factory=list)
    source_topics: dict[int, int] = field(default_factory=dict)
    current_topic: int | None = None
    ambiguous: bool = False


def certify_history(prompts, warnings, question_id):
    counts = Counter(completed_histories=1, prompt_blocks=len(prompts),
                     clamp_warnings=len(warnings))
    groups = []
    valid = bool(prompts)
    if any(not p.topics or p.ambiguous for p in prompts):
        valid = False
    if valid:
        ordered = sorted(prompts, key=lambda p: min(p.topics))
        last_topic = None
        for p in ordered:
            if last_topic is not None and min(p.topics) <= last_topic:
                valid = False
            last_topic = max(p.topics)
            if p.api_index == 0:
                groups.append([])
            if not groups:
                valid = False
                break
            groups[-1].append(p)
    starts = []
    group_maps = []
    if valid:
        for group in groups:
            if [p.api_index for p in group] != list(range(len(group))):
                valid = False
            source_map = {}
            for p in group:
                for source_id, topic_id in p.source_topics.items():
                    if source_id in source_map:
                        valid = False
                    source_map[source_id] = (topic_id, p.api_index)
            # Prompt source labels come from globally numbered user/assistant
            # pairs. Noncontiguous IDs signal an unsupported/corrupted block.
            if source_map and sorted(source_map) != list(range(max(source_map) + 1)):
                valid = False
            group_maps.append(source_map)
            starts.append(min(p.line for p in group))
        if starts != sorted(starts) or len(starts) != len(set(starts)):
            valid = False
    counts["extraction_events"] = len(groups)
    if not valid:
        counts["ambiguous_histories"] = 1
        counts["uncertified_warnings"] = len(warnings)
    else:
        counts["certified_histories"] = 1
        for line, original, max_valid, reported_batch, corrected in warnings:
            index = bisect_right(starts, line) - 1
            if index < 0:
                counts["uncertified_warnings"] += 1
                continue
            source_map = group_maps[index]
            if original not in source_map:
                counts["original_id_absent_from_event_prompts"] += 1
                continue
            counts["original_id_present_in_event_prompt"] += 1
            topic, actual_api_index = source_map[original]
            if actual_api_index != reported_batch:
                # convert_extraction_results filters empty batches, so this
                # mismatch may be real rather than a logging error.
                counts["reported_filtered_batch_differs_from_api_index"] += 1
            if corrected != original:
                counts["valid_displayed_id_was_changed"] += 1
            if corrected not in source_map:
                counts["corrected_id_absent_from_event_prompts"] += 1
                continue
            corrected_topic, corrected_api_index = source_map[corrected]
            if topic != corrected_topic:
                counts["proven_topic_remap"] += 1
            if actual_api_index != corrected_api_index:
                counts["cross_api_batch_remap"] += 1
    return {"question_id_sha256": hashlib.sha256(question_id.encode()).hexdigest(),
            "counts": dict(counts)}


def audit_lines(lines):
    totals = Counter()
    histories = []
    prompts, warnings = [], []
    current = None
    digest = hashlib.sha256()
    for line_number, raw in enumerate(lines, 1):
        digest.update(raw.encode())
        line = ANSI.sub("", raw.rstrip("\r\n"))
        match = PROMPT.fullmatch(line)
        if match:
            current = Prompt(line=line_number, api_index=int(match[1]))
            prompts.append(current)
            continue
        match = WARNING.search(line)
        if match:
            warnings.append((line_number, *(int(match[i]) for i in range(1, 5))))
            continue
        if line.startswith("{"):
            try:
                marker = json.loads(line)
            except ValueError:
                marker = None
            if (isinstance(marker, dict)
                    and set(marker) == {"question_id", "stage", "status"}
                    and marker.get("stage") == "construct"
                    and marker.get("status") == "complete"):
                record = certify_history(prompts, warnings, str(marker["question_id"]))
                histories.append(record)
                totals.update(record["counts"])
                prompts, warnings, current = [], [], None
                continue
        if current is not None:
            match = TOPIC.fullmatch(line)
            if match:
                topic = int(match[1])
                if topic in current.topics:
                    current.ambiguous = True
                current.topics.append(topic)
                current.current_topic = topic
                continue
            match = SOURCE.match(line)
            if match:
                source_id = int(match[1])
                if current.current_topic is None or source_id in current.source_topics:
                    current.ambiguous = True
                else:
                    current.source_topics[source_id] = current.current_topic
    totals["uncommitted_prompt_blocks_at_eof"] = len(prompts)
    totals["uncommitted_warnings_at_eof"] = len(warnings)
    return {"log_sha256": digest.hexdigest(), "counts": dict(totals), "histories": histories,
            "limitations": [
                "Certifies displayed source-ID membership/topic mapping, not semantic factual correctness.",
                "Reports ambiguous histories separately; prompt-like text inside benchmark messages or output corruption may prevent certification.",
                "Uses logical Topic order and event time intervals; does not assume APIcall0 prints first or warningbatch equals APIcall index.",
                "EOF histories without completed construct markers are not certified.",
                "Valid wrong-schema JSON returning empty cleaned_result cannot be fully excluded from these logs.",
            ], "api_requests": 0, "frozen_source_modified": False}


def self_test():
    # APIcall1 prints before call0; a warning follows both. A second event
    # includes an empty earlier result (reported filtered batch0 vs APIcall1).
    fixture = """User prompt for API call 1:
--- Topic 20 ---
[2026-01-02T00:00:00.000, Fri] 2.user: x
[2026-01-02T00:00:01.000, Fri] 3.user: y
User prompt for API call 0:
--- Topic 10 ---
[2026-01-01T00:00:00.000, Thu] 0.user: x
[2026-01-01T00:00:01.000, Thu] 1.user: y
LLM returned invalid source_id=3 (valid range: [0, 1]) in batch 1. Auto-corrected to source_id=1.
User prompt for API call 1:
--- Topic 40 ---
[2026-01-04T00:00:00.000, Sun] 2.user: x
[2026-01-04T00:00:01.000, Sun] 3.user: y
User prompt for API call 0:
--- Topic 30 ---
[2026-01-03T00:00:00.000, Sat] 0.user: x
[2026-01-03T00:00:01.000, Sat] 1.user: y
LLM returned invalid source_id=3 (valid range: [0, 1]) in batch 0. Auto-corrected to source_id=1.
{"question_id":"synthetic","stage":"construct","status":"complete"}
"""
    result = audit_lines(fixture.splitlines(keepends=True))
    c = result["counts"]
    assert c.get("proven_topic_remap") == 2, result
    assert c.get("reported_filtered_batch_differs_from_api_index") == 1, result
    assert c.get("certified_histories") == 1 and c.get("extraction_events") == 2, result
    return {"self_test_passed": True, "counts": c, "api_requests": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", action="append", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    elif args.log:
        outputs = []
        for path in args.log:
            with path.open(encoding="utf-8") as stream:
                outputs.append(audit_lines(stream))
        print(json.dumps({"logs": outputs}, indent=2))
    else:
        print(json.dumps(audit_lines(sys.stdin), indent=2))


if __name__ == "__main__":
    main()
