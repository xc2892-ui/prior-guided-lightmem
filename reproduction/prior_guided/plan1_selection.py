"""Select the Plan 1 pilot or full benchmark from pinned LongMemEval-S."""
from __future__ import annotations

import hashlib

if __package__:
    from .run_longmemeval import (
        PAPER_CORRUPTED_SAMPLES,
        PAPER_DATASET_SHA256,
        TASKS,
        load_dataset,
        paper_exclusion_for,
        sha256_file,
    )
else:
    from run_longmemeval import (
        PAPER_CORRUPTED_SAMPLES,
        PAPER_DATASET_SHA256,
        TASKS,
        load_dataset,
        paper_exclusion_for,
        sha256_file,
    )


SEED = "lightmem-plan1-pilot-v1"
PER_TYPE = 5
DATASET_SIZE = 500


def _rank(question_id: str) -> tuple[str, str]:
    material = f"{SEED}\0{question_id}".encode("utf-8")
    return hashlib.sha256(material).hexdigest(), question_id


def _select_pilot(data: list[dict]) -> list[tuple[int, dict]]:
    strata = {task: [] for task in sorted(TASKS)}
    for index, row in enumerate(data):
        if not paper_exclusion_for(index, row, PAPER_DATASET_SHA256):
            strata[row["question_type"]].append((index, row))

    selected = []
    for task, rows in strata.items():
        if len(rows) < PER_TYPE:
            raise ValueError(f"The pinned dataset has fewer than {PER_TYPE} eligible {task} histories")
        selected.extend(sorted(rows, key=lambda pair: _rank(pair[1]["question_id"]))[:PER_TYPE])
    return sorted(selected, key=lambda pair: pair[0])


def load_pilot_selection(data_path) -> tuple[dict, list[tuple[int, dict]]]:
    """Return a provenance manifest and selected complete rows in source order."""
    dataset_sha256 = sha256_file(data_path)
    if dataset_sha256 != PAPER_DATASET_SHA256:
        raise ValueError("Plan 1 requires the pinned longmemeval_s_cleaned.json release")
    data = load_dataset(data_path)
    if len(data) != DATASET_SIZE:
        raise ValueError(f"The pinned dataset must contain {DATASET_SIZE} histories")
    selected = _select_pilot(data)
    manifest = {
        "schema_version": 1,
        "benchmark": "LongMemEval-S",
        "dataset_sha256": dataset_sha256,
        "dataset_history_count": len(data),
        "eligible_history_count": len(data) - len(PAPER_CORRUPTED_SAMPLES),
        "selection_seed": SEED,
        "selection_rule": "Within each question type, sort by SHA256(UTF-8(seed + NUL + question_id)), then question ID. Take the first five eligible histories, and run in original dataset order.",
        "per_question_type": PER_TYPE,
        "paper_exclusions": [
            {"dataset_index": index, "question_id": question_id}
            for index, question_id in sorted(PAPER_CORRUPTED_SAMPLES.items())
        ],
        "selection": [
            {
                "dataset_index": index,
                "question_id": row["question_id"],
                "question_type": row["question_type"],
            }
            for index, row in selected
        ],
    }
    return manifest, selected


def load_full_selection(data_path) -> tuple[dict, list[tuple[int, dict]]]:
    """Bind all 500 score rows and return the 495 histories to execute."""
    dataset_sha256 = sha256_file(data_path)
    if dataset_sha256 != PAPER_DATASET_SHA256:
        raise ValueError("Plan 1 requires the pinned longmemeval_s_cleaned.json release")
    data = load_dataset(data_path)
    if len(data) != DATASET_SIZE:
        raise ValueError(f"The pinned dataset must contain {DATASET_SIZE} histories")

    selected = []
    score_rows = []
    exclusions = []
    for index, row in enumerate(data):
        excluded = paper_exclusion_for(index, row, dataset_sha256)
        identity = {"dataset_index": index, "question_id": row["question_id"]}
        score_rows.append({**identity, "question_type": row["question_type"],
                           "paper_excluded": excluded})
        if excluded:
            exclusions.append(identity)
        else:
            selected.append((index, row))

    if len(exclusions) != len(PAPER_CORRUPTED_SAMPLES):
        raise ValueError("The pinned dataset must contain all five predefined paper exclusions")
    manifest = {
        "schema_version": 1,
        "benchmark": "LongMemEval-S",
        "dataset_sha256": dataset_sha256,
        "dataset_history_count": len(data),
        "eligible_history_count": len(selected),
        "selection_rule": (
            "Score all 500 questions in original dataset order. Execute the 495 eligible "
            "histories and count the five fixed paper exclusions as incorrect in both arms."
        ),
        "paper_exclusions": exclusions,
        "selection": score_rows,
    }
    return manifest, selected
