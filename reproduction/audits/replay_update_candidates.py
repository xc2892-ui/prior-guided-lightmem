#!/usr/bin/env python3
"""Read-only replay of pinned LightMem offline-update eligibility.

Reads JSON exports, never opens a vector database or calls a model.  Threshold
sensitivity is diagnostic: it must not change the frozen experiment settings.
Only counts, numeric diagnostics and history labels are emitted, not memories.
"""
from __future__ import annotations

import os

# Set before importing numpy; do not let this audit compete for all CPU cores.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "2"

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

DEFAULT_THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def threshold_key(value):
    return format(value, ".12g")


def audit_history(pre_entries, post_entries=None, update_stage=None, *, label=None,
                  top_k=20, keep_top_n=10, thresholds=DEFAULT_THRESHOLDS,
                  tolerance=1e-6, dimension=384):
    """Pure in-memory numeric replay; input objects are never mutated."""
    if not isinstance(pre_entries, list):
        raise ValueError("pre_entries must be a JSON list")
    if top_k < 1 or keep_top_n < 1 or tolerance < 0:
        raise ValueError("invalid replay settings")
    thresholds = tuple(sorted(set(float(t) for t in (*thresholds, 0.8))))
    if any(not math.isfinite(t) for t in thresholds):
        raise ValueError("thresholds must be finite")
    ids, vectors, times = [], [], []
    missing_vectors = missing_times = invalid_vectors = invalid_times = zero_vectors = 0
    # Invalid/missing points cannot be reconstructed safely.  Record them rather
    # than replacing their time/vector with fabricated values.
    for entry in pre_entries:
        eid = str(entry["id"])
        payload = entry.get("payload") or {}
        vec, ts = entry.get("vector"), payload.get("float_time_stamp")
        missing_vectors += int(vec is None)
        missing_times += int(ts is None)
        good_time = (isinstance(ts, (int, float)) and not isinstance(ts, bool)
                     and math.isfinite(ts))
        invalid_times += int(ts is not None and not good_time)
        try:
            arr = np.asarray(vec, dtype=np.float32) if vec is not None else None
            good_vector = (arr is not None and arr.shape == (dimension,)
                           and bool(np.isfinite(arr).all()))
        except (TypeError, ValueError):
            arr, good_vector = None, False
        invalid_vectors += int(vec is not None and not good_vector)
        if good_vector and good_time:
            norm = float(np.linalg.norm(arr))
            zero_vectors += int(norm == 0)
            # Qdrant COSINE normalizes the query/vector.  Float32 replay is
            # checked below against exported actual queue scores and IDs.
            vectors.append(arr / norm if norm else arr)
            times.append(float(ts))
            ids.append(eid)
    all_ids = [str(e["id"]) for e in pre_entries]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("duplicate pre-entry ID")
    full_replay = not (missing_vectors or missing_times or invalid_vectors or invalid_times)
    n = len(ids)
    matrix = np.asarray(vectors, dtype=np.float32).reshape(n, dimension)
    similarities = matrix @ matrix.T
    timestamps = np.asarray(times, dtype=np.float64)
    queues, boundary_ties = {}, set()
    threshold_near_sources = {threshold_key(t): 0 for t in thresholds}
    eligible_targets = {threshold_key(t): set() for t in thresholds}
    eligible_low = {threshold_key(t): set() for t in thresholds}
    eligible_high = {threshold_key(t): set() for t in thresholds}
    for source, sid in enumerate(ids):
        # Important: apply <= time BEFORE top20; include self in top20 and
        # remove it only afterwards, matching the pinned core exactly.
        candidates = np.flatnonzero(timestamps <= timestamps[source])
        scores = similarities[source, candidates]
        order = np.argsort(-scores, kind="stable")
        ranked = candidates[order]
        if len(ranked) > top_k and abs(float(similarities[source, ranked[top_k - 1]])
                                      - float(similarities[source, ranked[top_k]])) <= tolerance:
            boundary_ties.add(sid)
        top = [int(i) for i in ranked[:top_k] if int(i) != source]
        if len(top) > keep_top_n and abs(float(similarities[source, top[keep_top_n - 1]])
                                         - float(similarities[source, top[keep_top_n]])) <= tolerance:
            boundary_ties.add(sid)
        queue = [(ids[i], float(similarities[source, i])) for i in top[:keep_top_n]]
        queues[sid] = queue
        for threshold in thresholds:
            key = threshold_key(threshold)
            eligible_targets[key].update(eid for eid, score in queue if score >= threshold)
            eligible_low[key].update(eid for eid, score in queue if score >= threshold + tolerance)
            eligible_high[key].update(eid for eid, score in queue if score >= threshold - tolerance)
            threshold_near_sources[key] += int(any(abs(score - threshold) <= tolerance
                                                    for _, score in queue))

    result = {
        "label": label, "pre_entry_count": len(pre_entries), "replay_entry_count": n,
        "missing_vector_count": missing_vectors,
        "missing_float_time_stamp_count": missing_times,
        "invalid_vector_count": invalid_vectors,
        "invalid_float_time_stamp_count": invalid_times,
        "zero_norm_vector_count": zero_vectors,
        "complete_replay": full_replay,
        "queue_boundary_tie_sources": len(boundary_ties),
        "near_threshold_sources": threshold_near_sources,
        "predicted_calls_by_threshold": {k: len(v) for k, v in eligible_targets.items()},
        "threshold_numeric_bounds_given_replayed_queues": {
            k: {"lower": len(eligible_low[k]), "upper": len(eligible_high[k])}
            for k in eligible_targets},
    }
    calls = None
    if update_stage is not None:
        if update_stage.get("stage") != "offline-update" or update_stage.get("status") != "complete":
            raise ValueError("offline-update stage must be complete")
        calls = update_stage["result"]["token_stats"]["update_calls"]
        if type(calls) is not int or calls < 0:
            raise ValueError("invalid recorded update_calls")
        settings = {key: update_stage["result"].get(key)
                    for key in ("score_threshold", "top_k", "keep_top_n", "max_workers")}
        settings_match = (settings["score_threshold"] == 0.8
                          and settings["top_k"] == top_k and settings["keep_top_n"] == keep_top_n)
        result.update(recorded_update_calls=calls, recorded_stage_settings=settings,
                      recorded_settings_match_replay=settings_match,
                      predicted_minus_recorded_at_0p8=len(eligible_targets["0.8"]) - calls,
                      exact_call_count_match_at_0p8=(full_replay and settings_match
                                                    and len(eligible_targets["0.8"]) == calls))

    if post_entries is not None:
        if not isinstance(post_entries, list):
            raise ValueError("post_entries must be a JSON list")
        post = {str(e["id"]): e for e in post_entries}
        if len(post) != len(post_entries):
            raise ValueError("duplicate post-entry ID")
        pre_ids = set(all_ids)
        compared = set_matches = ordered_matches = score_matches = missing_queues = 0
        mismatch_without_tie = max_score_error = 0
        actual_targets = {threshold_key(t): set() for t in thresholds}
        for sid in ids:
            if sid not in post:
                continue
            exported = post[sid].get("payload", {}).get("update_queue")
            if exported is None:
                missing_queues += 1
                continue
            actual = [(str(item["id"]), float(item["score"])) for item in exported]
            if any(not math.isfinite(score) for _, score in actual):
                raise ValueError("nonfinite actual queue score")
            ours = queues[sid]
            ours_map, actual_map = dict(ours), dict(actual)
            if len(actual_map) != len(actual):
                raise ValueError("duplicate candidate ID in actual queue")
            shared = ours_map.keys() & actual_map.keys()
            error = max((abs(ours_map[eid] - actual_map[eid]) for eid in shared), default=0)
            max_score_error = max(max_score_error, error)
            compared += 1
            set_matches += int(ours_map.keys() == actual_map.keys())
            ordered_matches += int([x[0] for x in ours] == [x[0] for x in actual])
            score_matches += int(ours_map.keys() == actual_map.keys() and error <= tolerance)
            mismatch_without_tie += int(ours_map.keys() != actual_map.keys() and sid not in boundary_ties)
            for threshold in thresholds:
                actual_targets[threshold_key(threshold)].update(eid for eid, score in actual
                                                                 if score >= threshold and eid in pre_ids)
        result["actual_surviving_source_queue_validation"] = {
            "post_entry_count": len(post_entries),
            "deleted_source_count": len(pre_ids - post.keys()),
            "unexpected_post_entry_count": len(post.keys() - pre_ids),
            "surviving_sources_without_queue": missing_queues,
            "compared_sources": compared,
            "same_candidate_ID_set_sources": set_matches,
            "same_candidate_ID_order_sources": ordered_matches,
            "same_ID_set_and_scores_within_tolerance_sources": score_matches,
            "ID_set_mismatch_without_boundary_tie_sources": mismatch_without_tie,
            "max_shared_candidate_score_abs_error": max_score_error,
            "actual_visible_eligible_target_count_by_threshold": {k: len(v) for k, v in actual_targets.items()},
            "note": "Deleted source queues are unavailable; visible target union is a lower bound, not the original complete call count.",
        }
    return result


def summarize(results, *, tolerance, top_k, keep_top_n):
    keys = sorted({k for r in results for k in r["predicted_calls_by_threshold"]}, key=float)
    n = len(results)
    recorded = [r["recorded_update_calls"] for r in results if "recorded_update_calls" in r]
    return {
        "audit": "read_only_exported_vector_candidate_replay",
        "model_API_requests": 0, "live_databases_opened": 0,
        "diagnostic_sensitivity_only_not_parameter_selection": True,
        "settings": {"distance": "cosine_float32", "time_filter": "lte", "top_k_including_self": top_k,
                     "keep_top_n_after_self_removal": keep_top_n, "score_tolerance": tolerance},
        "histories_audited": n,
        "histories_with_complete_replay": sum(r["complete_replay"] for r in results),
        "recorded_calls_histories": len(recorded),
        "recorded_update_calls_total": sum(recorded) if recorded else None,
        "recorded_update_calls_mean": sum(recorded) / len(recorded) if recorded else None,
        "predicted_calls_total_by_threshold": {k: sum(r["predicted_calls_by_threshold"].get(k, 0) for r in results) for k in keys},
        "predicted_calls_mean_by_threshold": {k: sum(r["predicted_calls_by_threshold"].get(k, 0) for r in results) / n for k in keys} if n else {},
        "limitations": ["Deterministic stable tie-breaking may differ from Qdrant at equal scores; boundary ties are flagged.",
                        "Missing/invalid points make replay incomplete; compare original export coverage before interpreting counts.",
                        "Queue validation covers surviving sources only; deleted sources cannot be observed in post_entries.",
                        "A matching threshold in sensitivity is not evidence of the paper setting and must not be used to tune the active run."],
        "histories": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history_directories", nargs="*", type=Path,
                        help="Completed history folders containing pre_entries.json; optional post_entries.json/offline-update.json")
    parser.add_argument("--pre-entries", type=Path, help="Single-history pre_entries JSON")
    parser.add_argument("--post-entries", type=Path)
    parser.add_argument("--update-stage", type=Path)
    parser.add_argument("--input-json", help="JSON path or '-' stdin: {histories:[{label,pre_entries,post_entries,offline_update}]} (arrays embedded in memory)")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--keep-top-n", type=int, default=10)
    parser.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--dimension", type=int, default=384)
    args = parser.parse_args(argv)
    modes = int(bool(args.history_directories)) + int(args.pre_entries is not None) + int(args.input_json is not None)
    if modes != 1:
        parser.error("Choose history directories, --pre-entries, or --input-json")
    if (args.post_entries or args.update_stage) and args.pre_entries is None:
        parser.error("--post-entries/--update-stage require --pre-entries")
    def records():
        if args.input_json:
            document = json.load(sys.stdin) if args.input_json == "-" else read_json(args.input_json)
            yield from document["histories"]
        elif args.pre_entries:
            yield {"label": args.pre_entries.parent.name, "pre_entries": read_json(args.pre_entries),
                   "post_entries": read_json(args.post_entries) if args.post_entries else None,
                   "offline_update": read_json(args.update_stage) if args.update_stage else None}
        else:
            for folder in args.history_directories:
                yield {"label": folder.name, "pre_entries": read_json(folder / "pre_entries.json"),
                       "post_entries": read_json(folder / "post_entries.json") if (folder / "post_entries.json").exists() else None,
                       "offline_update": read_json(folder / "offline-update.json") if (folder / "offline-update.json").exists() else None}
    results = [audit_history(item["pre_entries"], item.get("post_entries"), item.get("offline_update"),
                             label=item.get("label"), top_k=args.top_k, keep_top_n=args.keep_top_n,
                             thresholds=args.thresholds, tolerance=args.tolerance, dimension=args.dimension)
               for item in records()]
    print(json.dumps(summarize(results, tolerance=args.tolerance, top_k=args.top_k,
                               keep_top_n=args.keep_top_n), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
