#!/usr/bin/env python3
"""Display and cross-check the recorded Table 3 aggregates without inference."""

import json
from decimal import ROUND_HALF_UP, Decimal
from math import comb, isclose
from pathlib import Path


ARMS = ("lightmem", "prior_guided_lightmem")
STAGES = ("construction", "offline_update", "build_plus_update")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rounded(value, places, *, signed=False):
    number = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return f"{number:+f}" if signed and number else f"{number:f}"


def result_rows(dataset, rates):
    rows = {}
    for stage, outcome in dataset["accuracy"].items():
        counts = outcome["correct"]
        pairs = outcome["pair_outcomes"]
        n = outcome["scored_question_pairs"]
        improved = pairs["prior_guided_lightmem_only_correct"]
        declined = pairs["lightmem_only_correct"]
        require(sum(pairs.values()) == n, "Invalid count of paired outcomes")
        require(pairs["both_correct"] + declined == counts["lightmem"], "Invalid baseline correct count")
        require(pairs["both_correct"] + improved == counts["prior_guided_lightmem"], "Invalid guided correct count")
        if "exact_two_sided_mcnemar_p" in outcome:
            discordant = improved + declined
            tail = sum(comb(discordant, k) for k in range(min(improved, declined) + 1)) / 2**discordant
            require(isclose(min(1.0, 2 * tail), outcome["exact_two_sided_mcnemar_p"]), "McNemar p mismatch")
        baseline, guided = (Decimal(counts[arm]) * 100 / n for arm in ARMS)
        rows[f"{stage}_accuracy_percent"] = [
            rounded(baseline, 2),
            rounded(guided, 2),
            rounded(guided - baseline, 2, signed=True),
        ]

    resources = dataset["memory_resources"]
    for arm in ARMS:
        for metric, total in resources[arm]["build_plus_update"].items():
            stage_sum = resources[arm]["construction"][metric] + resources[arm]["offline_update"][metric]
            require(total == stage_sum, f"{arm} {metric} combined total mismatch")
        for stage in STAGES:
            record = resources[arm][stage]
            input_tokens = record["input_tokens"]
            output_tokens = record["output_tokens"]
            cost = record["estimated_api_cost_nusd"]
            require(record["total_tokens"] == input_tokens + output_tokens, "Token sum mismatch")
            uncached_cost = input_tokens * rates["uncached_input"] + output_tokens * rates["output"]
            cache_credit = uncached_cost - cost
            discount = rates["uncached_input"] - rates["cached_input"]
            require(0 <= cache_credit <= input_tokens * discount, "Estimated cost outside fixed-rate bounds")
            require(cache_credit % discount == 0, "Estimated cost inconsistent with integral token counts")

    metrics = {
        "construction_calls": ("construction", "successful_llm_calls", 1, 0),
        "offline_update_calls": ("offline_update", "successful_llm_calls", 1, 0),
        "post_update_entries": (None, "entries_after_update", 1, 0),
    }
    for stage in STAGES:
        metrics[f"{stage}_tokens_k"] = (stage, "total_tokens", 1000, 2)
        metrics[f"{stage}_api_cost_usd"] = (stage, "estimated_api_cost_nusd", 10**9, 4)
    for label, (stage, metric, divisor, places) in metrics.items():
        source = [resources[arm][stage] if stage else resources[arm] for arm in ARMS]
        baseline, guided = (Decimal(record[metric]) for record in source)
        rows[label] = [
            rounded(baseline / divisor, places),
            rounded(guided / divisor, places),
            rounded((guided - baseline) * 100 / baseline, 2, signed=True),
        ]
    return rows


def main():
    path = Path(__file__).resolve().parents[1] / "results" / "prior_guided_lightmem.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rates = data["protocol"]["fixed_api_rates_nusd_per_token"]
    print("Recorded paired Table 3 results (no inference)")
    print("Benchmark\tMetric\tLightMem\tPrior-Guided LightMem\tChange")
    for name, dataset in data["benchmarks"].items():
        actual_rows = result_rows(dataset, rates)
        expected_rows = dataset["table_3_display"]
        require(actual_rows.keys() == expected_rows.keys(), f"{name} report rows are incomplete")
        for metric, expected in expected_rows.items():
            actual = actual_rows[metric]
            require(actual == expected, f"{name} {metric}: calculated {actual}, report displays {expected}")
            print("\t".join([name, metric, *actual]))
    print("Accuracy changes use percentage points. Resource changes use percent relative to LightMem.")


if __name__ == "__main__":
    main()
