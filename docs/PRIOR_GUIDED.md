# Prior-Guided LightMem

This guide covers the paired experiments in Sections 4–5 and Table 3 of the final report. Both arms build independent stores from the same supplied history and answer the same eligible questions before and after offline consolidation. Use the LightMem arm of each paired run to calculate the effect of prior guidance. The Section 3 baseline reproduction has a separate protocol.

## Settings

| Benchmark | Histories and scored pairs | Compression r | Batch threshold | QA retrieval | Offline similarity threshold |
| --- | --- | ---: | ---: | ---: | ---: |
| LongMemEval-S | 495 runnable histories and 495 question pairs per snapshot | 0.6 | 256 | Top 20 | 0.8 |
| LoCoMo | 10 histories and 1,540 category 1–4 question pairs per snapshot | 0.8 | 768 | Top 60 | 0.9 |

Both arms use the pinned LightMem upstream code, LLMLingua-2 and MiniLM weights. All hosted extraction, updating, QA and judging use `gpt-4o-mini-2024-07-18`. The guided arm adds cosine retrieval of at most three existing entries from the same history. Complete entries occupy at most 128 tokens. The extractor sees them as read-only context in the same call. Empty context uses the original prompt. Both arms enforce current-batch source identifiers. The full comparisons use the short prior-guidance instruction. Offline update jobs use five workers per store.

On LongMemEval-S, the code admits the 500-item pinned release with five fixed paper exclusions. Table 3 uses the 495 runnable pairs. The original 500-item scoring convention counts the same five exclusions as incorrect in both arms. The runners use the benchmark's supplied histories, including sessions dated after the question time where present. LoCoMo summarizes the accuracy difference across the ten histories descriptively because questions within a history share a memory store.

## Prepare and inspect

Use Python 3.11 for installation and Linux with a CUDA GPU for full execution. An open checkout needs no RunPod account or archived checkpoint. Run commands from the repository root.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e vendor/LightMem -r requirements-fulltext.txt
python -m pip check

# Download and checksum the public data.
python scripts/prepare.py --benchmark all

# Validate the whole evaluation scope without model weights or API calls.
python scripts/run_prior_guided_lme.py --scope full
python scripts/run_prior_guided_locomo.py --scope full

# One complete LoCoMo history, both arms and both snapshots.
python scripts/run_prior_guided_locomo.py --scope smoke
~~~

Preparation records model and dataset paths in `data/prepared.json`. The data-only plan reports coverage with no charge. It does not generate answers or scores. The LoCoMo smoke scope keeps the full comparison's prompt and selects one whole history. The optional LongMemEval-S `--scope smoke` selects the 30-history development pilot and uses its longer prior instruction.

## Execute and compare

Download the two checksum-pinned local models with `python scripts/prepare.py --benchmark all --models all`. Set `OPENAI_API_KEY` in the process environment and clear provider-routing overrides. Set `DEADLINE_UTC` to a future UTC ISO 8601 timestamp for each run. These example budget ceilings cover billable API calls for the full protocol. Choose the deadline according to your own machine and available model access.

~~~bash
python scripts/run_prior_guided_lme.py --scope full --output runs/prior-guided-lme \
  --execute --max-usd 25 --deadline-utc "$DEADLINE_UTC"

python scripts/run_prior_guided_locomo.py --scope full --output runs/prior-guided-locomo \
  --execute --max-usd 5 --deadline-utc "$DEADLINE_UTC"
~~~

Each run uses a new output directory. LoCoMo processes the four pilot and six remaining histories in their original experiment order. LongMemEval-S uses the frozen full-run extraction prompt and original question order. The archival LME execution combined completed pairs across three attempts and isolated some provider errors and out-of-batch model source IDs before rescheduling those pairs. The fresh launcher keeps the baseline runner's strict failure behavior. A failed attempt leaves receipts and an incomplete result. Review unknown billing reservations or protocol failures before starting another execution.

In each completed output, read `summary.json` for paired counts, accuracy, and usage, and check that `complete` is true. LongMemEval-S reports its paired counts as well as accuracy under the five-exclusion convention. LoCoMo reports before and after counts for each history. For the efficiency rows, sum input and output tokens, successful calls and metered cost for the construction and offline update stages across the completed pairs. The Table 3 memory cost excludes QA, judging, access probes, failed attempts, GPU rental and storage. Fresh hosted calls can produce different responses, cached-token counts and timings.

See the [recorded Table 3 aggregates](../results/prior_guided_lightmem.json), [baseline reproduction guide](BASELINE_REPRODUCTION.md), [exact paired source manifest](../provenance/prior-guided-sources.json) and [validation notes](VALIDATION.md). Keep generated predictions, raw prompts, checkpoint archives and API usage ledgers outside Git.
