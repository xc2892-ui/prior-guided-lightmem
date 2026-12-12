# Baseline reproduction

The [recorded baseline results](../results/results.json) contain 13 rows from the GPT-4o-mini subset of LightMem Section 5.2, Tables 2 and 3. They include nine LightMem rows and four FullText and NaiveRAG rows. The final project's paired comparison reran LightMem in its own experiment protocol. Use the paired experiment's LightMem arm when calculating the effect of Prior-Guided LightMem.

## Settings

| Benchmark | Method | Setting | Scored output | Coverage |
| --- | --- | --- | --- | --- |
| LongMemEval-S | FullText | Complete supplied history | One accuracy row | 500 questions |
| LongMemEval-S | NaiveRAG | MiniLM, top 10 utterance entries | One accuracy row | 500 questions |
| LongMemEval-S | LightMem | `(r, th)` = `(0.5, 256)`, `(0.6, 256)`, `(0.7, 512)`. QA retrieves 20 memory entries. | Before and after offline updating per setting | 495 actual judges per stage, reported over 500 |
| LoCoMo | FullText | Complete supplied conversation | One accuracy row | 10 histories, 1,540 questions |
| LoCoMo | NaiveRAG | MiniLM, top 60 utterance entries | One accuracy row | 10 histories, 1,540 questions |
| LoCoMo | LightMem | `(r, th)` = `(0.7, 512)`, `(0.7, 768)`, `(0.8, 768)`. QA retrieves 60 memory entries. | After offline updating per setting | 10 histories, 1,540 questions |

`r` is the retained-token fraction and `th` is the short-term buffer threshold. All rows use `gpt-4o-mini-2024-07-18`. Five LongMemEval-S histories with the fixed compressor issue count as incorrect in the LightMem rows. LoCoMo evaluates categories 1–4. The runs consume the supplied histories, including the benchmark's existing text captions on LoCoMo. LongMemEval-S inputs follow the benchmark's supplied history for each item, including sessions dated after the question timestamp where present.

The pinned LightMem source is `09b57f75d82cc90148b8c14ab258f2a49a3fae21`. Official LongMemEval FullText prompt and scoring functions come from `9e0b455f4ef0e2ab8f2e582289761153549043fc`. LoCoMo rendering and data are pinned to `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`. The [dataset and model revisions](../reproduction/assets.lock.json), [model file hashes](../provenance/model-files.lock.json), and [third-party notices](../THIRD_PARTY_NOTICES.md) are part of the release.

## Install and prepare

Run commands from the repository root with Python 3.11. FullText uses the CPU path. LightMem and NaiveRAG use local weights on a CUDA GPU. The archival runs used one RTX 3090 with 24 GB VRAM for local compression and embeddings. Hosted OpenAI handles QA and judging for all three methods, as well as LightMem extraction and updating.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-fulltext.txt

# Install for NaiveRAG or LightMem.
python -m pip install -e vendor/LightMem -r requirements-baselines.txt
python -m pip check
```

Choose a preparation command for the methods you plan to run. Preparation downloads public files and verifies checksums. Asset paths are recorded in `data/prepared.json`.

```bash
# FullText
python scripts/prepare.py --benchmark all

# FullText and NaiveRAG
python scripts/prepare.py --benchmark all --models embedder

# All three methods
python scripts/prepare.py --benchmark all --models all
```

## Inspect before executing

```bash
python scripts/verify_sources.py
python scripts/show_results.py
python -m unittest discover -s tests -p 'test_public*.py' -v

# Select the first whole LoCoMo history and all 152 eligible questions.
python scripts/run_baseline.py --method fulltext --benchmark locomo \
  --data data/locomo10.json --limit 1 --output runs/fulltext-locomo-plan

# Inspect a LongMemEval-S LightMem configuration after preparing both weights.
python scripts/run_lightmem.py --benchmark lme --r 0.6 --th 256 \
  --limit 1 --output runs/lightmem-lme-inspect
```

These inspection commands make zero hosted model calls. FullText and NaiveRAG planning prints the selected IDs and protocol without creating a run directory. LightMem inspection writes protocol metadata. Set a fresh output path for execution. [Validation details](VALIDATION.md)

## Execute a fresh run

Set `OPENAI_API_KEY` in your shell environment and clear any `OPENAI_BASE_URL`, `OPENAI_API_BASE`, or `OPENROUTER_API_KEY` override. Set `BASELINE_MAX_USD` to a positive per-run API budget and `BASELINE_DEADLINE_UTC` to a future ISO 8601 timestamp with a UTC offset, such as the form `YYYY-MM-DDTHH:MM:SSZ`. Allow more than 330 seconds at startup and enough time for the selected run. Use a new `--output` directory for each command and choose commands according to your budget. Each invocation has its own usage ledger and cap.

FullText evaluates all histories when `--limit` is omitted.

```bash
python scripts/run_baseline.py --method fulltext --benchmark lme \
  --data data/longmemeval_s_cleaned.json --output runs/fulltext-lme \
  --execute --max-usd "$BASELINE_MAX_USD" --deadline-utc "$BASELINE_DEADLINE_UTC"

python scripts/run_baseline.py --method fulltext --benchmark locomo \
  --data data/locomo10.json --output runs/fulltext-locomo \
  --execute --max-usd "$BASELINE_MAX_USD" --deadline-utc "$BASELINE_DEADLINE_UTC"
```

NaiveRAG uses the verified local MiniLM snapshot. Run this block after preparing embedding weights.

```bash
MINILM_SNAPSHOT=$(python -c 'import json; from pathlib import Path; print(json.loads(Path("data/prepared.json").read_text())["models"]["embedder"]["path"])')

python scripts/run_baseline.py --method naiverag --benchmark lme \
  --data data/longmemeval_s_cleaned.json --embedder "$MINILM_SNAPSHOT" --output runs/naiverag-lme \
  --execute --max-usd "$BASELINE_MAX_USD" --deadline-utc "$BASELINE_DEADLINE_UTC"

python scripts/run_baseline.py --method naiverag --benchmark locomo \
  --data data/locomo10.json --embedder "$MINILM_SNAPSHOT" --output runs/naiverag-locomo \
  --execute --max-usd "$BASELINE_MAX_USD" --deadline-utc "$BASELINE_DEADLINE_UTC"
```

LightMem defaults to a one-history selection, so pass the complete history count explicitly. These examples use the configurations carried into the final project's paired comparison. For the remaining baseline rows, use the other `(r, th)` values from the table with distinct output paths.

```bash
python scripts/run_lightmem.py --benchmark lme --r 0.6 --th 256 --limit 500 \
  --output runs/lightmem-lme-r06-th256 \
  --execute --max-usd "$BASELINE_MAX_USD" --deadline-utc "$BASELINE_DEADLINE_UTC"

python scripts/run_lightmem.py --benchmark locomo --r 0.8 --th 768 --limit 10 \
  --output runs/lightmem-locomo-r08-th768 \
  --execute --max-usd "$BASELINE_MAX_USD" --deadline-utc "$BASELINE_DEADLINE_UTC"
```

## Check results and diagnostics

- FullText and NaiveRAG record `plan.json`, `status.json`, and per-history stages. Completed results are written to `results.json`. Check `full_benchmark_complete`, `actual_QA`, and `actual_judged` before comparing accuracy with the tables.
- LightMem writes `summary.json` and per-history stage receipts. Check the selected scope, exclusions, and per-stage coverage before using the aggregate. Read `pre` and `post` scores separately on LongMemEval-S. On LoCoMo this baseline runner reports the `post` score.
- The fresh-run entry points are serial. The archived results used separate parallel and recovery orchestration. Keep any partial output and inspect the ledger for an unresolved request before attempting another run. A portable LightMem deadline can interrupt its subprocess while a request is in flight.
- FullText has zero memory-management LLM calls. NaiveRAG also has zero memory-management LLM calls and uses local embedding and indexing. QA and judging are tracked separately. LightMem LongMemEval-S OP rows give the incremental update cost. Add the online cost for total memory management. LoCoMo LightMem reports combined cost.
- LoCoMo FullText and NaiveRAG use the toolkit's flat QA prompt. The recorded LightMem runs use the native system-only QA prompt. Historical paper prompt and accounting equivalence remains unverified. Measured runtimes also depend on hardware, API wait, concurrency, and audit I/O. [Implementation notes](IMPLEMENTATION.md)
