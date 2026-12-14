# Selective Memory Updating in LLM Agents

Source code for the final project report. We reproduced **LightMem, FullText, and
NaiveRAG** on LongMemEval-S and LoCoMo, then evaluated **Prior-Guided LightMem**
against a matched LightMem arm before and after offline consolidation. Both
experiments used `gpt-4o-mini-2024-07-18`.

| Report | Reproduction guide | Completed results |
| --- | --- | --- |
| Section 3, Tables 1–2 | [Baseline runners and all settings](docs/BASELINE_REPRODUCTION.md) | [Baseline aggregates](results/results.json) |
| Sections 4–5, Table 3 | [Prior-Guided LightMem and both paired runs](docs/PRIOR_GUIDED.md) | [Paired aggregates](results/prior_guided_lightmem.json) |

## Project contributions

**Our method and experiments.** Prior-Guided LightMem retrieves up to three
previously stored entries from the same history and supplies a block of complete
records of up to 128 tokens as read-only context to LightMem's existing Light2
extraction call. The prompt asks the extractor to omit facts clearly covered by
those records. We compare this change with a matched LightMem arm on 495
LongMemEval-S questions and 1,540 LoCoMo questions before and after offline
updating. See the [method implementation](reproduction/prior_guided/) and
[paired experiment commands](docs/PRIOR_GUIDED.md).

**Existing work.** We build on the [pinned LightMem code](vendor/LightMem/) for
compression, fact extraction, storage, and offline updating. Nemori's use of
prior knowledge to guide memory formation motivates our change to the Light2
prompt. The [third-party notices](THIRD_PARTY_NOTICES.md) list the upstream
revisions, licenses, and citations.

The actual public source we used is **copied into this repository**, with fixed
revisions and original notices. No submodule checkout is required. Our execution,
accounting, audit, recovery, and compatibility code is included separately.
Benchmark data and pretrained weights are downloaded from their original public
hosts using exact revisions/checksums.

- Original LightMem: [paper](https://arxiv.org/abs/2510.18866),
  [code](https://github.com/zjunlp/LightMem).
- Benchmarks: [LongMemEval](https://github.com/xiaowu0162/LongMemEval),
  [LoCoMo](https://github.com/snap-research/locomo).
- Read [third-party notices](THIRD_PARTY_NOTICES.md) and
  [implementation/deviation notes](docs/IMPLEMENTATION.md).

## Verify the release without paid inference

~~~bash
python scripts/verify_sources.py
python scripts/show_results.py
python scripts/show_prior_guided_results.py
python -m unittest discover -s tests -p 'test_public*.py' -v
~~~

The tests use Python 3.11 and the [FullText requirements](requirements-fulltext.txt).
CUDA and the local weights are needed for live LightMem and NaiveRAG execution.
See the guides for the full matrix, asset setup, budgeted commands and recorded
versus fresh-run differences.

## Recorded baseline results

All 13 rows below are completed experiments, not dry-run outputs. The public
export is [results/results.json](results/results.json); inspect without any
model request using `python scripts/show_results.py`.

| Benchmark | Method | r / th | State | Correct / denominator | Accuracy | Paper |
| --- | --- | --- | --- | --- | --- | --- |
| LongMemEval-S | FullText | — | full context | 291/500 | 58.20% | 56.80% |
| LongMemEval-S | NaiveRAG | — | top10 | 295/500 | 59.00% | 61.00% |
| LongMemEval-S | LightMem | .5 / 256 | online | 331/500 | 66.20% | 64.29% |
| LongMemEval-S | LightMem | .5 / 256 | after offline update | 336/500 | 67.20% | 64.69% |
| LongMemEval-S | LightMem | .6 / 256 | online | 372/500 | 74.40% | 67.78% |
| LongMemEval-S | LightMem | .6 / 256 | after offline update | 368/500 | 73.60% | 65.39% |
| LongMemEval-S | LightMem | .7 / 512 | online | 369/500 | 73.80% | 68.64% |
| LongMemEval-S | LightMem | .7 / 512 | after offline update | 359/500 | 71.80% | 67.07% |
| LoCoMo | FullText | — | full context | 1107/1540 | 71.88% | 71.83% |
| LoCoMo | NaiveRAG | — | top60 | 1031/1540 | 66.95% | 63.64% |
| LoCoMo | LightMem | .7 / 512 | online + offline | 1118/1540 | 72.60% | 71.95% |
| LoCoMo | LightMem | .7 / 768 | online + offline | 1115/1540 | 72.40% | 70.26% |
| LoCoMo | LightMem | .8 / 768 | online + offline | 1138/1540 | 73.90% | 72.99% |

LightMem LME has **495 real judges + five fixed paper-declared damaged histories
counted wrong**, denominator 500. FullText and NaiveRAG each have 500 real QA and
500 real judges. LoCoMo uses all 10 histories and 1,540 category-1–4 QA; category
5 is outside this protocol. Matching the historical paper's exact payload is
not established. Different QA organization/current code versions mean the table
is not a controlled claim of algorithmic superiority. Runtime and the large LME
offline Calls/token discrepancies require the qualifications in the report and
[notes](docs/IMPLEMENTATION.md).

## Repository layout

```text
vendor/LightMem/       copied original core, toolkit, relevant experiments, license
vendor/locomo/         copied original context formatter and its CC BY-NC license
artifacts/fulltext-sources/  copied official LongMemEval functions + AST manifest
reproduction/          historical experiment code and pinned paired method
scripts/               new portable setup/verification/run entry points
tests/                 historical tests and new offline entry-point tests
provenance/            exact source and pretrained-file hashes
results/               completed public metrics and paper targets
environment/           package-version observation from the original environment
```

The historical controllers preserve the code actually used, including recovery
paths. They contain the original deadlines and phase references. Use the new
`scripts/` entry points for a **fresh** run; do not launch an old continuation
controller on an empty checkout. The new serial entry points were validated
offline and with simulated SDK transport; they were not used to generate the
recorded results, and no fresh paid campaign was run for publication.

## Install

Use Python **3.11**. For LightMem and NaiveRAG, the evaluated setting uses Linux
and a CUDA GPU; the original environment used an RTX 3090 (24 GB). FullText can
run on CPU. Hosted OpenAI inference and local model downloads require Internet.
API access/credits are not supplied by this repository.

```bash
git clone https://github.com/xc2892-ui/prior-guided-lightmem.git
cd prior-guided-lightmem
python3.11 -m venv .venv
source .venv/bin/activate

# FullText only (CPU, no local model weights):
python -m pip install -r requirements-fulltext.txt

# For LightMem or NaiveRAG, also install the original pinned core/dependencies:
python -m pip install -e vendor/LightMem -r requirements-baselines.txt
python -m pip check
```

The untouched LightMem pyproject fixes its original dependencies. The observed
original package list is supplied for reference rather than a claim that every
platform resolves to the same environment. The upstream README's broader/newer
examples are not this reproduction's protocol.

## Fetch public assets

These commands download public data/weights; they make **zero model API calls**.
Data and cache folders are ignored by Git. Existing checksum-mismatching files
or partial downloads are rejected rather than overwritten.

```bash
# Both exact benchmark datasets, no weights:
python scripts/prepare.py --benchmark all

# NaiveRAG: add exact MiniLM weights:
python scripts/prepare.py --benchmark all --models embedder

# LightMem: add exact MiniLM and LLMLingua-2 weights:
python scripts/prepare.py --benchmark all --models all
```

Dataset/model revisions live in `reproduction/assets.lock.json`; actual model
file SHA256 locks live in `provenance/model-files.lock.json`. Prepared paths
are recorded in `data/prepared.json`. No benchmark answer/evidence annotation
is passed into memory construction or the QA input; the judge necessarily sees
the reference answer.

## Verify and inspect without inference

```bash
python scripts/verify_sources.py
python scripts/show_results.py
python -m unittest discover -s tests -p 'test_public*.py' -v

# Plan FullText on the first complete LoCoMo history (all 152 eligible QA):
python scripts/run_baseline.py --method fulltext --benchmark locomo \
  --data data/locomo10.json --limit 1 --output runs/ft-locomo-first

# Inspect LightMem on one LME history, using paths from data/prepared.json:
python scripts/run_lightmem.py --benchmark lme --r .5 --th 256 \
  --limit 1 --output runs/lightmem-lme-inspection
```

These are plans/inspection, not reproduced scores. LightMem inspection writes
protocol metadata; use a different fresh output directory for execution. For
NaiveRAG planning/execution, additionally pass the exact local snapshot path
from `data/prepared.json` as `--embedder /path/to/MiniLM/snapshot`.

## Run a fresh baseline experiment

Keep `OPENAI_API_KEY` in your shell environment, never in a source file or CLI
argument. Clear routing overrides for the direct OpenAI protocol. Set
`DEADLINE_UTC` yourself to a timezone-aware future time, for example in the
format `YYYY-MM-DDTHH:MM:SSZ`. Every execution requires an explicit budget and a
nonexistent output folder. Partial selections are labelled as partial.

```bash
# FullText, all 500 LME questions:
python scripts/run_baseline.py --method fulltext --benchmark lme \
  --data data/longmemeval_s_cleaned.json --output runs/fulltext-lme-new \
  --execute --max-usd 15 --deadline-utc "$DEADLINE_UTC"

# NaiveRAG, all 10 LoCoMo histories / 1,540 eligible QA:
python scripts/run_baseline.py --method naiverag --benchmark locomo \
  --data data/locomo10.json --embedder /path/to/MiniLM/snapshot \
  --output runs/naiverag-locomo-new \
  --execute --max-usd 5 --deadline-utc "$DEADLINE_UTC"

# LightMem LME: one configuration produces both online and post-update rows:
python scripts/run_lightmem.py --benchmark lme --r .5 --th 256 --limit 500 \
  --output runs/lightmem-lme-r05-new \
  --execute --max-usd 15 --deadline-utc "$DEADLINE_UTC"

# LightMem LoCoMo: all histories, offline update included:
python scripts/run_lightmem.py --benchmark locomo --r .7 --th 512 --limit 10 \
  --output runs/lightmem-locomo-r07-new \
  --execute --max-usd 10 --deadline-utc "$DEADLINE_UTC"
```

For the other baseline/benchmark pair, change `--method` and `--benchmark` with
its matching dataset. For the remaining LightMem rows use LME `.6/256`, `.7/512`
and LoCoMo `.7/768`, `.8/768` in distinct fresh outputs. Budgets shown are
examples for separately authorized new runs, not pooled spending or guaranteed
current cost. Historical pricing constants are disclosed in the accounting
code; check current provider pricing before spending.

No automatic API retry or incomplete-run resume is provided. Baselines stop
new requests before the deadline with a bounded request-time margin. The
portable LightMem entry stops its serial subprocess 330 seconds before the
chosen deadline; unlike the historical campaign's cooperative drain, this can
interrupt an in-flight request. Preserve its evidence/uncertainty and review it
manually before any new request. Never treat an interrupted request as free or
blindly replay it. Source/SDK/usage/store failures produce incomplete status,
not fabricated scores.

## Attribution and evidence

Read [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing copied
code. LightMem's original MIT license and conflicting original package metadata
are both retained. The LoCoMo formatter is CC BY-NC 4.0, so the repository is not
uniformly MIT-licensed.

The source submission contains aggregate completed results and provenance,
not API keys, private project notes, account configuration, model binaries,
datasets, raw multi-GB experiment archives, or live cloud credentials. Full raw
evidence was separately backed up and byte-verified. See
[docs/VALIDATION.md](docs/VALIDATION.md) for exactly what was checked for this
publication.
