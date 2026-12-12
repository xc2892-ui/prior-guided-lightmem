# Original code, our changes, and experimental boundaries

## What is copied unchanged

`vendor/LightMem/` contains the actual pinned public LightMem core, its memory
toolkit definitions used by the bindings, and relevant LongMemEval/LoCoMo
experiment code. This is an explicit source subset, not a full LightMem fork;
unrelated multimodal/baseline code, the unused graph-memory stub, and the unused
Qwen example are omitted. The official LongMemEval snapshot supplies
`prepare_prompt`, `get_anscheck_prompt`, and the original yes-substring score.
The snap LoCoMo snapshot supplies its original context formatter.

`provenance/copied-source-files.json` records SHA256 and size for every copied
upstream file and every unchanged historical wrapper/test. Run
`python scripts/verify_sources.py` to check the bytes and source/AST bindings.
Official functions are extracted from checksum-locked source by AST, avoiding
upstream CLI side effects while compiling the selected definitions unchanged.

## What this reproduction adds

The original project code is reused, but the entire experiment harness is not
an unchanged upstream script. `reproduction/` supplies explicit configuration,
isolated histories, pre/post snapshots, stage receipts, strict coverage checks,
usage accounting, concurrency, response audit, failure stopping, and reviewed
recovery. `api_meter.py` and `api_global_budget.py` account for real API usage
and preserve unresolved charges. These are engineering additions, not a new
memory algorithm.

The separate `run_official_compatible_adapter.py` restores the upstream offline
update policy for invalid JSON (`ignore`) where our earlier strict JSON guard
intercepted it. Only an actual offline-update call gets this compatibility
behavior; network/usage/store/build/QA failures remain strict. Its independent
hash is required because the older adapter's config hash does not include it.
The pinned vendor files were not edited.

Historical continuation/recovery controllers are preserved for traceability.
They reference archived phases, old absolute paths and the original deadline;
they are **not** fresh-run quickstarts. Do not launch them on an empty checkout.
`scripts/run_lightmem.py` and `scripts/run_baseline.py` are new portable,
explicitly budgeted submission entry points using those same algorithm and
prompt functions. Their serial orchestration is not the original campaign's
parallel timing. They have offline validation; this publication step did not
rerun the paid experiments or claim a new numerical result.

## Recorded protocol and limitations

- Baseline scope is 13 GPT-only rows: LightMem 9, FullText 2, NaiveRAG 2. No Qwen, GLM,
  LangMem, Mem0, A-MEM, or MemoryOS experiment is included.
- Model snapshot is `gpt-4o-mini-2024-07-18`; datasets/model revisions are locked.
  New calls are nondeterministic and hosted model availability may change.
- LightMem LongMemEval-S uses 495 actual pre/post judges plus five fixed
  paper-declared damaged histories counted wrong, denominator 500. No fake
  stages/judges were created. FullText/NaiveRAG have all 500 actual QA/judges.
- LoCoMo uses all 10 histories and 1,540 non-adversarial QA (categories 1–4).
  The 446 category-5 QA are outside that protocol. Existing BLIP text is used;
  no image/caption API is called.
- LME offline-update cost is incremental; LoCoMo LightMem cost combines online
  and offline operations. Summary/update input/output tokens are separate.
  Raw counts are normalized before independent rounding. LME efficiency has
  both 500 scheduled and 495 executed normalizers.
- Large LME offline Calls/token differences from the paper remain unresolved.
  The current-code updates discussed in upstream
  [issue 61](https://github.com/zjunlp/LightMem/issues/61), historical payload
  and score/Calls definitions prevent a claim of exact table reproduction.
- New LoCoMo baselines use toolkit flat QA (`system`+`user`); completed LightMem
  used its native system-only QA prompt. Historical paper payload equivalence
  is not established. Score differences do not establish controlled algorithm
  superiority.
- Runtime is observed on our hardware/API/concurrency/recovery/audit-IO setup,
  not a like-for-like speed comparison with the paper. NaiveRAG has local
  encoding and original 0.2-second/message waits; zero language-LLM construction
  calls do not mean zero computation. QA/judge fees are not construction fees.
- A NaiveLME retrieval RuntimeError's root cause remains unknown; completed
  closed stores were hash-cloned into fresh processes. A separate already-paid
  QA was adopted explicitly and only its missing judge was run.
- A FullTextLoCoMo connection error left one request with unknown cost. With
  explicit user authorization, a distinct once-only new QA/judge completed that
  item. The original request and its uncertainty were preserved, not overwritten.

The completed evidence audit covered every ID, actual SDK response, score and
local/global ledger chain. Multi-GB raw evidence and machine/account information
are intentionally outside Git; the public metrics export includes the source
summary hash. Known usage-priced API total was $38.10678510, with a permanent
unknown upper bound $0.06740115 (upper $38.17418625), excluding GPU/storage.
These values reconcile returned usage at locked prices; they are not an
independent provider billing-dashboard verification.


## Prior-Guided LightMem

The final report additionally compares two independent LightMem stores in each
benchmark. The paired experiment changes only the treatment arm's extraction
context. The baseline arm has the same strict source binding and no prior
context. The frozen comparison runs the compressor, topic segmentation,
offline updating, retrieval and judging with the same settings for both arms.

`reproduction/prior_guided/` holds the actual LoCoMo paired code and metering
from the frozen deployment. Its `lme_frozen/` folder holds the LongMemEval-S
scientific code used by the archived campaign and the later accounting layer.
The original baseline runner and accounting files remain separately pinned.
See [the paired source manifest](../provenance/prior-guided-sources.json) and
[Table 3 guide](PRIOR_GUIDED.md) for code scope, fresh execution and the
differences from historical checkpoint recovery.
