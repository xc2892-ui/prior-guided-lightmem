# Source publication validation

This check validates the source submission; it does not rerun the reported
experiments. No live model/embedding/image API request was made for publication.

Validated on 2026-11-15:

- 190 copied upstream/historical source files match their recorded SHA256 and
  size; the official LongMemEval, NaiveRAG and snap/LoCoMo AST bindings verify.
- All 183 included Python files parse successfully. The unused incomplete
  upstream GraphMem stub and unrelated implementations are outside this source
  subset. No upstream algorithm file in the included subset was patched.
- 18 new entry-point tests pass, including a clean Python 3.11 environment with
  the pinned FullText requirements and `pip check`. They cover exact source
  selection, categories/IDs, fresh output and deadline/budget admission, model
  file tampering, inherited ledger isolation, caption API disabling, and
  connection-failure behavior.
- The real OpenAI SDK is tested with `httpx.MockTransport`: exactly one QA plus
  one judge yields two audited responses and reconciled usage; a connection
  failure yields one attempt, preserved unknown reservation, and no fabricated
  result or automatic retry. These are mocked transport results, not actual
  benchmark answers.
- The new FullText/LoCoMo planning command accepts the exact public dataset,
  selects conv-26 and all 152 eligible QA, verifies copied sources, and creates
  no output directory or SDK/model request.
- The 13-row public results export preserves the completed counts, accuracy,
  normalization and limitations. Its source summary SHA256 is recorded.
- Credential/private-key pattern checks distinguish explicit fake test literals
  from real credentials. `.secrets`, personal records, raw request/response
  archives, SQLite ledgers, model weights and benchmark datasets are excluded.

The new public serial launcher has not been exercised with a real CUDA model
or a fresh paid full-data run. Actual GPU execution and all reported scientific
scores were validated during the separately documented original campaign.
Historical recovery/backup tests require their original archived fixtures and
are supplied for traceability; the quick offline test command runs
`test_public*.py` only. Hosted API model availability, current pricing, and
another machine's CUDA/dependency compatibility are not established by this
source-publication check.

Commands:

```bash
python scripts/verify_sources.py
python scripts/show_results.py
python -m unittest discover -s tests -p 'test_public*.py' -v
python -m pip check
```
