# Third-party source and attribution

This is an independent course reproduction, not an official release of any
upstream project. The memory algorithms, prompts and benchmark functions are
credited to their original authors. Original files are copied into this
repository as ordinary files, not submodules. They are not claimed as our work.

| Project | Exact revision | Copied source | License retained |
| --- | --- | --- | --- |
| [ZJUNLP/LightMem](https://github.com/zjunlp/LightMem) | `09b57f75d82cc90148b8c14ab258f2a49a3fae21` | `vendor/LightMem/src`, relevant original experiments, original metadata and README | `vendor/LightMem/LICENSE`: MIT, copyright 2025 ZJUNLP |
| [LongMemEval](https://github.com/xiaowu0162/LongMemEval) | `9e0b455f4ef0e2ab8f2e582289761153549043fc` | Frozen generation/evaluation utilities and source/AST manifest under `artifacts/fulltext-sources/LongMemEval-…` | Original MIT license, copyright 2024 Di Wu, beside the snapshot |
| [snap-research/locomo](https://github.com/snap-research/locomo) | `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376` | `vendor/locomo/task_eval/gpt_utils.py`; selected `get_input_context` compiled unchanged by our bindings | Original `vendor/locomo/LICENSE.txt`, Creative Commons Attribution-NonCommercial 4.0 International |

LightMem's pinned `LICENSE` says MIT while its pinned `pyproject.toml` says
Apache-2.0. Both are preserved unchanged; this repository does not resolve or
silently rewrite that upstream metadata inconsistency. Existing notices inside
copied upstream modules remain intact, including any notices for code they
derive from other projects.

The LoCoMo formatter is included for this noncommercial academic reproduction.
It is not relicensed under our MIT license. Cite LoCoMo and retain its attribution
and license if redistributing it. Benchmark datasets and pretrained model
weights are fetched from their original public hosts, not included here; their
own licensing and usage terms continue to apply.

Installed dependencies include mem0ai, LiteLLM, LLMLingua, Transformers,
SentenceTransformers, Qdrant, PyTorch, OpenAI SDK and tiktoken. They are installed
from their public packages, not copied/relicensed by this source distribution.
Using the mem0ai backend for the original NaiveRAG toolkit is not an experiment
evaluating the Mem0 method.

Please cite the original LightMem paper
([arXiv:2510.18866](https://arxiv.org/abs/2510.18866)), LongMemEval
([arXiv:2410.10813](https://arxiv.org/abs/2410.10813)), and LoCoMo
([ACL 2024](https://aclanthology.org/2024.acl-long.747/)), as well as the
upstream code revisions above. See each original README for author-provided
BibTeX and full credits.

Prior-Guided LightMem draws on [Nemori](https://aclanthology.org/2026.acl-long.1607/) for the idea of using previously stored information to guide retention. The paired experiment includes our extraction hook and uses no copied Nemori implementation.
