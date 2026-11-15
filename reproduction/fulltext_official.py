"""Pure, verified FullText prompt utilities from official LongMemEval sources.

Only named AST definitions/expressions are compiled. Upstream imports, CLI,
credential printing, API clients, retry decorators and exception/continue loops
are never executed. This module imports only the Python standard library.

``load_official()`` returns the unchanged prepare_prompt/get_anscheck_prompt,
the exact official yes-substring score expression, model limits and an AST
proof. Pass an existing o200k_base tokenizer to build_fulltext_prompt/messages.
No tokenizer/model/SDK is imported or downloaded here.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


UPSTREAM_COMMIT = "9e0b455f4ef0e2ab8f2e582289761153549043fc"
UPSTREAM_REPOSITORY = "https://github.com/xiaowu0162/LongMemEval"
DEFAULT_SOURCE_ROOT = (Path(__file__).resolve().parents[1] / "artifacts/fulltext-sources" /
                       ("LongMemEval-" + UPSTREAM_COMMIT))
MODEL = "gpt-4o-mini-2024-07-18"
GEN_LENGTH = 800
MANIFEST = "sources.manifest.json"
_LOCKED_FILES = {
    "src/generation/run_generation.py": ("8e9e0f25b804d3d0afbadc9619264b0c7a275dc0", "4f1eb3c69d7ad40f04065b9c0bc86f6582441018fc6ff751d162d66c95baf672"),
    "src/evaluation/evaluate_qa.py": ("4732f3772b04a2b9069121ade304e6320494abc2", "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251"),
    "src/generation/run_generation.sh": ("a95ae534d229e477fa8e63dc383090f2d6006085", "6602147b866eca4a80acdf5e6689389586086216c9198fce7b8380b7495c5422"),
    "requirements-lite.txt": ("04284937568b5bf27d60a76aba06773bb01cdfd7", "d9d66e3c70fa859855f0fb47f3b3ee39b881d599e27f9b10ba725c7796a9d14b"),
    "README.md": ("3490db4f796c14903788ecb3e33f056cab438bb0", "c4ff45676683d9e2f7cf7d9099d26426f14635ec110dbb1da818d1019a142573"),
}


class SourceVerificationError(RuntimeError):
    pass


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _canonical_ast(node):
    """Version-neutral AST proof; compiled nodes themselves are never modified."""
    if isinstance(node, ast.AST):
        return {"node": type(node).__name__, "fields": {
            key: _canonical_ast(value) for key, value in ast.iter_fields(node)
            if not (key == "type_params" and not value)}}
    if isinstance(node, list):
        return [_canonical_ast(value) for value in node]
    return node


def _node_proof(source, node):
    segment = ast.get_source_segment(source, node)
    if segment is None:
        raise SourceVerificationError("Cannot recover exact original source segment")
    encoded_ast = json.dumps(_canonical_ast(node), sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode()
    return {"start_line": node.lineno, "end_line": node.end_lineno,
            "source_segment_sha256": _sha(segment.encode()),
            "ast_structural_sha256": _sha(encoded_ast)}


def _function(tree, name):
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(nodes) != 1 or nodes[0].decorator_list:
        raise SourceVerificationError("Expected one undecorated original function: " + name)
    return nodes[0]


def _assign(tree, name):
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)]
    if len(nodes) != 1:
        raise SourceVerificationError("Expected one original assignment: " + name)
    return nodes[0]


def _read_sources(source_root):
    root = Path(source_root)
    contents, files = {}, {}
    for filename, (blob_expected, sha_expected) in _LOCKED_FILES.items():
        raw = (root / filename).read_bytes()
        sha = _sha(raw)
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if sha != sha_expected or blob != blob_expected:
            raise SourceVerificationError("Frozen official source checksum mismatch: " + filename)
        contents[filename] = raw.decode("utf-8")
        files[filename] = {"sha256": sha, "git_blob_sha1": blob, "bytes": len(raw),
                           "source_url": f"{UPSTREAM_REPOSITORY}/blob/{UPSTREAM_COMMIT}/{filename}"}
    return contents, files


def _definitions(contents):
    generation = contents["src/generation/run_generation.py"]
    evaluation = contents["src/evaluation/evaluate_qa.py"]
    generation_tree, evaluation_tree = ast.parse(generation), ast.parse(evaluation)
    prepare = _function(generation_tree, "prepare_prompt")
    judge = _function(evaluation_tree, "get_anscheck_prompt")
    score_assignment = _assign(evaluation_tree, "label")
    lengths = ast.literal_eval(_assign(generation_tree, "model2maxlength").value)
    judge_models = ast.literal_eval(_assign(evaluation_tree, "model_zoo").value)
    defaults = [node for node in ast.walk(generation_tree) if isinstance(node, ast.Assign)
                and isinstance(node.value, ast.IfExp)
                and any(isinstance(target, ast.Name) and target.id == "gen_length" for target in node.targets)]
    if len(defaults) != 1:
        raise SourceVerificationError("Cannot verify original output-length default")
    score_source = ast.get_source_segment(evaluation, score_assignment.value)
    if score_source != "'yes' in eval_response.lower()":
        raise SourceVerificationError("Official score expression differs from the expected frozen parser")
    proof = {
        "generation.prepare_prompt": _node_proof(generation, prepare),
        "evaluation.get_anscheck_prompt": _node_proof(evaluation, judge),
        "evaluation.score_parser": {**_node_proof(evaluation, score_assignment.value), "expression": score_source},
        "generation.output_length_default": {**_node_proof(generation, defaults[0]),
            "source": ast.get_source_segment(generation, defaults[0]),
            "string_argument_behavior": "Both CLI strings 'false' and 'true' are truthy, so the original omitted --gen_length evaluates to 800",
            "explicit_reproduction_value": GEN_LENGTH},
    }
    return prepare, judge, score_assignment.value, lengths, judge_models, proof


def audit_sources(source_root=None):
    """Return an exact source/AST audit; does not write the manifest or import SDKs."""
    contents, files = _read_sources(source_root or DEFAULT_SOURCE_ROOT)
    _prepare, _judge, _score, lengths, judge_models, proof = _definitions(contents)
    return {"schema_version": 1, "repository": UPSTREAM_REPOSITORY, "commit": UPSTREAM_COMMIT,
            "files": files, "extracted_definitions": proof,
            "ast_proof_format": "Original AST fields without source locations and without empty type_params, for Python 3.11/3.12 portability; original nodes compiled unchanged",
            "protocol": {"model": MODEL, "retriever_type": "orig-session", "topk_context": 1000,
                "history_format": "json", "useronly": False, "cot": False, "con": False,
                "merge_key_expansion_into_value": "none", "gen_length": GEN_LENGTH,
                "model_max_length": lengths[MODEL], "max_retrieval_length": lengths[MODEL] - GEN_LENGTH - 1000,
                "message_roles": ["user"], "temperature": 0,
                "official_judge_model": list(judge_models["gpt-4o-mini"]),
                "official_judge_max_tokens": 10,
                "history_order": "Sessions sorted by date ascending; original role/content order within each session",
                "annotations": "Upstream removes has_answer on copied history; gold answer and evidence metadata are never passed to QA",
                "original_truncation": "If history exceeds max_retrieval_length, keep the first tokens of chronological history; caller must record any truncation",
                "five_corrupted_LightMem_exclusions": "Not applied to FullText: this baseline has no LLMLingua compressor"},
            "execution_boundary": "No upstream imports, CLI, key argument, argument printing, clients, backoff wrappers, generation loop or evaluation loop are executed"}


def _disabled_api(*args, **kwargs):
    raise RuntimeError("FullText pure utilities disable CoN/API helper calls")


def load_official(source_root=None):
    """Verify raw-source and AST proof, then return callable original definitions."""
    root = Path(source_root or DEFAULT_SOURCE_ROOT)
    manifest = json.loads((root / MANIFEST).read_text())
    actual = audit_sources(root)
    if manifest != actual:
        raise SourceVerificationError("Official source/AST manifest differs from the frozen proof")
    contents, _files = _read_sources(root)
    prepare, judge, score, lengths, judge_models, _proof = _definitions(contents)
    namespace = {"json": json, "chat_completions_with_backoff": _disabled_api}
    for filename, node in (("src/generation/run_generation.py", prepare),
                           ("src/evaluation/evaluate_qa.py", judge)):
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(root / filename), "exec"), namespace)
    score_code = compile(ast.Expression(body=score), str(root / "src/evaluation/evaluate_qa.py"), "eval")

    def score_parser(raw):
        if not isinstance(raw, str):
            raise TypeError("Judge response must be text")
        # Mirrors upstream's preceding .strip(), then its original expression.
        return bool(eval(score_code, {"__builtins__": {}}, {"eval_response": raw.strip()}))

    return SimpleNamespace(prepare_prompt=namespace["prepare_prompt"],
                           get_anscheck_prompt=namespace["get_anscheck_prompt"],
                           score_parser=score_parser, model_max_lengths=lengths,
                           judge_models=judge_models, proof=actual)


def _safe_entry(entry):
    names = ("question", "question_date", "haystack_session_ids", "haystack_dates", "haystack_sessions")
    safe = {name: copy.deepcopy(entry[name]) for name in names}
    sizes = [len(safe[name]) for name in ("haystack_session_ids", "haystack_dates", "haystack_sessions")]
    if len(set(sizes)) != 1:
        raise ValueError("FullText session IDs, dates and history lengths differ")
    if not isinstance(safe["question"], str) or not isinstance(safe["question_date"], str):
        raise ValueError("Question and question date must be text")
    for session in safe["haystack_sessions"]:
        if not isinstance(session, list):
            raise ValueError("A history session must be a message array")
        for message in session:
            if not isinstance(message, dict) or not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str):
                raise ValueError("Every original history message needs text role/content")
    return safe


def build_fulltext_prompt(entry, tokenizer, *, max_retrieval_length=None, official=None, source_root=None):
    """Build official direct full-history JSON prompt, with no inference.

    ``max_retrieval_length=None`` preserves the original 126200-token history
    cap with explicit output=800. A larger explicit cap can produce an
    untruncated preflight prompt; runtime callers must enforce their context
    policy and record whether the original truncation would have applied.
    ``tokenizer`` must be the caller's existing o200k_base tokenizer.
    """
    official = official or load_official(source_root)
    limit = (official.model_max_lengths[MODEL] - GEN_LENGTH - 1000
             if max_retrieval_length is None else max_retrieval_length)
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_retrieval_length must be a positive integer")
    return official.prepare_prompt(_safe_entry(entry), retriever_type="orig-session", topk_context=1000,
        useronly=False, history_format="json", cot=False, tokenizer=tokenizer,
        tokenizer_backend="openai", max_retrieval_length=limit,
        merge_key_expansion_into_value="none", con=False)


def build_fulltext_messages(entry, tokenizer, **kwargs):
    return [{"role": "user", "content": build_fulltext_prompt(entry, tokenizer, **kwargs)}]


def build_judge_prompt(entry, hypothesis, *, official=None, source_root=None):
    official = official or load_official(source_root)
    return official.get_anscheck_prompt(entry["question_type"], entry["question"], entry["answer"],
                                        hypothesis, abstention="_abs" in entry["question_id"])


def official_score(raw, *, official=None, source_root=None):
    return (official or load_official(source_root)).score_parser(raw)
