"""Private LoCoMo baseline bindings copied from audited NaiveRAG utility; extended below.

Importing this module is standard-library only. ``load_runtime`` explicitly
loads the existing local dependencies, never downloads or instantiates models.
Original classes/functions are compiled from unchanged, checksum-locked AST
definitions; upstream CLIs and inference backends are not executed.
"""
from __future__ import annotations

import ast
from collections import Counter
from contextlib import contextmanager, nullcontext
from datetime import datetime
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import logging
import math
import os
from pathlib import Path
import socket
import string
import sys
import threading
import time
from types import MappingProxyType, SimpleNamespace, ModuleType
import typing

COMMIT = "09b57f75d82cc90148b8c14ab258f2a49a3fae21"
REPOSITORY = "https://github.com/zjunlp/LightMem"
MODEL = "gpt-4o-mini-2024-07-18"
LOCKED_FILES = {
    "memories/layers/naive_rag.py": "517515bc28e3faee04ebe343ca7ccaa76c6e997d95f3317845cb7e3e2579d3ff",
    "memories/layers/base.py": "3fb2efe7b8cda306013efb0da81ed0da19672d8c07b0f6a332d3ba45ead72b49",
    "memories/datasets/base.py": "12cf8c345d371f46e393456f832ea05915cf6aa420dc5c611e7008c395d97105",
    "memory_construction.py": "1e057286939bba3ba6e07f8196d23839038ef989a0352ad34d2cafbf67612738",
    "memory_search.py": "7a58b996462083b025def94c74c22b99e337b24cdf1c7b71a2a94bdf576d5226",
    "memory_evaluation.py": "cff03024c6a18dcd3522a977a24b34322f96ce6ae75d517085be13401eddda21",
    "inference_utils/operators.py": "4ec4010e6da962d2bf8062456bdeffa8fe15936cd36108dcbc2beb1fab616e8a",
    "inference_utils/prompts.py": "11576b65bf71b44bd131ce40f4ddd43434ae17f08544ea5f22b7cecea0e06763",
    "envs/rag_requirements.txt": "89482714159970f0d286aa1e659b549fc57f9b5d2ce87a86d5e260ddfa0cca31",
}
NODES = {
    "memories/layers/base.py": ["BaseMemoryLayer"],
    "memories/layers/naive_rag.py": ["NaiveRAGConfig", "NaiveRAGLayer"],
    "memory_construction.py": ["memory_construction"],
    "memory_evaluation.py": ["_build_context_text", "answer_questions"],
    "inference_utils/operators.py": ["QuestionAnsweringOperator"],
}


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_ast(node):
    if isinstance(node, ast.AST):
        return {"node": type(node).__name__, "fields": {k: _canonical_ast(v)
            for k, v in ast.iter_fields(node) if not (k == "type_params" and not v)}}
    if isinstance(node, list):
        return [_canonical_ast(x) for x in node]
    if node is Ellipsis:
        return {"python_constant": "Ellipsis"}
    if isinstance(node, bytes):
        return {"python_constant": "bytes", "hex": node.hex()}
    if isinstance(node, complex):
        return {"python_constant": "complex", "real": node.real, "imag": node.imag}
    return node


def toolkit_root(official_root):
    return Path(official_root).resolve() / "src/lightmem/memory_toolkits"


def _read(official_root):
    root = toolkit_root(official_root)
    result = {}
    for name, expected in LOCKED_FILES.items():
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise RuntimeError("Pinned NaiveRAG source checksum mismatch: " + name)
        result[name] = raw.decode("utf-8")
    return result


def _node(text, name):
    found = [n for n in ast.parse(text).body
             if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name]
    if len(found) != 1:
        raise RuntimeError("Expected one original definition: " + name)
    return found[0]


def _base_source_proof(official_root):
    """Pure read-only file/AST provenance; safe in a controller's plan mode."""
    texts = _read(official_root)
    definitions = {}
    for filename, names in NODES.items():
        for name in names:
            node = _node(texts[filename], name)
            segment = ast.get_source_segment(texts[filename], node)
            definitions[filename + ":" + name] = {
                "start_line": node.lineno, "end_line": node.end_lineno,
                "source_segment_sha256": hashlib.sha256(segment.encode()).hexdigest(),
                "ast_structural_sha256": canonical(_canonical_ast(node)),
            }
    return {"repository": REPOSITORY, "commit": COMMIT,
        "files": {name: {"sha256": digest, "source_url":
            f"{REPOSITORY}/blob/{COMMIT}/src/lightmem/memory_toolkits/{name}"}
            for name, digest in LOCKED_FILES.items()},
        "extracted_definitions": definitions,
        "execution_boundary": "Unchanged definitions; no original CLI, tokenizer monitor, optional baseline imports, or inference backends executed",
        "engineering_adaptations": [],
        "comparison_only_definitions": ["FullContextConfig", "FullContextLayer", "get_tokenizer_for_model"],
        "active_adaptations": "Specified by the public LoCoMo source_proof() below, after selecting whole-context FullText versus incremental NaiveRAG."}


def _compile(nodes, ns, filename):
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), filename, "exec"), ns)


def _base_build_qa_messages(official_root, question, retrievals):
    """Pure unchanged original context/preprocessing and QA template."""
    texts = _read(official_root)
    ns = {k: v for k, v in vars(typing).items() if not k.startswith("__")}
    _compile([_node(texts["memory_evaluation.py"], "_build_context_text")], ns,
             "official/memory_evaluation.py")
    operator = _node(texts["inference_utils/operators.py"], "QuestionAnsweringOperator")
    preprocess = next(n for n in operator.body if isinstance(n, ast.FunctionDef) and n.name == "_preprocess")
    _compile([preprocess], ns, "official/inference_utils/operators.py")
    assignment = next(n.value for n in ast.parse(texts["inference_utils/prompts.py"]).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_INCOMPLETE_PROMPT_COLLECTIONS" for t in n.targets))
    holder = SimpleNamespace(_prompt=string.Template(ast.literal_eval(assignment)["question-answering"]))
    return ns["_preprocess"](holder, [question], [ns["_build_context_text"](retrievals)])[0]


def _base_dependency_proof():
    """Hash the installed external backend without importing its model code."""
    distribution = importlib.metadata.distribution("mem0ai")
    if distribution.version != "1.0.2":
        raise RuntimeError("NaiveRAG requires the locked mem0ai1.0.2 dependency")
    root = Path(distribution.locate_file("mem0")).resolve()
    files = {}
    for entry in distribution.files or []:
        relative = Path(str(entry))
        if relative.parts and relative.parts[0] == "mem0" and relative.suffix == ".py":
            path = Path(distribution.locate_file(entry)).resolve()
            if not path.is_relative_to(root):
                raise RuntimeError("External mem0 source is outside its distribution")
            files[str(path.relative_to(root))] = sha(path)
    if "memory/main.py" not in files or "embeddings/huggingface.py" not in files:
        raise RuntimeError("External mem0 distribution source file list is incomplete")
    memory_file = root / "memory/main.py"
    return {"mem0ai_version": distribution.version, "mem0_package_root": str(root),
        "mem0_source_sha256": files,
        "external_python_files": {str(root / name): value for name, value in files.items()},
        "memory_class_source_path": str(memory_file),
        "memory_class_source_sha256": files["memory/main.py"],
        "package_versions": {name: importlib.metadata.version(name) for name in (
            "pydantic", "qdrant-client", "sentence-transformers", "torch", "openai", "transformers")}}


def _base_load_runtime(official_root):
    """Load exact official definitions and installed mem0ai1.0.2, without model init."""
    texts = _read(official_root)
    if importlib.metadata.version("mem0ai") != "1.0.2":
        raise RuntimeError("NaiveRAG requires the locked mem0ai1.0.2 dependency")
    import pydantic
    from abc import ABC, abstractmethod
    from collections.abc import Mapping
    from functools import total_ordering
    import random
    from tqdm import tqdm
    from mem0.memory.main import Memory

    module = ModuleType("_hw3_naiverag_official_runtime")
    sys.modules[module.__name__] = module
    ns = module.__dict__
    ns.update({"os": os, "json": json,
        "logging": logging, "logger": logging.getLogger("hw3.naiverag.suppressed"),
        "Mapping": Mapping, "MappingProxyType": MappingProxyType,
        "ABC": ABC, "abstractmethod": abstractmethod, "datetime": datetime,
        "total_ordering": total_ordering, "random": random, "Memory": Memory,
        "time": time, "threading": threading, "_LOCK": threading.Lock(),
        "tqdm": tqdm, "nullcontext": nullcontext,
        **{k: v for k, v in vars(typing).items() if not k.startswith("__")}})
    for name in ("BaseModel", "Field", "model_validator", "field_serializer",
                 "field_validator", "ConfigDict"):
        ns[name] = getattr(pydantic, name)
    _compile([_node(texts["memories/layers/base.py"], "BaseMemoryLayer")], ns, "official/layers/base.py")
    _compile([_node(texts["memories/layers/naive_rag.py"], name)
        for name in ("NaiveRAGConfig", "NaiveRAGLayer")], ns, "official/layers/naive_rag.py")
    # Dataset base contains only local imports, constants, helpers and class definitions.
    exec(compile(texts["memories/datasets/base.py"], "official/datasets/base.py", "exec"), ns)
    ns["CONFIG_MAPPING"] = {"NaiveRAG": ns["NaiveRAGConfig"]}
    ns["MEMORY_LAYERS_MAPPING"] = {"NaiveRAG": ns["NaiveRAGLayer"]}
    _compile([_node(texts["memory_construction.py"], "memory_construction")], ns, "official/memory_construction.py")
    dependency = dependency_proof()
    memory_file = Path(inspect.getfile(Memory)).resolve()
    if (str(memory_file) != dependency["memory_class_source_path"]
            or sha(memory_file) != dependency["memory_class_source_sha256"]):
        raise RuntimeError("Imported Memory class is not the locked external mem0 distribution")
    return SimpleNamespace(Config=ns["NaiveRAGConfig"], Layer=ns["NaiveRAGLayer"],
        construct=ns["memory_construction"], namespace=ns,
        source_proof=_base_source_proof(official_root), dependency=dependency)


def _base_config(embedding_model, device="cuda"):
    if device != "cuda":
        raise ValueError("Frozen NaiveRAG run requires cuda")
    return {"user_id": "injected_by_original_function", "llm_backend": "openai",
        "llm_model": MODEL, "embedder_provider": "huggingface",
        "retriever_name_or_path": str(Path(embedding_model).resolve()),
        "embedding_model_dims": 384, "use_gpu": device,
        "vector_store_provider": "qdrant", "qdrant_on_disk": True}


def expected_raw(trajectory):
    return Counter((message.content, message.role, session.get_string_timestamp())
        for session in trajectory for message in session)


def validate_raw_entries(entries, trajectory):
    expected = expected_raw(trajectory)
    actual = Counter()
    for item in entries:
        meta = item.get("metadata") or {}
        actual[(item.get("memory"), meta.get("raw_role", item.get("raw_role")),
            meta.get("timestamp", item.get("timestamp")))] += 1
    if actual != expected:
        raise RuntimeError("Official raw index differs from all original message content/role/timestamps")
    return {"raw_message_count": sum(expected.values()), "stored_entry_count": len(entries),
        "content_role_timestamp_multiset_sha256": canonical(sorted(
            [[*key, value] for key, value in expected.items()])),
        "exact_content_role_timestamp_match": True}


def vector_rows(layer, expected_count):
    backend = layer.memory_layer
    points, offset = backend.vector_store.client.scroll(
        collection_name=backend.collection_name, limit=expected_count + 1,
        with_payload=True, with_vectors=True)
    if offset is not None or len(points) != expected_count:
        raise RuntimeError("Vector snapshot does not contain exactly one point per raw message")
    rows = []
    for point in points:
        row = point.model_dump(mode="json")
        vector = row.get("vector")
        if not isinstance(vector, list) or len(vector) != 384 or not all(
            isinstance(x, (int, float)) and math.isfinite(x) for x in vector):
            raise RuntimeError("Raw vector dimension/finite-value check failed")
        rows.append(row)
    return rows


def _base_close_layer(layer):
    """Explicitly close official backend handles before snapshot or next history."""
    backend = layer.memory_layer
    for name in ("vector_store", "_telemetry_vector_store"):
        store = getattr(backend, name, None)
        client = getattr(store, "client", None)
        if client is not None:
            client.close()
    db = getattr(backend, "db", None)
    if db is not None and hasattr(db, "close"):
        db.close()
    llm_client = getattr(getattr(backend, "llm", None), "client", None)
    if llm_client is not None and hasattr(llm_client, "close"):
        llm_client.close()


@contextmanager
def no_network():
    """Prevent any remote inference/download/telemetry in memory stages."""
    def forbidden(*args, **kwargs):
        raise RuntimeError("Network forbidden during local NaiveRAG memory stage")
    old = socket.socket.connect, socket.socket.connect_ex, socket.create_connection
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = forbidden
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection = old


# This file contains a private source copy of the audited LME bindings above.
# It never imports a running/frozen LME reproduction module at runtime.
DATA_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
SNAP_COMMIT = "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"
SNAP_RENDERER_SHA = "5fc977375878199735acd28fba5ae6f4d657fa0e000c0d2918a90c07b6035793"
CATEGORY_COUNTS = {1: 282, 2: 321, 3: 96, 4: 841, 5: 446}
CAPS = {"NaiveRAG": 5, "FullText": 15}
LOCKED_FILES.update({
    "memories/datasets/locomo.py": "4d0ca7778e57038207cb2324c1fa05d9d6b225812564e14d1ff6257469654f0d",
    "memories/layers/full_context.py": "cad483d6553731a5ebfcd23ef66f0ad5bf931657552d3a0ba1994ece9c164a6e",
    "token_monitor.py": "01378cff613e4fb70cdc0a2e655cadddb8755d06b1a8ab51b1ca7c55d5c0eb6f",
})
NODES.update({"memories/datasets/locomo.py": ["_parse_session_datetime", "LoCoMo"],
    "memories/layers/full_context.py": ["FullContextConfig", "FullContextLayer"],
    "token_monitor.py": ["get_tokenizer_for_model"]})


def dependency_proof():
    proof = _base_dependency_proof()
    dist = importlib.metadata.distribution("litellm")
    if dist.version != "1.75.9":
        raise RuntimeError("Original FullContext tokenizer requires locked litellm1.75.9")
    root = Path(dist.locate_file("litellm")).resolve()
    files = {}
    for entry in dist.files or []:
        relative = Path(str(entry))
        if relative.parts and relative.parts[0] == "litellm" and relative.suffix == ".py":
            path = Path(dist.locate_file(entry)).resolve()
            if not path.is_relative_to(root):
                raise RuntimeError("External litellm source is outside its locked distribution")
            files[str(path)] = sha(path)
    if not files:
        raise RuntimeError("No locked litellm Python source files")
    proof.update(litellm_version=dist.version, litellm_package_root=str(root), litellm_python_files=files)
    proof["external_python_files"].update(files)
    proof["package_versions"].update({name: importlib.metadata.version(name)
        for name in ("litellm", "tokenizers", "tiktoken", "numpy", "huggingface-hub")})
    return proof


def settings(method):
    if method not in CAPS:
        raise ValueError("Unknown LoCoMo baseline method")
    return {"method": method, "model": MODEL, "judge_model": MODEL,
        "top_k": 60 if method == "NaiveRAG" else -1,
        "embedding_provider": "huggingface" if method == "NaiveRAG" else None,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2" if method == "NaiveRAG" else None,
        "embedding_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41" if method == "NaiveRAG" else None,
        "embedding_dims": 384 if method == "NaiveRAG" else None,
        "device": "cuda" if method == "NaiveRAG" else "cpu",
        "primary_categories": [1, 2, 3, 4], "histories": 10, "QA_denominator": 1540,
        "context_renderer": "unchanged_snap_get_input_context_per_speech_hook" if method == "NaiveRAG" else "unchanged_snap_get_input_context_whole_conversation",
        "renderer_model_registry_extension": {MODEL: 128000},
        "renderer_num_question_tokens": 0, "renderer_batch_size": 1,
        "original_incremental_sleep_seconds": .2 if method == "NaiveRAG" else 0,
        "FullText_uses_toolkit_FullContext_class": False,
        "construction_source": "toolkit_incremental_NaiveRAG_with_snap_speech_hook" if method == "NaiveRAG" else "snap_whole_context_renderer",
        "context_order": "cosine_ranked_top60" if method == "NaiveRAG" else "snap_session_reverse_with_turns_preserved",
        "QA_template": "locomo-question-answering-flat-memory-system",
        "QA_roles": ["system", "user"], "QA_output_cap": 800,
        "judge_prompt": "LightMem_experiments_locomo_ACCURACY_PROMPT",
        "judge_response_format": {"type": "json_object"}, "judge_output_cap": 256,
        "judge_parser": "strict_json_CORRECT_or_WRONG", "temperature": 0, "n": 1,
        "stream": False, "SDK_retries": 0, "timeout_seconds": 300,
        "QA_start_interval_seconds": 10 if method == "FullText" else 5,
        "cumulative_API_cap_USD": CAPS[method], "paper_exclusions": []}


def load_data(path):
    if sha(path) != DATA_SHA256:
        raise RuntimeError("Frozen LoCoMo dataset checksum mismatch")
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list) or len(data) != 10:
        raise RuntimeError("Exactly10 LoCoMo histories required")
    ids = [x["sample_id"] for x in data]
    counts = Counter(qa["category"] for item in data for qa in item["qa"])
    if len(set(ids)) != 10 or counts != CATEGORY_COUNTS:
        raise RuntimeError("Frozen LoCoMo IDs or1986/1540 category denominator changed")
    return data


def selected_qa(item):
    return [(i, qa) for i, qa in enumerate(item["qa"]) if qa["category"] in (1, 2, 3, 4)]


def _snap_source(snap_root):
    path = Path(snap_root) / "task_eval/gpt_utils.py"
    if sha(path) != SNAP_RENDERER_SHA:
        raise RuntimeError("Frozen snap LoCoMo renderer checksum mismatch")
    return path.read_text()


def _literal_assignment(tree, name):
    found = []
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            found.append(node.value)
    if len(found) != 1:
        raise RuntimeError("Expected one original literal assignment: " + name)
    return ast.literal_eval(found[0])


def source_proof(official_root, snap_root):
    proof = _base_source_proof(official_root)
    snap = _snap_source(snap_root)
    node = _node(snap, "get_input_context")
    extra = Path(official_root) / "experiments/locomo/llm_judge.py"
    if sha(extra) != "753889df01f381980b1d96a4aab480b5ff8b0919e0e0ac7092bbf828bdfe1dc6":
        raise RuntimeError("Frozen official LoCoMo judge checksum mismatch")
    tokenizer = toolkit_root(official_root) / "token_monitor.py"
    text = tokenizer.read_text()
    proof["additional_files"] = {
        "snap/task_eval/gpt_utils.py": {"sha256": SNAP_RENDERER_SHA,
            "url": f"https://github.com/snap-research/locomo/blob/{SNAP_COMMIT}/task_eval/gpt_utils.py"},
        "experiments/locomo/llm_judge.py": {"sha256": sha(extra)},
        "src/lightmem/memory_toolkits/token_monitor.py": {"sha256": sha(tokenizer)}}
    proof["snap_renderer"] = {"commit": SNAP_COMMIT, "start_line": node.lineno,
        "end_line": node.end_lineno, "source_segment_sha256": hashlib.sha256(ast.get_source_segment(snap, node).encode()).hexdigest(),
        "original_body_unchanged": True, "MAX_LENGTH_explicit_extension": {MODEL: 128000},
        "single_speech_hook_adaptation": "NaiveRAG only: each speech gets the original DATE/CONVERSATION/speaker/text/BLIP rendering; dia_id remains audit metadata.",
        "FullText_active_path": "Whole-conversation original renderer with reverse sessions and original within-session turns. Toolkit FullContext is audited for comparison but is not executed."}
    proof["tokenizer_definition"] = {"source_segment_sha256": hashlib.sha256(ast.get_source_segment(text,
        _node(text, "get_tokenizer_for_model")).encode()).hexdigest()}
    proof["engineering_adaptations"] = [
        "NaiveRAG uses original incremental core and public message_preprocessor hook with unchanged snap per-speech rendering; top60 explicitly overrides toolkit default10 to match completed LightMem LoCoMo retrieval count.",
        "FullText uses unchanged snap whole-conversation rendering and a pure JSON context packet; no toolkit FullContext construction, artificial sleep, embedding or learned generation is used locally.",
        "Both use the exact public toolkit flat LoCoMo QA preprocessing and exact experiment ACCURACY_PROMPT with strict CORRECT/WRONG JSON, on1540 nonadversarial QAs.",
        "Actual GPTmini128k is explicitly registered in the original renderer capacity dictionary without changing its function body; every chunk/context is proven untruncated.",
        "Direct metered transport has QA800/judge256 caps, retries0, timeout300 and preserves raw finish/usage; global QA pacing is5seconds NaiveRAG and10seconds FullText.",
        "The two new baselines share toolkit system+user flatQA; completed LightMem LoCoMo used native ANSWER_PROMPT organization, so these are disclosed public-code reruns, not a fully controlled three-way payload comparison."]
    return proof


def load_renderer(snap_root, encoding=None):
    """Pure original single-speech formatter; tokenizer only, never a model/API."""
    if encoding is None:
        import tiktoken
        with no_network():
            encoding = tiktoken.get_encoding("o200k_base")
    text = _snap_source(snap_root)
    tree = ast.parse(text)
    limits = dict(_literal_assignment(tree, "MAX_LENGTH"))
    limits[MODEL] = 128000  # Explicit configuration extension, not a body rewrite.
    ns = {"MAX_LENGTH": limits, "PER_QA_TOKEN_BUDGET": _literal_assignment(tree, "PER_QA_TOKEN_BUDGET")}
    _compile([_node(text, "get_input_context")], ns, "snap/task_eval/gpt_utils.py")
    def render(speech, raw_date):
        if not isinstance(speech.get("speaker"), str) or not isinstance(speech.get("text"), str):
            raise RuntimeError("Malformed LoCoMo speech")
        selected = {k: speech[k] for k in ("speaker", "text", "blip_caption") if k in speech}
        data = {"session_1": [selected], "session_1_date_time": raw_date}
        result = ns["get_input_context"](data, 0, encoding, SimpleNamespace(model=MODEL, batch_size=1))
        turn = speech["speaker"] + ' said, "' + speech["text"] + '"\n'
        if "blip_caption" in speech:
            turn += " and shared %s." % speech["blip_caption"]
        turn += "\n"
        expected = "DATE: " + raw_date + "\nCONVERSATION:\n" + turn + "\n\n"
        if result != expected:
            raise RuntimeError("Original renderer dropped/truncated a raw speech")
        return result
    return render


def render_full_context(item, snap_root, encoding=None):
    """Original snap whole-conversation context, proved equal to an unbounded run.

    Its original reverse-session and within-session original turn order are
    preserved. Only conversation is passed; no QA, observations or summaries.
    """
    if encoding is None:
        import tiktoken
        with no_network():
            encoding = tiktoken.get_encoding("o200k_base")
    text = _snap_source(snap_root)
    tree = ast.parse(text)
    limits = dict(_literal_assignment(tree, "MAX_LENGTH"))
    limits[MODEL] = 128000
    ns = {"MAX_LENGTH": limits, "PER_QA_TOKEN_BUDGET": _literal_assignment(tree, "PER_QA_TOKEN_BUDGET")}
    _compile([_node(text, "get_input_context")], ns, "snap/task_eval/gpt_utils.py")
    args = SimpleNamespace(model=MODEL, batch_size=1)
    conversation = item["conversation"]
    context = ns["get_input_context"](conversation, 0, encoding, args)
    limits[MODEL] = 10**12
    # The reference only proves complete original formatting. An enormous cap
    # and UTF8 byte lengths avoid repeating quadratic model-BPE tokenization;
    # actual128k admission above and every final QA use the real model BPE.
    byte_length_only = SimpleNamespace(encode=lambda text: text.encode("utf-8"))
    reference = ns["get_input_context"](conversation, 0, byte_length_only, args)
    if context != reference:
        raise RuntimeError("Original full-context formatter truncated the conversation")
    sessions = [k for k in conversation if __import__("re").fullmatch(r"session_\d+", k)]
    count = sum(len(conversation[k]) for k in sessions)
    return {"context": context, "context_sha256": canonical(context),
        "reference_unbounded_sha256": canonical(reference), "no_truncation": True,
        "raw_message_count": count, "stored_speech_count": count, "full_context_packets": 1,
        "sessions": len(sessions), "order": "reverse_sessions_original_turn_order_within_session",
        "BLIP_captions": sum(bool(s.get("blip_caption")) for k in sessions for s in conversation[k]),
        "original_formatter_model_registry_extension": {MODEL: 128000},
        "reference_proof_configuration": {"context_limit": 10**12,
            "encoding": "UTF8 byte length only; formatting-completeness reference, never actual model fit or token pricing"}}


def formatted_history(item, renderer):
    """Conversation-only boundary; no QA, evidence, observations or summaries."""
    conversation = item["conversation"]
    speakers = [conversation["speaker_a"], conversation["speaker_b"]]
    records = []
    for key in sorted((k for k in conversation if __import__("re").fullmatch(r"session_\d+", k)),
                      key=lambda k: int(k.split("_")[1])):
        raw_date = conversation[key + "_date_time"]
        for turn_index, speech in enumerate(conversation[key]):
            if speech["speaker"] not in speakers or not speech.get("dia_id"):
                raise RuntimeError("Unknown speaker or missing stable dialog identity")
            records.append({"dia_id": speech["dia_id"], "session_key": key,
                "turn_index": turn_index, "raw_date": raw_date, "speaker": speech["speaker"],
                "raw_text": speech["text"], "BLIP_present": "blip_caption" in speech,
                "blip_caption": speech.get("blip_caption"), "rendered_content": renderer(speech, raw_date)})
    if not records or len({r["dia_id"] for r in records}) != len(records):
        raise RuntimeError("Empty/duplicate LoCoMo dialog identities")
    return records


def preprocessor(records):
    by_id = {r["dia_id"]: r for r in records}
    seen = []
    def preprocess(message, session):
        row = by_id[message.metadata["dia_id"]]
        if message.content != row["raw_text"] or message.metadata["name"] != row["speaker"]:
            raise RuntimeError("Official dataset conversion changed the raw speech")
        if int(session.metadata["id"].split("_")[-1]) != int(row["session_key"].split("_")[-1]):
            raise RuntimeError("Session mapping changed in original dataset conversion")
        seen.append(row["dia_id"])
        return {"role": message.role, "content": row["rendered_content"], "name": row["speaker"]}
    preprocess.seen = seen
    return preprocess


def build_qa_messages(official_root, question, retrievals):
    texts = _read(official_root)
    ns = {k: v for k, v in vars(typing).items() if not k.startswith("__")}
    _compile([_node(texts["memory_evaluation.py"], "_build_context_text")], ns, "official/memory_evaluation.py")
    op = _node(texts["inference_utils/operators.py"], "QuestionAnsweringOperator")
    _compile([next(n for n in op.body if isinstance(n, ast.FunctionDef) and n.name == "_preprocess")], ns, "official/operators.py")
    prompts = _literal_assignment(ast.parse(texts["inference_utils/prompts.py"]), "_INCOMPLETE_PROMPT_COLLECTIONS")
    holder = SimpleNamespace(_prompt=string.Template(prompts["locomo-question-answering-flat-memory-system"]))
    return ns["_preprocess"](holder, [question], [ns["_build_context_text"](retrievals)])[0]


def judge_prompt(official_root, question, gold, generated):
    path = Path(official_root) / "experiments/locomo/llm_judge.py"
    if sha(path) != "753889df01f381980b1d96a4aab480b5ff8b0919e0e0ac7092bbf828bdfe1dc6":
        raise RuntimeError("Official judge source drift")
    prompt = _literal_assignment(ast.parse(path.read_text()), "ACCURACY_PROMPT")
    return prompt.format(question=question, gold_answer=gold, generated_answer=generated)


def parse_judge_label(text):
    import re
    stripped = text.strip()
    matched = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL)
    if matched:
        stripped = matched.group(1)
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise RuntimeError("Ambiguous duplicate JSON judge key")
            result[key] = value
        return result
    value = json.loads(stripped, object_pairs_hook=unique_keys)
    if not isinstance(value, dict) or value.get("label") not in ("CORRECT", "WRONG"):
        raise RuntimeError("Judge response must contain a valid exact CORRECT/WRONG label")
    return value["label"] == "CORRECT"


def config(method, embedding_model=None):
    if method == "NaiveRAG":
        return _base_config(embedding_model, "cuda")
    if method != "FullText":
        raise ValueError("Unknown method")
    return {"user_id": "injected_by_original_function", "llm_backend": "openai",
        "llm_model": MODEL, "context_window": 1000000}


def load_runtime(official_root, snap_root):
    runtime = _base_load_runtime(official_root)
    texts = _read(official_root)
    ns = runtime.namespace
    ns["CATEGORY_ID_TO_TYPE"] = _literal_assignment(ast.parse(texts["memories/datasets/locomo.py"]), "CATEGORY_ID_TO_TYPE")
    _compile([_node(texts["memories/datasets/locomo.py"], name) for name in ("_parse_session_datetime", "LoCoMo")], ns,
        "official/datasets/locomo.py")
    ns["CONFIG_MAPPING"] = {"NaiveRAG": runtime.Config}
    ns["MEMORY_LAYERS_MAPPING"] = {"NaiveRAG": runtime.Layer}
    runtime.Configs = {"NaiveRAG": runtime.Config}
    runtime.Layers = {"NaiveRAG": runtime.Layer}
    runtime.Dataset = ns["LoCoMo"]
    runtime.source_proof = source_proof(official_root, snap_root)
    return runtime


def close_layer(layer):
    if hasattr(layer, "memory_layer"):
        _base_close_layer(layer)


def validate_formatted_entries(entries, records):
    expected = Counter(r["rendered_content"] for r in records)
    actual = Counter(item.get("memory", item.get("content")) for item in entries)
    if actual != expected:
        raise RuntimeError("Raw formatted source speeches and actual stored entries differ")
    return {"raw_message_count": len(records), "stored_entry_count": len(entries),
        "rendered_content_multiset_sha256": canonical(sorted(expected.items())),
        "exact_rendered_content_match": True}
