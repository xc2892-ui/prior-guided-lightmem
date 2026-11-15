"""Verified thin bindings to the pinned LightMem NaiveRAG baseline.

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
DATA_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
SETTINGS = {
    "model": MODEL, "embedding_model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "embedding_dims": 384, "device": "cuda", "top_k": 10,
    "embedder_provider": "huggingface", "vector_store_provider": "qdrant",
    "qdrant_on_disk": True, "construction_infer": False,
    "raw_roles": "user_and_assistant", "stored_role": "user_with_original_role_metadata",
    "message_granularity": "one_raw_message", "sleep_seconds_per_message": 0.2,
    "qa_output_cap": 800, "judge_output_cap": 10, "temperature": 0, "n": 1,
    "stream": False, "SDK_retries": 0, "timeout_seconds": 300,
    "question_timestamp_in_QA": False, "judge": "original_LongMemEval_yes_substring",
    "paper_exclusions": [],
}
LOCKED_FILES = {
    "memories/layers/naive_rag.py": "517515bc28e3faee04ebe343ca7ccaa76c6e997d95f3317845cb7e3e2579d3ff",
    "memories/layers/base.py": "3fb2efe7b8cda306013efb0da81ed0da19672d8c07b0f6a332d3ba45ead72b49",
    "memories/datasets/base.py": "12cf8c345d371f46e393456f832ea05915cf6aa420dc5c611e7008c395d97105",
    "memories/datasets/longmemeval.py": "da60e12e0ffecac357bb527768f1b8758646e8b7809eedec2e12437489bc345e",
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
    "memories/datasets/longmemeval.py": ["LongMemEval"],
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


def source_proof(official_root):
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
        "engineering_adaptations": [
            "Direct metered OpenAI transport replaces the toolkit backend; original QA prompt/preprocess is preserved",
            "Explicit QA800/judge10 output caps, timeout300 and SDK retries0; real length finishes are retained and scored",
            "Runtime network is forbidden during construction/retrieval; all MiniLM weights are local",
            "Original incremental memory_construction and sleep0.2 are preserved; total_add_time excludes sleep/model initialization",
            "Original benchmark judge replaces toolkit incorrect-substring bug and incomplete question-type mapping",
            "Closed-store snapshots and raw content/role/timestamp/vector fidelity checks are additional audit work",
        ]}


def _compile(nodes, ns, filename):
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), filename, "exec"), ns)


def build_qa_messages(official_root, question, retrievals):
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


def dependency_proof():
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


def load_runtime(official_root):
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
    _compile([_node(texts["memories/datasets/longmemeval.py"], "LongMemEval")], ns, "official/datasets/longmemeval.py")
    ns["CONFIG_MAPPING"] = {"NaiveRAG": ns["NaiveRAGConfig"]}
    ns["MEMORY_LAYERS_MAPPING"] = {"NaiveRAG": ns["NaiveRAGLayer"]}
    _compile([_node(texts["memory_construction.py"], "memory_construction")], ns, "official/memory_construction.py")
    _compile([_node(texts["memory_evaluation.py"], name)
        for name in ("_build_context_text", "answer_questions")], ns, "official/memory_evaluation.py")
    # Only the original preprocessing method is needed; its inherited network
    # backend is intentionally absent. The function body is unchanged.
    operator = _node(texts["inference_utils/operators.py"], "QuestionAnsweringOperator")
    preprocess = next(n for n in operator.body if isinstance(n, ast.FunctionDef) and n.name == "_preprocess")
    _compile([preprocess], ns, "official/inference_utils/operators.py")
    prompt_dict = next(n.value for n in ast.parse(texts["inference_utils/prompts.py"]).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_INCOMPLETE_PROMPT_COLLECTIONS" for t in n.targets))
    template = string.Template(ast.literal_eval(prompt_dict)["question-answering"])
    def qa_messages(question, retrievals):
        holder = SimpleNamespace(_prompt=template)
        return ns["_preprocess"](holder, [question], [ns["_build_context_text"](retrievals)])[0]
    dependency = dependency_proof()
    memory_file = Path(inspect.getfile(Memory)).resolve()
    if (str(memory_file) != dependency["memory_class_source_path"]
            or sha(memory_file) != dependency["memory_class_source_sha256"]):
        raise RuntimeError("Imported Memory class is not the locked external mem0 distribution")
    return SimpleNamespace(Config=ns["NaiveRAGConfig"], Layer=ns["NaiveRAGLayer"],
        Dataset=ns["LongMemEval"], construct=ns["memory_construction"], namespace=ns,
        qa_messages=qa_messages, source_proof=source_proof(official_root), dependency=dependency)


def config(embedding_model, device="cuda"):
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


def close_layer(layer):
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
