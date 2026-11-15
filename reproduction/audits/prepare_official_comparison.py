#!/usr/bin/env python3
"""Prepare auditable minimal copies of the pinned official LME scripts.

This preparation command performs no model inference and imports neither
LightMem nor the external execution hooks.  Run generated copies only through
the reviewed harness with HW3_COMPARISON_CONFIG set to the reviewed JSON.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path


UPSTREAM_COMMIT = "09b57f75d82cc90148b8c14ab258f2a49a3fae21"
SOURCE_HASHES = {
    "run_lightmem_gpt.py": "7c279c7d8cae0a49ae86bb2af439402eb99585490a43c4001a9702b4f86e1f31",
    "offline_update.py": "6ca36b7be3c85082e52224f8f0fedbd265c961983aabdb8ed5dd7580bbb76d24",
}
REQUIRED_CONFIG = ("model", "compressor_path", "embedder_path", "r", "th",
                   "data_path", "results_dir", "stores_dir")
HOOK_INTERFACES = {
    "after_load": "after_load(memory, collection_name, mode); mode is construct or offline",
    "after_construct": "after_construct(memory, question_id, construction_time)",
    "after_online": "after_online(memory, question_id, save_data)",
    "before_offline": "before_offline(memory, collection_name)",
    "after_offline": "after_offline(memory, collection_name)",
}


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def validate_config(config):
    if not isinstance(config, dict) or any(key not in config for key in REQUIRED_CONFIG):
        raise ValueError("Comparison config is missing required fields")
    forbidden = {"api_key", "openai_api_key", "runpod_api_key", "authorization",
                 "password", "secret", "private_key"}
    def check(node):
        if isinstance(node, dict):
            if any(str(key).lower() in forbidden for key in node):
                raise ValueError("Credentials must be environment-only, not in comparison config")
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)
    check(config)
    if config["model"] != "gpt-4o-mini-2024-07-18":
        raise ValueError("Comparison requires the authorized fixed model snapshot")
    if (not isinstance(config["r"], (int, float)) or isinstance(config["r"], bool)
            or not 0 < config["r"] <= 1):
        raise ValueError("Invalid compression rate")
    if type(config["th"]) is not int or config["th"] <= 0:
        raise ValueError("Invalid STM threshold")
    for key in ("compressor_path", "embedder_path", "data_path", "results_dir", "stores_dir"):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError("Comparison paths must be nonempty strings")


def patch_script(name, original):
    """Only exact, uniquely anchored text substitutions; never AST-unparse code."""
    source, changes = original, []
    def replace(label, old, new, category):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Patch anchor is not unique: {name}/{label}")
        source = source.replace(old, new, 1)
        changes.append({"id": label, "category": category,
                        "old": old, "new": new})

    online = name == "run_lightmem_gpt.py"
    replace("external_hooks_import", "from lightmem.memory.lightmem import LightMemory\n",
            "from lightmem.memory.lightmem import LightMemory\n"
            + ("import os\n" if online else "")
            + "import official_comparison_hooks as _audit\n", "instrumentation")
    replace("snapshot_model", '"model": "gpt-4o-mini",',
            '"model": _audit.CONFIG["model"],', "configuration")
    replace("official_OpenAI_endpoint", '"openai_base_url": ""',
            '"openai_base_url": "https://api.openai.com/v1"', "configuration")
    old_path = '"path": f\'/{collection_name}\',' if online else '"path": f"/{collection_name}",'
    replace("isolated_persistent_store", old_path,
            '"path": os.path.join(_audit.CONFIG["stores_dir"], collection_name),\n'
            '                "on_disk": True,', "storage")
    replace("isolated_auxiliary_paths", '        "update": "offline",\n',
            '        "update": "offline",\n'
            '        "history_db_path": os.path.join(_audit.CONFIG["results_dir"], f"history_{collection_name}.db"),\n'
            '        "kv_cache_path": os.path.join(_audit.CONFIG["results_dir"], f"kv_cache_{collection_name}.db"),\n',
            "storage")
    mode = "construct" if online else "offline"
    replace("load_threshold_and_hook",
            "    lightmem = LightMemory.from_config(config)\n    return lightmem",
            "    lightmem = LightMemory.from_config(config)\n"
            '    lightmem.shortmem_buffer_manager.max_tokens = _audit.CONFIG["th"]\n'
            f'    _audit.after_load(lightmem, collection_name, "{mode}")\n'
            "    return lightmem", "configuration_and_instrumentation")

    if online:
        replace("local_compressor_path", '"model_name": "/models/llmlingua-2-bert-base-multilingual-cased-meetingbank",',
                '"model_name": _audit.CONFIG["compressor_path"],', "configuration")
        replace("explicit_compression_rate", '                    "use_llmlingua2": True,\n                },',
                '                    "use_llmlingua2": True,\n                },\n'
                '                "compress_config": {"instruction": "", "rate": _audit.CONFIG["r"], "target_token": -1},',
                "configuration")
        replace("local_embedder_path", '"model": "all-MiniLM-L6-v2",',
                '"model": _audit.CONFIG["embedder_path"],', "configuration")
        replace("no_hidden_QA_SDK_retry", "self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)",
                "self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, max_retries=0)", "budget_safety")
        replace("no_manual_QA_replay", 'max_retries = kwargs.get("max_retries", 3)',
                'max_retries = kwargs.get("max_retries", 1)', "budget_safety")
        replace("judge_environment_config", 'llm_judge = LLMModel("gpt-4o-mini", "", "")',
                'llm_judge = LLMModel(_audit.CONFIG["model"], os.environ["OPENAI_API_KEY"], "https://api.openai.com/v1")',
                "configuration")
        replace("QA_environment_config", 'llm = LLMModel("gpt-4o-mini", "", "")',
                'llm = LLMModel(_audit.CONFIG["model"], os.environ["OPENAI_API_KEY"], "https://api.openai.com/v1")',
                "configuration")
        replace("frozen_subset_input", 'data = json.load(open("longmemeval/longmemeval_s.json", "r"))',
                'data = json.load(open(_audit.CONFIG["data_path"], "r"))', "configuration")
        replace("construction_snapshot_hook", "    construction_time = time_end - time_start\n",
                "    construction_time = time_end - time_start\n"
                '    _audit.after_construct(lightmem, item["question_id"], construction_time)\n', "instrumentation")
        replace("python311_equivalent_fstring", "{'\\n'.join(related_memories)}",
                "{chr(10).join(related_memories)}", "syntax_compatibility")
        replace("isolated_result_path", 'filename = f"lightmem/results/result_{item[\'question_id\']}.json"',
                'filename = os.path.join(_audit.CONFIG["results_dir"], f"result_{item[\'question_id\']}.json")', "storage")
        replace("online_completion_and_close_hook", "        json.dump(save_data, f, ensure_ascii=False, indent=4)",
                "        json.dump(save_data, f, ensure_ascii=False, indent=4)\n"
                '    _audit.after_online(lightmem, item["question_id"], save_data)', "instrumentation")
    else:
        replace("isolated_store_scan_root", 'base_dir = ""',
                'base_dir = _audit.CONFIG["stores_dir"]', "storage")
        replace("offline_timing_snapshot_close_hooks",
                "        lightmem.construct_update_queue_all_entries()\n"
                "        lightmem.offline_update_all_entries(score_threshold=0.8)\n",
                "        _audit.before_offline(lightmem, collection_name)\n"
                "        lightmem.construct_update_queue_all_entries()\n"
                "        lightmem.offline_update_all_entries(score_threshold=0.8)\n"
                "        _audit.after_offline(lightmem, collection_name)\n", "instrumentation")
    # Compile only: generated imports/hooks are not evaluated.
    compile(source, name, "exec")
    return source, changes


def build_artifacts(vendor, config_json, output):
    vendor, config_json, output = Path(vendor).resolve(), Path(config_json).resolve(), Path(output).resolve()
    raw_config = config_json.read_bytes()
    validate_config(json.loads(raw_config))
    files, scripts = {}, {}
    for name, expected_sha in SOURCE_HASHES.items():
        path = vendor / "experiments" / "longmemeval" / name
        raw = path.read_bytes()
        if sha256(raw) != expected_sha:
            raise ValueError(f"Pinned official source checksum mismatch: {name}")
        original = raw.decode("utf-8")
        modified, patches = patch_script(name, original)
        diff_lines = difflib.unified_diff(original.splitlines(keepends=True), modified.splitlines(keepends=True),
                                         fromfile=f"vendor/experiments/longmemeval/{name}",
                                         tofile=f"generated/{name}")
        # The pinned online script has no final newline.  Preserve exact source
        # bytes and emit proper unified-diff EOF markers instead of joining two
        # unterminated diff body lines together.
        delta = "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                        for line in diff_lines)
        files[name], files[name + ".diff"] = modified, delta
        scripts[name] = {"source_path": str(path), "source_sha256": expected_sha,
                         "generated_sha256": sha256(modified.encode()),
                         "diff_sha256": sha256(delta.encode()), "patches": patches}
    manifest = {
        "version": 1, "purpose": "small_fresh_official_script_comparison_not_main_results",
        "upstream_commit": UPSTREAM_COMMIT, "API_requests_during_preparation": 0,
        "config_json": str(config_json), "config_sha256": sha256(raw_config),
        "output_directory": str(output), "scripts": scripts,
        "runtime_configuration": "official_comparison_hooks.CONFIG loaded from HW3_COMPARISON_CONFIG; harness must verify config hash before execution",
        "required_environment": ["HW3_COMPARISON_CONFIG", "OPENAI_API_KEY"],
        "external_hook_module": "official_comparison_hooks", "hook_interfaces": HOOK_INTERFACES,
        "comparison_API_cap_USD": 0.50, "cap_enforcement": "External reviewed harness/meter; preparation alone does not authorize execution",
        "preserved": ["Original per-history loop and preprocessing", "Original add_memory calls and force flags",
                      "Original QA/judge prompts and successful request parameters",
                      "Offline queue call with no overrides: top20/keep10/workers8 defaults",
                      "Offline update score_threshold0.8 with workers5 default"],
        "caveats": ["Offline official except catches errors; harness must require hook completion and healthy ledger, not just process exit0.",
                    "Original global topic behavior is preserved; harness must record that each fresh process receives one history.",
                    "No original-data filtering is implemented here; the harness must mechanically prepare and verify the authorized subset.",
                    "SDK/manual retries are disabled for fee safety; no successful QA request parameter was changed.",
                    "Model manager TLS/SDK retry, logging, snapshots, closure and budget enforcement belong to the external after_load/hooks.",
                    "No embedder or index_strategy is added to the original offline loader."],
    }
    files["patch_manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return files, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Validate/compile and emit manifest only; write nothing")
    args = parser.parse_args(argv)
    files, manifest = build_artifacts(args.vendor, args.config_json, args.output)
    if not args.check:
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.iterdir()):
            raise ValueError("Generated output directory must be empty; refusing overwrite")
        for name, content in files.items():
            with (args.output / name).open("x", encoding="utf-8", newline="") as stream:
                stream.write(content)
    print(json.dumps({"status": "checked_no_files_written" if args.check else "prepared_not_executed",
                      "manifest": manifest}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
