"""Exercise the real CUDA compressor/segmenter/embedder with API calls forbidden."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/hw3-lightmem"))
    args = parser.parse_args()
    os.environ["OPENAI_API_KEY"] = "local-smoke-placeholder-not-a-real-key"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    assets = json.loads((args.root / "data/assets.verified.json").read_text())
    from openai.resources.chat.completions import Completions, AsyncCompletions
    import torch
    from run_longmemeval import opened_memory, ensure_clean, write_json

    config = SimpleNamespace(
        llmlingua_model=assets["models"]["compressor"]["local_path"],
        embedding_model=assets["models"]["embedder"]["local_path"],
        r=0.7, th=512, model="gpt-4o-mini-2024-07-18", device="cuda", timeout=120,
    )
    output = args.root / "artifacts/local-smoke"
    output.mkdir(parents=True, exist_ok=True)
    with patch.object(Completions, "create", side_effect=AssertionError("API forbidden in local smoke")), \
         patch.object(AsyncCompletions, "create", side_effect=AssertionError("API forbidden in local smoke")):
        with opened_memory(config, output / "store", "local_smoke", construction=True) as (memory, failures):
            messages = [{"role": "user", "content": "I moved to New York in May. I enjoy reading books and hiking with friends."}]
            compressed = memory.compressor.compress(messages, memory.segmenter.tokenizer)
            ensure_clean(failures)
            matrix = memory.segmenter.sentence_level_attention([
                "I moved to New York in May.", "I enjoy hiking with friends."])
            embedding = memory.text_embedder.embed("A short local model readiness check.")
            if not compressed[0]["content"] or tuple(matrix.shape) != (2, 2) or len(embedding) != 384:
                raise RuntimeError("Local model smoke returned an unexpected shape")
            report = {
                "status": "local_models_ready_not_a_benchmark",
                "api_requests": 0, "device": torch.cuda.get_device_name(0),
                "effective_r": memory.compressor.config.compress_config["rate"],
                "effective_th": memory.shortmem_buffer_manager.max_tokens,
                "attention_matrix_shape": list(matrix.shape), "embedding_dimensions": len(embedding),
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
    write_json(output / "report.json", report)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
