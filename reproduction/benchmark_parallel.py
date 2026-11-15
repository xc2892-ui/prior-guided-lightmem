"""Bounded four-history throughput pilot; secret enters only on SSH stdin."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    root = Path("/workspace/hw3-lightmem")
    key = sys.stdin.readline().strip()
    if not key.startswith("sk-") or len(key) < 20:
        raise RuntimeError("Missing project API key on protected stdin")
    assets = json.loads((root / "data/assets.verified.json").read_text())
    data = json.loads(Path(assets["dataset"]["local_path"]).read_text())
    selected = [item["question_id"] for item in data[1:5]]
    out = root / "artifacts/parallel-pilot"
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "status.json"
    if marker.exists():
        raise RuntimeError("Parallel pilot already has a checkpoint; no automatic replay")
    environment = dict(os.environ, OPENAI_API_KEY=key, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                       OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY"):
        environment.pop(name, None)
    # Four independent $0.24 caps plus the first $0.011 pilot fit under $1.
    processes, logs = [], []
    started, peak = time.monotonic(), 0
    state = {"status": "running", "selection_rule": "frozen dataset indices1..4; full histories",
             "ids": selected, "workers": 4, "maximum_combined_api_usd": 0.96,
             "wall_timeout_seconds": 900, "gpu_peak_used_mib": 0}

    def save():
        temporary = marker.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(marker)

    def terminate():
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

    save()
    try:
        for index, qid in enumerate(selected):
            folder = out / f"worker{index}"
            folder.mkdir(exist_ok=True)
            log = (out / f"worker{index}.log").open("w")
            logs.append(log)
            command = [str(root / ".venv/bin/python"), "-u", str(root / "reproduction/run_longmemeval.py"),
                       "--data", assets["dataset"]["local_path"], "--ids", qid, "--r", "0.7", "--th", "512",
                       "--llmlingua-model", assets["models"]["compressor"]["local_path"],
                       "--embedding-model", assets["models"]["embedder"]["local_path"],
                       "--vendor", str(root / "vendor/LightMem"), "--output", str(folder),
                       "--stage", "all", "--execute", "--budget-usd", "0.24"]
            processes.append(subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                              stdin=subprocess.DEVNULL, start_new_session=True))
        while any(process.poll() is None for process in processes):
            codes = [process.poll() for process in processes]
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError("A parallel pilot worker failed")
            if time.monotonic() - started > 900:
                raise TimeoutError("Parallel pilot time cap reached")
            reading = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10, check=True)
            peak = max(peak, int(reading.stdout.strip().splitlines()[0]))
            state.update(gpu_peak_used_mib=peak, elapsed_seconds=time.monotonic() - started,
                         worker_return_codes=codes)
            save()
            time.sleep(2)
        state.update(status="complete", worker_return_codes=[p.returncode for p in processes])
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError("A parallel pilot worker failed")
    except BaseException as error:
        state.update(status="infra_failure", error_type=type(error).__name__)
        raise
    finally:
        terminate()
        state["elapsed_seconds"] = time.monotonic() - started
        save()
        for log in logs:
            log.close()
    print(json.dumps(state, sort_keys=True))


if __name__ == "__main__":
    main()
