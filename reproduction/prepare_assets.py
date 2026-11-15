"""Download the locked public LME dataset and two local pretrained models."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/hw3-lightmem"))
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("assets.lock.json"))
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    args.root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(args.root / "cache/huggingface")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi(token=False)
    data = lock["dataset"]
    dataset_path = Path(hf_hub_download(
        repo_id=data["repo_id"], repo_type="dataset", revision=data["revision"],
        filename=data["filename"], token=False,
    ))
    actual = sha256(dataset_path)
    if actual != data["sha256"]:
        raise ValueError("Dataset checksum differs from the frozen source.")
    samples = json.loads(dataset_path.read_text())
    if len(samples) != data["expected_instances"]:
        raise ValueError("Unexpected dataset coverage.")
    ids = [str(row["question_id"]) for row in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("Dataset question IDs are not unique.")
    report = {
        "dataset": {**data, "local_path": str(dataset_path), "verified_sha256": actual,
                    "instance_count": len(samples), "question_ids": ids,
                    "pilot_id": ids[lock["pilot_selection"]["index"]]},
        "models": {},
        "scope": lock["scope"],
    }
    for role, model in lock["models"].items():
        files = api.list_repo_files(model["repo_id"], revision=model["revision"])
        if "model.safetensors" not in files:
            raise ValueError(f"Frozen {role} repository lacks the expected safetensors weights.")
        model_path = Path(snapshot_download(
            repo_id=model["repo_id"], revision=model["revision"], token=False,
            allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors"],
        ))
        hashes = {str(p.relative_to(model_path)): sha256(p) for p in sorted(model_path.rglob("*")) if p.is_file()}
        report["models"][role] = {**model, "local_path": str(model_path), "file_sha256": hashes}
    target = args.root / "data/assets.verified.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(target)
    # Do not print dataset questions/gold answers or any environment credentials.
    print(json.dumps({"status": "assets_verified", "report": str(target),
                      "instances": len(samples), "pilot_id": report["dataset"]["pilot_id"],
                      "model_paths": {k: v["local_path"] for k, v in report["models"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
