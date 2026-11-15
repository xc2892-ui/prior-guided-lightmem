"""Download the frozen official LoCoMo release without model/API inference."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import urllib.request

from run_locomo import DATASET_BLOB, DATASET_COMMIT, DATASET_URL, CATEGORY_COUNTS, load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/hw3-lightmem"))
    args = parser.parse_args()
    target = args.root / "data/locomo10.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raw = target.read_bytes()
    else:
        with urllib.request.urlopen(DATASET_URL, timeout=120) as response:
            raw = response.read()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != DATASET_BLOB:
        raise ValueError("LoCoMo Git blob differs from the frozen official source")
    if not target.exists():
        temporary = target.with_suffix(".json.tmp")
        temporary.write_bytes(raw)
        temporary.replace(target)
    data = load_dataset(target)
    counts = Counter(qa["category"] for item in data for qa in item["qa"])
    if len(data) != 10 or dict(counts) != CATEGORY_COUNTS:
        raise ValueError("Frozen LoCoMo coverage differs")
    report = {"status": "verified_public_dataset_not_experiment", "source_url": DATASET_URL,
              "source_commit": DATASET_COMMIT, "git_blob_sha1": blob,
              "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
              "local_path": str(target.resolve()), "histories": len(data),
              "sample_ids": [item["sample_id"] for item in data],
              "qa_by_category": dict(counts), "non_adversarial_qa": sum(counts[k] for k in (1, 2, 3, 4))}
    (target.parent / "locomo.verified.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_ids"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
