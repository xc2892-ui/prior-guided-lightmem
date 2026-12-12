#!/usr/bin/env python3
"""Verify every vendored/frozen source byte, without network or model imports."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
def verify_manifest(name):
    manifest=json.loads((ROOT/'provenance'/name).read_text())
    for entry in manifest['files']:
        path=ROOT/entry['path']
        if path.is_symlink() or not path.is_file(): raise ValueError('Missing regular source: '+entry['path'])
        raw=path.read_bytes()
        if len(raw)!=entry['bytes'] or hashlib.sha256(raw).hexdigest()!=entry['sha256']:
            raise ValueError('Source changed: '+entry['path'])
    return len(manifest['files'])

def main():
    baseline_count=verify_manifest('copied-source-files.json')
    paired_count=verify_manifest('prior-guided-sources.json')
    sys.path.insert(0,str(ROOT/'reproduction'))
    import fulltext_official,naiverag_official,locomo_baselines_official
    fulltext_official.load_official()
    naiverag_official.source_proof(ROOT/'vendor/LightMem')
    locomo_baselines_official.source_proof(ROOT/'vendor/LightMem',ROOT/'vendor/locomo')
    print(json.dumps({'verified_source_files':baseline_count,
        'verified_prior_guided_files':paired_count,
        'official_source_and_AST_bindings':'passed','network_calls':0,'model_calls':0}))
    return 0
if __name__=='__main__': raise SystemExit(main())
