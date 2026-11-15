#!/usr/bin/env python3
"""Fetch checksum-pinned public benchmarks and, optionally, local model weights.

No OpenAI request is made. Model downloads require --models explicitly.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request
from public_assets import validate_model

REPO = Path(__file__).resolve().parents[1]
LOCK = REPO / 'reproduction/assets.lock.json'
LOCOMO_COMMIT = '3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376'
LOCOMO_SHA = '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()

def fetch(url, target, expected):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha(target)!=expected: raise ValueError('Existing dataset checksum mismatch: '+target.name)
        return target
    part=target.with_suffix(target.suffix+'.part')
    if part.exists(): raise ValueError('Partial download exists; inspect it before retrying: '+str(part))
    with urllib.request.urlopen(url,timeout=120) as response, part.open('xb') as f:
        while block:=response.read(2**20): f.write(block)
    if sha(part)!=expected: raise ValueError('Downloaded checksum mismatch; partial file retained')
    part.rename(target)
    return target

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=REPO)
    p.add_argument('--benchmark',choices=['lme','locomo','all'],default='all')
    p.add_argument('--models',choices=['none','embedder','all'],default='none')
    a=p.parse_args(argv); root=a.root.resolve(); lock=json.loads(LOCK.read_text())
    report={'datasets':{},'models':{},'model_api_requests':0}
    if a.benchmark in ('lme','all'):
        d=lock['dataset']; url=f"https://huggingface.co/datasets/{d['repo_id']}/resolve/{d['revision']}/{d['filename']}"
        path=fetch(url,root/'data'/d['filename'],d['sha256'])
        rows=json.loads(path.read_text())
        if len(rows)!=500 or len({x['question_id'] for x in rows})!=500: raise ValueError('LME coverage mismatch')
        report['datasets']['lme']={'path':str(path),'sha256':sha(path),'instances':500,'url':url}
    if a.benchmark in ('locomo','all'):
        url=f'https://raw.githubusercontent.com/snap-research/locomo/{LOCOMO_COMMIT}/data/locomo10.json'
        path=fetch(url,root/'data/locomo10.json',LOCOMO_SHA)
        rows=json.loads(path.read_text())
        eligible=sum(q['category'] in (1,2,3,4) for h in rows for q in h['qa'])
        if len(rows)!=10 or eligible!=1540: raise ValueError('LoCoMo coverage mismatch')
        report['datasets']['locomo']={'path':str(path),'sha256':sha(path),'histories':10,'eligible_QA':1540,'url':url}
    if a.models!='none':
        os.environ['HF_HOME']=str(root/'cache/huggingface')
        os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
        from huggingface_hub import snapshot_download
        roles=['embedder'] if a.models=='embedder' else ['embedder','compressor']
        for role in roles:
            m=lock['models'][role]
            path=Path(snapshot_download(repo_id=m['repo_id'],revision=m['revision'],token=False,
                allow_patterns=['*.json','*.txt','*.model','model.safetensors']))
            report['models'][role]=validate_model(path,role)
    target=root/'data/prepared.json';target.parent.mkdir(parents=True,exist_ok=True)
    # Merge dataset-only and optional model-only invocations.
    if target.exists():
        previous=json.loads(target.read_text())
        for key in ('datasets','models'): report[key]={**previous.get(key,{}),**report[key]}
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':'public_assets_prepared_no_model_API_calls','manifest':str(target)},indent=2))
    return 0

if __name__=='__main__': raise SystemExit(main())
