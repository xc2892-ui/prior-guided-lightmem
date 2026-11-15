#!/usr/bin/env python3
"""Portable entry to the unchanged LightMem runners and final compatibility shim.

Default is inspect-only. The public entry's serial orchestration is new; archived
results were produced by the disclosed historical parallel/recovery controllers.
"""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys
from public_assets import validate_model

REPO=Path(__file__).resolve().parents[1]

def command(a):
    if not (0<a.r<=1 and a.th>0 and a.limit>0): raise ValueError('Invalid configuration or selection')
    data=a.data
    embedder=Path(a.embedder).expanduser().resolve() if a.embedder else None
    compressor=Path(a.compressor).expanduser().resolve() if a.compressor else None
    prepared=REPO/'data/prepared.json'
    if prepared.exists():
        assets=json.loads(prepared.read_text())
        data=data or Path(assets.get('datasets',{}).get(a.benchmark,{}).get('path',''))
        embedder=embedder or assets.get('models',{}).get('embedder',{}).get('path')
        compressor=compressor or assets.get('models',{}).get('compressor',{}).get('path')
    if not data or not data.is_file(): raise ValueError('Prepare benchmark data or pass --data')
    if not embedder or not compressor: raise ValueError('Prepare both models or pass --embedder and --compressor')
    embedder=Path(validate_model(embedder,'embedder')['path'])
    compressor=Path(validate_model(compressor,'compressor')['path'])
    if a.output.exists() or a.output.is_symlink(): raise ValueError('Use a fresh --output; review incomplete mutating runs manually')
    args=[sys.executable,str(REPO/'reproduction/run_official_compatible_adapter.py'),
          '--adapter',a.benchmark,'--data',str(data.resolve()),'--vendor',str(REPO/'vendor/LightMem'),
          '--llmlingua-model',str(compressor),
          '--embedding-model',str(embedder),'--r',str(a.r),'--th',str(a.th),
          '--output',str(a.output.resolve()),'--limit',str(a.limit),'--timeout','300',
          '--update-workers','5','--stage','all' if a.execute else 'inspect']
    if a.execute:
        cap=Decimal(a.max_usd or '0')
        if not cap.is_finite() or cap<=0: raise ValueError('Execution requires --max-usd > 0')
        if not a.deadline_utc: raise ValueError('Execution requires --deadline-utc')
        deadline=datetime.fromisoformat(a.deadline_utc.replace('Z','+00:00'))
        if deadline.tzinfo is None or (deadline-datetime.now(timezone.utc)).total_seconds()<=330:
            raise ValueError('Future timezone-aware deadline with at least 330 seconds required')
        if not os.environ.get('OPENAI_API_KEY'): raise ValueError('Set OPENAI_API_KEY in environment')
        if any(os.environ.get(k) for k in ('OPENAI_BASE_URL','OPENAI_API_BASE','OPENROUTER_API_KEY')):
            raise ValueError('Clear provider routing overrides for direct OpenAI')
        args+=['--execute','--budget-usd',str(cap)]
    return args

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',choices=['lme','locomo'],required=True)
    p.add_argument('--data',type=Path);p.add_argument('--embedder');p.add_argument('--compressor')
    p.add_argument('--r',type=float,required=True);p.add_argument('--th',type=int,required=True)
    p.add_argument('--limit',type=int,default=1,help='Histories: 500 LME or 10 LoCoMo for full coverage')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true');p.add_argument('--max-usd');p.add_argument('--deadline-utc')
    a=p.parse_args(argv)
    args=command(a)
    timeout=None
    if a.execute:
        deadline=datetime.fromisoformat(a.deadline_utc.replace('Z','+00:00'))
        # The legacy serial runner lacks an admission-deadline callback. Its
        # separate process is stopped 330 seconds early; interrupted requests
        # remain uncertain. This is an explicit public-entry abort policy.
        timeout=max(0,(deadline-datetime.now(timezone.utc)).total_seconds()-330)
    try:
        env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
             'USE_GPT4O_CAPTION':'0','HW3_GLOBAL_API_LEDGER':str(a.output.absolute()/'global_api_budget.sqlite')}
        # Never inherit a different campaign's meter gate. Inspect mode does
        # not instantiate a meter; execution uses only this fresh ledger.
        if a.execute: env['HW3_GLOBAL_API_CAP_USD']=str(a.max_usd)
        else: env.pop('HW3_GLOBAL_API_CAP_USD',None)
        return subprocess.run(args,cwd=REPO,timeout=timeout,env=env).returncode
    except subprocess.TimeoutExpired:
        # Preserve all evidence. This new entry kills its serial subprocess at
        # the user deadline; it does not claim in-flight billing is settled.
        print('Deadline reached; evidence retained. Treat any unfinished request as uncertain; do not replay.',file=sys.stderr)
        return 2

if __name__=='__main__':
    try: raise SystemExit(main())
    except (ValueError,KeyError) as e: print(str(e),file=sys.stderr);raise SystemExit(2)
