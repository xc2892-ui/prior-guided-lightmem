#!/usr/bin/env python3
"""Detach a reviewed NaiveRAG recovery once; key only through protected stdin."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('/workspace/hw3-naiverag-lme-v2'))
    cli.add_argument('--phase-root',type=Path,default=Path('/workspace/hw3-naiverag-lme-v2/artifacts/naiverag-gpt-lme-v2'))
    cli.add_argument('--reviewed-plan-sha256',required=True);cli.add_argument('--execute',action='store_true')
    args=cli.parse_args(argv);root=args.root.resolve();phase=args.phase_root.resolve()
    if any(root.is_relative_to(old_root) for old_root in (Path('/workspace/hw3-lightmem'),Path('/workspace/hw3-naiverag-lme'),Path('/workspace/hw3-locomo-baselines'))) or phase==root/'artifacts' or not phase.is_relative_to(root/'artifacts'):raise RuntimeError('Fresh_recovery_root_required')
    path=phase/'plan.json'
    if sha(path)!=args.reviewed_plan_sha256:raise RuntimeError('Reviewed_plan_file_changed')
    plan=read(path);p=plan['protocol']
    if (plan['schema_version']!=2 or canonical(p)!=plan['config_hash'] or canonical({k:v for k,v in plan.items() if k!='plan_hash'})!=plan['plan_hash']
        or p['paths']['root']!=str(root) or p['paths']['phase_root']!=str(phase)):raise RuntimeError('Recovery_plan_identity_changed')
    if p['budget']['cap_usd']!=4.9525568 or p['budget']['prior_actual_nusd']!=47443200 or p['budget']['original_cap_nusd']!=5000000000 or len(plan['jobs'])!=386:raise RuntimeError('Reviewed_carry_budget_changed')
    for name,digest in {**p['base_source_sha256'],**p['source_sha256']}.items():
        if sha(root/'reproduction'/name)!=digest or sha(phase/'implementation'/name)!=digest:raise RuntimeError('Frozen_source_changed')
    if sha(p['paths']['inventory_file'])!=p['inventory_sha256'] or sha(p['paths']['adoption_file'])!=p['adoption_sha256']:raise RuntimeError('Frozen_recovery_inventory_changed')
    if not args.execute:
        print(json.dumps({'status':'inspection_only','config_hash':plan['config_hash'],'remaining_API_cap_USD':4.9525568,'prior_actual_USD':.0474432,'API_calls':0}));return 0
    if sys.stdin.isatty():raise RuntimeError('Protected_key_stdin_required')
    key=sys.stdin.readline().strip()
    if not key.startswith('sk-') or len(key)<20 or any(c.isspace() for c in key):raise RuntimeError('Invalid_project_key')
    receipt=phase/'launcher.json'
    with (phase/'launcher.lock').open('a+') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists() or any((phase/name).exists() for name in ('status.json','jobs','global_api_budget.sqlite')):raise RuntimeError('Existing_recovery_execution_no_replay')
        paths=p['paths']
        command=[paths['python'],'-u',str(root/'reproduction/run_naiverag_recovery.py'),'--root',str(root),'--phase-root',str(phase),
           '--old-phase-root',paths['old_phase_root'],'--data',p['dataset']['path'],'--official-root',paths['official_root'],
           '--benchmark-root',paths['benchmark_root'],'--embedding-model',paths['embedding_model'],'--python',paths['python'],
           '--dependency-proof',paths['dependency_provenance_file'],'--deadline-utc',p['deadline_utc'],'--mode','run','--execute','--key-stdin']
        env=dict(os.environ)
        for name in ('OPENAI_API_KEY','OPENAI_BASE_URL','OPENAI_API_BASE','OPENROUTER_API_KEY','OPENAI_LOG','HW3_GLOBAL_API_LEDGER','HW3_GLOBAL_API_CAP_USD'):env.pop(name,None)
        env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TIKTOKEN_CACHE_DIR=str(root/'cache/tiktoken'))
        log=phase/'controller.log';previous=signal.getsignal(signal.SIGHUP);signal.signal(signal.SIGHUP,signal.SIG_IGN)
        try:
            with log.open('xb',buffering=0) as output:
                process=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.PIPE,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
                try:process.stdin.write((key+'\n').encode());process.stdin.close()
                except BaseException:
                    try:os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    raise
        finally:signal.signal(signal.SIGHUP,previous)
        record={'schema_version':2,'controller_pid':process.pid,'config_hash':plan['config_hash'],
           'reviewed_plan_sha256':args.reviewed_plan_sha256,'command':command,'log':str(log),'remaining_API_cap_USD':4.9525568,
           'old_actual_nusd_preserved':47443200,'original_cumulative_cap_USD':5,'old_phase_read_only':paths['old_phase_root'],
           'key_delivery':'Protected SSH stdin then child pipe then environment; no key file or argv','Pod_control':'manual'}
        temporary=receipt.with_suffix('.json.tmp');temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(receipt)
        end=time.monotonic()+45
        while time.monotonic()<end:
            if process.poll() is not None:raise RuntimeError('Controller_exited_preserve_receipt_no_replay')
            state=read(phase/'status.json') if (phase/'status.json').exists() else None
            if state and state.get('controller_pid')==process.pid:
                record['startup_status']=state['status'];print(json.dumps(record));return 0
            time.sleep(.25)
        record['startup_status']='alive_validating_old_evidence_do_not_relaunch';print(json.dumps(record));return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status':'refused','error_type':type(error).__name__}),file=sys.stderr);raise SystemExit(2)
