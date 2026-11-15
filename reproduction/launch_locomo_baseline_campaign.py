#!/usr/bin/env python3
"""Detach the reviewed sequential LoCoMo campaign; credential only on stdin."""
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
    cli.add_argument('--root',type=Path,default=Path('/workspace/hw3-locomo-baselines'))
    cli.add_argument('--workflow-root',type=Path,default=Path('/workspace/hw3-locomo-baselines/artifacts/locomo-baselines-v1'))
    cli.add_argument('--reviewed-workflow-sha256',required=True)
    cli.add_argument('--execute',action='store_true')
    args=cli.parse_args(argv);root=args.root.resolve();folder=args.workflow_root.resolve()
    if root in (Path('/workspace/hw3-lightmem'),Path('/workspace/hw3-naiverag-lme')) or folder==root/'artifacts' or not folder.is_relative_to(root/'artifacts'):
        raise RuntimeError('Separate_new_root_required')
    path=folder/'workflow.json'
    if sha(path)!=args.reviewed_workflow_sha256:raise RuntimeError('Reviewed_workflow_changed')
    workflow=read(path)
    if canonical({k:v for k,v in workflow.items() if k!='workflow_hash'})!=workflow['workflow_hash'] or workflow['root']!=str(root) or workflow['workflow_root']!=str(folder):raise RuntimeError('Workflow_identity_changed')
    plans={}
    for method,info in workflow['methods'].items():
        plan=read(info['plan_file']);p=plan['protocol'];phase=Path(p['paths']['phase_root'])
        if (plan['config_hash']!=info['config_hash'] or plan['plan_hash']!=info['plan_hash'] or canonical(p)!=plan['config_hash']
            or canonical({k:v for k,v in plan.items() if k!='plan_hash'})!=plan['plan_hash'] or p['method']!=method
            or p['paths']['root']!=str(root) or p['paths']['workflow_root']!=str(folder)
            or not phase.is_relative_to(folder)):
            raise RuntimeError('Method_plan_changed')
        for name,expected in p['source_sha256'].items():
            if sha(root/'reproduction'/name)!=expected or sha(phase/'implementation'/name)!=expected:raise RuntimeError('Reviewed_source_changed')
        plans[method]=plan
    if set(plans)!={'NaiveRAG','FullText'} or [plans[x]['protocol']['budget']['cap_usd'] for x in ('NaiveRAG','FullText')]!=[5,15]:raise RuntimeError('Frozen_caps_changed')
    if not args.execute:
        print(json.dumps({'status':'inspection_only','workflow_hash':workflow['workflow_hash'],'new_API_caps_USD':20,'API_calls':0}));return 0
    if sys.stdin.isatty():raise RuntimeError('Protected_credential_stdin_required')
    key=sys.stdin.readline().strip()
    if not key.startswith('sk-') or len(key)<20 or any(c.isspace() for c in key):raise RuntimeError('Invalid_project_key')
    p=plans['NaiveRAG']['protocol'];paths=p['paths'];receipt=folder/'launcher.json'
    with (folder/'launcher.lock').open('a+') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists() or (folder/'status.json').exists():raise RuntimeError('Existing_launch_no_replay')
        for plan in plans.values():
            phase=Path(plan['protocol']['paths']['phase_root'])
            if any((phase/name).exists() for name in ('status.json','jobs','histories','global_api_budget.sqlite','qa_pacer.sqlite')):raise RuntimeError('Existing_method_execution_no_replay')
        command=[paths['python'],'-u',str(root/'reproduction/run_locomo_baseline_campaign.py'),
           '--root',str(root),'--workflow-root',str(folder),'--data',p['dataset']['path'],
           '--official-root',paths['official_root'],'--snap-root',paths['snap_root'],
           '--embedding-model',paths['embedding_model'],'--python',paths['python'],
           '--dependency-proof',paths['dependency_provenance_file'],
           '--lme-phase-root',workflow['LME_predecessor']['phase_root'],
           '--deadline-utc',workflow['deadline_utc'],'--mode','run','--execute','--key-stdin']
        env=dict(os.environ)
        for name in ('OPENAI_API_KEY','OPENAI_BASE_URL','OPENAI_API_BASE','OPENROUTER_API_KEY','OPENAI_LOG','HW3_GLOBAL_API_LEDGER','HW3_GLOBAL_API_CAP_USD'):env.pop(name,None)
        env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        env['TIKTOKEN_CACHE_DIR']=str(root/'cache/tiktoken')
        log=folder/'controller.log';previous=signal.getsignal(signal.SIGHUP);signal.signal(signal.SIGHUP,signal.SIG_IGN)
        try:
            with log.open('xb',buffering=0) as output:
                process=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.PIPE,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
                try:process.stdin.write((key+'\n').encode());process.stdin.close()
                except BaseException:
                    try:os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    raise
        finally:signal.signal(signal.SIGHUP,previous)
        record={'schema_version':1,'controller_pid':process.pid,'workflow_hash':workflow['workflow_hash'],
           'reviewed_workflow_sha256':args.reviewed_workflow_sha256,'command':command,'log':str(log),
           'key_delivery':'Protected SSH stdin to child pipe to environment; no key file or argv',
           'sequence':'Strict LME500 then NaiveRAG pilot/full then FullText pilot/full',
           'new_cumulative_caps_USD':{'NaiveRAG':5,'FullText':15},'old_caps_and_fees_untouched':True,'Pod_control':'manual'}
        temporary=receipt.with_suffix('.json.tmp');temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(receipt)
        end=time.monotonic()+45
        while time.monotonic()<end:
            if process.poll() is not None:raise RuntimeError('Controller_exited_preserve_receipt_no_replay')
            status=read(folder/'status.json') if (folder/'status.json').exists() else None
            if status and status.get('controller_pid')==process.pid:
                record['startup_status']=status['status'];print(json.dumps(record));return 0
            time.sleep(.25)
        record['startup_status']='alive_initializing_do_not_relaunch';print(json.dumps(record));return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status':'refused','error_type':type(error).__name__}),file=sys.stderr);raise SystemExit(2)
