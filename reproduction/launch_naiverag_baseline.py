#!/usr/bin/env python3
"""Detach one reviewed NaiveRAG pilot/full phase; key enters on protected stdin."""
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

def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('/workspace/hw3-naiverag-lme'))
    cli.add_argument('--phase-root',type=Path,default=Path('/workspace/hw3-naiverag-lme/artifacts/naiverag-gpt-lme-v1'))
    cli.add_argument('--phase',choices=('pilot','full'),required=True)
    cli.add_argument('--reviewed-plan-sha256',required=True)
    cli.add_argument('--pilot-review-sha256')
    cli.add_argument('--execute',action='store_true')
    args=cli.parse_args(argv);root=args.root.resolve();phase=args.phase_root.resolve()
    if root==Path('/workspace/hw3-lightmem') or phase==root/'artifacts' or not phase.is_relative_to(root/'artifacts'):
        raise RuntimeError('Separate_NaiveRAG_root_and_artifacts_descendant_required')
    plan_path=phase/'plan.json'
    if sha(plan_path)!=args.reviewed_plan_sha256:raise RuntimeError('Reviewed_plan_file_changed')
    plan=read(plan_path);protocol=plan['protocol']
    if protocol['paths']['root']!=str(root) or protocol['paths']['phase_root']!=str(phase):raise RuntimeError('Campaign_path_mismatch')
    for name,expected in protocol['source_sha256'].items():
        if sha(root/'reproduction'/name)!=expected or sha(phase/'implementation'/name)!=expected:raise RuntimeError('Reviewed_source_changed')
    if not args.execute:
        print(json.dumps({'status':'inspection_only','phase':args.phase,'config_hash':plan['config_hash'],'API_cap_USD':5}));return 0
    if sys.stdin.isatty():raise RuntimeError('Protected_credential_stdin_required')
    key=sys.stdin.readline().strip()
    if not key.startswith('sk-') or len(key)<20 or any(c.isspace() for c in key):raise RuntimeError('Missing_project_credential')
    old=read(phase/'status.json') if (phase/'status.json').exists() else None
    if args.phase=='pilot' and old is not None:raise RuntimeError('Pilot_replay_refused')
    if args.phase=='full':
        if not old or old['status']!='pilot_complete':raise RuntimeError('Only_reviewed_pilot_may_continue')
        if not args.pilot_review_sha256 or sha(phase/'pilot-review.json')!=args.pilot_review_sha256:raise RuntimeError('Pilot_review_hash_required')
        try:os.kill(old['controller_pid'],0)
        except ProcessLookupError:pass
        else:raise RuntimeError('Previous_controller_may_still_be_active')
    receipt=phase/('launcher-'+args.phase+'.json')
    with (phase/'launcher.lock').open('a+') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():raise RuntimeError('Existing_launch_receipt_no_duplicate')
        command=[protocol['paths']['python'],'-u',str(root/'reproduction/run_naiverag_baseline.py'),
            '--root',str(root),'--phase-root',str(phase),'--data',protocol['dataset']['path'],
            '--official-root',protocol['paths']['official_root'],'--benchmark-root',protocol['paths']['benchmark_root'],
            '--embedding-model',protocol['paths']['embedding_model'],'--python',protocol['paths']['python'],
            '--dependency-proof',protocol['paths']['dependency_provenance_file'],
            '--deadline-utc',protocol['deadline_utc'],'--mode',args.phase,'--execute','--key-stdin']
        if args.phase=='full':command+=['--pilot-review-sha256',args.pilot_review_sha256]
        env=dict(os.environ)
        for name in ('OPENAI_API_KEY','OPENAI_BASE_URL','OPENAI_API_BASE','OPENROUTER_API_KEY','OPENAI_LOG','HW3_GLOBAL_API_LEDGER','HW3_GLOBAL_API_CAP_USD'):env.pop(name,None)
        env.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        log=phase/('controller-'+args.phase+'.log')
        previous=signal.getsignal(signal.SIGHUP);signal.signal(signal.SIGHUP,signal.SIG_IGN)
        try:
            with log.open('xb',buffering=0) as output:
                process=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.PIPE,
                    stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
                try:process.stdin.write((key+'\n').encode());process.stdin.close()
                except BaseException:
                    try:os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    raise
        finally:signal.signal(signal.SIGHUP,previous)
        record={'controller_pid':process.pid,'phase':args.phase,'command':command,'config_hash':plan['config_hash'],
            'reviewed_plan_sha256':args.reviewed_plan_sha256,'cap_USD':5,'pilot_fees_included_not_reset':True,
            'log':str(log),'key_delivery':'Encrypted SSH stdin then child pipe; no key file or argv','Pod_control':'manual'}
        temporary=receipt.with_suffix('.json.tmp');temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(receipt)
        end=time.monotonic()+45
        while time.monotonic()<end:
            if process.poll() is not None:raise RuntimeError('Controller_exited_during_startup_preserve_receipt')
            status=read(phase/'status.json') if (phase/'status.json').exists() else None
            if status and status.get('controller_pid')==process.pid:
                record['startup_status']=status['status'];print(json.dumps(record));return 0
            time.sleep(.25)
        record['startup_status']='pid_alive_initializing_do_not_relaunch';print(json.dumps(record));return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status':'refused','error_type':type(error).__name__}),file=sys.stderr)
        raise SystemExit(2)
