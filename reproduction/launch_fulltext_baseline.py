#!/usr/bin/env python3
"""Protected detachment of the reviewed FullText continuation after its pilot."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('/workspace/hw3-lightmem')
REVIEWED_SHA = '10cc57fae6e16e4160c9b37332cee0160b2e093b6c620980605f0c63c9868015'


def main():
    if sys.stdin.isatty():
        raise RuntimeError('Protected credential stdin required')
    key = sys.stdin.readline().strip()
    if not key.startswith('sk-') or len(key) < 20:
        raise RuntimeError('Missing protected project credential')
    source = ROOT/'reproduction/run_fulltext_baseline.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != REVIEWED_SHA:
        raise RuntimeError('Reviewed FullText source mismatch')
    phase = ROOT/'artifacts/fulltext-gpt-lme-v1'
    previous = json.loads((phase/'status.json').read_text())
    if previous['status'] != 'pilot_complete':
        raise RuntimeError('Only the audited pilot may be continued')
    try:
        os.kill(previous['controller_pid'],0)
    except ProcessLookupError:
        pass
    else:
        raise RuntimeError('Previous FullText process still alive')
    receipt = ROOT/'artifacts/fulltext-gpt-lme-v1-launcher.json'
    with (ROOT/'artifacts/.fulltext-gpt-lme-v1-launch.lock').open('a+') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():
            raise RuntimeError('Already launched; inspect existing evidence, never duplicate')
        env = dict(os.environ)
        for name in ('OPENAI_API_KEY','OPENAI_BASE_URL','OPENAI_API_BASE','OPENROUTER_API_KEY','OPENAI_LOG',
                     'HW3_GLOBAL_API_LEDGER','HW3_GLOBAL_API_CAP_USD'):
            env.pop(name,None)
        env.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        log = ROOT/'artifacts/fulltext-gpt-lme-v1-launch.log'
        old = signal.getsignal(signal.SIGHUP);signal.signal(signal.SIGHUP,signal.SIG_IGN)
        try:
            with log.open('xb',buffering=0) as output:
                child = subprocess.Popen([str(ROOT/'.venv/bin/python'),'-u',str(source),
                    '--mode','run','--execute','--key-stdin'],env=env,stdin=subprocess.PIPE,
                    stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
                child.stdin.write((key+'\n').encode());child.stdin.close()
        finally:
            signal.signal(signal.SIGHUP,old)
        data = {'controller_pid':child.pid,'phase':str(phase),'source_sha256':REVIEWED_SHA,
            'log':str(log),'cap_USD':15,'pilot_fees_included_not_reset':True,
            'key_delivery':'Encrypted SSH stdin then child pipe; never credential argv/file',
            'LightMem_gate_not_inherited':True,'GPU_management_used':False}
        receipt.write_text(json.dumps(data,indent=2)+'\n')
        end = time.monotonic()+90
        while time.monotonic()<end:
            if child.poll() is not None:
                raise RuntimeError('FullText exited during startup; preserve receipt/log and diagnose')
            status=json.loads((phase/'status.json').read_text())
            if status['controller_pid']==child.pid:
                data['startup_status']=status['status'];print(json.dumps(data),flush=True);return
            time.sleep(.25)
        data['startup_status']='pid_alive_initializing; inspect without relaunch'
        print(json.dumps(data),flush=True)


if __name__=='__main__':
    main()
