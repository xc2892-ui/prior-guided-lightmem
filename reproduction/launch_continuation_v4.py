#!/usr/bin/env python3
"""Detach the specifically reviewed v4 continuation; key arrives on SSH stdin."""
from __future__ import annotations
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
SOURCE_SHA256 = 'c0e6fe5a94bef535a995a2213f5c9afefbaabfe7ce78a3f643b0d8ceb074dfb7'


def main():
    if sys.stdin.isatty():
        raise RuntimeError('Use protected SSH stdin')
    key = sys.stdin.readline().strip()
    if not key.startswith('sk-') or len(key) < 20:
        raise RuntimeError('Missing protected credential')
    source = ROOT / 'reproduction/continue_openai_phase_v4.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError('Reviewed continuation source mismatch')
    proof = json.loads(Path('/tmp/hw3-v4-zero-api-plan.json').read_text())
    if (proof.get('status') != 'verified_zero_API_plan'
            or proof['execution_plan']['source_sha256'][source.name] != SOURCE_SHA256):
        raise RuntimeError('Reviewed actual-host zero-API preflight is missing')
    phase = ROOT / 'artifacts/openai-first-main-v4'
    receipt = ROOT / 'artifacts/openai-first-main-v4-launcher.json'
    lock = ROOT / 'artifacts/.openai-continuation-v4-launch.lock'
    with lock.open('a+') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if phase.exists() or receipt.exists():
            raise RuntimeError('Continuation already launched or requires explicit review')
        env = dict(os.environ)
        for name in ('OPENAI_API_KEY','OPENAI_BASE_URL','OPENAI_API_BASE','OPENROUTER_API_KEY','OPENAI_LOG'):
            env.pop(name, None)
        env.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        log = ROOT / 'artifacts/openai-first-main-v4-launch.log'
        previous = signal.getsignal(signal.SIGHUP)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            with log.open('xb', buffering=0) as handle:
                child = subprocess.Popen([str(ROOT/'.venv/bin/python'), '-u', str(source),
                    '--root', str(ROOT), '--execute', '--key-stdin'], env=env,
                    stdin=subprocess.PIPE, stdout=handle, stderr=subprocess.STDOUT,
                    start_new_session=True)
                child.stdin.write((key+'\n').encode())
                child.stdin.close()
        finally:
            signal.signal(signal.SIGHUP, previous)
        data = {'controller_pid':child.pid,'phase':str(phase),'source_sha256':SOURCE_SHA256,
                'log':str(log),'key_delivery':'protected SSH stdin then local child pipe; no key file/argv',
                'full_envelope_usd':49,'prior_committed_usd':11.54806620,'new_cap_usd':37.45193380}
        receipt.write_text(json.dumps(data,indent=2)+'\n')
        deadline = time.monotonic()+90
        while time.monotonic()<deadline:
            code = child.poll()
            if code is not None:
                raise RuntimeError('Continuation exited during startup; inspect preserved log/receipt')
            if (phase/'status.json').exists():
                state=json.loads((phase/'status.json').read_text())
                data['observed_startup_status']=state['status']
                print(json.dumps(data),flush=True)
                return
            time.sleep(.25)
        data['observed_startup_status']='pid_alive_preparing; inspect status without relaunch'
        print(json.dumps(data),flush=True)


if __name__=='__main__':
    main()
