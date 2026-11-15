#!/usr/bin/env python3
"""Versioned one-history-process recovery; default preparation is zero API."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import uuid

CAP=4.9525568
PRIOR_NUSD=47443200
MODEL='gpt-4o-mini-2024-07-18'
DATA_SHA='d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
OLD_CONFIG='113b92cb102e5ff5ca7fbc59199d7ee9096a78d17c927839f4ed9a60660a24fc'
OLD_PLAN_SHA='a00484fd3426f9b012cbef163628a2fc637893b2f98dc18331407112dda959ab'
DEADLINE='2026-11-13T22:46:11Z'
SOURCE_FILES=('run_naiverag_recovery.py','launch_naiverag_recovery.py','naiverag_recovery_core.py','run_naiverag_recovery_worker.py')
BASE_FILES={
 'run_naiverag_baseline.py':'b1a8dcfc296407591c1ff341fdfd7feaaaa66ebe2c378637267e922c6a8c2e72',
 'launch_naiverag_baseline.py':'4b55540f67bf88ec7eabe541a6cc3018ab1bb93f41b15accec594775c116d269',
 'run_naiverag_worker.py':'c4c5e6732fa2e3fa0c3e534ac37c0fed065118708a40da32d7630b65586c750a',
 'naiverag_official.py':'4d8798e7437aac1b93ab8eac534f9531b5b122fdcf5fbbcc690695f3d5d19284',
 'fulltext_official.py':'140b39d63ec8aa080024ce5e8c37ea5505c5b7bbe14789d79c5342d6c88fc574',
 'api_meter.py':'87d050608d77d6a8e1563f8330758b13d8695ec6559bcea2d795304a85b77c40',
 'api_global_budget.py':'b5b2cd8234e8a472697c335438d696cc527831c9de60dde7a475e04d0c0f49aa'}
THREAD_ENV={name:'2' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')}
THREAD_ENV.update(TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                  PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
FAILED={'infra_failure','unknown','cancelled','timed_out','interrupted','launching','running'}

class CampaignError(RuntimeError):pass

def utc():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text())
def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(4*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('x') as handle:
            json.dump(value,handle,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
            handle.write('\n');handle.flush();os.fsync(handle.fileno())
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

def parse_utc(value):
    result=datetime.fromisoformat(value.replace('Z','+00:00'))
    if result.tzinfo is None or result.utcoffset().total_seconds()!=0:raise CampaignError('UTC_deadline_required')
    return result.timestamp()

def history_directory(phase,qid):return Path(phase)/'histories'/hashlib.sha256(qid.encode()).hexdigest()

def core_module(root):
    path=str(Path(root)/'reproduction')
    if path not in sys.path:sys.path.insert(0,path)
    return importlib.import_module('naiverag_recovery_core')

def load_data(path):
    if sha(path)!=DATA_SHA:raise CampaignError('exact_original_dataset_required')
    data=read(path)
    if len(data)!=500 or len({x['question_id'] for x in data})!=500:raise CampaignError('exact_500_unique_histories_required')
    return data

def file_json_sha(value):
    return hashlib.sha256((json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()

def build_plan(args):
    root=Path(args.root).resolve();phase=Path(args.phase_root).resolve();old=Path(args.old_phase_root).resolve()
    if (any(root.is_relative_to(old_root) for old_root in (Path('/workspace/hw3-lightmem'),Path('/workspace/hw3-naiverag-lme'),Path('/workspace/hw3-locomo-baselines')))
        or phase==root/'artifacts' or not phase.is_relative_to(root/'artifacts') or old==phase or old.is_relative_to(root)):
        raise CampaignError('fresh_recovery_root_required')
    core=core_module(root);base=core.load_base(root,BASE_FILES)
    official=base.official;benchmark=base.benchmark;data_path=Path(args.data).resolve();data=load_data(data_path)
    inventory=core.build_inventory(old,data,base)
    if (inventory['old_config_hash']!=OLD_CONFIG or inventory['old_plan_sha256']!=OLD_PLAN_SHA
        or inventory['old_success_requests']!=229 or inventory['old_actual_nusd']!=PRIOR_NUSD
        or inventory['counts']!={'complete_import':114,'partial_clone':8,'fresh':378,'qa_adoption':1,'expected_new_requests':771}):raise CampaignError('reviewed_inventory_or_prior_cost_changed')
    adoption={'schema_version':2,'old_config_hash':OLD_CONFIG,'items':[x['qa_adoption'] for x in inventory['entries'] if x.get('qa_adoption') is not None]}
    dependency_path=Path(args.dependency_proof).resolve() if args.dependency_proof else root/'artifacts/dependency-provenance.json'
    dependency=read(dependency_path)
    if dependency!=official.dependency_proof() or dependency.get('mem0ai_version')!='1.0.2':raise CampaignError('frozen_dependency_provenance_required')
    embedding=Path(args.embedding_model).resolve()
    assets={str(p.relative_to(embedding)):sha(p) for p in sorted(embedding.rglob('*')) if p.is_file() and (p.suffix in {'.json','.txt','.model'} or p.name=='model.safetensors')}
    if 'model.safetensors' not in assets:raise CampaignError('local_MiniLM_assets_required')
    deadline=min(parse_utc(args.deadline_utc),parse_utc(DEADLINE))
    paths={'root':str(root),'phase_root':str(phase),'old_phase_root':str(old),'old_base_root':str(root),
       'official_root':str(Path(args.official_root).resolve()),'benchmark_root':str(Path(args.benchmark_root).resolve()),
       'embedding_model':str(embedding),'python':str(Path(args.python).absolute() if args.python else root/'.venv/bin/python'),
       'inventory_file':str(phase/'inventory.json'),'adoption_file':str(phase/'qa-adoptions.json'),'dependency_provenance_file':str(dependency_path)}
    protocol={'schema_version':2,'method':'NaiveRAG','benchmark':'LongMemEval-S','old_config_hash':OLD_CONFIG,
       'original_reference_config_hash':OLD_CONFIG,'old_plan_sha256':OLD_PLAN_SHA,'old_global_ledger_sha256':inventory['old_global_ledger_sha256'],
       'dataset':{'path':str(data_path),'sha256':DATA_SHA,'instances':500,'question_ids':[x['question_id'] for x in data],
          'selection':[{'dataset_index':i,'question_id':x['question_id']} for i,x in enumerate(data)]},
       'paths':paths,'scientific_settings':dict(official.SETTINGS),'source_sha256':{n:sha(root/'reproduction'/n) for n in SOURCE_FILES},
       'base_source_sha256':dict(BASE_FILES),'official_source_proof':official.source_proof(args.official_root),
       'benchmark_source_proof':benchmark.audit_sources(args.benchmark_root),
       'inventory_sha256':file_json_sha(inventory),'adoption_sha256':file_json_sha(adoption),
       'dependency_provenance':dependency,'dependency_provenance_file_sha256':sha(dependency_path),
       'embedding_assets':{'repository':'sentence-transformers/all-MiniLM-L6-v2','requested_revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41','file_sha256':assets},
       'budget':{'cap_usd':CAP,'ledger':str(phase/'global_api_budget.sqlite'),'prior_actual_nusd':PRIOR_NUSD,
          'prior_successful_requests':229,'original_cap_nusd':5000000000,'expected_new_requests':771,
          'prior_unknown_nusd':0,'prior_reserved_nusd':0,'old_ledger_not_reset':True,'combined_API_envelopes_USD':90,'cash_ceiling_CNY':1000},
       'deadline_utc':datetime.fromtimestamp(deadline,timezone.utc).isoformat(),
       'failure_policy':{'maximum_workers':8,'fresh_process_per_pending_history':True,
          'retrieval_uses_verified_closed_snapshot_clone':True,'original_work_store_is_not_queried':True,
          'drain_seconds':330,'automatic_replay':False,'SDK_retries':0},
       'diagnosis':'Original index16 retrieval RuntimeError did not reproduce on one verified closed clone in an isolated process. Root cause remains unknown; fresh-process isolation is an engineering change.',
       'adoption_policy':'114 strict complete histories referenced without execution; 8 completed old constructions and 378 fresh closed constructions use verified snapshot clones; known-success index203 retrieval/QA are reused and only judge is sent.',
       'runtime_engineering_changes':['Each unfinished history uses one fresh process; original root cause is unestablished.',
          'Every actual new retrieval queries a separate SHA-verified clone of the completed closed snapshot with original collection/UID/vectors and explicit new save_dir/on_disk=True; original load_memory is not called. Snapshot bytes are checked before and after; clone IO is reported separately.']}
    jobs={}
    for entry in inventory['entries']:
        if entry['mode']=='complete_import':continue
        index=entry['index'];jid=f'q{index:05d}'
        jobs[jid]={'job_id':jid,'index':index,'question_id':entry['question_id'],'selection_file':str(phase/'selections'/(jid+'.json'))}
    if len(jobs)!=386 or len({j['index'] for j in jobs.values()})!=386:raise CampaignError('exact_386_pending_history_jobs_required')
    plan={'schema_version':2,'config_hash':canonical(protocol),'protocol':protocol,'jobs':jobs};plan['plan_hash']=canonical(plan)
    return plan,data,inventory,adoption

def selection(plan,job):return {'schema_version':2,'config_hash':plan['config_hash'],**job}

def check_sources(plan):
    p=plan['protocol'];root=Path(p['paths']['root']);phase=Path(p['paths']['phase_root'])
    if canonical(p)!=plan['config_hash'] or canonical({k:v for k,v in plan.items() if k!='plan_hash'})!=plan['plan_hash']:raise CampaignError('recovery_plan_hash_mismatch')
    for filename,digest in {**p['base_source_sha256'],**p['source_sha256']}.items():
        if sha(root/'reproduction'/filename)!=digest or sha(phase/'implementation'/filename)!=digest:raise CampaignError('recovery_frozen_source_changed')
    core=core_module(root);core.check_sources(plan)
    base=core.load_base(root,p['base_source_sha256'])
    dependency=Path(p['paths']['dependency_provenance_file'])
    if (sha(dependency)!=p['dependency_provenance_file_sha256'] or read(dependency)!=p['dependency_provenance']
        or base.official.dependency_proof()!=p['dependency_provenance']):raise CampaignError('runtime_dependency_changed')
    if (base.official.source_proof(p['paths']['official_root'])!=p['official_source_proof']
        or base.benchmark.audit_sources(p['paths']['benchmark_root'])!=p['benchmark_source_proof']):raise CampaignError('public_source_proof_changed')
    if sha(p['dataset']['path'])!=DATA_SHA:raise CampaignError('frozen_dataset_changed')
    for name,digest in p['embedding_assets']['file_sha256'].items():
        if sha(Path(p['paths']['embedding_model'])/name)!=digest:raise CampaignError('frozen_embedding_asset_changed')

def freeze_plan(plan,inventory,adoption):
    p=plan['protocol'];phase=Path(p['paths']['phase_root']);path=phase/'plan.json'
    if path.exists():
        if read(path)!=plan:raise CampaignError('existing_recovery_plan_differs')
        check_sources(plan);return
    if phase.exists() and any(phase.iterdir()):raise CampaignError('fresh_recovery_phase_required')
    for name,digest in {**p['base_source_sha256'],**p['source_sha256']}.items():
        target=phase/'implementation'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(Path(p['paths']['root'])/'reproduction'/name,target)
        if sha(target)!=digest:raise CampaignError('source_changed_during_freeze')
    write(p['paths']['inventory_file'],inventory);write(p['paths']['adoption_file'],adoption)
    if sha(p['paths']['inventory_file'])!=p['inventory_sha256'] or sha(p['paths']['adoption_file'])!=p['adoption_sha256']:raise CampaignError('frozen_inventory_bytes_mismatch')
    for job in plan['jobs'].values():write(job['selection_file'],selection(plan,job))
    write(path,plan);core_module(p['paths']['root']).prepare_inputs(plan)

def collect_recovery(plan,data,*,require_complete=False,verify_payloads=False):
    return core_module(plan['protocol']['paths']['root']).collect_recovery(plan,data,require_complete=require_complete,verify_payloads=verify_payloads)

@contextmanager
def campaign_lock(phase):
    with (Path(phase)/'controller.lock').open('a+') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise CampaignError('another_recovery_controller_active') from None
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)

def worker_command(plan,job):
    p=plan['protocol'];paths=p['paths']
    return [paths['python'],'-u',str(Path(paths['root'])/'reproduction/run_naiverag_recovery_worker.py'),
       '--root',paths['root'],'--phase-root',paths['phase_root'],'--job-id',job['job_id'],'--index',str(job['index']),
       '--data',p['dataset']['path'],'--official-root',paths['official_root'],'--benchmark-root',paths['benchmark_root'],
       '--embedding-model',paths['embedding_model'],'--config-hash',plan['config_hash'],'--plan',str(Path(paths['phase_root'])/'plan.json'),
       '--selection-file',job['selection_file'],'--deadline-utc',p['deadline_utc'],'--execute']

def stop_and_drain(active,gate,absolute_deadline,drain_seconds=330):
    if gate is not None:
        try:gate.fail('NaiveRAGRecoveryControllerStopped')
        except Exception:pass
    end=min(time.time()+drain_seconds,absolute_deadline)
    while any(p.poll() is None for p,_ in active.values()) and time.time()<end-2:time.sleep(.2)
    for process,_ in active.values():
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
    grace=min(time.time()+1,absolute_deadline)
    while any(p.poll() is None for p,_ in active.values()) and time.time()<grace:time.sleep(.05)
    for process,handle in active.values():
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait();handle.close()

class Controller:
    def __init__(self,args,plan,data,gate_module):
        self.args,self.plan,self.data=args,plan,data;self.phase=Path(plan['protocol']['paths']['phase_root']);self.active={};self.gate=None
        self.deadline=parse_utc(plan['protocol']['deadline_utc']);self.admission_deadline=self.deadline-330
        self.status_path=self.phase/'status.json'
        if self.status_path.exists() or (self.phase/'jobs').exists() or (self.phase/'global_api_budget.sqlite').exists():raise CampaignError('existing_recovery_execution_no_replay')
        self.state={'schema_version':2,'config_hash':plan['config_hash'],'plan_hash':plan['plan_hash'],'original_config_reference':OLD_CONFIG,
           'first_started_at':utc(),'imported_complete_histories':114,'jobs':{},'old_actual_nusd':PRIOR_NUSD,'remaining_API_cap_USD':CAP}
        self.gate=gate_module.GlobalBudgetGate(plan['protocol']['budget']['ledger'],CAP);self.gate.assert_healthy()

    def save(self,status=None):
        if status is not None:self.state['status']=status
        self.state.update(updated_at=utc(),controller_pid=os.getpid(),active_jobs=list(self.active),deadline_utc=self.plan['protocol']['deadline_utc'])
        try:self.state['API']=self.gate.summary()
        except Exception as error:self.state['API']={'error_type':type(error).__name__}
        write(self.status_path,self.state)

    def spawn(self,job):
        if time.time()>=self.admission_deadline:raise TimeoutError()
        check_sources(self.plan);self.gate.assert_healthy();jid=job['job_id']
        if read(job['selection_file'])!=selection(self.plan,job):raise CampaignError('job_selection_changed')
        if jid in self.state['jobs'] or (self.phase/'jobs'/jid).exists():raise CampaignError('history_job_replay_refused')
        path=self.phase/'logs'/(jid+'.log');path.parent.mkdir(parents=True,exist_ok=True);handle=path.open('xb',buffering=0)
        env=dict(os.environ)
        for name in ('OPENAI_BASE_URL','OPENAI_API_BASE','OPENROUTER_API_KEY','OPENAI_LOG','HW3_GLOBAL_API_LEDGER','HW3_GLOBAL_API_CAP_USD'):env.pop(name,None)
        env.update(THREAD_ENV,HW3_GLOBAL_API_LEDGER=self.plan['protocol']['budget']['ledger'],HW3_GLOBAL_API_CAP_USD=str(CAP),TIKTOKEN_CACHE_DIR=str(Path(self.plan['protocol']['paths']['root'])/'cache/tiktoken'))
        self.state['jobs'][jid]={'status':'launching','index':job['index'],'question_id':job['question_id'],'started_at':utc()};self.save()
        try:process=subprocess.Popen(worker_command(self.plan,job),cwd=self.plan['protocol']['paths']['root'],env=env,stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        except BaseException:
            handle.close();self.state['jobs'][jid]['status']='infra_failure';raise
        self.active[jid]=(process,handle);self.state['jobs'][jid].update(status='running',pid=process.pid,process_group=process.pid);self.save()

    def run(self):
        pending=list(self.plan['jobs'].values());self.save('running')
        try:
            while pending or self.active:
                if time.time()>=self.admission_deadline:raise TimeoutError()
                self.gate.assert_healthy()
                for jid in list(self.active):
                    process,handle=self.active[jid];code=process.poll()
                    if code is None:continue
                    self.state['jobs'][jid].update(status='complete' if code==0 else 'infra_failure',returncode=code,ended_at=utc())
                    if code:raise CampaignError('worker_nonzero_exit')
                    self.active.pop(jid);handle.close();self.save()
                while pending and len(self.active)<8:self.spawn(pending.pop(0))
                if self.active:time.sleep(.5)
                if time.monotonic()-getattr(self,'last_save',0)>5:
                    self.state['coverage']=collect_recovery(self.plan,self.data);self.save();self.last_save=time.monotonic()
            self.save('verifying');check_sources(self.plan)
            result=collect_recovery(self.plan,self.data,require_complete=True,verify_payloads=True)
            if (result.get('config_hash')!=self.plan['config_hash'] or result.get('complete') is not True or result.get('actual_QA')!=500 or result.get('actual_judged')!=500
                or result.get('API_successful_requests')!=1000 or result.get('strict_raw_and_store_verification') is not True
                or result.get('local_global_usage_cost_payload_and_score_chain_verified') is not True
                or result.get('original_reference_config_hash')!=OLD_CONFIG or result.get('recovery_cohort_config_hash')!=self.plan['config_hash']
                or type(result.get('all_attempts_API_actual_nusd')) is not int or not PRIOR_NUSD<=result['all_attempts_API_actual_nusd']<=5000000000):raise CampaignError('strict_500_history_final_proof_required')
            write(self.phase/'results.json',result);self.state['coverage']=result;self.save('complete');return 0
        except BaseException as error:
            self.state['error_type']=type(error).__name__;self.state['error_code']=str(error) if type(error) is CampaignError else None
            signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
            try:self.gate.fail('NaiveRAGRecoveryControllerStopped')
            except Exception:pass
            try:self.save('draining')
            except Exception:pass
            stop_and_drain(self.active,self.gate,self.deadline)
            for jid in self.active:
                if self.state['jobs'][jid]['status'] in ('running','launching'):self.state['jobs'][jid]['status']='cancelled'
            self.active.clear();self.save('timed_out' if isinstance(error,TimeoutError) else 'infra_failure');return 2

def parser():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('/workspace/hw3-naiverag-lme-v2'))
    cli.add_argument('--phase-root',type=Path,default=Path('/workspace/hw3-naiverag-lme-v2/artifacts/naiverag-gpt-lme-v2'))
    cli.add_argument('--old-phase-root',type=Path,default=Path('/workspace/hw3-naiverag-lme/artifacts/naiverag-gpt-lme-v1'))
    for name in ('data','official-root','benchmark-root','embedding-model'):cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--dependency-proof',type=Path);cli.add_argument('--python',type=Path);cli.add_argument('--deadline-utc',default=DEADLINE)
    cli.add_argument('--mode',choices=('prepare','run','aggregate'),default='prepare');cli.add_argument('--write-plan',action='store_true')
    cli.add_argument('--execute',action='store_true');cli.add_argument('--key-stdin',action='store_true')
    return cli

def main(argv=None):
    args=parser().parse_args(argv);os.environ['TIKTOKEN_CACHE_DIR']=str(Path(args.root).resolve()/'cache/tiktoken')
    plan,data,inventory,adoption=build_plan(args);phase=Path(plan['protocol']['paths']['phase_root'])
    if args.mode=='prepare':
        if args.write_plan:freeze_plan(plan,inventory,adoption)
        print(json.dumps({'status':'prepared_0API' if args.write_plan else 'inspection_only','config_hash':plan['config_hash'],'plan_hash':plan['plan_hash'],'jobs':len(plan['jobs']),'remaining_API_cap_USD':CAP}));return 0
    if args.mode=='aggregate':
        if args.execute:raise CampaignError('aggregate_is_read_only')
        print(json.dumps(collect_recovery(plan,data),sort_keys=True));return 0
    if not args.execute or read(phase/'plan.json')!=plan:raise CampaignError('reviewed_frozen_execution_plan_required')
    check_sources(plan);core_module(args.root).verify_plan(plan,data)
    if args.key_stdin:
        if sys.stdin.isatty():raise CampaignError('protected_key_stdin_required')
        key=sys.stdin.readline().strip()
        if not key.startswith('sk-') or len(key)<20 or any(c.isspace() for c in key):raise CampaignError('invalid_project_key')
        os.environ['OPENAI_API_KEY']=key
    if not os.environ.get('OPENAI_API_KEY'):raise CampaignError('project_key_missing')
    gate=importlib.import_module('api_global_budget')
    def stopped(*_):raise TimeoutError('Controller_stop_requested')
    signal.signal(signal.SIGTERM,stopped);signal.signal(signal.SIGINT,stopped)
    with campaign_lock(phase):return Controller(args,plan,data,gate).run()

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status':'refused','error_type':type(error).__name__}),file=sys.stderr);raise SystemExit(2)

