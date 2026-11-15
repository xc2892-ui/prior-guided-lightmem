#!/usr/bin/env python3
"""Separate, capped official NaiveRAG campaign. Default: inspection only.

Pilot indices 0..2 and the eight full jobs partition 3..499. All stages share
one immutable scientific plan and one cumulative $5 SQLite gate. This script
never opens old LightMem stores/ledgers or manages the Pod.
"""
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

CAP=5
MODEL='gpt-4o-mini-2024-07-18'
DATA_SHA='d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
DEADLINE='2026-11-13T22:46:11Z'
STAGES=('construct','retrieve','qa','judge')
SOURCE_FILES=('run_naiverag_baseline.py','launch_naiverag_baseline.py','run_naiverag_worker.py',
              'naiverag_official.py','fulltext_official.py','api_meter.py','api_global_budget.py')
METER_SHA={'api_meter.py':'87d050608d77d6a8e1563f8330758b13d8695ec6559bcea2d795304a85b77c40',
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

def modules(root):
    path=str(Path(root)/'reproduction')
    if path not in sys.path:sys.path.insert(0,path)
    return importlib.import_module('naiverag_official'),importlib.import_module('fulltext_official')

def load_data(path):
    if sha(path)!=DATA_SHA:raise CampaignError('frozen_dataset_checksum_mismatch')
    data=read(path)
    if not isinstance(data,list) or len(data)!=500:raise CampaignError('exact_500_histories_required')
    ids=[item['question_id'] for item in data]
    if len(set(ids))!=500:raise CampaignError('duplicate_dataset_ID')
    keys={key for item in data for session in item['haystack_sessions'] for message in session for key in message}
    if keys-{'role','content','has_answer'}:raise CampaignError('unexpected_history_annotation_needs_review')
    return data

def build_plan(args):
    root,phase=Path(args.root).resolve(),Path(args.phase_root).resolve()
    artifact_root=root/'artifacts'
    if root==Path('/workspace/hw3-lightmem') or phase==artifact_root or not phase.is_relative_to(artifact_root):
        raise CampaignError('separate_NaiveRAG_root_required')
    data_path=Path(args.data).resolve();data=load_data(data_path)
    official_root=Path(args.official_root).resolve();benchmark_root=Path(args.benchmark_root).resolve()
    embedding=Path(args.embedding_model).resolve()
    official,benchmark=modules(root)
    dependency_path=Path(args.dependency_proof).resolve() if args.dependency_proof else root/'artifacts/dependency-provenance.json'
    dependency=read(dependency_path)
    if dependency!=official.dependency_proof() or dependency.get('mem0ai_version')!='1.0.2':
        raise CampaignError('reviewed_runtime_dependency_provenance_mismatch')
    sources={name:sha(root/'reproduction'/name) for name in SOURCE_FILES}
    if any(sources[name]!=expected for name,expected in METER_SHA.items()):
        raise CampaignError('reviewed_meter_bytes_changed')
    model_files={str(path.relative_to(embedding)):sha(path) for path in sorted(embedding.rglob('*'))
                 if path.is_file() and (path.suffix in {'.json','.txt','.model'} or path.name=='model.safetensors')}
    if 'model.safetensors' not in model_files:raise CampaignError('MiniLM_safetensors_missing')
    deadline=min(parse_utc(args.deadline_utc),parse_utc(DEADLINE))
    protocol={'schema_version':1,'method':'NaiveRAG','benchmark':'LongMemEval-S',
       'dataset':{'path':str(data_path),'sha256':DATA_SHA,'instances':500,
          'question_ids':[item['question_id'] for item in data],
          'selection':[{'dataset_index':i,'question_id':item['question_id']} for i,item in enumerate(data)]},
       'paths':{'root':str(root),'phase_root':str(phase),'official_root':str(official_root),
          'benchmark_root':str(benchmark_root),'embedding_model':str(embedding),
          'dependency_provenance_file':str(dependency_path),
          'python':str(Path(args.python).absolute() if args.python else root/'.venv/bin/python')},
       'scientific_settings':dict(official.SETTINGS),'source_sha256':sources,
       'official_source_proof':official.source_proof(official_root),
       'benchmark_source_proof':benchmark.audit_sources(benchmark_root),
       'dependency_provenance':dependency,'dependency_provenance_file_sha256':sha(dependency_path),
       'embedding_assets':{'repository':'sentence-transformers/all-MiniLM-L6-v2',
          'requested_revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41','file_sha256':model_files},
       'budget':{'cap_usd':CAP,'ledger':str(phase/'global_api_budget.sqlite'),
          'pilot_and_full_share_one_cumulative_cap':True,'old_campaign_envelopes_untouched_usd':65,
          'combined_authorized_API_envelopes_usd':70,'cash_ceiling_CNY':1000},
       'deadline_utc':datetime.fromtimestamp(deadline,timezone.utc).isoformat(),
       'failure_policy':{'SDK_retries':0,'automatic_failed_stage_or_job_replay':False,
          'maximum_workers':8,'drain_seconds':330,'close_API_admission_before_deadline_seconds':330}}
    if protocol['scientific_settings']['model']!=MODEL or protocol['scientific_settings']['top_k']!=10:
        raise CampaignError('only_reviewed_model_and_top10_supported')
    config_hash=canonical(protocol)
    groups=[('pilot','pilot',[0,1,2])]
    for n in range(8):
        start=3+(497*n)//8;stop=3+(497*(n+1))//8
        groups.append((f'full-{n}','full',list(range(start,stop))))
    jobs={jid:{'job_id':jid,'mode':mode,'indices':indices,
               'question_ids':[data[i]['question_id'] for i in indices],
               'selection_file':str(phase/'selections'/(jid+'.json'))} for jid,mode,indices in groups}
    indices=[i for job in jobs.values() for i in job['indices']]
    if sorted(indices)!=list(range(500)) or len(set(indices))!=500:raise CampaignError('job_partition_is_not_exact_500')
    plan={'schema_version':1,'config_hash':config_hash,'protocol':protocol,'jobs':jobs}
    plan['plan_hash']=canonical(plan)
    return plan,data

def selection(plan,job):
    return {'schema_version':1,'config_hash':plan['config_hash'],'job_id':job['job_id'],'mode':job['mode'],
            'indices':job['indices'],'selection':[plan['protocol']['dataset']['selection'][i] for i in job['indices']]}

def check_sources(plan,*,bundle=True):
    protocol=plan['protocol'];root=Path(protocol['paths']['root']);phase=Path(protocol['paths']['phase_root'])
    if canonical(protocol)!=plan['config_hash'] or canonical({k:v for k,v in plan.items() if k!='plan_hash'})!=plan['plan_hash']:
        raise CampaignError('scientific_plan_hash_mismatch')
    for name,expected in protocol['source_sha256'].items():
        if sha(root/'reproduction'/name)!=expected:raise CampaignError('frozen_source_changed')
        if bundle and sha(phase/'implementation'/name)!=expected:raise CampaignError('frozen_implementation_copy_changed')
    dependency_path=Path(protocol['paths']['dependency_provenance_file'])
    if sha(dependency_path)!=protocol['dependency_provenance_file_sha256'] or read(dependency_path)!=protocol['dependency_provenance']:
        raise CampaignError('frozen_dependency_provenance_changed')
    official,_=modules(root)
    if official.dependency_proof()!=protocol['dependency_provenance']:raise CampaignError('installed_backend_source_changed')

def freeze_plan(plan):
    phase=Path(plan['protocol']['paths']['phase_root']);path=phase/'plan.json'
    if path.exists():
        if read(path)!=plan:raise CampaignError('existing_campaign_plan_differs')
        check_sources(plan);return
    if phase.exists() and any(phase.iterdir()):raise CampaignError('fresh_campaign_directory_required')
    phase.mkdir(parents=True,exist_ok=True)
    source=Path(plan['protocol']['paths']['root'])/'reproduction'
    for name,expected in plan['protocol']['source_sha256'].items():
        destination=phase/'implementation'/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/name,destination)
        if sha(destination)!=expected or sha(source/name)!=expected:raise CampaignError('source_changed_during_freeze')
    for job in plan['jobs'].values():write(job['selection_file'],selection(plan,job))
    write(path,plan)

@contextmanager
def campaign_lock(phase):
    phase=Path(phase);phase.mkdir(parents=True,exist_ok=True)
    with (phase/'controller.lock').open('a+') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise CampaignError('another_controller_active') from None
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)

def stage_value(record,name):
    nested=record.get('result',{})
    if name in nested and name in record and nested[name]!=record[name]:raise CampaignError('ambiguous_stage_value')
    return nested[name] if name in nested else record.get(name)

def read_stage(plan,item,index,stage):
    phase=Path(plan['protocol']['paths']['phase_root']);path=history_directory(phase,item['question_id'])/(stage+'.json')
    if not path.exists():return None
    record=read(path)
    job=next(job for job in plan['jobs'].values() if index in job['indices'])
    if any(record.get(key)!=value for key,value in {'schema_version':1,'question_id':item['question_id'],
           'dataset_index':index,'stage':stage,'config_hash':plan['config_hash'],'job_id':job['job_id']}.items()):
        raise CampaignError('history_stage_identity_mismatch')
    return record

def verify_snapshot(snapshot,phase):
    if not isinstance(snapshot,dict) or not isinstance(snapshot.get('files'),list):raise CampaignError('store_snapshot_manifest_missing')
    root=Path(snapshot['path']);root=(phase/root).resolve() if not root.is_absolute() else root.resolve()
    if not root.is_relative_to(phase.resolve()) or not root.is_dir():raise CampaignError('store_snapshot_outside_campaign')
    expected={row['path']:row for row in snapshot['files']}
    if len(expected)!=len(snapshot['files']) or not expected:raise CampaignError('store_snapshot_empty_or_duplicate')
    actual={str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()}
    if actual!=set(expected):raise CampaignError('store_snapshot_file_set_changed')
    for relative,row in expected.items():
        part=Path(relative)
        if part.is_absolute() or '..' in part.parts:raise CampaignError('unsafe_store_manifest_path')
        path=root/part
        if path.is_symlink() or path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise CampaignError('store_snapshot_bytes_changed')

def verify_raw_vectors(plan,item,construction):
    phase=Path(plan['protocol']['paths']['phase_root']).resolve()
    info=construction['raw_vectors'];path=Path(info['path']).resolve()
    if not path.is_relative_to(phase) or path.is_symlink() or path.stat().st_size!=info['bytes'] or sha(path)!=info['sha256']:
        raise CampaignError('raw_vector_snapshot_bytes_changed')
    with gzip.open(path,'rt') as handle:raw=json.load(handle)
    if raw['question_id']!=item['question_id'] or raw['config_hash']!=plan['config_hash']:
        raise CampaignError('raw_vector_snapshot_identity_mismatch')
    expected=Counter()
    for session,date in zip(item['haystack_sessions'],item['haystack_dates']):
        timestamp=datetime.strptime(date,'%Y/%m/%d (%a) %H:%M').isoformat()
        for message in session:expected[(message['content'],message['role'],timestamp)]+=1
    actual=Counter()
    for entry in raw['entries']:
        metadata=entry.get('metadata') or {}
        actual[(entry.get('memory'),metadata.get('raw_role',entry.get('raw_role')),
                metadata.get('timestamp',entry.get('timestamp')))]+=1
    if actual!=expected or len(raw['entries'])!=sum(expected.values()):raise CampaignError('raw_vector_index_content_role_timestamp_mismatch')
    points=raw['vectors']
    if len(points)!=len(raw['entries']) or {str(p['id']) for p in points}!={str(e['id']) for e in raw['entries']}:
        raise CampaignError('raw_vector_point_ID_set_mismatch')
    for point in points:
        vector=point['vector']
        if not isinstance(vector,list) or len(vector)!=384 or any(type(n) not in (int,float) or not math.isfinite(n) for n in vector):
            raise CampaignError('raw_vector_dimension_or_finite_value_mismatch')

def local_ledgers(plan):
    phase=Path(plan['protocol']['paths']['phase_root']);ledgers={};all_ids=set()
    for jid in plan['jobs']:
        path=phase/'jobs'/jid/'api_usage.json'
        if not path.exists():continue
        value=read(path)
        if value.get('version')!=1:raise CampaignError('unknown_local_ledger_schema')
        entries={entry['id']:entry for entry in value['entries']}
        if len(entries)!=len(value['entries']) or all_ids&set(entries):raise CampaignError('duplicate_local_request_ID')
        all_ids.update(entries);ledgers[jid]=entries
    return ledgers

def collect_phase(plan,data,*,mode='full',require_complete=False,verify_payloads=False):
    phase=Path(plan['protocol']['paths']['phase_root']);indices=range(3) if mode=='pilot' else range(500)
    records={};counts=Counter();correct=0;missing=[];failures=[];by_type={};add_seconds=wall_seconds=0.0
    selected_requests=set();selected_globals=set();ledgers=local_ledgers(plan)
    official=benchmark=None
    if verify_payloads:official,benchmark=modules(plan['protocol']['paths']['root']);op=benchmark.load_official(plan['protocol']['paths']['benchmark_root'])
    allowed_dirs={history_directory(phase,data[i]['question_id']).name for i in indices}
    histories=phase/'histories'
    if histories.exists() and {path.name for path in histories.iterdir()}-allowed_dirs:raise CampaignError('unexpected_history_directory')
    for index in indices:
        item=data[index];qid=item['question_id'];job=next(job for job in plan['jobs'].values() if index in job['indices']);jid=job['job_id']
        found={name:read_stage(plan,item,index,name) for name in STAGES}
        records[qid]=found
        for name,record in found.items():
            if record is not None and record.get('status')=='complete':counts[name]+=1
            elif record is not None and record.get('status')!='in_progress':failures.append({'question_id':qid,'stage':name,'status':record.get('status')})
        if not all(record is not None and record.get('status')=='complete' for record in found.values()):missing.append(qid);continue
        construct=found['construct']['result'];retrieve=found['retrieve']['result']
        for key in ('official_total_add_time_seconds','construction_wall_seconds'):
            value=construct[key]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:raise CampaignError('invalid_memory_runtime')
        add_seconds+=construct['official_total_add_time_seconds'];wall_seconds+=construct['construction_wall_seconds']
        qa_text=stage_value(found['qa'],'text');judge_text=stage_value(found['judge'],'text');label=stage_value(found['judge'],'correct')
        if not isinstance(qa_text,str) or not qa_text.strip() or not isinstance(judge_text,str) or type(label) is not bool:
            raise CampaignError('missing_actual_answer_or_judge')
        correct+=int(label);bucket=by_type.setdefault(item['question_type'],{'judged':0,'correct':0});bucket['judged']+=1;bucket['correct']+=int(label)
        if not verify_payloads:continue
        snapshot=retrieve.get('store_snapshot',construct['store_snapshot']);verify_snapshot(snapshot,phase)
        verify_raw_vectors(plan,item,construct)
        if construct['raw_message_count']!=sum(len(session) for session in item['haystack_sessions']):raise CampaignError('raw_message_count_mismatch')
        if construct['stored_entry_count']!=construct['raw_message_count']:raise CampaignError('not_one_stored_entry_per_raw_message')
        if retrieve.get('top_k',10)!=10 or retrieve.get('question_sha256',canonical(item['question']))!=canonical(item['question']):raise CampaignError('retrieval_identity_mismatch')
        rebuilt_messages=official.build_qa_messages(plan['protocol']['paths']['official_root'],item['question'],retrieve['retrieved_memories'])
        if rebuilt_messages!=retrieve['messages']:raise CampaignError('retrieval_messages_differ_from_official_template')
        for name in ('qa','judge'):
            record=found[name];rid=stage_value(record,'local_request_id')
            if not isinstance(rid,str) or rid in selected_requests:raise CampaignError('missing_or_reused_request_ID')
            selected_requests.add(rid)
            job_root=phase/'jobs'/jid
            with gzip.open(job_root/'requests'/(rid+'.json.gz'),'rt') as handle:request=json.load(handle)
            response=read(job_root/'responses'/(rid+'.json'))
            for value in (request,response):
                if (value['question_id'],value['stage'],value['local_request_id'])!=(qid,name,rid):raise CampaignError('raw_request_response_identity_mismatch')
            gid=request['global_request_id']
            if gid in selected_globals or response.get('global_request_id')!=gid:raise CampaignError('duplicate_or_mismatched_global_ID')
            selected_globals.add(gid)
            body=request['body'];raw=response['response'];cap=800 if name=='qa' else 10
            expected_messages=retrieve['messages'] if name=='qa' else [{'role':'user','content':benchmark.build_judge_prompt(item,qa_text,official=op)}]
            if (request['request_sha256']!=canonical(body) or body['messages']!=expected_messages or body['model']!=MODEL
                or body['max_tokens']!=cap or body.get('n',1)!=1 or body['temperature']!=0 or body.get('stream',False) is not False):
                raise CampaignError('request_payload_differs_from_official_frozen_protocol')
            if stage_value(record,'messages_sha256')!=canonical(body['messages']):raise CampaignError('stage_messages_hash_mismatch')
            choice=raw['choices'][0];text=stage_value(record,'text')
            if (len(raw['choices'])!=1 or not response['settlement_succeeded'] or choice['message']['content'].strip()!=text
                or choice['finish_reason']!=stage_value(record,'finish_reason') or raw['model']!=MODEL):raise CampaignError('SDK_response_stage_mismatch')
            paid=ledgers.get(jid,{}).get(rid);usage=raw['usage'];cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
            actual=(usage['prompt_tokens']-cached)*150+cached*75+usage['completion_tokens']*600
            numeric={'prompt_tokens':usage['prompt_tokens'],'completion_tokens':usage['completion_tokens'],'cached_prompt_tokens':cached}
            if (not paid or paid['status']!='success' or paid['usage']!=numeric or paid['actual_nusd']!=actual
                or paid['stage']!=name or paid['response_model']!=raw['model'] or paid['request_id']!=response['provider_request_id']):
                raise CampaignError('raw_response_local_ledger_mismatch')
            if not record['started_at']<=paid['started_at']<=paid['ended_at']<=record['completed_at']:raise CampaignError('request_outside_stage_interval')
            if name=='judge' and label!=benchmark.official_score(judge_text,official=op):raise CampaignError('official_judge_score_mismatch')
    target=len(indices);complete=counts['construct']==counts['retrieve']==counts['qa']==counts['judge']==target and not missing and not failures
    result={'method':'NaiveRAG','benchmark':'LongMemEval-S','config_hash':plan['config_hash'],'mode':mode,
       'target':target,'final_fixed_denominator':500,'stage_counts':dict(counts),'actual_QA':counts['qa'],'actual_judged':counts['judge'],
       'complete_histories':target-len(missing),'correct':correct,'paper_excluded':0,'accounted':target-len(missing),
       'complete':complete,'accuracy':correct/target if complete else None,'accuracy_percent':100*correct/target if complete else None,
       'paper_accuracy_percent':61.0,'missing_ids':missing,'infra_failures':failures,'by_question_type':by_type,
       'official_total_add_time_seconds':add_seconds,'official_total_add_time_mean_seconds':add_seconds/target if complete else None,
       'construction_wall_seconds':wall_seconds,'construction_wall_mean_seconds':wall_seconds/target if complete else None,
       'memory_construction_LLM_calls':0,'memory_construction_LLM_tokens':0,
       'scientific_setting':'Official toolkit NaiveRAG; top10 MiniLM raw-message indexing; official LongMemEval judge; all500 actual judgments.',
       'strict_raw_and_store_verification':verify_payloads and complete,'model_requests_by_collector':0}
    if require_complete and not complete:raise CampaignError('incomplete_fixed_coverage')
    if verify_payloads and complete:
        expected_requests=2*target
        expected_jobs=['pilot'] if mode=='pilot' else list(plan['jobs'])
        local={rid:entry for jid in expected_jobs for rid,entry in ledgers.get(jid,{}).items()}
        if len(selected_requests)!=expected_requests or set(local)!=selected_requests or any(entry['status']!='success' for entry in local.values()):
            raise CampaignError('extra_missing_or_unsettled_local_requests')
        ledger=Path(plan['protocol']['budget']['ledger'])
        with sqlite3.connect(ledger.resolve().as_uri()+'?mode=ro',uri=True) as connection:
            connection.row_factory=sqlite3.Row
            global_rows={row['id']:dict(row) for row in connection.execute('SELECT * FROM requests')}
            meta=dict(connection.execute('SELECT * FROM metadata WHERE id=1').fetchone())
        if set(global_rows)!=selected_globals or any(row['status']!='success' for row in global_rows.values()):raise CampaignError('global_request_set_mismatch')
        for jid in expected_jobs:
            job_root=phase/'jobs'/jid
            request_names={p.name[:-8] for p in (job_root/'requests').glob('*.json.gz')}
            response_names={p.stem for p in (job_root/'responses').glob('*.json')}
            if request_names!=set(ledgers.get(jid,{})) or response_names!=request_names:raise CampaignError('raw_artifact_ID_set_mismatch')
            for rid,entry in ledgers.get(jid,{}).items():
                with gzip.open(job_root/'requests'/(rid+'.json.gz'),'rt') as handle:request=json.load(handle)
                row=global_rows[request['global_request_id']]
                if (row['actual_nusd']!=entry['actual_nusd'] or json.loads(row['usage_json'])!=entry['usage']
                    or row['stage']!=entry['stage'] or row['run_tag']!=str(job_root.absolute()) or row['model']!=entry['model']
                    or row['owner_pid']!=entry['owner_pid'] or row['owner_host']!=entry['owner_host']):
                    raise CampaignError('local_global_cost_identity_mismatch')
        spent=sum(entry['actual_nusd'] for entry in local.values())
        if meta['spent_nusd']!=spent or meta['reserved_nusd'] or meta['unknown_nusd'] or meta['hard_stop_reason'] or meta['cap_nusd']!=CAP*10**9:
            raise CampaignError('global_final_budget_mismatch')
        result.update(API_successful_requests=expected_requests,API_actual_nusd=spent,API_actual_usd=spent/10**9,
                      local_global_usage_cost_payload_and_score_chain_verified=True)
    return result

def worker_command(plan,job):
    p=plan['protocol'];paths=p['paths']
    return [paths['python'],'-u',str(Path(paths['root'])/'reproduction/run_naiverag_worker.py'),
       '--root',paths['root'],'--phase-root',paths['phase_root'],'--job-id',job['job_id'],
       '--data',p['dataset']['path'],'--indices',*[str(i) for i in job['indices']],
       '--official-root',paths['official_root'],'--benchmark-root',paths['benchmark_root'],
       '--embedding-model',paths['embedding_model'],'--device','cuda','--top-k','10','--model',MODEL,
       '--config-hash',plan['config_hash'],'--plan',str(Path(paths['phase_root'])/'plan.json'),
       '--selection-file',job['selection_file'],'--deadline-utc',p['deadline_utc'],'--api-cap-usd',str(CAP),'--execute']

def stop_and_drain(active,gate,absolute_deadline,drain_seconds=330):
    try:gate.fail('NaiveRAGControllerStopped')
    except Exception:pass
    end=min(time.time()+drain_seconds,absolute_deadline)
    while any(process.poll() is None for process,_ in active.values()) and time.time()<end-2:time.sleep(.2)
    for process,_ in active.values():
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
    grace=min(time.time()+1,absolute_deadline)
    while any(process.poll() is None for process,_ in active.values()) and time.time()<grace:time.sleep(.05)
    for process,handle in active.values():
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait();handle.close()

class Controller:
    def __init__(self,args,plan,data,gate_module):
        self.args,self.plan,self.data,self.gate_module=args,plan,data,gate_module
        self.phase=Path(plan['protocol']['paths']['phase_root']);self.active={}
        self.deadline=parse_utc(plan['protocol']['deadline_utc']);self.admission_deadline=self.deadline-330
        self.status_path=self.phase/'status.json'
        if self.status_path.exists():
            self.state=read(self.status_path)
            if self.state['config_hash']!=plan['config_hash'] or self.state['plan_hash']!=plan['plan_hash']:raise CampaignError('status_plan_mismatch')
            if self.state['status'] not in {'pilot_complete','complete'}:raise CampaignError('failed_running_or_uncertain_campaign_requires_review')
            if args.mode!='full' or self.state['status']!='pilot_complete':raise CampaignError('pilot_or_full_may_not_be_replayed')
            pilot=read(self.phase/'pilot-summary.json');review_path=self.phase/'pilot-review.json'
            if not args.pilot_review_sha256 or sha(review_path)!=args.pilot_review_sha256:raise CampaignError('explicit_reviewed_pilot_evidence_required')
            review=read(review_path)
            if (review.get('status')!='reviewed_passed' or review.get('config_hash')!=plan['config_hash']
                or review.get('pilot_summary_sha256')!=sha(self.phase/'pilot-summary.json') or review.get('indices')!=[0,1,2]):raise CampaignError('pilot_review_does_not_match_fixed_pilot')
            if not pilot.get('complete') or not pilot.get('strict_raw_and_store_verification'):raise CampaignError('pilot_not_strictly_complete')
            collect_phase(plan,data,mode='pilot',require_complete=True,verify_payloads=True)
        else:
            if args.mode!='pilot':raise CampaignError('pilot_must_precede_full_campaign')
            self.state={'schema_version':1,'config_hash':plan['config_hash'],'plan_hash':plan['plan_hash'],
               'first_started_at':utc(),'jobs':{jid:{'status':'pending'} for jid in plan['jobs']}}
        self.gate=gate_module.GlobalBudgetGate(plan['protocol']['budget']['ledger'],CAP)
        self.gate.assert_healthy()

    def save(self,status=None):
        if status is not None:self.state['status']=status
        try:usage=self.gate.summary()
        except Exception as error:usage={'status':'unavailable','error_type':type(error).__name__,'budget_usd':CAP}
        self.state.update(updated_at=utc(),controller_pid=os.getpid(),active_jobs=list(self.active),mode=self.args.mode,
             deadline_utc=self.plan['protocol']['deadline_utc'],API=usage,Pod_control='manual')
        write(self.status_path,self.state)

    def spawn(self,job):
        check_sources(self.plan)
        if read(job['selection_file'])!=selection(self.plan,job):raise CampaignError('execution_selection_changed')
        jid=job['job_id']
        if self.state['jobs'][jid]['status']!='pending':raise CampaignError('job_replay_refused')
        if (self.phase/'jobs'/jid).exists():raise CampaignError('unproven_existing_job_output')
        self.state['jobs'][jid]={'status':'launching','started_at':utc()};self.save('running')
        log_path=self.phase/'logs'/(jid+'.log');log_path.parent.mkdir(parents=True,exist_ok=True)
        log=log_path.open('xb',buffering=0)
        env=dict(os.environ)
        for name in ('OPENAI_BASE_URL','OPENAI_API_BASE','OPENROUTER_API_KEY','OPENAI_LOG','HW3_GLOBAL_API_LEDGER','HW3_GLOBAL_API_CAP_USD'):env.pop(name,None)
        env.update(THREAD_ENV,HW3_GLOBAL_API_LEDGER=self.plan['protocol']['budget']['ledger'],HW3_GLOBAL_API_CAP_USD=str(CAP))
        try:process=subprocess.Popen(worker_command(self.plan,job),cwd=self.plan['protocol']['paths']['root'],env=env,
               stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        except BaseException:
            log.close();self.state['jobs'][jid].update(status='infra_failure',error_type='WorkerLaunchFailure');raise
        self.active[jid]=(process,log)
        self.state['jobs'][jid].update(status='running',pid=process.pid,process_group=process.pid,log=str(log_path));self.save()

    def run(self):
        jobs=[job for job in self.plan['jobs'].values() if job['mode']==self.args.mode]
        pending=[job['job_id'] for job in jobs]
        self.save('running')
        try:
            while pending or self.active:
                if time.time()>=self.admission_deadline:raise TimeoutError()
                self.gate.assert_healthy()
                for jid in list(self.active):
                    process,log=self.active[jid];code=process.poll()
                    if code is None:continue
                    self.state['jobs'][jid].update(status='complete' if code==0 else 'infra_failure',returncode=code,ended_at=utc())
                    if code!=0:raise CampaignError('worker_nonzero_exit')
                    self.active.pop(jid);log.close()
                    self.save()
                while pending and len(self.active)<(1 if self.args.mode=='pilot' else 8):self.spawn(self.plan['jobs'][pending.pop(0)])
                if self.active:time.sleep(.5)
                if time.monotonic()-getattr(self,'last_progress_save',0)>=5:
                    self.state['coverage']=collect_phase(self.plan,self.data,mode=self.args.mode)
                    self.save();self.last_progress_save=time.monotonic()
            self.save('verifying')
            check_sources(self.plan)
            result=collect_phase(self.plan,self.data,mode=self.args.mode,require_complete=True,verify_payloads=True)
            write(self.phase/('pilot-summary.json' if self.args.mode=='pilot' else 'results.json'),result)
            self.state['coverage']=result;self.save('pilot_complete' if self.args.mode=='pilot' else 'complete')
            return 0
        except BaseException as error:
            self.state['error_type']=type(error).__name__
            try:self.save('draining')
            except Exception:pass
            stop_and_drain(self.active,self.gate,self.deadline)
            for jid in self.active:
                if self.state['jobs'][jid]['status'] in {'running','launching'}:
                    self.state['jobs'][jid].update(status='timed_out' if isinstance(error,TimeoutError) else 'cancelled',ended_at=utc())
            self.active.clear();self.save('timed_out' if isinstance(error,TimeoutError) else 'infra_failure')
            try:write(self.phase/'partial-results.json',collect_phase(self.plan,self.data,mode=self.args.mode))
            except Exception:pass
            return 2

def parser():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('/workspace/hw3-naiverag-lme'))
    cli.add_argument('--phase-root',type=Path,default=Path('/workspace/hw3-naiverag-lme/artifacts/naiverag-gpt-lme-v1'))
    cli.add_argument('--data',type=Path,required=True)
    cli.add_argument('--official-root','--vendor',dest='official_root',type=Path,required=True)
    cli.add_argument('--benchmark-root',type=Path,required=True)
    cli.add_argument('--embedding-model',type=Path,required=True)
    cli.add_argument('--dependency-proof','--dependency-provenance',dest='dependency_proof',type=Path)
    cli.add_argument('--python',type=Path)
    cli.add_argument('--deadline-utc',default=DEADLINE)
    cli.add_argument('--mode','--phase',dest='mode',choices=('prepare','pilot','full','aggregate'),default='prepare')
    cli.add_argument('--write-plan',action='store_true',help='Write frozen plan/copies only; no model or API calls')
    cli.add_argument('--execute',action='store_true')
    cli.add_argument('--key-stdin',action='store_true')
    cli.add_argument('--pilot-review-sha256')
    return cli

def main(argv=None):
    args=parser().parse_args(argv);plan,data=build_plan(args)
    phase=Path(plan['protocol']['paths']['phase_root'])
    if args.mode=='prepare':
        if args.write_plan:freeze_plan(plan)
        print(json.dumps({'status':'frozen_plan_written_no_model_API_calls' if args.write_plan else 'inspection_only',
            'config_hash':plan['config_hash'],'plan_hash':plan['plan_hash'],'jobs':plan['jobs'],'API_cap_USD':CAP,'API_requests':0},sort_keys=True));return 0
    if args.mode=='aggregate':
        if args.execute:raise CampaignError('aggregate_is_read_only')
        print(json.dumps(collect_phase(plan,data,require_complete=False,verify_payloads=False),sort_keys=True));return 0
    if not args.execute:raise CampaignError('paid_execution_requires_execute')
    if not (phase/'plan.json').exists() or read(phase/'plan.json')!=plan:raise CampaignError('reviewed_frozen_plan_required')
    check_sources(plan)
    if args.key_stdin:
        if sys.stdin.isatty():raise CampaignError('protected_credential_stdin_required')
        key=sys.stdin.readline().strip()
        if not key.startswith('sk-') or len(key)<20 or any(c.isspace() for c in key):raise CampaignError('invalid_project_credential')
        os.environ['OPENAI_API_KEY']=key
    if not os.getenv('OPENAI_API_KEY'):raise CampaignError('project_credential_required')
    if any(os.getenv(k) for k in ('OPENAI_BASE_URL','OPENAI_API_BASE','OPENROUTER_API_KEY')):raise CampaignError('unexpected_provider_routing')
    gate=importlib.import_module('api_global_budget')
    with campaign_lock(phase):
        previous=signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
        try:return Controller(args,plan,data,gate).run()
        finally:signal.signal(signal.SIGTERM,previous)

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status':'refused','error_type':type(error).__name__}),file=sys.stderr)
        raise SystemExit(2)
