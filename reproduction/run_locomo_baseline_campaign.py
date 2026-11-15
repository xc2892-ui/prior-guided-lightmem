#!/usr/bin/env python3
"""Isolated sequential LoCoMo baselines; default preparation sends no requests."""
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

CAPS={'NaiveRAG':5,'FullText':15}
MODEL='gpt-4o-mini-2024-07-18'
DATA_SHA='79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'
DEADLINE='2026-11-13T22:46:11Z'
STAGES=('construct','retrieve','qa','judge')
SOURCE_FILES=('run_locomo_baseline_campaign.py','launch_locomo_baseline_campaign.py','run_locomo_baseline_worker.py','locomo_baselines_official.py','api_meter.py','api_global_budget.py')
LME_CONFIG='113b92cb102e5ff5ca7fbc59199d7ee9096a78d17c927839f4ed9a60660a24fc'
LME_PLAN_SHA='a00484fd3426f9b012cbef163628a2fc637893b2f98dc18331407112dda959ab'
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

def official_module(root):
    path=str(Path(root)/'reproduction')
    if path not in sys.path:sys.path.insert(0,path)
    return importlib.import_module('locomo_baselines_official')

def load_data(path):
    if sha(path)!=DATA_SHA:raise CampaignError('frozen_LoCoMo_checksum_mismatch')
    data=read(path)
    counts=Counter(q['category'] for x in data for q in x['qa'])
    if (len(data)!=10 or len({x['sample_id'] for x in data})!=10
        or counts!={1:282,2:321,3:96,4:841,5:446}):raise CampaignError('fixed_10_history_1540_QA_required')
    return data

def build_plan(args,method):
    root=Path(args.root).resolve();workflow=Path(args.workflow_root).resolve()
    if root in (Path('/workspace/hw3-lightmem'),Path('/workspace/hw3-naiverag-lme')) or workflow==root/'artifacts' or not workflow.is_relative_to(root/'artifacts'):
        raise CampaignError('new_isolated_root_and_artifacts_descendant_required')
    if method not in CAPS:raise CampaignError('unknown_method')
    phase=workflow/('naiverag-gpt-locomo-v1' if method=='NaiveRAG' else 'fulltext-gpt-locomo-v1')
    data_path=Path(args.data).resolve();data=load_data(data_path);official=official_module(root)
    dep_path=Path(args.dependency_proof).resolve() if args.dependency_proof else root/'artifacts/dependency-provenance.json'
    dependency=read(dep_path)
    if dependency!=official.dependency_proof() or dependency.get('mem0ai_version')!='1.0.2':raise CampaignError('dependency_provenance_mismatch')
    sources={name:sha(root/'reproduction'/name) for name in SOURCE_FILES}
    if any(sources[k]!=v for k,v in METER_SHA.items()):raise CampaignError('frozen_meter_bytes_changed')
    embedding=Path(args.embedding_model).resolve()
    assets={str(p.relative_to(embedding)):sha(p) for p in sorted(embedding.rglob('*')) if p.is_file() and (p.suffix in {'.json','.txt','.model'} or p.name=='model.safetensors')}
    if 'model.safetensors' not in assets:raise CampaignError('frozen_MiniLM_assets_missing')
    selection_rows=[{'dataset_index':i,'sample_id':x['sample_id'],'qa_indices':[j for j,q in enumerate(x['qa']) if q['category'] in (1,2,3,4)]} for i,x in enumerate(data)]
    deadline=min(parse_utc(args.deadline_utc),parse_utc(DEADLINE))
    prerequisite={'kind':'LME-S-NaiveRAG' if method=='NaiveRAG' else 'LoCoMo-NaiveRAG',
       'required_config_hash':LME_CONFIG if method=='NaiveRAG' else args.naive_config_hash,
       'completion_receipt':str(workflow/'prerequisites'/('lme.json' if method=='NaiveRAG' else 'naiverag-locomo.json')),
       'required_QA':500 if method=='NaiveRAG' else 1540,'required_requests':1000 if method=='NaiveRAG' else 3080}
    p={'schema_version':1,'method':method,'benchmark':'LoCoMo',
       'dataset':{'path':str(data_path),'sha256':DATA_SHA,'instances':10,'sample_ids':[x['sample_id'] for x in data],
          'selection':selection_rows,'QA_denominator':1540,'category_counts':{str(k):v for k,v in sorted(Counter(q['category'] for x in data for q in x['qa']).items())}},
       'paths':{'root':str(root),'workflow_root':str(workflow),'phase_root':str(phase),
          'official_root':str(Path(args.official_root).resolve()),'snap_root':str(Path(args.snap_root).resolve()),
          'embedding_model':str(embedding),'dependency_provenance_file':str(dep_path),
          'python':str(Path(args.python).absolute() if args.python else root/'.venv/bin/python')},
       'scientific_settings':official.settings(method),'source_sha256':sources,
       'official_source_proof':official.source_proof(args.official_root,args.snap_root),
       'dependency_provenance':dependency,'dependency_provenance_file_sha256':sha(dep_path),
       'embedding_assets':{'repository':'sentence-transformers/all-MiniLM-L6-v2','revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41','file_sha256':assets},
       'budget':{'cap_usd':CAPS[method],'ledger':str(phase/'global_api_budget.sqlite'),'pilot_and_full_share_one_cumulative_cap':True,
          'old_campaign_envelopes_untouched_usd':70,'combined_API_envelopes_usd':90,'cash_ceiling_CNY':1000},
       'prerequisite':prerequisite,'deadline_utc':datetime.fromtimestamp(deadline,timezone.utc).isoformat(),
       'failure_policy':{'maximum_workers':3,'SDK_retries':0,'drain_seconds':330,'automatic_replay':False},
       'pilot_policy':{'history_index':0,'all_eligible_QA':152,'mechanical_strict_review_only':True,'accuracy_threshold':None},
       'comparison_limitations':['Public flat QA uses system+user; completed LightMem LoCoMo used native system-only ANSWER_PROMPT. This is not a controlled identical-prompt comparison.',
          'Paper-era exact baseline payload is unverified; source-locked engineering adaptations remain explicit.']}
    jobs={}
    for row in selection_rows:
        i=row['dataset_index'];jid=f'h{i:02d}'
        jobs[jid]={'job_id':jid,'mode':'pilot' if i==0 else 'full','index':i,'sample_id':row['sample_id'],
           'qa_indices':row['qa_indices'],'selection_file':str(phase/'selections'/(jid+'.json'))}
    if sum(len(j['qa_indices']) for j in jobs.values())!=1540 or len(jobs['h00']['qa_indices'])!=152:raise CampaignError('whole_history_partition_mismatch')
    plan={'schema_version':1,'config_hash':canonical(p),'protocol':p,'jobs':jobs};plan['plan_hash']=canonical(plan)
    return plan,data

def build_workflow(args):
    naive,data=build_plan(args,'NaiveRAG');args.naive_config_hash=naive['config_hash']
    full,_=build_plan(args,'FullText')
    value={'schema_version':1,'workflow_root':str(Path(args.workflow_root).resolve()),'root':str(Path(args.root).resolve()),
       'deadline_utc':naive['protocol']['deadline_utc'],'sequence':['LME-S-NaiveRAG-strict500','NaiveRAG-pilot','NaiveRAG-full','FullText-pilot','FullText-full'],
       'LME_predecessor':{'phase_root':str(Path(args.lme_phase_root).resolve()),'config_hash':LME_CONFIG,'plan_file_sha256':LME_PLAN_SHA},
       'methods':{x['protocol']['method']:{'plan_file':str(Path(x['protocol']['paths']['phase_root'])/'plan.json'),
          'config_hash':x['config_hash'],'plan_hash':x['plan_hash'],'cap_usd':CAPS[x['protocol']['method']]} for x in (naive,full)},
       'new_cumulative_API_caps_usd':20,'old_API_caps_untouched_usd':70,'combined_API_caps_usd':90,'Pod_control':'manual'}
    value['workflow_hash']=canonical(value)
    return value,{'NaiveRAG':naive,'FullText':full},data

def selection(plan,job):return {'schema_version':1,'config_hash':plan['config_hash'],**job}

def check_sources(plan,bundle=True):
    p=plan['protocol'];root=Path(p['paths']['root']);phase=Path(p['paths']['phase_root'])
    if canonical(p)!=plan['config_hash'] or canonical({k:v for k,v in plan.items() if k!='plan_hash'})!=plan['plan_hash']:raise CampaignError('plan_hash_mismatch')
    for name,digest in p['source_sha256'].items():
        if sha(root/'reproduction'/name)!=digest or (bundle and sha(phase/'implementation'/name)!=digest):raise CampaignError('frozen_source_changed')
    dependency=Path(p['paths']['dependency_provenance_file'])
    official=official_module(root)
    if (sha(dependency)!=p['dependency_provenance_file_sha256'] or read(dependency)!=p['dependency_provenance']
        or official.dependency_proof()!=p['dependency_provenance']):raise CampaignError('dependency_changed')
    if official.source_proof(p['paths']['official_root'],p['paths']['snap_root'])!=p['official_source_proof']:raise CampaignError('official_source_changed')
    if sha(p['dataset']['path'])!=DATA_SHA:raise CampaignError('data_changed')
    for name,digest in p['embedding_assets']['file_sha256'].items():
        if sha(Path(p['paths']['embedding_model'])/name)!=digest:raise CampaignError('embedding_asset_changed')

def freeze_plan(plan):
    phase=Path(plan['protocol']['paths']['phase_root']);path=phase/'plan.json'
    if path.exists():
        if read(path)!=plan:raise CampaignError('existing_plan_differs')
        check_sources(plan);return
    if phase.exists() and any(phase.iterdir()):raise CampaignError('fresh_method_directory_required')
    for name,digest in plan['protocol']['source_sha256'].items():
        target=phase/'implementation'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(Path(plan['protocol']['paths']['root'])/'reproduction'/name,target)
        if sha(target)!=digest:raise CampaignError('source_changed_while_freezing')
    for job in plan['jobs'].values():write(job['selection_file'],selection(plan,job))
    write(path,plan)

def freeze_workflow(workflow,plans):
    path=Path(workflow['workflow_root'])/'workflow.json'
    if path.exists() and read(path)!=workflow:raise CampaignError('existing_workflow_differs')
    for plan in plans.values():freeze_plan(plan)
    write(path,workflow)

@contextmanager
def campaign_lock(phase):
    phase=Path(phase);phase.mkdir(parents=True,exist_ok=True)
    with (phase/'controller.lock').open('a+') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise CampaignError('another_controller_active') from None
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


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

def read_stage(plan,job,item,stage,qa_index=None):
    folder=history_directory(plan['protocol']['paths']['phase_root'],item['sample_id'])
    path=folder/(stage+'.json') if qa_index is None else folder/'qas'/f'{qa_index:05d}'/(stage+'.json')
    if not path.exists():return None
    value=read(path)
    expected={'schema_version':1,'sample_id':item['sample_id'],'question_id':item['sample_id'] if qa_index is None else f"{item['sample_id']}:{qa_index}",
       'dataset_index':job['index'],'stage':stage,'config_hash':plan['config_hash'],'job_id':job['job_id']}
    if qa_index is not None:expected.update(qa_index=qa_index,category=item['qa'][qa_index]['category'])
    if any(value.get(k)!=v for k,v in expected.items()):raise CampaignError('stage_identity_mismatch')
    return value

def verify_construction(plan,item,construction,official):
    p=plan['protocol'];phase=Path(p['paths']['phase_root']).resolve()
    folder=history_directory(phase,item['sample_id']);verify_snapshot(construction['store_snapshot'],phase)
    records=official.formatted_history(item,official.load_renderer(p['paths']['snap_root']))
    audit=read(folder/'input-audit.json')
    if audit.get('sample_id')!=item['sample_id'] or audit.get('config_hash')!=plan['config_hash'] or audit.get('records')!=records:raise CampaignError('source_input_audit_mismatch')
    if construction['raw_message_count']!=len(records):raise CampaignError('source_speech_count_mismatch')
    if construction['memory_management_LLM_calls']!=0 or construction['memory_management_LLM_tokens']!=0:raise CampaignError('unexpected_construction_LLM')
    if p['method']=='FullText':
        packet=read(Path(construction['store_snapshot']['path'])/'context-packet.json')
        expected=official.render_full_context(item,p['paths']['snap_root'])
        if (packet!=expected or not packet['no_truncation'] or construction['stored_entry_count']!=1
            or construction['stored_speech_count']!=len(records) or construction['context_sha256']!=packet['context_sha256']
            or construction['official_total_add_time_seconds'] is not None or construction['sleep_seconds_scheduled']!=0):
            raise CampaignError('full_context_original_packet_mismatch')
        return packet
    info=construction['stored_entries'];path=Path(info['path']).resolve()
    if not path.is_relative_to(phase) or path.is_symlink() or path.stat().st_size!=info['bytes'] or sha(path)!=info['sha256']:raise CampaignError('stored_entry_artifact_changed')
    with gzip.open(path,'rt') as handle:value=json.load(handle)
    if value['sample_id']!=item['sample_id'] or value['config_hash']!=plan['config_hash']:raise CampaignError('stored_entries_identity_mismatch')
    expected=official.validate_formatted_entries(value['entries'],records)
    if construction['stored_entry_count']!=len(records) or not construction['exact_rendered_content_match']:raise CampaignError('source_entry_fidelity_mismatch')
    if construction['rendered_content_multiset_sha256']!=expected['rendered_content_multiset_sha256']:raise CampaignError('source_entry_multiset_mismatch')
    entries=value['entries'];points=value['vectors']
    if len(points)!=len(entries) or len({str(e['id']) for e in entries})!=len(entries) or {str(x['id']) for x in points}!={str(x['id']) for x in entries}:raise CampaignError('stored_vector_identity_mismatch')
    for point in points:
        vector=point['vector']
        if not isinstance(vector,list) or len(vector)!=384 or any(type(x) not in (int,float) or not math.isfinite(x) for x in vector):raise CampaignError('stored_vector_invalid')
    return value

def verify_request(plan,job,item,qa_index,stage,record,messages,ledgers,request_ids,global_ids):
    phase=Path(plan['protocol']['paths']['phase_root']);jid=job['job_id'];result=record['result'];rid=result['local_request_id']
    if not isinstance(rid,str) or rid in request_ids:raise CampaignError('missing_or_duplicate_local_request')
    request_ids.add(rid);job_root=phase/'jobs'/jid
    with gzip.open(job_root/'requests'/(rid+'.json.gz'),'rt') as handle:request=json.load(handle)
    response=read(job_root/'responses'/(rid+'.json'))
    for value in (request,response):
        if (value['question_id'],value['sample_id'],value['qa_index'],value['stage'],value['local_request_id'])!=(f"{item['sample_id']}:{qa_index}",item['sample_id'],qa_index,stage,rid):raise CampaignError('raw_identity_mismatch')
    gid=request['global_request_id']
    if gid in global_ids or response['global_request_id']!=gid:raise CampaignError('global_ID_duplicate_or_mismatch')
    global_ids.add(gid);body=request['body'];raw=response['response'];cap=800 if stage=='qa' else 256
    if (request['request_sha256']!=canonical(body) or body['messages']!=messages or body['model']!=MODEL or body['max_tokens']!=cap
        or body.get('n',1)!=1 or body['temperature']!=0 or body.get('stream',False) is not False
        or (stage=='judge' and body.get('response_format')!={'type':'json_object'})):
        raise CampaignError('frozen_request_payload_mismatch')
    if result['messages_sha256']!=canonical(messages) or result['output_cap']!=cap:raise CampaignError('stage_payload_hash_mismatch')
    if (response['response_sha256']!=canonical(raw) or not response['settlement_succeeded'] or len(raw['choices'])!=1
        or raw['model']!=MODEL):raise CampaignError('SDK_response_mismatch')
    choice=raw['choices'][0]
    if choice['message']['content'].strip()!=result['text'] or choice['finish_reason']!=result['finish_reason'] or choice['finish_reason'] not in ('stop','length'):raise CampaignError('SDK_stage_content_mismatch')
    paid=ledgers.get(jid,{}).get(rid);usage=raw['usage'];cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
    numeric={'prompt_tokens':usage['prompt_tokens'],'completion_tokens':usage['completion_tokens'],'cached_prompt_tokens':cached}
    if (any(type(x) is not int or x<0 for x in numeric.values()) or cached>usage['prompt_tokens']
        or usage['completion_tokens']>cap or usage['prompt_tokens']+usage['completion_tokens']>128000):raise CampaignError('invalid_actual_usage')
    actual=(usage['prompt_tokens']-cached)*150+cached*75+usage['completion_tokens']*600
    if (not paid or paid['status']!='success' or paid['usage']!=numeric or paid['actual_nusd']!=actual
        or paid['stage']!=stage or paid['response_model']!=MODEL or paid['request_id']!=response['provider_request_id']):raise CampaignError('SDK_local_fee_mismatch')
    if not record['started_at']<=paid['started_at']<=paid['ended_at']<=record['completed_at']:raise CampaignError('request_outside_stage')
    return numeric

def verify_final_billing(plan,ledgers,jobs,selected_requests,selected_globals,target):
    phase=Path(plan['protocol']['paths']['phase_root']);local={rid:e for jid in jobs for rid,e in ledgers.get(jid,{}).items()}
    if len(selected_requests)!=2*target or set(local)!=selected_requests or any(e['status']!='success' for e in local.values()):raise CampaignError('local_request_set_or_settlement_mismatch')
    with sqlite3.connect(Path(plan['protocol']['budget']['ledger']).resolve().as_uri()+'?mode=ro',uri=True) as connection:
        connection.row_factory=sqlite3.Row
        global_rows={row['id']:dict(row) for row in connection.execute('SELECT * FROM requests')}
        meta=dict(connection.execute('SELECT * FROM metadata WHERE id=1').fetchone())
    if set(global_rows)!=selected_globals or any(row['status']!='success' for row in global_rows.values()):raise CampaignError('global_request_set_or_settlement_mismatch')
    for jid in jobs:
        root=phase/'jobs'/jid;ids=set(ledgers.get(jid,{}))
        if {x.name[:-8] for x in (root/'requests').glob('*.json.gz')}!=ids or {x.stem for x in (root/'responses').glob('*.json')}!=ids:raise CampaignError('extra_or_missing_raw_artifacts')
        runtime=read(root/'runtime.json')
        job=plan['jobs'][jid];folder=history_directory(phase,job['sample_id']);job_result=read(root/'result.json')
        if (runtime['dependency']!=plan['protocol']['dependency_provenance'] or runtime['official_source_proof']!=plan['protocol']['official_source_proof']
            or runtime['embedding_API_requests']!=0 or runtime['images_downloaded']!=0
            or runtime['input_audit_sha256']!=sha(folder/'input-audit.json')):raise CampaignError('runtime_provenance_mismatch')
        if (job_result.get('status')!='complete' or job_result.get('config_hash')!=plan['config_hash']
            or job_result.get('sample_id')!=job['sample_id'] or job_result.get('completed_qa_indices')!=job['qa_indices']
            or job_result.get('actual_QA')!=len(job['qa_indices']) or job_result.get('actual_judged')!=len(job['qa_indices'])):
            raise CampaignError('whole_history_worker_final_result_missing')
        for rid,entry in ledgers[jid].items():
            with gzip.open(root/'requests'/(rid+'.json.gz'),'rt') as handle:request=json.load(handle)
            row=global_rows[request['global_request_id']]
            if (row['actual_nusd']!=entry['actual_nusd'] or json.loads(row['usage_json'])!=entry['usage'] or row['stage']!=entry['stage']
                or row['run_tag']!=str(root.absolute()) or row['model']!=entry['model'] or row['owner_pid']!=entry['owner_pid'] or row['owner_host']!=entry['owner_host']):raise CampaignError('global_local_identity_cost_mismatch')
    spent=sum(e['actual_nusd'] for e in local.values());cap=plan['protocol']['budget']['cap_usd']
    if (meta['spent_nusd']!=spent or meta['reserved_nusd'] or meta['unknown_nusd'] or meta['hard_stop_reason'] or meta['cap_nusd']!=cap*10**9):raise CampaignError('global_final_budget_mismatch')
    interval=5 if plan['protocol']['method']=='NaiveRAG' else 10
    with sqlite3.connect((phase/'qa_pacer.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
        row=db.execute('SELECT * FROM pacing WHERE id=1').fetchone()
        columns=[c[1] for c in db.execute('PRAGMA table_info(pacing)')];pacer=dict(zip(columns,row))
    if pacer['admitted']!=target or pacer['interval_seconds']!=interval:raise CampaignError('cumulative_QA_pacer_mismatch')
    return {'API_successful_requests':2*target,'API_actual_nusd':spent,'API_actual_usd':spent/10**9,
       'local_global_usage_cost_payload_and_score_chain_verified':True,'QA_pacer':pacer}

def collect_phase(plan,data,*,mode='full',require_complete=False,verify_payloads=False):
    p=plan['protocol'];phase=Path(p['paths']['phase_root']);indices=[0] if mode=='pilot' else list(range(10))
    official=official_module(p['paths']['root']);ledgers=local_ledgers(plan);counts=Counter();correct=0;missing=[];failures=[]
    request_ids=set();global_ids=set();by_category={str(c):{'target':0,'judged':0,'correct':0} for c in (1,2,3,4)}
    add_seconds=wall_seconds=0.;totals={s:Counter() for s in ('qa','judge')};complete_histories=0
    allowed={history_directory(phase,data[i]['sample_id']).name for i in indices}
    if (phase/'histories').exists() and {x.name for x in (phase/'histories').iterdir()}-allowed:raise CampaignError('unexpected_history_output')
    for index in indices:
        item=data[index];job=plan['jobs'][f'h{index:02d}'];folder=history_directory(phase,item['sample_id'])
        construction=read_stage(plan,job,item,'construct');store=None;history_complete=True
        if construction and construction['status']=='complete':
            counts['construct']+=1;result=construction['result'];wall=result['construction_wall_seconds']
            if type(wall) not in (int,float) or not math.isfinite(wall) or wall<0:raise CampaignError('invalid_construction_runtime')
            wall_seconds+=wall
            if p['method']=='NaiveRAG':
                add=result['official_total_add_time_seconds']
                if type(add) not in (int,float) or not math.isfinite(add) or add<0:raise CampaignError('invalid_official_add_runtime')
                add_seconds+=add
            if verify_payloads:store=verify_construction(plan,item,result,official)
        else:
            history_complete=False
            if construction and construction['status']!='in_progress':failures.append({'sample_id':item['sample_id'],'stage':'construct','status':construction['status']})
        expected_qa={f'{q:05d}' for q in job['qa_indices']}
        if (folder/'qas').exists() and {x.name for x in (folder/'qas').iterdir()}-expected_qa:raise CampaignError('unexpected_QA_output')
        for qa_index in job['qa_indices']:
            qa=item['qa'][qa_index];bucket=by_category[str(qa['category'])];bucket['target']+=1
            stages={s:read_stage(plan,job,item,s,qa_index) for s in ('retrieve','qa','judge')}
            for name,record in stages.items():
                if record and record['status']=='complete':counts[name]+=1
                elif record and record['status']!='in_progress':failures.append({'sample_id':item['sample_id'],'qa_index':qa_index,'stage':name,'status':record['status']})
            if not construction or construction['status']!='complete' or not all(r and r['status']=='complete' for r in stages.values()):
                missing.append(f"{item['sample_id']}:{qa_index}");history_complete=False;continue
            retrieval=stages['retrieve']['result'];answer=stages['qa']['result'];judge=stages['judge']['result']
            if type(judge.get('correct')) is not bool or not isinstance(answer.get('text'),str) or not answer['text'].strip():raise CampaignError('missing_real_QA_or_score')
            if judge['correct']!=official.parse_judge_label(judge['text']):raise CampaignError('strict_official_label_mismatch')
            correct+=int(judge['correct']);bucket['judged']+=1;bucket['correct']+=int(judge['correct'])
            if not verify_payloads:continue
            memories=retrieval['retrieved_memories'];expected_count=60 if p['method']=='NaiveRAG' else 1
            if retrieval['question_sha256']!=canonical(qa['question']) or retrieval['top_k']!=p['scientific_settings']['top_k'] or retrieval['retrieved_count']!=len(memories) or len(memories)!=expected_count:raise CampaignError('retrieval_count_or_identity_mismatch')
            if p['method']=='FullText':
                if memories[0]['used_content']!=store['context'] or memories[0]['content']!=store['context']:raise CampaignError('FullText_context_mismatch')
            else:
                indexed={str(e['id']):e for e in store['entries']}
                seen_memory_ids=set()
                for memory in memories:
                    # Original NaiveRAG retains the backend entry ID inside metadata.
                    mid=memory.get('metadata',{}).get('id')
                    if str(mid) not in indexed or str(mid) in seen_memory_ids:raise CampaignError('retrieval_entry_not_unique_in_actual_index')
                    seen_memory_ids.add(str(mid));entry=indexed[str(mid)]
                    if memory['content']!=entry['memory']:raise CampaignError('retrieval_content_differs_from_actual_index')
                    metadata=memory['metadata'];used={'Time':metadata.get('timestamp'),'Memory':entry['memory']}
                    if memory['used_content']!='\n'.join(f'{k}: {v}' for k,v in used.items() if v is not None):raise CampaignError('retrieval_used_content_differs_from_original_wrapper')
            messages=official.build_qa_messages(p['paths']['official_root'],qa['question'],memories)
            if messages!=retrieval['messages'] or canonical(messages)!=retrieval['messages_sha256']:raise CampaignError('official_QA_template_mismatch')
            judge_messages=[{'role':'user','content':official.judge_prompt(p['paths']['official_root'],qa['question'],qa['answer'],answer['text'])}]
            for name,expected in (('qa',messages),('judge',judge_messages)):
                numeric=verify_request(plan,job,item,qa_index,name,stages[name],expected,ledgers,request_ids,global_ids);totals[name].update(numeric)
        if history_complete:complete_histories+=1
    target=sum(len(plan['jobs'][f'h{i:02d}']['qa_indices']) for i in indices)
    complete=counts['construct']==len(indices) and counts['retrieve']==counts['qa']==counts['judge']==target and not missing and not failures
    for value in by_category.values():value['accuracy']=value['correct']/value['target'] if value['target'] and value['judged']==value['target'] else None
    result={'method':p['method'],'benchmark':'LoCoMo','config_hash':plan['config_hash'],'mode':mode,'complete':complete,
       'target_histories':len(indices),'target':target,'final_fixed_denominator':1540,'stage_counts':dict(counts),'complete_histories':complete_histories,
       'actual_QA':counts['qa'],'actual_judged':counts['judge'],'correct':correct,'accuracy':correct/target if complete else None,
       'accuracy_percent':100*correct/target if complete else None,'by_category':by_category,'excluded_adversarial_QA':446 if mode=='full' else 47,
       'missing_ids':missing,'infra_failures':failures,'memory_construction_LLM_calls':0,'memory_construction_LLM_tokens':0,
       'official_total_add_time_seconds':add_seconds if p['method']=='NaiveRAG' else None,
       'official_total_add_time_mean_seconds':add_seconds/len(indices) if complete and p['method']=='NaiveRAG' else None,
       'construction_wall_seconds':wall_seconds,'construction_wall_mean_seconds':wall_seconds/len(indices) if complete else None,
       'raw_API_usage_totals':{s:dict(v) for s,v in totals.items()},'strict_raw_and_store_verification':verify_payloads and complete,
       'comparison_limitations':p['comparison_limitations'],'model_requests_by_collector':0}
    if require_complete and not complete:raise CampaignError('incomplete_fixed_denominator')
    if verify_payloads and complete:
        check_sources(plan)
        result.update(verify_final_billing(plan,ledgers,[f'h{i:02d}' for i in indices],request_ids,global_ids,target))
    return result

def assert_completion(result,config,target,requests):
    if (result.get('config_hash')!=config or result.get('complete') is not True
        or result.get('strict_raw_and_store_verification') is not True
        or result.get('local_global_usage_cost_payload_and_score_chain_verified') is not True
        or result.get('actual_QA')!=target or result.get('actual_judged')!=target
        or result.get('API_successful_requests')!=requests):raise CampaignError('predecessor_strict_completion_required')

def completion_receipt(spec,source,result):
    assert_completion(result,spec['required_config_hash'],spec['required_QA'],spec['required_requests'])
    source=Path(source).resolve();saved=read(source)
    assert_completion(saved,spec['required_config_hash'],spec['required_QA'],spec['required_requests'])
    if saved!=result:raise CampaignError('strict_collector_differs_from_saved_result')
    receipt={'schema_version':1,'kind':spec['kind'],'config_hash':spec['required_config_hash'],
       'source_results_file':str(source),'source_results_sha256':sha(source),'completion':result,
       'completion_sha256':canonical(result),'verified_at':utc(),'verification':'strict_raw_store_source_ledger_chain'}
    path=Path(spec['completion_receipt'])
    if path.exists():raise CampaignError('completion_receipt_may_not_be_overwritten')
    write(path,receipt);return receipt

def verify_lme_predecessor(workflow):
    spec=workflow['LME_predecessor'];phase=Path(spec['phase_root']);status_path=phase/'status.json'
    if not status_path.exists():return None
    status=read(status_path)
    if status.get('config_hash')!=LME_CONFIG:raise CampaignError('LME_predecessor_config_changed')
    if status.get('status')!='complete':
        if status.get('status') in {'infra_failure','timed_out','cancelled','draining'}:raise CampaignError('LME_predecessor_failed_no_new_admissions')
        return None
    plan_path=phase/'plan.json'
    if sha(plan_path)!=spec['plan_file_sha256']:raise CampaignError('LME_predecessor_plan_file_changed')
    plan=read(plan_path);p=plan['protocol'];root=Path(p['paths']['root'])
    if plan['config_hash']!=LME_CONFIG or sha(root/'reproduction/run_naiverag_baseline.py')!='b1a8dcfc296407591c1ff341fdfd7feaaaa66ebe2c378637267e922c6a8c2e72':raise CampaignError('LME_predecessor_source_changed')
    # Run its frozen, already-reviewed pure collector in its own environment.
    # No CLI execution, SDK import, model initialization, or write is performed.
    script="""import importlib.util,json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())
r=Path(p['protocol']['paths']['root'])
s=importlib.util.spec_from_file_location('lme_readonly_verifier',r/'reproduction/run_naiverag_baseline.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.check_sources(p)
d=m.load_data(p['protocol']['dataset']['path'])
x=m.collect_phase(p,d,mode='full',require_complete=True,verify_payloads=True)
print(json.dumps(x,sort_keys=True))
"""
    completed=subprocess.run([p['paths']['python'],'-I','-c',script,str(plan_path)],cwd=root,
       stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=300,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
    if completed.returncode:raise CampaignError('LME_predecessor_strict_verification_failed')
    result=json.loads(completed.stdout);assert_completion(result,LME_CONFIG,500,1000)
    return result

def wait_for_lme(workflow,plan,save):
    deadline=parse_utc(workflow['deadline_utc'])-330
    while time.time()<deadline:
        save('waiting_for_LME_strict500')
        result=verify_lme_predecessor(workflow)
        if result is not None:return completion_receipt(plan['protocol']['prerequisite'],Path(workflow['LME_predecessor']['phase_root'])/'results.json',result)
        time.sleep(min(10,max(0,deadline-time.time())))
    raise TimeoutError('Original_compute_deadline_reached_while_waiting')

def worker_command(plan,job):
    p=plan['protocol'];paths=p['paths']
    return [paths['python'],'-u',str(Path(paths['root'])/'reproduction/run_locomo_baseline_worker.py'),
       '--root',paths['root'],'--phase-root',paths['phase_root'],'--job-id',job['job_id'],'--method',p['method'],
       '--data',p['dataset']['path'],'--index',str(job['index']),'--official-root',paths['official_root'],
       '--snap-root',paths['snap_root'],'--embedding-model',paths['embedding_model'],
       '--config-hash',plan['config_hash'],'--plan',str(Path(paths['phase_root'])/'plan.json'),
       '--selection-file',job['selection_file'],'--deadline-utc',p['deadline_utc'],
       '--api-cap-usd',str(p['budget']['cap_usd']),'--execute']

def stop_and_drain(active,gate,absolute_deadline,drain_seconds=330):
    if gate is not None:
        try:gate.fail('LoCoMoBaselineControllerStopped')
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

def mechanical_pilot_review(plan,data):
    result=collect_phase(plan,data,mode='pilot',require_complete=True,verify_payloads=True)
    assert_completion(result,plan['config_hash'],152,304)
    return {'schema_version':1,'status':'reviewed_passed','config_hash':plan['config_hash'],
       'history_index':0,'whole_history_eligible_QA':152,'API_successful_requests':304,
       'strict_result_sha256':canonical(result),'acceptance_uses_accuracy':False,
       'mechanical_policy':'All raw payloads, public prompts, strict labels, closed stores, source and cumulative local/global ledgers verified; no unresolved request.'},result

class Controller:
    def __init__(self,args,workflow,plans,data,gate_module):
        self.args,self.workflow,self.plans,self.data,self.gate_module=args,workflow,plans,data,gate_module
        self.root=Path(workflow['workflow_root']);self.status_path=self.root/'status.json';self.active={};self.gate=None;self.current=None
        self.deadline=parse_utc(workflow['deadline_utc']);self.admission_deadline=self.deadline-330
        if self.status_path.exists():raise CampaignError('existing_workflow_no_automatic_replay')
        for plan in plans.values():
            phase=Path(plan['protocol']['paths']['phase_root'])
            if any((phase/name).exists() for name in ('status.json','jobs','histories','global_api_budget.sqlite','qa_pacer.sqlite')):raise CampaignError('existing_method_execution_no_replay')
        self.state={'schema_version':1,'workflow_hash':workflow['workflow_hash'],'first_started_at':utc(),'methods':{},'jobs':{},'active_jobs':[]}

    def save(self,status=None):
        if status is not None:self.state['status']=status
        self.state.update(updated_at=utc(),controller_pid=os.getpid(),active_jobs=list(self.active),deadline_utc=self.workflow['deadline_utc'])
        if self.gate:
            try:self.state['current_API']=self.gate.summary()
            except Exception as error:self.state['current_API']={'error_type':type(error).__name__}
        write(self.status_path,self.state)
        if self.current:
            phase=Path(self.current['protocol']['paths']['phase_root']);progress={};done_pairs=0;done_histories=0
            for jid,job in self.current['jobs'].items():
                path=phase/'jobs'/jid/'status.json'
                if not path.exists():continue
                worker=read(path)
                if worker.get('config_hash')!=self.current['config_hash'] or worker.get('job_id')!=jid:raise CampaignError('worker_status_identity_mismatch')
                completed=worker.get('completed_qa_indices',[])
                if len(set(completed))!=len(completed) or any(q not in job['qa_indices'] for q in completed):raise CampaignError('worker_status_QA_identity_mismatch')
                done_pairs+=len(completed);done_histories+=worker.get('status')=='complete'
                progress[jid]={'status':worker['status'],'pid':worker['pid'],'completed_QA_judge_pairs':len(completed),'target_QA':len(job['qa_indices'])}
            self.state['coverage']={'method':self.current['protocol']['method'],'completed_QA_judge_pairs':done_pairs,'target_QA':1540,'complete_histories':done_histories,'target_histories':10,'jobs':progress}
            write(self.status_path,self.state)
            value={**self.state,'config_hash':self.current['config_hash'],'method':self.current['protocol']['method']}
            write(phase/'status.json',value)

    def spawn(self,plan,job):
        if time.time()>=self.admission_deadline:raise TimeoutError()
        check_sources(plan);self.gate.assert_healthy()
        if read(job['selection_file'])!=selection(plan,job):raise CampaignError('job_selection_changed')
        phase=Path(plan['protocol']['paths']['phase_root']);jid=job['job_id'];key=plan['protocol']['method']+':'+jid
        if key in self.state['jobs'] or (phase/'jobs'/jid).exists():raise CampaignError('job_replay_refused')
        path=phase/'logs'/(jid+'.log');path.parent.mkdir(parents=True,exist_ok=True);log=path.open('xb',buffering=0)
        env=dict(os.environ)
        for name in ('OPENAI_BASE_URL','OPENAI_API_BASE','OPENROUTER_API_KEY','OPENAI_LOG','HW3_GLOBAL_API_LEDGER','HW3_GLOBAL_API_CAP_USD'):env.pop(name,None)
        env.update(THREAD_ENV,HW3_GLOBAL_API_LEDGER=plan['protocol']['budget']['ledger'],HW3_GLOBAL_API_CAP_USD=str(plan['protocol']['budget']['cap_usd']))
        env['TIKTOKEN_CACHE_DIR']=str(Path(plan['protocol']['paths']['root'])/'cache/tiktoken')
        self.state['jobs'][key]={'status':'launching','index':job['index'],'started_at':utc()};self.save()
        try:process=subprocess.Popen(worker_command(plan,job),cwd=plan['protocol']['paths']['root'],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        except BaseException:
            log.close();self.state['jobs'][key]['status']='infra_failure';raise
        self.active[key]=(process,log);self.state['jobs'][key].update(status='running',pid=process.pid,process_group=process.pid);self.save()

    def execute_jobs(self,plan,jobs):
        pending=list(jobs)
        while pending or self.active:
            if time.time()>=self.admission_deadline:raise TimeoutError()
            self.gate.assert_healthy()
            for key in list(self.active):
                process,handle=self.active[key];code=process.poll()
                if code is None:continue
                self.state['jobs'][key].update(status='complete' if code==0 else 'infra_failure',returncode=code,ended_at=utc())
                if code:raise CampaignError('worker_nonzero_exit')
                self.active.pop(key);handle.close();self.save()
            while pending and len(self.active)<3:self.spawn(plan,pending.pop(0))
            if self.active:time.sleep(.5)
            if time.monotonic()-getattr(self,'last_save',0)>5:self.save();self.last_save=time.monotonic()

    def run(self):
        try:
            for plan in self.plans.values():check_sources(plan)
            wait_for_lme(self.workflow,self.plans['NaiveRAG'],self.save)
            for method in ('NaiveRAG','FullText'):
                plan=self.plans[method];self.current=plan;phase=Path(plan['protocol']['paths']['phase_root'])
                self.gate=self.gate_module.GlobalBudgetGate(plan['protocol']['budget']['ledger'],CAPS[method]);self.gate.assert_healthy()
                # Persist the shared pacing schema before parallel admission.
                worker=importlib.import_module('run_locomo_baseline_worker')
                worker.QAPacer(phase/'qa_pacer.sqlite',5 if method=='NaiveRAG' else 10)
                self.save(method+'_pilot');self.execute_jobs(plan,[plan['jobs']['h00']])
                self.save(method+'_pilot_verifying');review,pilot=mechanical_pilot_review(plan,self.data)
                write(phase/'pilot-summary.json',pilot);write(phase/'pilot-review.json',review)
                self.state['methods'][method]={'status':'pilot_reviewed','pilot_review_sha256':sha(phase/'pilot-review.json')};self.save(method+'_full')
                self.execute_jobs(plan,[plan['jobs'][f'h{i:02d}'] for i in range(1,10)])
                self.save(method+'_verifying')
                result=collect_phase(plan,self.data,require_complete=True,verify_payloads=True)
                assert_completion(result,plan['config_hash'],1540,3080);write(phase/'results.json',result)
                self.state['methods'][method].update(status='complete',results_sha256=sha(phase/'results.json'),API_actual_usd=result['API_actual_usd'])
                self.save(method+'_complete')
                phase_status=read(phase/'status.json');phase_status['status']='complete';write(phase/'status.json',phase_status)
                if method=='NaiveRAG':completion_receipt(self.plans['FullText']['protocol']['prerequisite'],phase/'results.json',result)
            output={'schema_version':1,'workflow_hash':self.workflow['workflow_hash'],'status':'complete','complete_both_baselines':True,
               'methods':self.state['methods'],'new_actual_API_USD':sum(x['API_actual_usd'] for x in self.state['methods'].values()),
               'old_campaign_fees_preserved':True,'all_new_cumulative_caps_USD':20,'Pod_control':'manual'}
            write(self.root/'results.json',output);self.save('complete');return 0
        except BaseException as error:
            self.state['error_type']=type(error).__name__
            self.state['error_code']=str(error) if type(error) is CampaignError else None
            # A second ordinary termination signal must not interrupt cleanup.
            signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
            if self.gate is not None:
                try:self.gate.fail('LoCoMoBaselineControllerStopped')
                except Exception:pass
            try:self.save('draining')
            except Exception:pass
            stop_and_drain(self.active,self.gate,self.deadline)
            for key in self.active:
                if self.state['jobs'][key]['status'] in ('running','launching'):self.state['jobs'][key]['status']='cancelled'
            self.active.clear();self.save('timed_out' if isinstance(error,TimeoutError) else 'infra_failure');return 2

def parser():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('/workspace/hw3-locomo-baselines'))
    cli.add_argument('--workflow-root',type=Path,default=Path('/workspace/hw3-locomo-baselines/artifacts/locomo-baselines-v1'))
    for name in ('data','official-root','snap-root','embedding-model'):cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--dependency-proof',type=Path);cli.add_argument('--python',type=Path)
    cli.add_argument('--lme-phase-root',type=Path,default=Path('/workspace/hw3-naiverag-lme/artifacts/naiverag-gpt-lme-v1'))
    cli.add_argument('--deadline-utc',default=DEADLINE);cli.add_argument('--mode',choices=('prepare','run','aggregate'),default='prepare')
    cli.add_argument('--write-plan',action='store_true');cli.add_argument('--execute',action='store_true');cli.add_argument('--key-stdin',action='store_true')
    return cli

def main(argv=None):
    args=parser().parse_args(argv)
    os.environ['TIKTOKEN_CACHE_DIR']=str(Path(args.root).resolve()/'cache/tiktoken')
    workflow,plans,data=build_workflow(args)
    if args.mode=='prepare':
        if args.write_plan:freeze_workflow(workflow,plans)
        print(json.dumps({'status':'prepared_0API' if args.write_plan else 'inspection_only','workflow':workflow},sort_keys=True));return 0
    if args.mode=='aggregate':
        if args.execute:raise CampaignError('aggregate_is_read_only')
        print(json.dumps({name:collect_phase(plan,data) for name,plan in plans.items()},sort_keys=True));return 0
    if not args.execute:raise CampaignError('explicit_execute_required')
    if read(Path(workflow['workflow_root'])/'workflow.json')!=workflow:raise CampaignError('frozen_workflow_required')
    for plan in plans.values():
        if read(Path(plan['protocol']['paths']['phase_root'])/'plan.json')!=plan:raise CampaignError('frozen_plan_required')
        check_sources(plan)
    if args.key_stdin:
        if sys.stdin.isatty():raise CampaignError('protected_stdin_required')
        key=sys.stdin.readline().strip()
        if not key.startswith('sk-') or len(key)<20 or any(c.isspace() for c in key):raise CampaignError('invalid_key')
        os.environ['OPENAI_API_KEY']=key
    if not os.environ.get('OPENAI_API_KEY'):raise CampaignError('project_key_missing')
    gate=importlib.import_module('api_global_budget')
    def stopped(*_):raise TimeoutError('Stop_requested')
    signal.signal(signal.SIGTERM,stopped);signal.signal(signal.SIGINT,stopped)
    with campaign_lock(workflow['workflow_root']):return Controller(args,workflow,plans,data,gate).run()

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status':'refused','error_type':type(error).__name__}),file=sys.stderr);raise SystemExit(2)

