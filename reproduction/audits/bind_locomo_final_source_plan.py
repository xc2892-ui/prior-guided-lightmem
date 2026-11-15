#!/usr/bin/env python3
"""Bind exact LOCAL final readback into a non-executable backup-plan draft.

No SSH, discovery, model call, archive or readiness approval. The independent
source-plan review and readiness-only changes remain a later root action.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import sys

sys.dont_write_bytecode = True
PROJECT = Path(__file__).absolute().parents[2]
TEMPLATE_SHA = '507cdb3fac175ab50134552c911bf6afe332bbb7f44dfebc50509b49d5dde766'
HELPER_SHA = 'faeede05e5a58bce8c5226c7f49c6d745c2b7b346dfb085cbeff3a478e2506be'
ROOT = '/workspace/hw3-locomo-baselines-v2'
ENGINE_CONFIG = '96c2bb7c0dd3d422b054e85603605ea4921a2f81a80e30030c91f07f1e141c89'
FORMULA_CONFIG = '7a3348fa809f497ebbc683460d20d340bf2417ed2cda59a6e9cc8897a8eee378'
FORMULA_SHA = '4b37d38ff8c0274f5fc2f5c92e7b257da2cd7f18b7865ede5dcd7f9f241c3a6a'
REMOTE_FILES = {
    'old_status': ROOT+'/artifacts/locomo-baselines-v2/status.json',
    'engine_status': ROOT+'/artifacts/fulltext-locomo-recovery-v1/status.json',
    'engine_results': ROOT+'/artifacts/fulltext-locomo-recovery-v1/results.json',
    'once_formula': ROOT+'/artifacts/fulltext-locomo-once-v1/formula-plan.json',
    'once_execution': ROOT+'/artifacts/fulltext-locomo-once-v1/execution-plan.json',
    'once_results': ROOT+'/artifacts/fulltext-locomo-once-v1/results.json',
    'once_status': ROOT+'/artifacts/fulltext-locomo-once-v1/status.json',
}

class BindingError(RuntimeError):pass

def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def file_bytes(path):
    path=Path(path)
    if not path.is_absolute() or '..' in path.parts or any(p in {'.secrets','.ssh','.env','Ideas'} for p in path.parts):
        raise BindingError('Explicit normalized non-credential local metadata path required')
    for part in [*reversed(path.parents),path]:
        if stat.S_ISLNK(part.lstat().st_mode):raise BindingError('Local metadata symlink refused')
    if not stat.S_ISREG(path.lstat().st_mode):raise BindingError('Local metadata must be a regular file')
    return path.read_bytes()

def read_record(record, remote=None):
    if remote is not None and record.get('remote_path')!=remote:raise BindingError('Exact remote source identity required')
    raw=file_bytes(record['path']);digest=hashlib.sha256(raw).hexdigest()
    if record.get('sha256')!=digest or type(record.get('bytes')) is not int or record['bytes']!=len(raw):
        raise BindingError('Local readback byte SHA/size does not match source receipt')
    return json.loads(raw),{**record,'sha256':digest,'bytes':len(raw)}

def load_helper():
    path=PROJECT/'reproduction/audits/prepare_locomo_final_backup.py'
    if hashlib.sha256(file_bytes(path)).hexdigest()!=HELPER_SHA:raise BindingError('Frozen final backup helper changed')
    spec=importlib.util.spec_from_file_location('_locked_final_backup_for_local_binding',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def plan_identity(plan):
    if canonical(plan['protocol'])!=plan['config_hash'] or canonical({k:v for k,v in plan.items() if k!='plan_hash'})!=plan['plan_hash']:
        raise BindingError('Actual formula/execution canonical identity mismatch')

def build_draft(index, template_path=None):
    if index.get('schema_version')!=1 or set(index.get('files',{}))!=set(REMOTE_FILES):
        raise BindingError('All seven exact final source metadata files are required')
    template_path=template_path or PROJECT/'artifacts/reproduction/locomo-baselines-preparation/backup/locomo-final-source-plan-template.json'
    raw=file_bytes(template_path)
    if hashlib.sha256(raw).hexdigest()!=TEMPLATE_SHA:raise BindingError('Unchanged reviewed507c NOT_READY template required')
    plan=json.loads(raw);values={};receipts={}
    for name,remote in REMOTE_FILES.items():values[name],receipts[name]=read_record(index['files'][name],remote)
    proof,proof_receipt=read_record(index['strict_proof'])
    expected_proof={
        'schema_version':1,'status':'passed_zero_API_final_strict_readback','model_requests_sent':0,
        'engine_saved_result_file_SHA256':receipts['engine_results']['sha256'],
        'engine_collector_canonical_SHA256':canonical(values['engine_results']),
        'combined_saved_result_file_SHA256':receipts['once_results']['sha256'],
        'combined_collector_canonical_SHA256':canonical(values['once_results']),
        'all_recorded_controllers_and_workers_dead':True,
        'all_selected_global_and_pacer_SQLite_closed_no_sidecars':True,
        'all_frozen_experiment_source_SHA_verified':True,'old_failed_workflow_preserved':True,
        'old_unknown_nusd_preserved':15124200,'new_engine_unknown_nusd':0,'new_engine_reserved_nusd':0,
        'new_once_unknown_nusd':0,'new_once_reserved_nusd':0}
    if any(proof.get(k)!=v or type(proof.get(k)) is not type(v) for k,v in expected_proof.items()):
        raise BindingError('Actual zero-API strict/dead-PID/closed-SQL/source proof is missing or mismatched')
    old,engine_state,engine=values['old_status'],values['engine_status'],values['engine_results']
    once_state,formula,execution,combined=values['once_status'],values['once_formula'],values['once_execution'],values['once_results']
    if (old.get('status')!='infra_failure' or old.get('active_jobs')
            or old.get('workflow_hash')!='3cc089dc35160f960d6e1519ac37c81119376f4216d51ac34b09311c40a53a3c'):
        raise BindingError('Original failed workflow must remain failed and inactive')
    if (engine_state.get('status')!='selected_complete_unknown_question_pending' or engine_state.get('config_hash')!=ENGINE_CONFIG
            or engine_state.get('active_jobs') or set(engine_state.get('jobs',{}))!={f'h{i:02d}' for i in range(1,10)}
            or any(j.get('status')!='complete' or j.get('returncode')!=0 for j in engine_state['jobs'].values())):
        raise BindingError('Actual immutable1297 engine has not reached its real1539 terminal state')
    plan_identity(formula);plan_identity(execution)
    if receipts['once_formula']['sha256']!=FORMULA_SHA or formula['config_hash']!=FORMULA_CONFIG:
        raise BindingError('Actual reviewed once formula differs from4b37/7a3348')
    efee=engine.get('budget_carry',{}).get('new_actual_nusd');fee=combined.get('once_actual_nusd')
    if type(efee) is not int or efee<=0 or type(fee) is not int or not 0<fee<=46662600:
        raise BindingError('Actual separate engine-only and once-only settled fees required')
    ep=execution['protocol'];pred=ep['predecessor_proof'];factory=ep['factory_validation'];budget=ep['budget']
    remaining=15000000000-381222450-efee
    if (pred['results_sha256']!=receipts['engine_results']['sha256'] or pred['strict_result_canonical_sha256']!=canonical(engine)
            or pred['engine_new_actual_nusd']!=efee or budget['cap_nusd']!=min(remaining,46662600)
            or remaining<46662600 or factory['status']!='mechanically_validated_by_independently_reviewed_factory'
            or factory['future_independent_human_or_agent_actual_readback_review_claimed'] is not False):
        raise BindingError('Actual deterministic factory predecessor/cumulative budget binding mismatch')
    if (once_state.get('status')!='complete' or once_state.get('actual_new_API_requests')!=2
            or once_state.get('config_hash')!=execution['config_hash'] or once_state.get('formula_config_hash')!=formula['config_hash']
            or once_state.get('results_sha256')!=receipts['once_results']['sha256']
            or once_state.get('predecessor_results_sha256')!=receipts['engine_results']['sha256']
            or once_state.get('actual_execution_binding_sha256')!=receipts['once_execution']['sha256']):
        raise BindingError('Actual authorized once status does not bind its real two-call final results')
    helper=load_helper()
    plan['old_v2_gate']['status_sha256']=receipts['old_status']['sha256']
    plan['FullText_recovery_gate'].update(results_sha256=receipts['engine_results']['sha256'],new_actual_nusd=efee)
    helper.ENGINE._result_semantics(engine,plan['FullText_recovery_gate'])
    plan['engine_scientific_identity'].update(FullText_actual_completed_QA_pending_final_readback=1539,
        FullText_actual_successful_requests_pending_final_readback=3078)
    gate=plan['once_gate'];gate.update(formula_sha256=receipts['once_formula']['sha256'],formula_config_hash=formula['config_hash'],
        execution_sha256=receipts['once_execution']['sha256'],execution_config_hash=execution['config_hash'],
        results_sha256=receipts['once_results']['sha256'],status_sha256=receipts['once_status']['sha256'],
        cap_nusd=budget['cap_nusd'],actual_nusd=fee)
    helper._final_semantics(combined,plan)
    plan['scientific_identity'].update(FullText_actual_QA=1540,FullText_actual_judged=1540,
        FullText_actual_successful_requests=3080,FullText_all_attempt_records=3081,
        FullText_preserved_unknown_attempts=1,FullText_scientific_complete=True,
        FullText_final_execution_config_hash=execution['config_hash'])
    # These are actual metadata facts, not source-plan approval. Keep both
    # approval gates false until a separate independent final-scope review.
    for flags in (plan['final_binding'],plan['engine_final_binding']):
        flags['parent_reviewed']=False;flags['review_evidence']=[]
    plan['final_binding']['strict_final1540_readback_bound']=False
    plan['engine_final_binding']['available_strict_readback_bound']=False
    plan.update(status='DRAFT_ACTUAL_FINAL_METADATA_BOUND_NOT_READY_SCOPE_REVIEW_PENDING',
        bound_at_utc=datetime.now(timezone.utc).isoformat(),
        local_actual_final_binding_evidence={'files':receipts,'strict_proof':proof_receipt,
            'strict_proof_canonical_SHA256':canonical(proof),'remote_actions':0,'model_requests':0,
            'readiness_approval_claimed':False})
    plan['readiness_limitations']=['All final metadata above comes from exact actual readback plus a separately saved zero-API strict proof. This is still a DRAFT, not approval for source enumeration or an archive.','Independent final scope review must verify exact sourceplan/helper SHA, actual quiescence, physical source types and closedSQLite. Only then may root set the existing readiness booleans and review references.','No existing source/helper/template/ledger/request/response has been modified by this local binder; all earlier unknown fees remain.']
    helper.validate_plan(plan,require_ready=False)
    try:helper.validate_plan(plan)
    except helper.ScopeError:pass
    else:raise BindingError('Binder must never produce an executable ready plan')
    return plan

def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--inputs',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args(argv)
    allowed=PROJECT/'artifacts/reproduction/locomo-baselines-preparation/backup'
    if not args.output.is_absolute() or not args.output.is_relative_to(allowed):raise BindingError('New local backup-metadata output path required')
    index=json.loads(file_bytes(args.inputs));plan=build_draft(index)
    data=(json.dumps(plan,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    with args.output.open('xb') as handle:handle.write(data)
    print(json.dumps({'status':'local_DRAFT_bound_NOT_READY_no_enum','output':str(args.output),
        'output_SHA256':hashlib.sha256(data).hexdigest(),'API_requests':0,'remote_actions':0,
        'old_unknown_nusd_preserved':15124200,'FullText_actual_QA':1540,'Stop_allowed':False}))
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status':'refused','error_type':type(error).__name__,'reason':str(error)}),file=sys.stderr)
        raise SystemExit(1)
