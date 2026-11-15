#!/usr/bin/env python3
"""Map two actual LOCAL read-only proof schemas into the binder contract.

The mapper runs no remote collector. Each positive output field is checked
against an existing strict collector proof and/or an actual quiescence audit;
its source files and transitive engine-check basis are preserved explicitly.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).absolute().parent))
import bind_locomo_final_source_plan as binder


def checked(value, condition, message):
    if not condition:raise binder.BindingError(message)
    return value


def adapt(strict_path,quiescence_path):
    sr=binder.file_bytes(strict_path);qr=binder.file_bytes(quiescence_path)
    strict=json.loads(sr);quiet=json.loads(qr)
    checked(None,strict.get('audit_model_requests')==0 and strict.get('remote_mutations')==0
        and quiet.get('model_requests_sent')==0 and quiet.get('remote_mutations')==0,
        'Both original proofs must explicitly record zero model/remote mutations')
    checked(None,strict.get('strict_saved_equals_actual_canonical') is True,
        'Genuine strict collector equality proof required, not a status snapshot')
    rows={r['path']:r for r in strict['files']}
    checked(None,len(rows)==len(strict['files']),'Duplicate raw remote metadata readback identity')
    # Independently recheck every exact metadata payload returned by the
    # transport, not only the seven files selected for binding.
    for remote,row in rows.items():
        binder.read_record({'path':row['local_path'],'remote_path':remote,'sha256':row['sha256'],'bytes':row['bytes']},remote)
    values={};files={}
    for alias,remote in binder.REMOTE_FILES.items():
        row=rows[remote]
        info={'path':row['local_path'],'remote_path':remote,'sha256':row['sha256'],'bytes':row['bytes']}
        values[alias],files[alias]=binder.read_record(info,remote)
    engine=values['engine_results'];execution=values['once_execution'];combined=values['once_results']
    checked(None,binder.canonical(combined)==strict['strict_result_canonical_sha256'],
        'Actual combined result is not the actual reexecuted collector output')
    for key,expected in {'actual_QA':1540,'actual_judged':1540,'API_successful_requests':3080,
        'all_attempts_API_attempt_records':3081,'all_attempts_API_unknown_requests':1,
        'all_attempts_API_in_flight_requests':0,'billing_all_attempts_settled':False}.items():
        checked(None,strict.get(key)==expected and type(strict.get(key)) is type(expected),
            'Strict proof full1540 request/fee facts differ')
    checked(None,strict['budget_carry']==combined['budget_carry'],'Saved and recomputed cumulative fee carry differ')
    # a9fe.collect_combined actually calls core.collect_recovery on the engine,
    # then checks this predecessor canonical SHA before validating the newpair.
    # Thus this is an explicitly TRANSITIVE actual engine-recompute proof, not
    # an invented claim of a separate second remote collector invocation.
    pred=execution['protocol']['predecessor_proof']
    checked(None,pred['strict_result_canonical_sha256']==binder.canonical(engine)
        and pred['results_sha256']==files['engine_results']['sha256'],
        'Actual engine nested-collector canonical proof differs')
    formula=values['once_formula']
    expected_sources={**formula['protocol']['base_source_sha256'],**formula['protocol']['source_sha256']}
    checked(None,quiet.get('all_frozen_experiment_source_SHA_verified') is True
        and set(quiet['source_SHA256'])==set(expected_sources),
        'Actual full11-source verification must be present')
    for name,digest in expected_sources.items():
        mapping=quiet['source_SHA256'][name]
        expected={binder.ROOT+'/reproduction/'+name,
            binder.ROOT+'/artifacts/fulltext-locomo-once-v1/implementation/'+name}
        checked(None,set(mapping)==expected and set(mapping.values())=={digest},
            'Actual root and once implementation source hashes differ')
    checked(None,quiet.get('all_recorded_controllers_workers_and_request_owners_dead') is True,
        'Actual complete dead-PID check required')
    required_pids=set()
    for alias in ('old_status','engine_status','once_status'):
        value=values[alias];required_pids.add(value['controller_pid'])
        required_pids.update(j['pid'] for j in value.get('jobs',{}).values() if 'pid' in j)
    old0='/workspace/hw3-locomo-baselines/artifacts/locomo-baselines-v1/status.json'
    row=rows[old0];old0_value,_=binder.read_record({'path':row['local_path'],'remote_path':old0,'sha256':row['sha256'],'bytes':row['bytes']},old0)
    required_pids.add(old0_value['controller_pid'])
    checked(None,required_pids.issubset(set(quiet['checked_PIDs'])),'Some actual source controllers/workers were not checked dead')
    for alias in ('old_status','engine_status','once_status'):
        checked(None,quiet['status_file_SHA256'][binder.REMOTE_FILES[alias]]==files[alias]['sha256'],
            'Quiescence audit status bytes differ from final exact readback')
    phases=[binder.ROOT+'/artifacts/locomo-baselines-v2/'+name for name in ('naiverag-gpt-locomo-v1','fulltext-gpt-locomo-v1')]
    phases += [binder.ROOT+'/artifacts/'+name for name in ('fulltext-locomo-recovery-v1','fulltext-locomo-once-v1')]
    expected_sql={phase+'/'+name for phase in phases for name in ('global_api_budget.sqlite','qa_pacer.sqlite')}
    checked(None,quiet.get('all_selected_global_and_pacer_SQLite_closed_no_sidecars') is True
        and set(quiet['closed_SQL_files'])==expected_sql,'Actual eight closed ledger/pacer checks required')
    old=quiet['ledgers'][phases[1]];em=quiet['ledgers'][phases[2]]['metadata'];om=quiet['ledgers'][phases[3]]['metadata']
    unknown=old['unknown_entries']
    checked(None,quiet.get('old_failed_workflow_preserved') is True
        and values['old_status']['status']=='infra_failure' and quiet.get('old_unknown_nusd_preserved')==15124200
        and old['metadata']['unknown_nusd']==15124200 and old['metadata']['spent_nusd']==366098250
        and old['metadata']['hard_stop_reason']=='UnknownCharge' and len(unknown)==1
        and unknown[0]['id']=='a92da28b831b40e0a8813cefccc9a2d5' and unknown[0]['reserved_nusd']==15124200
        and unknown[0]['status']=='unknown' and unknown[0]['actual_nusd'] is None,
        'Actual original failure and unknown fee evidence must remain')
    checked(None,em['unknown_nusd']==em['reserved_nusd']==om['unknown_nusd']==om['reserved_nusd']==0
        and em['hard_stop_reason'] is None and om['hard_stop_reason'] is None
        and em['spent_nusd']==engine['budget_carry']['new_actual_nusd']
        and om['spent_nusd']==combined['once_actual_nusd'],
        'New settled fees/zero-uncertainty facts differ')
    proof={'schema_version':1,'status':'passed_zero_API_final_strict_readback','model_requests_sent':strict['audit_model_requests'],
        'engine_saved_result_file_SHA256':files['engine_results']['sha256'],
        'engine_collector_canonical_SHA256':pred['strict_result_canonical_sha256'],
        'combined_saved_result_file_SHA256':files['once_results']['sha256'],
        'combined_collector_canonical_SHA256':strict['strict_result_canonical_sha256'],
        'all_recorded_controllers_and_workers_dead':quiet['all_recorded_controllers_workers_and_request_owners_dead'],
        'all_selected_global_and_pacer_SQLite_closed_no_sidecars':quiet['all_selected_global_and_pacer_SQLite_closed_no_sidecars'],
        'all_frozen_experiment_source_SHA_verified':quiet['all_frozen_experiment_source_SHA_verified'],
        'old_failed_workflow_preserved':quiet['old_failed_workflow_preserved'],
        'old_unknown_nusd_preserved':quiet['old_unknown_nusd_preserved'],
        'new_engine_unknown_nusd':em['unknown_nusd'],'new_engine_reserved_nusd':em['reserved_nusd'],
        'new_once_unknown_nusd':om['unknown_nusd'],'new_once_reserved_nusd':om['reserved_nusd'],
        'source_proofs':{'strict_readback':{'path':str(strict_path),'sha256':hashlib.sha256(sr).hexdigest(),'bytes':len(sr)},
            'independent_quiescence_source_budget':{'path':str(quiescence_path),'sha256':hashlib.sha256(qr).hexdigest(),'bytes':len(qr)}},
        'engine_recompute_provenance':'Transitive actual nested core.collect_recovery inside the actual a9fe collect_combined(require_complete=True); canonical equality checked against execution.predecessor_proof and saved exact engine result. No extra remote collector is claimed.',
        'exact_metadata_files_independently_byte_verified':len(rows),
        'adapter_execution':{'remote_actions':0,'model_requests':0,'new_runtime_verification_claimed':False}}
    return proof,{'schema_version':1,'files':files}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--strict-readback',type=Path,required=True);p.add_argument('--quiescence-proof',type=Path,required=True)
    p.add_argument('--proof-output',type=Path,required=True);p.add_argument('--inputs-output',type=Path,required=True)
    args=p.parse_args(argv)
    proof,index=adapt(args.strict_readback,args.quiescence_proof)
    raw=(json.dumps(proof,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    index['strict_proof']={'path':str(args.proof_output),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    with args.proof_output.open('xb') as handle:handle.write(raw)
    data=(json.dumps(index,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    with args.inputs_output.open('xb') as handle:handle.write(data)
    print(json.dumps({'status':'adapted_actual_LOCAL_proofs_no_runtime_or_remote_actions',
        'normalized_proof_SHA256':hashlib.sha256(raw).hexdigest(),'inputs_SHA256':hashlib.sha256(data).hexdigest(),'model_requests':0,'remote_actions':0}))
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status':'refused','error_type':type(error).__name__,'reason':str(error)}),file=sys.stderr)
        raise SystemExit(1)
