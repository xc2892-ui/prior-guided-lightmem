"""Local-only checks of final four-tree completion and fee-preservation gates."""
import copy
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('final_backup_under_test',ROOT/'reproduction/audits/prepare_locomo_final_backup.py')
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)
TEMPLATE=ROOT/'artifacts/reproduction/locomo-baselines-preparation/backup/locomo-final-source-plan-template.json'

def template():return json.loads(TEMPLATE.read_text())

def ready():
    p=template(); e=p['FullText_recovery_gate']; g=p['once_gate']
    e.update(results_sha256='e'*64,new_actual_nusd=1_000_000_000)
    p['old_v2_gate']['status_sha256']='d'*64
    p['engine_final_binding'].update(available_strict_readback_bound=True,parent_reviewed=True,review_evidence=['actual-engine-final-review.json'])
    p['engine_scientific_identity'].update(FullText_actual_completed_QA_pending_final_readback=1539,FullText_actual_successful_requests_pending_final_readback=3078)
    g.update(formula_sha256='f'*64,formula_config_hash='a'*64,execution_sha256='b'*64,
        execution_config_hash='c'*64,results_sha256='d'*64,status_sha256='e'*64,actual_nusd=2_000_000,cap_nusd=M.ONCE_CAP)
    p['final_binding'].update(strict_final1540_readback_bound=True,parent_reviewed=True,review_evidence=['actual-final-review.json'])
    p['scientific_identity'].update(FullText_actual_QA=1540,FullText_actual_judged=1540,FullText_actual_successful_requests=3080,
        FullText_all_attempt_records=3081,FullText_preserved_unknown_attempts=1,FullText_scientific_complete=True,
        FullText_final_execution_config_hash=g['execution_config_hash'])
    return p

def result():
    p=ready(); g=p['once_gate']; efee=p['FullText_recovery_gate']['new_actual_nusd'];fee=g['actual_nusd']
    r={'method':'FullText','benchmark':'LoCoMo','config_hash':g['execution_config_hash'],
        'recovery_cohort_config_hash':g['execution_config_hash'],'predecessor1539_config_hash':M.ENGINE_CONFIG,
        'formula_config_hash':g['formula_config_hash'],'complete':True,'full_complete':True,
        'available_coverage_complete':True,'actual_QA':1540,'actual_judged':1540,'final_fixed_denominator':1540,
        'selected_target':1540,'API_successful_requests':3080,'all_attempts_API_attempt_records':3081,
        'all_attempts_API_unknown_requests':1,'all_attempts_API_in_flight_requests':0,'billing_all_attempts_settled':False,
        'API_actual_nusd':366098250+efee+fee,'all_attempts_API_committed_nusd':381222450+efee+fee,
        'explicit_user_authorization_sha256':M.AUTH_SHA,'once_actual_nusd':fee,'once_successful_requests':2,
        'original_failed_workflow_relabelled_complete':False,'unknown_original_attempt_preserved':True,
        'strict_all1540_identity_source_payload_and_fee_chain_verified':True,'strict_raw_and_store_verification':True,
        'local_global_usage_cost_payload_and_score_chain_verified':True,'pending_user_decision_ids':[],'missing_ids':[],
        'memory_construction_LLM_calls':0,'memory_construction_LLM_tokens':0,
        'QA_pacer':{'interval_seconds':10,'admitted':1543},
        'completed_question_ids':['fixture:'+str(i) for i in range(1539)]+['conv-42:43'],
        'budget_carry':{'old_actual_nusd':366098250,'old_unknown_committed_nusd':15124200,'old_committed_nusd':381222450,
            'engine_new_actual_nusd':efee,'successor_cap_nusd':M.ONCE_CAP,'successor_actual_nusd':fee,
            'total_known_actual_nusd':366098250+efee+fee,'total_committed_nusd':381222450+efee+fee,'original_cap_nusd':15000000000}}
    return r,p

class FinalBackupTests(unittest.TestCase):
    def test_inspection_only_template_structure(self):M.validate_plan(template(),require_ready=False)

    def test_four_entrypoints_reject_NOT_READY_before_discovery(self):
        with patch.object(M.SHARED,'enumerate_sources',side_effect=AssertionError('discovery reached')):
            for f in [lambda:M.verify_gates(template()),lambda:M.enumerate_sources(template(),'a'*64),lambda:M.verify_sources(template(),{}),lambda:M.pack_stdout(template(),{},io.BytesIO())]:
                with self.subTest(f=f):
                    with self.assertRaises(M.ScopeError):f()

    def test_genuine_ready_structure_and_three_tree_projection(self):
        p=ready();M.validate_plan(p);projection=M.engine_projection(p);M.ENGINE.validate_plan(projection)
        self.assertEqual(len(projection['trees']),3);self.assertEqual(projection['FullText_recovery_gate']['selected_target'],1539)
        self.assertFalse(projection['final_binding']['FullText_scientific_complete'])

    def test_engine_still_partial_cannot_be_relabelled_complete(self):
        p=ready();p['engine_final_binding']['FullText_scientific_complete']=True
        with self.assertRaises(M.ScopeError):M.validate_plan(p)

    def test_1539_or_missing_final_proof_cannot_be_final_manifest(self):
        for key,value in [('FullText_actual_QA',1539),('FullText_actual_successful_requests',3078),('FullText_scientific_complete',False),('FullText_preserved_unknown_attempts',0)]:
            p=ready();p['scientific_identity'][key]=value
            with self.subTest(key=key):
                with self.assertRaises(M.ScopeError):M.validate_plan(p)

    def test_exact_authorization_request_source_and_cap_required(self):
        for key,value in [('authorization_sha256','0'*64),('source_sha256','1'*64),('original_unknown_request_sha256','2'*64),('required_reservation_nusd',15000000000)]:
            p=template();p['once_gate'][key]=value
            with self.subTest(key=key):
                with self.assertRaises(M.ScopeError):M.validate_plan(p,require_ready=False)
        p=ready();p['once_gate']['cap_nusd']=15000000000
        with self.assertRaises(M.ScopeError):M.validate_plan(p)

    def test_scope_cannot_drop_tree_source_test_or_public_runtime(self):
        for key in ['trees','files','identity_files','runtime_python_allowlist']:
            p=template()
            if isinstance(p[key],dict):p[key].pop(next(iter(p[key])))
            else:p[key].pop()
            with self.subTest(key=key):
                with self.assertRaises(M.ScopeError):M.validate_plan(p,require_ready=False)

    def test_actual_future_SHA_and_fee_required(self):
        for key,value in [('execution_sha256',None),('results_sha256',None),('actual_nusd',None),('actual_nusd',M.ONCE_CAP+1)]:
            p=ready();p['once_gate'][key]=value
            with self.subTest(key=key,value=value):
                with self.assertRaises(M.ScopeError):M.validate_plan(p)

    def test_ready_gate_reaches_collector_through_actual_factory_proof_join(self):
        # Exercise the complete gate control path with fake closed evidence and
        # a fake collector, not merely the final-result semantic subfunction.
        # No network, inference, real source discovery or remote PID probes.
        r,p=result();g=p['once_gate'];engine=p['FullText_recovery_gate'];phase=Path(g['phase_root'])
        state={'status':'complete','config_hash':g['execution_config_hash'],
            'formula_config_hash':g['formula_config_hash'],'actual_new_API_requests':2,
            'results_sha256':g['results_sha256'],'controller_pid':101,'active_jobs':[]}
        worker={'status':'complete','config_hash':g['execution_config_hash'],'pid':101}
        formula={'config_hash':g['formula_config_hash'],'protocol':{'root':M.ROOT}}
        execution={'config_hash':g['execution_config_hash'],'protocol':{
            'predecessor_proof':{'results_sha256':engine['results_sha256'],'engine_new_actual_nusd':engine['new_actual_nusd']},
            'budget':{'cap_nusd':M.ONCE_CAP},'factory_validation':{
                'status':'mechanically_validated_by_independently_reviewed_factory',
                'future_independent_human_or_agent_actual_readback_review_claimed':False}}}
        values={str(phase/'status.json'):state,str(phase/'jobs/once-q43/status.json'):worker,
            g['formula_file']:formula,g['execution_file']:execution,g['results_file']:r}
        rows={row['path']:row for row in p['identity_files']}
        seen=[]
        def filehash(path):
            row=rows[str(path)];return row['sha256'],row.get('bytes',0),[]
        def collect(value,*,require_complete=False):
            seen.append(require_complete);return copy.deepcopy(r)
        core=SimpleNamespace(load_base=lambda *_:SimpleNamespace(official=SimpleNamespace(no_network=nullcontext)))
        def load(mod):
            mod.verify_formula=lambda _:(core,{'protocol':{'base_source_sha256':{}}})
            mod.collect_combined=collect
        spec=SimpleNamespace(loader=SimpleNamespace(exec_module=load))
        with ExitStack() as patches:
            prior=patches.enter_context(patch.object(M.ENGINE,'verify_gates',return_value={}))
            patches.enter_context(patch.object(M.SHARED,'check_path'))
            patches.enter_context(patch.object(M,'hash_regular',side_effect=filehash))
            patches.enter_context(patch.object(M.ENGINE,'_json',side_effect=lambda _,path,digest=None:copy.deepcopy(values[str(path)])))
            patches.enter_context(patch.object(M.ENGINE,'_dead_status_jobs'))
            patches.enter_context(patch.object(M.ENGINE.LEGACY,'_dead'))
            patches.enter_context(patch.object(M.ENGINE,'_require_closed_phase_sql'))
            patches.enter_context(patch.object(M.importlib.util,'spec_from_file_location',return_value=spec))
            patches.enter_context(patch.object(M.importlib.util,'module_from_spec',return_value=SimpleNamespace()))
            proof=M.verify_gates(p)
            self.assertTrue(proof['both_LoCoMo_methods_scientific_complete'])
            self.assertEqual(seen,[True]);self.assertEqual(len(prior.call_args.args[0]['trees']),3)
            execution['protocol']['predecessor_proof']['engine_new_actual_nusd']+=1
            with self.assertRaises(M.ScopeError):M.verify_gates(p)

    def test_true_final_semantics(self):
        r,p=result();M._final_semantics(r,p)

    def test_successes_attempts_unknown_and_primary1540_distinct(self):
        for key,value in [('actual_QA',1539),('API_successful_requests',3081),('all_attempts_API_attempt_records',3080),('all_attempts_API_unknown_requests',0),('billing_all_attempts_settled',True),('original_failed_workflow_relabelled_complete',True)]:
            r,p=result();r[key]=value
            with self.subTest(key=key):
                with self.assertRaises(M.ScopeError):M._final_semantics(r,p)

    def test_budget_carry_and_actual1543_pacing_not_reset(self):
        r,p=result();r['budget_carry']['old_unknown_committed_nusd']=0
        with self.assertRaises(M.ScopeError):M._final_semantics(r,p)
        r,p=result();r['QA_pacer']['admitted']=1540
        with self.assertRaises(M.ScopeError):M._final_semantics(r,p)

    def test_actual_q43_and_unique1540_ids_required(self):
        r,p=result();r['completed_question_ids'][-1]='not-q43'
        with self.assertRaises(M.ScopeError):M._final_semantics(r,p)
        r,p=result();r['completed_question_ids'][1]=r['completed_question_ids'][0]
        with self.assertRaises(M.ScopeError):M._final_semantics(r,p)

    def test_manifest_is_completion_evidence_not_Stop_permission(self):
        M._manifest_semantics(ready(),{'both_LoCoMo_methods_scientific_complete':True,'Stop_allowed_by_helper':False})
        for v in [{},{'both_LoCoMo_methods_scientific_complete':False,'Stop_allowed_by_helper':False},{'both_LoCoMo_methods_scientific_complete':True,'Stop_allowed_by_helper':True}]:
            with self.assertRaises(M.ScopeError):M._manifest_semantics(ready(),v)

if __name__=='__main__':unittest.main()
