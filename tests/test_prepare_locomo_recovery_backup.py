"""No-network local tests of recovery evidence gates, not experiment results."""
import copy
from contextlib import contextmanager
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('recovery_backup_under_test', ROOT/'reproduction/audits/prepare_locomo_recovery_backup.py')
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)
TEMPLATE = ROOT/'artifacts/reproduction/locomo-baselines-preparation/backup/locomo-recovery-source-plan-template.json'


def template():
    return json.loads(TEMPLATE.read_text())


def ready(selected=1539):
    p = template(); g = p['FullText_recovery_gate']
    g.update(config_hash='a'*64, plan_sha256='b'*64, results_sha256='c'*64, selected_target=selected, new_actual_nusd=1_000_000_000)
    p['old_v2_gate']['status_sha256'] = 'd'*64
    p['scientific_identity'].update(FullText_selected_QA_target=selected,
        FullText_actual_completed_QA_pending_final_readback=selected,
        FullText_actual_successful_requests_pending_final_readback=484+2*(selected-242))
    p['scientific_identity']['method_config_hashes']['FullText_new_recovery']=g['config_hash']
    p['final_binding'].update(available_strict_readback_bound=True, parent_reviewed=True,
        FullText_scientific_complete=selected==1540, review_evidence=['independent-final-review.json'])
    return p


def result(selected=1539):
    g = ready(selected)['FullText_recovery_gate']; new = selected-242; full=selected==1540
    value = {'method':'FullText','benchmark':'LoCoMo','config_hash':g['config_hash'],
        'original_reference_config_hash':M.OLD_FULL_CONFIG,'complete':full,'full_complete':full,
        'available_coverage_complete':True,'strict_verified_available_coverage':True,
        'strict_raw_and_store_verification':True,'local_global_usage_cost_payload_and_score_chain_verified':True,
        'final_fixed_denominator':1540,'selected_target':selected,'actual_QA':selected,'actual_judged':selected,
        'pending_user_decision_ids':[] if full else [M.UNKNOWN_QID],'missing_ids':[],
        'unknown_original_attempt_preserved':True,'all_attempts_API_unknown_requests':1,
        'all_attempts_API_in_flight_requests':0,'API_successful_requests':484+2*new,
        'all_attempts_API_attempt_records':485+2*new,'API_actual_nusd':M.OLD_ACTUAL+g['new_actual_nusd'],
        'all_attempts_API_committed_nusd':M.OLD_COMMIT+g['new_actual_nusd'],
        'billing_all_attempts_settled':False,'memory_construction_LLM_calls':0,'memory_construction_LLM_tokens':0,
        'completed_question_ids':['fixture:'+str(i) for i in range(selected)], 'correct':0,
        'accuracy':0.0 if full else None,'accuracy_percent':0.0 if full else None,
        'QA_pacer':{'interval_seconds':10,'admitted':245+new},
        'by_category':{str(k):{'target_denominator':n,'judged':n-(1 if k==2 and not full else 0),'correct':0} for k,n in [(1,282),(2,321),(3,96),(4,841)]},
        'budget_carry':{'old_actual_nusd':M.OLD_ACTUAL,'old_unknown_committed_nusd':M.OLD_UNKNOWN,
            'old_committed_nusd':M.OLD_COMMIT,'new_cap_nusd':M.NEW_CAP,'new_actual_nusd':g['new_actual_nusd'],
            'total_known_actual_nusd':M.OLD_ACTUAL+g['new_actual_nusd'],
            'total_committed_nusd':M.OLD_COMMIT+g['new_actual_nusd'],'original_cap_nusd':15000000000}}
    return value, g


class RecoveryBackupTests(unittest.TestCase):
    def test_template_inspect_structure_only(self):
        M.validate_plan(template(),require_ready=False)

    def test_all_four_execution_paths_reject_template_before_discovery(self):
        with patch.object(M.SHARED,'enumerate_sources',side_effect=AssertionError('discovery reached')):
            for action in [lambda:M.verify_gates(template()),lambda:M.enumerate_sources(template(),'a'*64),
                    lambda:M.verify_sources(template(),{}),lambda:M.pack_stdout(template(),{},io.BytesIO())]:
                with self.subTest(action=action):
                    with self.assertRaises(M.ScopeError):action()

    def test_ready_full_and_partial_structures(self):
        M.validate_plan(ready()); M.validate_plan(ready(1540))

    def test_partial_cannot_claim_full_or_stop(self):
        for key,value in [('FullText_scientific_complete',True),('Stop_allowed_by_helper',True)]:
            p=ready();p['final_binding'][key]=value
            with self.subTest(key=key):
                with self.assertRaises(M.ScopeError):M.validate_plan(p)

    def test_root_runtime_or_source_scope_cannot_change(self):
        for field in ['allowed_roots','excluded_roots','runtime_python_allowlist','identity_files','files']:
            p=template()
            if isinstance(p[field],dict):p[field].pop(next(iter(p[field])))
            else:p[field].pop(0)
            with self.subTest(field=field):
                with self.assertRaises(M.ScopeError):M.validate_plan(p,require_ready=False)

    def test_prerequisite_proofs_mandatory(self):
        p=template();p['prerequisite_gates'].pop()
        with self.assertRaises(M.ScopeError):M.validate_plan(p,require_ready=False)

    def test_budget_cannot_reset_or_unknown_be_removed(self):
        for key,value in [('old_unknown_nusd',0),('new_cap_nusd',15000000000),('old_committed_nusd',M.OLD_ACTUAL)]:
            p=template();p['FullText_recovery_gate'][key]=value
            with self.subTest(key=key):
                with self.assertRaises(M.ScopeError):M.validate_plan(p,require_ready=False)

    def test_no_fake_old_complete_workflow(self):
        p=template();p['old_v2_gate']['terminal_status']='complete'
        with self.assertRaises(M.ScopeError):M.validate_plan(p,require_ready=False)

    def test_genuine_partial_and_full_semantic_shapes(self):
        for selected in (1539,1540):
            value,g=result(selected);M._result_semantics(value,g)

    def test_partial_primary_accuracy_and_duplicate_ids_rejected(self):
        value,g=result();value['accuracy']=0.0
        with self.assertRaises(M.ScopeError):M._result_semantics(value,g)
        value,g=result();value['completed_question_ids'][1]=value['completed_question_ids'][0]
        with self.assertRaises(M.ScopeError):M._result_semantics(value,g)

    def test_original_unknown_and_success_attempt_split_required(self):
        for key,v in [('all_attempts_API_unknown_requests',0),('billing_all_attempts_settled',True),
                ('all_attempts_API_attempt_records',3078),('API_successful_requests',3080)]:
            value,g=result();value[key]=v
            with self.subTest(key=key):
                with self.assertRaises(M.ScopeError):M._result_semantics(value,g)

    def test_pacer_must_count_carried_attempt_admissions(self):
        value,g=result();value['QA_pacer']['admitted']=1540
        with self.assertRaises(M.ScopeError):M._result_semantics(value,g)

    def test_manifest_metadata_cannot_promote_partial_or_authorize_stop(self):
        p=ready();M._manifest_semantics(p,{'FullText_scientific_complete':False,'Stop_allowed_by_helper':False})
        for value in [{'FullText_scientific_complete':True,'Stop_allowed_by_helper':False},
                {'FullText_scientific_complete':False,'Stop_allowed_by_helper':True}, {}]:
            with self.subTest(value=value):
                with self.assertRaises(M.ScopeError):M._manifest_semantics(p,value)

    def test_new_and_old_phase_require_both_SQLite_sources_closed(self):
        calls=[]
        class DB:
            def execute(self,sql):
                self.sql=sql;return self
            def fetchone(self):return (1,)
        @contextmanager
        def closed(plan,path):
            calls.append(str(path));yield DB()
        with patch.object(M.LEGACY,'_closed_sqlite',side_effect=closed):
            M._require_closed_phase_sql({},'/explicit/phase')
        self.assertEqual(calls,['/explicit/phase/global_api_budget.sqlite','/explicit/phase/qa_pacer.sqlite'])

    def test_final_scientific_manifest_cannot_keep_unknown_or_wrong_counts(self):
        p=ready();p['scientific_identity']['FullText_actual_completed_QA_pending_final_readback']=None
        with self.assertRaises(M.ScopeError):M.validate_plan(p)
        p=ready();p['scientific_identity']['FullText_actual_successful_requests_pending_final_readback']=3080
        with self.assertRaises(M.ScopeError):M.validate_plan(p)

    def test_dead_controller_and_all_workers_required(self):
        calls=[]
        with patch.object(M.LEGACY,'_dead',side_effect=lambda p:calls.append(p)):
            M._dead_status_jobs({'controller_pid':1,'active_jobs':[],'jobs':{'h01':{'pid':2},'h02':{'pid':3}}})
        self.assertEqual(calls,[1,2,3])
        with patch.object(M.LEGACY,'_dead'):
            with self.assertRaises(M.ScopeError):M._dead_status_jobs({'controller_pid':1,'active_jobs':['h01']})


if __name__=='__main__':unittest.main()
