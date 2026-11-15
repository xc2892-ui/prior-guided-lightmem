"""Local readback fault injections; never alter actual evidence or run models."""
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('local_final_binder_test',ROOT/'reproduction/audits/bind_locomo_final_source_plan.py')
B=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(B)
SPEC2=importlib.util.spec_from_file_location('local_final_adapter_test',ROOT/'reproduction/audits/adapt_locomo_final_binding_proofs.py')
A=importlib.util.module_from_spec(SPEC2);SPEC2.loader.exec_module(A)
BASE=ROOT/'artifacts/reproduction/locomo-baselines-preparation'
INDEX=BASE/'backup/locomo-final-binding-inputs.json'
STRICT=BASE/'final-fulltext/strict-final-readback-proof.json'
QUIET=BASE/'final-fulltext/independent-quiescence-source-budget-audit.json'

@contextmanager
def changed(alias,mutator):
    index=json.loads(INDEX.read_text())
    record=index['strict_proof'] if alias=='strict_proof' else index['files'][alias]
    value=json.loads(Path(record['path']).read_text());mutator(value)
    with tempfile.TemporaryDirectory(dir='/private/tmp',prefix='hw3-final-binding-') as temp:
        p=Path(temp)/'changed.json';raw=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode();p.write_bytes(raw)
        record.update(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
        yield index

class BindingTests(unittest.TestCase):
    def test_actual_proofs_adapt_without_claiming_new_runtime_calls(self):
        proof,index=A.adapt(STRICT,QUIET)
        self.assertEqual(proof['exact_metadata_files_independently_byte_verified'],48)
        self.assertEqual(proof['combined_collector_canonical_SHA256'],'56fbc6930baa25d522375623b19d454b6519bd19138459d5ad7bfd1cc77e7e1b')
        self.assertFalse(proof['adapter_execution']['new_runtime_verification_claimed'])
        self.assertEqual(len(index['files']),7)

    def test_actual_binding_is_always_a_not_ready_draft(self):
        p=B.build_draft(json.loads(INDEX.read_text()));h=B.load_helper()
        self.assertFalse(p['final_binding']['parent_reviewed']);self.assertFalse(p['final_binding']['strict_final1540_readback_bound'])
        self.assertFalse(p['engine_final_binding']['parent_reviewed']);self.assertFalse(p['engine_final_binding']['available_strict_readback_bound'])
        self.assertEqual(p['once_gate']['actual_nusd'],3357000);self.assertEqual(p['FullText_recovery_gate']['new_actual_nusd'],2354670300)
        self.assertEqual(p['scientific_identity']['FullText_actual_QA'],1540)
        with self.assertRaises(h.ScopeError):h.validate_plan(p)

    def test_wrong_local_readback_SHA_or_remote_identity_rejected(self):
        index=json.loads(INDEX.read_text());index['files']['once_results']['sha256']='0'*64
        with self.assertRaises(B.BindingError):B.build_draft(index)
        index=json.loads(INDEX.read_text());index['files']['engine_results']['remote_path']='/workspace/unrelated/results.json'
        with self.assertRaises(B.BindingError):B.build_draft(index)

    def test_live_PID_or_unsettled_fee_proof_cannot_bind(self):
        for key,value in [('all_recorded_controllers_and_workers_dead',False),('new_once_unknown_nusd',1),('old_unknown_nusd_preserved',0)]:
            with self.subTest(key=key),changed('strict_proof',lambda p:p.update({key:value})) as index:
                with self.assertRaises(B.BindingError):B.build_draft(index)

    def test_old_failure_cannot_be_relabelled_complete(self):
        with changed('old_status',lambda p:p.update(status='complete')) as index:
            with self.assertRaises(B.BindingError):B.build_draft(index)

    def test_actual_engine_only_fee_factory_cannot_double_count_old_fee(self):
        def mutate(p):
            p['protocol']['predecessor_proof']['engine_new_actual_nusd']+=366098250
            p['config_hash']=B.canonical(p['protocol']);p['plan_hash']=B.canonical({k:v for k,v in p.items() if k!='plan_hash'})
        with changed('once_execution',mutate) as index:
            with self.assertRaises(B.BindingError):B.build_draft(index)

    def test_forbidden_context_and_metadata_symlinks_refused(self):
        with self.assertRaises(B.BindingError):B.file_bytes(ROOT/'Ideas'/'must-not-be-read.json')
        with tempfile.TemporaryDirectory(dir='/private/tmp',prefix='hw3-final-binding-link-') as temp:
            p=Path(temp)/'record.json';p.symlink_to(INDEX)
            with self.assertRaises(B.BindingError):B.file_bytes(p)

if __name__=='__main__':unittest.main()
