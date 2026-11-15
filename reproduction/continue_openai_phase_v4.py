#!/usr/bin/env python3
"""Reviewed per-history recovery, with the official invalid-update JSON policy.

Only the separate compatibility adapter is executed. Preserved phases are
read-only; import views contain verified JSON evidence, never mutable stores.
"""
from __future__ import annotations

import argparse
import copy
from decimal import Decimal
import importlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time

import continue_openai_phase_v3 as v3

NUSD = 10**9
V3_ACTUAL = 2403672750
PRIOR_ACTUAL = 11495789250
PRIOR_UNKNOWN = 52276950
PRIOR_COMMITTED = 11548066200
NEW_CAP = 37451933800
COMPAT = 'run_official_compatible_adapter.py'
AUDIT = 'prove_completed_history_imports.py'


def view_jobs(imports, destination):
    jobs = copy.deepcopy(imports['jobs'])
    for job in jobs:
        job['output'] = str(Path(destination) / job['id'])
        if job.get('command'):
            raise RuntimeError('Imported JSON views must never be executable')
    return jobs


def materialize(imports, destination, base):
    destination = Path(destination)
    manifest = []
    for job_id, files in imports['files_by_job'].items():
        for relative, value in files.items():
            relative = Path(relative)
            if relative.is_absolute() or '..' in relative.parts:
                raise RuntimeError('Unsafe imported evidence path')
            target = destination / job_id / relative
            if target.exists():
                raise RuntimeError('Refuse to overwrite an import view')
            base.write_json(target, value)
            if v3.read_json(target) != value:
                raise RuntimeError('Import view changed JSON content')
            manifest.append({'path': str(target.relative_to(destination)),
                'view_file_sha256': v3.sha256(target)})
    base.write_json(destination / 'view_manifest.json', {
        'files': manifest, 'view_encoding': 'New JSON serialization; content preserved',
        'source_byte_hashes': 'Separate completed_import_proof.json records original source bytes'})


def import_summary(imports):
    return {key: imports['proof'][key] for key in (
        'completed_histories', 'paper_excluded', 'import_accounted_histories',
        'selected_success_requests', 'selected_actual_nusd', 'unselected_actual_nusd')}


def rehash(base, plan):
    plan.pop('plan_hash', None)
    plan['plan_hash'] = base.canonical_hash(plan)
    return plan


def carry(new=None):
    b = new or {'spent_nusd': 0, 'reserved_nusd': 0, 'unknown_nusd': 0}
    committed = sum(b[k] for k in ('spent_nusd', 'reserved_nusd', 'unknown_nusd'))
    return {'currency': 'USD', 'prior_actual_nusd': PRIOR_ACTUAL,
            'prior_unknown_upper_bound_nusd': PRIOR_UNKNOWN,
            'prior_committed_nusd': PRIOR_COMMITTED, 'new_effective_cap_nusd': NEW_CAP,
            'new_actual_nusd': b['spent_nusd'], 'new_reserved_nusd': b['reserved_nusd'],
            'new_unknown_nusd': b['unknown_nusd'], 'new_committed_nusd': committed,
            'all_attempts_actual_nusd': PRIOR_ACTUAL + b['spent_nusd'],
            'all_attempts_worst_case_committed_nusd': PRIOR_COMMITTED + committed,
            'all_attempts_actual_usd': v3.usd(PRIOR_ACTUAL + b['spent_nusd']),
            'all_attempts_worst_case_committed_usd': v3.usd(PRIOR_COMMITTED + committed),
            'within_full_envelope': PRIOR_COMMITTED + committed <= 49 * NUSD,
            'full_API_envelope_usd': 49, 'imported_cost_already_in_prior_actual': True,
            'preparation_cap_separate_usd': 1, 'preparation_actual_usd': .11372115,
            'GPU_storage_cash_not_in_this_API_ledger': True}


def prior_three(root, base):
    records = v3.verify_priors(root, base)
    outer = root / 'artifacts/openai-first-main-v3'
    folder = outer / 'engine'
    state, plan = v3.read_json(folder / 'status.json'), v3.read_json(folder / 'plan.json')
    status = v3.read_json(outer / 'status.json')
    if state['status'] not in base.TERMINAL_FAILURES or status['status'] not in base.TERMINAL_FAILURES:
        raise RuntimeError('Old v3 is not terminal')
    pids = {state['controller_pid'], status['controller_pid'],
            *[j['pid'] for j in state['jobs'].values() if j.get('pid')]}
    if any(v3.pid_alive(p) for p in pids):
        raise RuntimeError('Old v3 process still alive')
    if state['plan_hash'] != plan['plan_hash'] or base.canonical_hash({k: v for k, v in plan.items() if k != 'plan_hash'}) != plan['plan_hash']:
        raise RuntimeError('Old v3 plan provenance mismatch')
    db = folder / 'global_api_budget.sqlite'
    before = v3.sha256(db)
    b = v3.ledger_readonly(db, verify_rows=True)
    if (b['cap_nusd'] != 39855606550 or b['spent_nusd'] != V3_ACTUAL
            or b['reserved_nusd'] or b['unknown_nusd'] or v3.sha256(db) != before):
        raise RuntimeError('Old v3 expenses changed or are unresolved')
    for name, sha in plan['source_sha256'].items():
        if v3.sha256(root / 'reproduction' / name) != sha:
            raise RuntimeError('Frozen v3 source changed')
    records.append({'phase': str(folder), 'state': state, 'plan': plan,
                    'status_sha256': v3.sha256(folder / 'status.json'),
                    'plan_sha256': v3.sha256(folder / 'plan.json'),
                    'ledger_sha256': before, 'balances': b,
                    'all_recorded_processes_dead': True})
    if (sum(r['balances']['spent_nusd'] for r in records) != PRIOR_ACTUAL
            or sum(r['balances']['reserved_nusd'] + r['balances']['unknown_nusd'] for r in records) != PRIOR_UNKNOWN
            or NEW_CAP + PRIOR_COMMITTED != 49 * NUSD):
        raise RuntimeError('Three-phase budget chain mismatch')
    return records


def compatibility(root):
    return {'policy': 'Official _call_update_llm handles malformed offline JSON as action=ignore',
            'old_behavior': 'Custom pre-validation raised before official fallback; v3 stopped',
            'new_adapter_sha256': v3.sha256(root / 'reproduction' / COMPAT),
            'new_response_observation': 'Full content, finish_reason and usage; no response alteration/retry',
            'legacy_adapter_config_hash_does_not_cover_external_shim': True,
            'scientific_parameters_unchanged': True,
            'old_completed_history_compatibility': 'All seven stages passed old strict JSON checks; changed error path was not taken',
            'invalid_update_response_accounting': 'Count every actual HTTP request/token/cost; retain fallback evidence',
            'LoCoMo_length_policy': 'Only successful HTTP finish_reason=length inside offline _call_update_llm reaches the official parser; other stages/finish reasons and transport errors remain strict',
            'runtime_observation_deviation': 'Full response audit file writes add stage overhead for new histories; old imported histories have their original observed timing',
            'manifest_hash_convention': 'Shim compatibility_manifest_sha256 denotes canonical JSON hash; source/view hashes denote file bytes',
            'no_extra_paper_exclusion': True, 'request_timeout_seconds': 300, 'SDK_retries': 0}


def build(root, phase, base, workers):
    priors = prior_three(root, base)
    engine = phase / 'engine'
    args = base.parser().parse_args(['--root', str(root), '--phase-root', str(engine),
        '--phase', 'all', '--workers', str(workers), '--wall-hours', '60',
        '--deadline-utc', v3.SUBMISSION_DEADLINE, '--compute-deadline-utc', v3.COMPUTE_DEADLINE])
    full, inputs = base.build_plan(args)
    # The audit module only reads closed JSON evidence and the frozen dataset.
    audit = importlib.import_module('audits.prove_completed_history_imports')
    imports = audit.build_imports(root, priors[2]['plan'], inputs, base)
    if tuple(imports['proof'][k] for k in ('completed_histories', 'paper_excluded', 'source_actual_nusd', 'selected_actual_nusd')) != (158, 2, V3_ACTUAL, 2358185850):
        raise RuntimeError('Completed-history import differs from specifically reviewed snapshot')
    old05 = [copy.deepcopy(j) for j in priors[1]['plan']['jobs'] if j['config_id'] == 'lme-r0p5-th256']
    if len(old05) != 4:
        raise RuntimeError('Missing first configuration')
    for job in old05:
        base.collect_job(job, inputs, require_complete=True)
    if sum(v3.exact_job_actual(j) for j in old05) != v3.IMPORTED_R05_SPENT_NUSD:
        raise RuntimeError('First configuration fees changed')
    execution = copy.deepcopy(full)
    execution['jobs'] = [j for j in execution['jobs'] if j['config_id'] != 'lme-r0p5-th256']
    execution['configs'] = [c for c in execution['configs'] if c['id'] != 'lme-r0p5-th256']
    imported_ids = {sid for job in imports['jobs'] for sid in job['expected_ids']}
    for job in execution['jobs']:
        if job['config_id'] == 'lme-r0p6-th256':
            job['selection'] = [x for x in job['selection'] if x['question_id'] not in imported_ids]
            job['expected_ids'] = [x['question_id'] for x in job['selection']]
            command = job['command']; a, b = command.index('--ids'), command.index('--stage')
            command[a + 1:b] = job['expected_ids']
        if not job['expected_ids']:
            raise RuntimeError('Unexpected empty fresh shard')
        job['command'][2] = str(root / 'reproduction' / COMPAT)
        job['command'][3:3] = ['--adapter', job['kind']]
        job['command'] += ['--timeout', '300']
    for c in execution['configs']:
        if c['id'] == 'lme-r0p6-th256':
            c['expected_histories'] -= len(imported_ids)
            c['expected_qa'] -= len(imported_ids)
    ids = {j['id'] for j in execution['jobs']}
    execution['groups'] = [[jid for jid in group if jid in ids] for group in full['groups']]
    execution['groups'] = [g for g in execution['groups'] if g]
    execution['source_sha256'].update({Path(__file__).name: v3.sha256(__file__),
        COMPAT: v3.sha256(root / 'reproduction' / COMPAT),
        'continue_openai_phase_v3.py': v3.sha256(root / 'reproduction/continue_openai_phase_v3.py'),
        'audits/' + AUDIT: v3.sha256(root / 'reproduction/audits' / AUDIT)})
    execution['global_api_cap_usd'] = v3.usd(NEW_CAP)
    execution['worker_environment']['HW3_GLOBAL_API_CAP_USD'] = str(Decimal(NEW_CAP) / NUSD)
    execution['compatibility'] = compatibility(root)
    execution['imported_completed_or_excluded_ids'] = sorted(imported_ids)
    rehash(base, execution)
    imported_jobs = view_jobs(imports, phase / 'imports')
    report = copy.deepcopy(full)
    report['jobs'] = old05 + imported_jobs + copy.deepcopy(execution['jobs'])
    report['groups'] = []
    report['report_only_do_not_execute'] = True
    report['compatibility'] = compatibility(root)
    report['source_sha256'] = execution['source_sha256']
    rehash(base, report)
    for c in report['configs']:
        selected = [sid for j in report['jobs'] if j['config_id'] == c['id'] for sid in j['expected_ids']]
        if len(selected) != len(set(selected)) or len(selected) != c['expected_histories']:
            raise RuntimeError('Full report is not an exact disjoint ID partition')
    return args, execution, report, inputs, priors, imports, audit


def controller_type(base, outer, imported_summary):
    class Controller(base.Controller):
        def save(self, status=None):
            super().save(status)
            b = v3.ledger_readonly(self.plan['global_ledger'])
            base.write_json(outer / 'status.json', {'status': 'finalizing' if self.state['status'] == 'complete' else self.state['status'],
                'updated_at': base.utc(), 'controller_pid': os.getpid(), 'engine_phase': str(self.root),
                'engine_status': self.state['status'], 'active_worker_pids': {jid: p.pid for jid, (p, _) in self.active.items()},
                'jobs': self.state['jobs'], 'archives': self.state.get('archives', {}),
                'remaining_seconds': self.remaining(), 'compute_stop_at': v3.COMPUTE_DEADLINE,
                'submission_deadline_utc': v3.SUBMISSION_DEADLINE, 'imported_r06': imported_summary,
                'imported_r05': {'actual_judged': 495, 'paper_excluded': 5, 'accounted': 500},
                'budget_carry': carry(b), 'global_API_usage': self.state.get('global_API_usage'),
                'drain': self.state.get('drain'), 'error_type': self.state.get('error_type'),
                'complete_all_9_rows': False, 'pod_shutdown': 'manual'})

        def fail(self, status, error_type):
            allowance = min(330, max(0, self.remaining() - 10))
            self.state['drain'] = {'started_at': base.utc(), 'maximum_seconds': allowance,
                'reason': error_type, 'new_request_admissions': 'blocked'}
            try:
                self.gate.GlobalBudgetGate(Path(self.plan['global_ledger']), Decimal(NEW_CAP) / NUSD).fail('ContinuationDraining')
                self.save('draining')
                end = time.monotonic() + allowance
                while self.active and time.monotonic() < end and self.remaining() > 10:
                    if all(p.poll() is not None for p, _ in self.active.values()):
                        break
                    time.sleep(.5)
                    if time.monotonic() - self.last_saved_monotonic >= 5:
                        self.save('draining')
            finally:
                self.state['drain']['ended_at'] = base.utc()
                super().fail(status, error_type)
    return Controller


def execute(root, phase, base, args, engine, report, inputs, priors, imports, audit):
    phase.mkdir(exist_ok=False)
    base.write_json(phase / 'status.json', {'status': 'preparing', 'controller_pid': os.getpid(), 'budget_carry': carry(), 'complete_all_9_rows': False})
    try:
        materialize(imports, phase / 'imports', base)
        imported_exact = 0
        for job in report['jobs']:
            if job not in engine['jobs']:
                base.collect_job(job, inputs, require_complete=True)
                imported_exact += v3.exact_job_actual(job)
        bundle = phase / 'implementation'; bundle.mkdir()
        for name, sha in engine['source_sha256'].items():
            target = bundle / name; target.parent.mkdir(parents=True, exist_ok=True)
            if v3.sha256(root / 'reproduction' / name) != sha:
                raise RuntimeError('Source changed before bundle')
            shutil.copy2(root / 'reproduction' / name, target)
            if v3.sha256(target) != sha:
                raise RuntimeError('Immutable bundle mismatch')
        base.write_json(phase / 'full_report_plan.json', report)
        base.write_json(phase / 'completed_import_proof.json', imports['proof'])
        base.write_json(phase / 'compatibility.json', compatibility(root))
        base.write_json(phase / 'budget_transfer.json', {'prior_evidence': [{k: v for k, v in p.items() if k not in {'state', 'plan'}} for p in priors],
            'budget_carry': carry(), 'imported_selected_cost_nusd': imported_exact,
            'failed_history_cost_policy': 'All costs carried; incomplete old history excluded from scientific metrics',
            'reason': 'Restore official malformed offline JSON ignore; reuse strictly complete histories only'})
        gate = base.require_global_gate()
        gate.GlobalBudgetGate(Path(engine['global_ledger']), Decimal(NEW_CAP) / NUSD).assert_healthy()
        seed = v3.ledger_readonly(engine['global_ledger'])
        if seed['cap_nusd'] != NEW_CAP or any(seed[k] for k in ('spent_nusd', 'reserved_nusd', 'unknown_nusd')):
            raise RuntimeError('Fresh cap seed mismatch')
        cls = controller_type(base, phase, import_summary(imports))
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            with base.controller_lock(args.phase_root):
                code = cls(args, engine, inputs, gate).run()
        finally:
            signal.signal(signal.SIGTERM, previous)
        result = base.aggregate_plan(report, inputs)
        b = v3.ledger_readonly(engine['global_ledger'], verify_rows=True)
        result.update(budget_carry=carry(b), compatibility=compatibility(root),
            result_scope='Unique completed old histories plus fresh pending histories; fixed nine rows')
        complete = code == 0 and len(result['rows']) == 9 and result['complete_all_9_rows']
        if complete:
            for row in result['rows']:
                expected = (495, 5, 500) if row['benchmark'] == 'LongMemEval-S' else (1540, 0, 1540)
                if (row['actual_judged'], row['paper_excluded'], row['accounted']) != expected:
                    raise RuntimeError('Final nine-row coverage mismatch')
            fresh_actual = sum(v3.exact_job_actual(j) for j in engine['jobs'])
            selected_actual = sum(v3.exact_job_actual(j) for j in report['jobs'])
            if (fresh_actual != b['spent_nusd'] or selected_actual != imported_exact + fresh_actual
                    or b['reserved_nusd'] or b['unknown_nusd'] or b['hard_stop_reason']
                    or not result['budget_carry']['within_full_envelope']):
                raise RuntimeError('Campaign/new/selected expense reconciliation failed')
            result.update(selected_result_jobs_actual_nusd=selected_actual,
                selected_result_jobs_actual_usd=v3.usd(selected_actual), verification_status='complete_coverage_and_reconciled_billing')
        result['complete_all_9_rows'] = complete
        base.write_json(phase / 'results.json', result)
        s = v3.read_json(phase / 'status.json')
        s.update(status='complete' if complete else s['status'], updated_at=base.utc(),
            complete_all_9_rows=complete, budget_carry=carry(b))
        base.write_json(phase / 'status.json', s)
        return code if not (code == 0 and not complete) else 2
    except BaseException as exc:
        s = v3.read_json(phase / 'status.json')
        s.update(status='infra_failure', updated_at=base.utc(), complete_all_9_rows=False, error_type=type(exc).__name__)
        if Path(engine['global_ledger']).exists():
            s['budget_carry'] = carry(v3.ledger_readonly(engine['global_ledger']))
        base.write_json(phase / 'status.json', s)
        raise


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=Path('/workspace/hw3-lightmem'))
    cli.add_argument('--phase-root', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--verify-plan', action='store_true')
    cli.add_argument('--execute', action='store_true')
    cli.add_argument('--key-stdin', action='store_true')
    a = cli.parse_args(argv); root = a.root.resolve()
    phase = (a.phase_root or root / 'artifacts/openai-first-main-v4').resolve()
    if not a.verify_plan and not a.execute:
        print(json.dumps({'status': 'inspection_only', 'new_cap_usd': v3.usd(NEW_CAP), 'API_requests': 0})); return 0
    old = [root / 'artifacts' / n for n in ('openai-first-main', 'openai-first-main-v2', 'openai-first-main-v3')]
    if (not phase.is_relative_to(root / 'artifacts') or any(phase.is_relative_to(x) for x in old)
            or a.workers not in range(1, 5) or (a.execute and phase.exists())):
        raise RuntimeError('Isolated fresh output/workers required')
    if Path(__file__).resolve() != root / 'reproduction' / Path(__file__).name:
        raise RuntimeError('Wrong project controller source')
    base = importlib.import_module('run_openai_phase')
    prepared = build(root, phase, base, a.workers)
    args, engine, report, inputs, priors, imports, audit = prepared
    # Zero-API preflight uses temporary JSON views, never old output/store writes.
    with tempfile.TemporaryDirectory(prefix='hw3-v4-import-proof-') as tmp:
        materialize(imports, Path(tmp), base)
        for job in view_jobs(imports, Path(tmp)):
            base.collect_job(job, inputs, require_complete=True)
    if not a.execute:
        print(json.dumps({'status': 'verified_zero_API_plan', 'API_requests': 0,
            'old_outputs_mutated': False, 'scratch_JSON_views_only': True,
            'budget_carry': carry(), 'import_summary': import_summary(imports),
            'execution_plan': engine, 'report_plan': report})); return 0
    if (not a.key_stdin or sys.stdin.isatty() or time.time() >= base.parse_utc(v3.COMPUTE_DEADLINE)):
        raise RuntimeError('Protected stdin and unexpired compute deadline required')
    key = sys.stdin.readline().strip()
    if not key.startswith('sk-') or len(key) < 20:
        raise RuntimeError('Missing protected credential')
    os.environ['OPENAI_API_KEY'] = key
    for name in ('OPENAI_BASE_URL', 'OPENAI_API_BASE', 'OPENROUTER_API_KEY', 'OPENAI_LOG'):
        os.environ.pop(name, None)
    return execute(root, phase, base, *prepared)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({'status': 'refused_or_failed', 'error_type': type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2)
