#!/usr/bin/env python3
"""Read-only final FullText evidence, fee and timing audit; never invokes models."""
import collections
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else '/workspace/hw3-lightmem')
    phase = root / 'artifacts/fulltext-gpt-lme-v1'
    sys.path.insert(0, str(root / 'reproduction'))
    import run_fulltext_baseline as f
    from api_global_budget import read_summary
    plan = f.read(phase / 'plan.json')
    preflight = f.read(phase / 'preflight.json')
    status = f.read(phase / 'status.json')
    saved = f.read(phase / 'results.json')
    assert status['status'] == 'complete' and not saved['pilot_only']
    protocol = plan['protocol']
    assert f.canonical(protocol) == plan['config_hash'] == preflight['config_hash']
    assert preflight['protocol'] == protocol
    assert f.sha(Path(protocol['dataset_path'])) == protocol['dataset_sha256']
    data = f.read(Path(protocol['dataset_path']))
    assert len(data) == len({x['question_id'] for x in data}) == 500
    op = f.official.load_official()
    assert op.proof == protocol['official_source_proof']
    assert f.official.audit_sources(phase / 'implementation/official_sources') == op.proof
    for name, sha in protocol['source_sha256'].items():
        assert f.sha(root / 'reproduction' / name) == sha
        assert f.sha(phase / 'implementation' / name) == sha
    proof = {x['question_id']: x for x in preflight['rows']}
    result = f.aggregate(phase, data, plan['config_hash'], op=op, proof_rows=proof)
    assert result['actual_QA'] == result['actual_judged'] == result['accounted'] == 500
    assert result['paper_excluded'] == 0 and result['complete']
    for key, value in result.items():
        assert saved[key] == value, key
    selected = result['selected_request_ids']
    f.verify_global(phase, selected)
    api = read_summary(phase / 'global_api_budget.sqlite')
    assert api['successful_requests'] == 1000
    assert api['unknown_requests'] == api['in_flight_requests'] == api['stale_in_flight_requests'] == 0
    assert api['hard_stop_reason'] is None and api['spent_usd'] <= 15
    assert saved['API'] == status['API'] == api
    entries = f.read(phase / 'api_usage.json')['entries']
    assert len(entries) == len(selected) == 1000
    assert {e['id'] for e in entries} == set(selected)
    assert all(e['status'] == 'success' for e in entries)
    assert sum(e['actual_nusd'] for e in entries) == round(api['spent_usd'] * 10**9)
    assert {p.stem for p in (phase / 'responses').glob('*.json')} == set(selected)
    assert {p.name.removesuffix('.json.gz') for p in (phase / 'requests').glob('*.json.gz')} == set(selected)
    assert len(list((phase / 'questions').iterdir())) == 500
    headers = [f.read(p) for p in (phase / 'headers').glob('*.json')]
    assert len(headers) == 1000 and all(h['status_code'] == 200 for h in headers)
    by_stage = {}
    markers = []
    for stage in ('qa', 'judge'):
        paid = [e for e in entries if e['stage'] == stage]
        stage_markers = [f.read(f.question(phase, item['question_id']) / (stage + '.json')) for item in data]
        responses = [f.read(phase / 'responses' / (e['id'] + '.json')) for e in paid]
        assert len(paid) == len(stage_markers) == 500
        assert all(m['dataset_index'] == i for i, m in enumerate(stage_markers))
        inputs = sum(e['usage']['prompt_tokens'] for e in paid)
        outputs = sum(e['usage']['completion_tokens'] for e in paid)
        by_stage[stage] = {
            'calls': 500, 'input_tokens': inputs, 'output_tokens': outputs,
            'cached_input_tokens': sum(e['usage']['cached_prompt_tokens'] for e in paid),
            'input_tokens_mean': inputs / 500, 'output_tokens_mean': outputs / 500,
            'input_k_mean': inputs / 500000, 'output_k_mean': outputs / 500000,
            'total_k_mean': (inputs + outputs) / 500000,
            'actual_nusd': sum(e['actual_nusd'] for e in paid),
            'API_observed_seconds_sum': sum(r['network_seconds'] for r in responses),
            'API_observed_seconds_mean': sum(r['network_seconds'] for r in responses) / 500,
            'stage_wall_seconds_sum': sum(m['wall_seconds'] for m in stage_markers),
            'stage_wall_seconds_mean': sum(m['wall_seconds'] for m in stage_markers) / 500,
            'finish_reasons': dict(collections.Counter(m['finish_reason'] for m in stage_markers)),
            'response_models': dict(collections.Counter(r['response']['model'] for r in responses)),
        }
        markers.extend(stage_markers)
    qa = sorted((m for m in markers if m['stage'] == 'qa'), key=lambda m: m['started_at'])
    parse = datetime.fromisoformat
    gaps = [(parse(b['started_at']) - parse(a['started_at'])).total_seconds() for a,b in zip(qa,qa[1:])]
    # The pilot and continuation share a fee ledger but have separate controller sessions.
    normal_gaps = [g for g in gaps if g < 60]
    elapsed = (max(parse(m['completed_at']) for m in markers) - min(parse(m['started_at']) for m in markers)).total_seconds()
    stage_wall = sum(m['wall_seconds'] for m in markers)
    files = []
    for path in sorted(phase.rglob('*')):
        assert not path.is_symlink(), str(path)
        if path.is_file():
            files.append({'path': str(path.relative_to(phase)), 'bytes': path.stat().st_size, 'sha256': f.sha(path)})
    result.pop('selected_request_ids')
    output = {'checked_at': datetime.now(timezone.utc).isoformat(), 'read_only': True,
              'model_requests_sent': 0, 'phase': str(phase), 'result': result, 'API': api,
              'global_local_raw_1000_request_chain_verified': True,
              'fixed_500_unique_QA_and_judge_ids_verified': True,
              'source_bundle_and_official_AST_manifest_verified': True,
              'by_stage': by_stage,
              'timing': {'first_actual_stage_at': min(m['started_at'] for m in markers),
                  'last_actual_stage_at': max(m['completed_at'] for m in markers),
                  'all_attempts_elapsed_seconds_including_pilot_gap': elapsed,
                  'all_actual_stage_wall_seconds_sum': stage_wall,
                  'non_stage_gaps_seconds': elapsed - stage_wall,
                  'QA_start_gap_min_seconds': min(gaps),
                  'QA_start_gap_median_seconds': sorted(gaps)[len(gaps)//2],
                  'QA_start_gap_mean_under_60_seconds': sum(normal_gaps)/len(normal_gaps),
                  'long_gaps_seconds': [g for g in gaps if g >= 60],
                  'interpretation': 'Non-stage gaps include deliberate pacing, payload preparation, controller/IO overhead and pilot-review gap; no separate sleep counter exists. API-observed timing includes SDK/transport work and is not pure remote compute.'},
              'comparison': {'paper_accuracy_percent': 56.80,
                  'observed_accuracy_percent': result['accuracy'] * 100,
                  'difference_percentage_points': round(result['accuracy'] * 100 - 56.80, 8),
                  'paper_Total_k_mean': 105.07,
                  'observed_QA_total_k_mean': by_stage['qa']['total_k_mean'],
                  'token_ratio': by_stage['qa']['total_k_mean']/105.07,
                  'limitation': 'Original LongMemEval official protocol; exact historical LightMem Table2 FullText payload not established. Paper Total input/output split unknown. QA tokens are not memory-management construction tokens; original table has no FullText Runtime.'},
              'backup_manifest': files}
    print(json.dumps(output, ensure_ascii=False))


if __name__ == '__main__':
    main()
