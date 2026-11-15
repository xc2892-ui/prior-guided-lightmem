"""Independent LOCAL manifest/scope audit; no remote IO or archive reads."""
from pathlib import Path, PurePosixPath
from collections import Counter
import datetime, hashlib, importlib.util, json, re
PROJECT = Path('/Users/xinger/Desktop/hw3')
BACKUP = PROJECT/'artifacts/reproduction/locomo-baselines-preparation/backup'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
pp, mp = BACKUP/'locomo-final-source-plan.json', BACKUP/'locomo-final-source-manifest.json'
assert sha(pp) == '52c462b9150ca7edc0afe77a6afce58e5ad1900f50fc7e60030192c56c05329f'
assert sha(mp) == '6e360821f9f4804af534a5728d65268e02ae6a2ee7c23c40d0aab573551fef76'
p, m = json.loads(pp.read_text()), json.loads(mp.read_text())
spec = importlib.util.spec_from_file_location('_scope_for_manifest_local', PROJECT/'reproduction/audits/prepare_locomo_final_backup.py')
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h); h.validate_plan(p)
rows, root = m['files'], PurePosixPath(p['source_base'])
assert m['state'] == 'complete' and m['source_root'] == str(root) and m['scope_plan_sha256'] == sha(pp)
assert h.canonical(m['scientific_identity']) == h.canonical(p['scientific_identity'])
assert m['symlinks'] == [] and m['both_LoCoMo_methods_scientific_complete'] is True and m['Stop_allowed_by_helper'] is False
assert m['model_requests'] == m['source_writes'] == 0 and m['archive_created'] is False
assert len(rows) == m['file_count'] == 23452 and sum(r['bytes'] for r in rows) == m['source_bytes'] == 791907373
by_source = {r['source_path']: r for r in rows}
assert len(by_source) == len(rows) == len({r['path'] for r in rows})
allowed = list(map(PurePosixPath, p['allowed_roots'])); excluded = list(map(PurePosixPath, p['excluded_roots']))
trees = list(map(PurePosixPath, p['trees'])); explicit = {r['path']: r for r in p['files']}
assert len(explicit) == 1122 and len(p['identity_files']) == 1129 and len(p['runtime_python_allowlist']) == 1066
by_tree = {str(t): {'files': 0, 'bytes': 0} for t in trees}; outside, venv = set(), set()
for r in rows:
    q, member = PurePosixPath(r['source_path']), PurePosixPath(r['path'])
    assert q.is_absolute() and str(q) == r['source_path'] and '..' not in q.parts and q.is_relative_to(root)
    assert not member.is_absolute() and str(member) == r['path'] and '..' not in member.parts and str(q.relative_to(root)) == r['path']
    assert any(q.is_relative_to(a) for a in allowed) and not any(q.is_relative_to(e) for e in excluded)
    assert not h.SHARED.unsafe_component(Path(str(q)))
    assert type(r['bytes']) is int and r['bytes'] >= 0 and re.fullmatch('[0-9a-f]{64}', r['sha256'])
    assert len(r['stat_identity']) == 5 and all(type(x) is int for x in r['stat_identity']) and r['stat_identity'][2] == r['bytes']
    parents = [t for t in trees if q.is_relative_to(t)]; assert len(parents) <= 1
    if parents:
        assert q != parents[0]; by_tree[str(parents[0])]['files'] += 1; by_tree[str(parents[0])]['bytes'] += r['bytes']
    else:
        assert str(q) in explicit; outside.add(str(q))
    if '.venv' in q.parts: venv.add(str(q))
assert all(v['files'] > 0 for v in by_tree.values()) and outside == set(explicit)
for row in p['files'] + p['identity_files']:
    r = by_source[row['path']]
    if 'sha256' in row: assert r['sha256'] == row['sha256'], row['path']
    if 'bytes' in row: assert r['bytes'] == row['bytes'], row['path']
assert venv == set(p['runtime_python_allowlist'])
for path, digest in p['runtime_python_allowlist'].items(): assert by_source[path]['sha256'] == digest and PurePosixPath(path).suffix == '.py'
assert by_source[p['execution_paths']['scope_json']]['sha256'] == sha(pp)
ordinary = BACKUP/'locomo-recovery-source-plan.json'
assert by_source['/workspace/hw3-locomo-baselines-v2/artifacts/backup-preparation/locomo-recovery-source-plan.json']['sha256'] == sha(ordinary) == '020e32ff8b8e7da8bb631c8ac2c17f901634a8e8cb7cc7298e18a210066c7c2d'
strict_path = PROJECT/'artifacts/reproduction/locomo-baselines-preparation/final-fulltext/strict-final-readback-proof.json'
strict = json.loads(strict_path.read_text()); assert len(strict['files']) == 48
for rec in strict['files']:
    row = by_source[rec['path']]; local = Path(rec['local_path'])
    assert sha(local) == rec['sha256'] == row['sha256'] and local.stat().st_size == rec['bytes'] == row['bytes']
phases = {'NaiveRAG': p['NaiveRAG_gate']['phase_root'], 'old_FullText': p['FullText_recovery_gate']['old_phase_root'], 'engine1539': p['FullText_recovery_gate']['phase_root'], 'once_q43': p['once_gate']['phase_root']}
expected = {'NaiveRAG': (3080, 3080, 10, 1540, 1540, 1540, 10), 'old_FullText': (485, 484, 4, 245, 245, 242, 4), 'engine1539': (2594, 2594, 9, 1297, 1297, 1297, 9), 'once_q43': (2, 2, 1, 1, 1, 1, 1)}
counts = {}
for name, phase in phases.items():
    c, base = Counter(), PurePosixPath(phase)
    for r in rows:
        q = PurePosixPath(r['source_path'])
        if not q.is_relative_to(base): continue
        a = q.relative_to(base).parts; c['files'] += 1; c['bytes'] += r['bytes']
        if len(a) == 4 and a[0] == 'jobs' and a[2] == 'requests' and a[3].endswith('.json.gz'): c['raw_requests'] += 1
        if len(a) == 4 and a[0] == 'jobs' and a[2] == 'responses' and a[3].endswith('.json'): c['raw_responses'] += 1
        if len(a) == 3 and a[0] == 'jobs' and a[2] == 'api_usage.json': c['local_ledgers'] += 1
        if len(a) == 3 and a[0] == 'histories' and a[2] == 'construct.json': c['construct_markers'] += 1
        if len(a) == 5 and a[0] == 'histories' and a[2] == 'qas' and a[4] in ['retrieve.json', 'qa.json', 'judge.json']: c[a[4]] += 1
        if a[0] == 'histories' and a[-1] == 'context-packet.json': c['context_packets'] += 1
        if len(a) == 3 and a[0] == 'histories' and a[2] == 'stored-entries.json.gz': c['raw_store_entry_exports'] += 1
        if 'store-snapshot' in a: c['store_snapshot_files'] += 1
    assert tuple(c[k] for k in ['raw_requests', 'raw_responses', 'construct_markers', 'retrieve.json', 'qa.json', 'judge.json', 'local_ledgers']) == expected[name], (name, c)
    for file in ['execution-plan.json' if name == 'once_q43' else 'plan.json', 'status.json', 'global_api_budget.sqlite', 'qa_pacer.sqlite']: assert phase+'/'+file in by_source
    for db in ['global_api_budget.sqlite', 'qa_pacer.sqlite']:
        for suffix in ['-wal', '-shm', '-journal']: assert phase+'/'+db+suffix not in by_source
    counts[name] = dict(c)
assert sum(v['raw_requests'] for v in counts.values()) == 6161 and sum(v['raw_responses'] for v in counts.values()) == 6160
assert counts['NaiveRAG']['raw_store_entry_exports'] == 10 and counts['NaiveRAG']['store_snapshot_files'] > 0
assert [counts[n]['context_packets'] for n in ['old_FullText', 'engine1539', 'once_q43']] == [8, 18, 2]
imports = [r for r in rows if PurePosixPath(r['source_path']).parent == PurePosixPath(phases['engine1539'])/'imports']
assert len(imports) == 242 and all(r['source_path'].endswith('.json') for r in imports)
inv = json.loads((PROJECT/'artifacts/reproduction/locomo-fulltext-recovery-v1/prelaunch/inventory.json').read_text())
refs = inv['old_identity_files'] + inv['old_raw_request_refs'] + inv['old_raw_response_refs'] + inv['old_failed_stage_refs']
for e in inv['entries']: refs += list(e['source_refs'].values())
for ref in refs: assert by_source[ref['path']]['sha256'] == ref['sha256'], ref['path']
u = inv['unknown']; assert by_source[u['request']['path']]['sha256'] == u['request']['sha256']
assert phases['old_FullText']+'/jobs/h03/responses/'+u['local_request_id']+'.json' not in by_source
local_matches = []
for path, row in by_source.items():
    prefix = '/workspace/hw3-locomo-baselines-v2/'
    if path.startswith(prefix):
        rel = path[len(prefix):]
        if rel.startswith(('reproduction/', 'tests/')):
            local = PROJECT/rel; assert local.is_file() and sha(local) == row['sha256'] and local.stat().st_size == row['bytes'], rel; local_matches.append(rel)
report = {'schema_version': 1, 'status': 'passed_independent_LOCAL_manifest_scope_and_exact_metadata_review', 'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'manifest_SHA256': sha(mp), 'manifest_bytes': mp.stat().st_size, 'scope_plan_SHA256': sha(pp), 'source_root': m['source_root'], 'regular_files': len(rows), 'source_bytes': m['source_bytes'], 'symlinks': 0, 'all_member_source_paths_normalized_safe_selected_and_unique': True, 'no_secret_or_model_weight_or_excluded_LME_phase_or_unlisted_venv_member': True, 'four_tree_counts': by_tree, 'explicit_files_checked': len(explicit), 'identity_pins_checked': len(p['identity_files']), 'public_runtime_Py_checked': len(venv), 'public_runtime_breakdown': {'mem0': sum('/mem0/' in x for x in venv), 'litellm': sum('/litellm/' in x for x in venv)}, 'exact_actual_metadata_files_SHA_size_matched': 48, 'phase_request_response_stage_context_store_counts': counts, 'total_raw_requests': 6161, 'total_raw_responses': 6160, 'extra_request_is_preserved_original_unknown_no_fabricated_response': True, 'engine_source_only_JSON_imports': 242, 'old_inventory_source_refs_SHA_checked': len(refs), 'all8_API_pacer_SQLite_no_sidecars_in_manifest': True, 'local_frozen_source_and_test_files_SHA_size_matched': local_matches, 'ordinary_projection_SHA256': sha(ordinary), 'model_requests': 0, 'remote_actions': 0, 'old_archives_or_remote_sources_scanned': False, 'archive_bytes_not_yet_verified': True, 'archive_stream_started_by_this_auditor': False, 'Stop_allowed': False, 'limitation': 'Completed source manifest/scope/pinned hashes/exact48metadata and source-graph audit only. Downloaded archive per-member SHA/size and full gzip CRC still mandatory before backup completion or Stop.'}
q = BACKUP/'manifest-independent-review.json'
with q.open('x') as f: json.dump(report, f, ensure_ascii=False, indent=2); f.write('\n')
print('REVIEW_SHA256', sha(q)); print(json.dumps({k:v for k,v in report.items() if k not in ['local_frozen_source_and_test_files_SHA_size_matched', 'phase_request_response_stage_context_store_counts']}, ensure_ascii=False, indent=2))
