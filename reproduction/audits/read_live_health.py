#!/usr/bin/env python3
"""Read-only live campaign health. No inference, credentials or file writes."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, TypeError):
        return False


def main():
    root = Path('/workspace/hw3-lightmem')
    sys.path.insert(0, str(root / 'reproduction'))
    from api_global_budget import read_summary
    main_phase = root / 'artifacts/openai-first-main-v4'
    engine = main_phase / 'engine'
    ft = root / 'artifacts/fulltext-gpt-lme-v1'
    ms, es, ep = (read(p) for p in [main_phase/'status.json', engine/'status.json', engine/'plan.json'])
    fs, fp, fr = (read(ft/p) for p in ['status.json', 'plan.json', 'results.json'])
    mb, fb = (read_summary(p/'global_api_budget.sqlite') for p in [engine, ft])
    prior = []
    for record in read(main_phase/'budget_transfer.json')['prior_evidence']:
        phase = Path(record['phase'])
        same = all(sha(phase/name) == record[key] for name,key in [
            ('status.json','status_sha256'), ('plan.json','plan_sha256'),
            ('global_api_budget.sqlite','ledger_sha256')])
        prior.append({'phase':str(phase), 'stable':same})
    expected_ft = {
        'api_usage.json':'f415381b9b1759f36faf59a000b1c66614e257c2a6abcb451214cdc3b430c4ed',
        'global_api_budget.sqlite':'611df0af0faed4be4ec73ad4b698ee780aa0d0c5797d975d271b852da1c0e119',
        'plan.json':'692bc7b727e7282d419b41b77769d3ec0c53c278dd652313bcc8cc7f322c648f',
        'preflight.json':'dbebd166c7ce4b1fdd3120b61548c43315fe35b7668dede3717a7b0435943f28',
        'results.json':'d207d5001192b30aec7ed87ce32c0201260ec223d89dc20743de644406a195ac',
        'status.json':'d5f5dca54cb0819ec01ad011e32769cbeca56bc215478e28910ada0a22dc7841'}
    qa = judged = 0
    actual_ids = []
    for item in fp['protocol']['selection']:
        folder = ft/'questions'/hashlib.sha256(item['question_id'].encode()).hexdigest()
        for stage in ['qa','judge']:
            record = read(folder/(stage+'.json'))
            assert (record['question_id'], record['config_hash'], record['status'], record['dataset_index']) == (
                item['question_id'], fp['config_hash'], 'complete', item['dataset_index'])
            actual_ids.append(record['local_request_id'])
            qa += stage == 'qa'
            judged += stage == 'judge'
    raw_ok = (len(actual_ids) == len(set(actual_ids)) == 1000 and
        set(actual_ids) == set(fr['selected_request_ids']) ==
        {p.stem for p in (ft/'responses').glob('*.json')} ==
        {p.name.removesuffix('.json.gz') for p in (ft/'requests').glob('*.json.gz')})
    local_entries = read(ft/'api_usage.json')['entries']
    output = {'checked_at':datetime.now(timezone.utc).isoformat(),
        'LightMem':{'status':ms['status'], 'strict_all_9_complete':ms['complete_all_9_rows'],
            'PID':ms['controller_pid'], 'alive':alive(ms['controller_pid']),
            'workers':{k:{'pid':p,'alive':alive(p)} for k,p in ms['active_worker_pids'].items()},
            'jobs':{k:{a:b for a,b in v.items() if a in ['status','pid','started_at','ended_at','returncode']}
                    for k,v in es['jobs'].items()},
            'archives':{k:v['status'] for k,v in es.get('archives',{}).items()},
            'budget':mb, 'old_evidence':prior,
            'sources_match':{n:sha(root/'reproduction'/n)==h for n,h in ep['source_sha256'].items()},
            'remaining_seconds':ms['remaining_seconds'], 'error':ms.get('error_type'), 'drain':ms.get('drain')},
        'FullText':{'status':fs['status'], 'PID':57988, 'alive':alive(57988), 'coverage':fs['coverage'],
            'actual_QA_stages':qa, 'actual_judge_stages':judged, 'raw_1000_identity_sets_match':raw_ok,
            'critical_evidence_unchanged':{n:sha(ft/n)==h for n,h in expected_ft.items()},
            'budget':fb, 'local_successes':sum(x['status']=='success' for x in local_entries),
            'local_actual_nusd':sum(x['actual_nusd'] or 0 for x in local_entries),
            'sources_match':{n:sha(root/'reproduction'/n)==h for n,h in fp['protocol']['source_sha256'].items()},
            'error':fs.get('error_type')},
        'combined_actual_USD':round(11.49578925+mb['spent_usd']+fb['spent_usd']+.11372115,8),
        'combined_committed_USD_with_prep_actual':round(11.54806620+mb['committed_usd']+fb['committed_usd']+.11372115,8),
        'API_caps_USD':65, 'read_only':True, 'model_requests_sent':0, 'remote_writes':0}
    print(json.dumps(output))


if __name__ == '__main__':
    main()
