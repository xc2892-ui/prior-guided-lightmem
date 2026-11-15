#!/usr/bin/env python3
"""Budgeted FullText run using unchanged official LongMemEval pure functions.

No upstream CLI, credentials-in-argv, retries, or failure-skipping loops run.
The LightMem process/environment/ledger are never modified by this controller.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager, redirect_stdout
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import sys
import time
import uuid

import fulltext_official as official

CAP = Decimal('15')
MODEL = official.MODEL
DEADLINE = '2026-11-13T22:46:11+00:00'
QA_INTERVAL = 20
DATA_SHA = 'd6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('x') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def question(root, sid):
    return Path(root) / 'questions' / hashlib.sha256(sid.encode()).hexdigest()


@contextmanager
def lock(path):
    with Path(path).open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare(root):
    main = read(root / 'artifacts/openai-first-main-v4/engine/plan.json')
    job = next(j for j in main['jobs'] if j['kind'] == 'lme')
    data_path = Path(job['command'][job['command'].index('--data') + 1])
    if sha(data_path) != job['dataset_sha256'] or job['dataset_sha256'] != DATA_SHA:
        raise RuntimeError('Frozen dataset checksum mismatch')
    data = read(data_path); ids = [x['question_id'] for x in data]
    if len(ids) != 500 or len(set(ids)) != 500:
        raise RuntimeError('FullText requires the exact 500 unique dataset IDs')
    message_keys = sorted({k for item in data for session in item['haystack_sessions'] for m in session for k in m})
    if set(message_keys) - {'role','content','has_answer'}:
        raise RuntimeError('Unexpected history annotation needs explicit leak review')
    sources = {name: sha(root / 'reproduction' / name) for name in (
        'run_fulltext_baseline.py', 'fulltext_official.py', 'api_meter.py', 'api_global_budget.py')}
    op = official.load_official()
    protocol = {'benchmark': 'LongMemEval-S', 'method': 'FullText', 'model': MODEL,
        'dataset_path': str(data_path), 'dataset_sha256': job['dataset_sha256'],
        'selection': [{'dataset_index': i, 'question_id': sid} for i, sid in enumerate(ids)],
        'target_qa': 500, 'paper_excluded': 0, 'source_sha256': sources,
        'audited_history_message_key_union': message_keys,
        'official_source_proof': op.proof,
        'scientific_settings': {'retriever_type': 'orig-session', 'topk_context': 1000,
            'useronly': False, 'history_format': 'json', 'cot': False, 'con': False,
            'merge_key_expansion_into_value': 'none', 'context_window': 128000,
            'history_token_cap': 126200, 'qa_output_cap': official.GEN_LENGTH,
            'judge_output_cap': 10, 'temperature': 0, 'n': 1,
            'history_overflow_policy': 'Unchanged official earliest token prefix truncation'},
        'operational_settings': {'stream': False, 'SDK_retries': 0, 'upstream_backoff_disabled': True,
            'timeout_seconds': 300, 'QA_minimum_start_interval_seconds': QA_INTERVAL,
            'history_workers': 1, 'budget_USD': 15, 'compute_deadline': DEADLINE,
            'gold_and_evidence_annotations_not_in_QA': True},
        'comparison': {'author_ACC_percent': 56.80, 'author_Total_k': 105.07,
            'historical_LightMem_Table2_FullText_payload_not_established': True,
            'implementation': 'Official benchmark FullText functions, not the later LightMem toolkit defaults',
            'paper_Total_input_output_split_unknown': True},
        'budget_scope': {'FullText': 15, 'LightMem_main_unchanged': 49,
            'preparation_unchanged': 1, 'combined_API_envelopes': 65,
            'cash_ceiling_CNY': 1000, 'no_new_GPU_rental': True}}
    return data, protocol, canonical(protocol), op


def messages_and_count(item, enc, op):
    with redirect_stdout(io.StringIO()):
        messages = official.build_fulltext_messages(item, enc, official=op)
    # Model API chat framing overhead allowance; official leaves 1000 tokens.
    count = sum(len(enc.encode(m['content'], allowed_special={'<|endoftext|>'})) for m in messages) + 8
    if count + official.GEN_LENGTH > 128000:
        raise RuntimeError('QA prompt plus output exceeds model context')
    json.dumps(messages, ensure_ascii=False).encode('utf-8', errors='strict')
    return messages, count


def preflight(data, protocol, config_hash, op):
    import tiktoken
    enc = tiktoken.get_encoding('o200k_base'); rows = []
    for i, item in enumerate(data):
        if len(item['haystack_sessions']) > 1000:
            raise RuntimeError('topk_context would discard a session')
        messages, count = messages_and_count(item, enc, op)
        with redirect_stdout(io.StringIO()):
            full = official.build_fulltext_prompt(item, enc, official=op, max_retrieval_length=10**9)
        untruncated = len(enc.encode(full, allowed_special={'<|endoftext|>'})) + 8
        rows.append({'dataset_index': i, 'question_id': item['question_id'],
            'request_messages_sha256': canonical(messages), 'estimated_input_tokens': count,
            'untruncated_input_tokens': untruncated, 'history_truncated': full != messages[0]['content'],
            'sessions': len(item['haystack_sessions']),
            'messages': sum(len(s) for s in item['haystack_sessions'])})
    return {'status': 'zero_API_preflight', 'config_hash': config_hash, 'protocol': protocol,
        'API_requests': 0, 'rows': rows, 'min_input_tokens': min(r['estimated_input_tokens'] for r in rows),
        'max_input_tokens': max(r['estimated_input_tokens'] for r in rows),
        'mean_input_tokens': sum(r['estimated_input_tokens'] for r in rows) / 500,
        'truncated_histories': sum(r['history_truncated'] for r in rows),
        'nominal_QA_input_USD_no_cache': sum(r['estimated_input_tokens'] for r in rows) * .15 / 1e6}


class Audit:
    def __init__(self, root, meter):
        self.root, self.meter = root, meter
        self.current = None; self.request_ids = {}; self.last_response_id = None

    @contextmanager
    def installed(self):
        old_prepare, old_settle = self.meter.APIMeter.prepare, self.meter.APIMeter.settle
        audit = self
        def prepare(instance, resource, args, kwargs):
            result = old_prepare(instance, resource, args, kwargs)
            _, body, identifier = result
            try:
                if audit.current is None:
                    raise RuntimeError('Request outside a fixed question/stage')
                global_id = instance._global_ids[identifier]
                info = {'question_id': audit.current[0], 'stage': audit.current[1],
                        'local_request_id': identifier, 'global_request_id': global_id,
                        'request_sha256': canonical(body), 'prepared_at': utc(), 'body': body}
                path = audit.root / 'requests' / (identifier + '.json.gz')
                path.parent.mkdir(exist_ok=True)
                with path.open('xb') as raw:
                    with gzip.GzipFile(fileobj=raw, mode='wb') as f:
                        f.write(json.dumps(info, ensure_ascii=False).encode())
                    raw.flush(); os.fsync(raw.fileno())
                audit.request_ids[identifier] = {'question_id': audit.current[0], 'stage': audit.current[1], 'global_request_id': global_id}
                return result
            except BaseException as exc:
                # The transport has not been called, but never silently drop
                # an allocated reservation or lose its identity on audit IO error.
                try:
                    instance.unknown(identifier, 'FullTextAuditBeforeSend')
                finally:
                    instance.fail(exc)
                raise
        def settle(instance, identifier, response, seconds):
            error = None; result = None
            try:
                result = old_settle(instance, identifier, response, seconds)
            except BaseException as e:
                error = e
            write(audit.root / 'responses' / (identifier + '.json'), {
                **audit.request_ids[identifier], 'local_request_id': identifier,
                'recorded_at': utc(), 'settlement_succeeded': error is None,
                'settlement_error_type': type(error).__name__ if error else None,
                'network_seconds': seconds, 'response': response.model_dump(mode='json'),
                'provider_request_id': getattr(response, '_request_id', None)})
            audit.last_response_id = identifier
            if error:
                raise error
            return result
        self.meter.APIMeter.prepare, self.meter.APIMeter.settle = prepare, settle
        try:
            yield self
        finally:
            self.meter.APIMeter.prepare, self.meter.APIMeter.settle = old_prepare, old_settle


def aggregate(root, data, config_hash, *, op=None, proof_rows=None):
    op = op or official.load_official()
    entries = read(root / 'api_usage.json')['entries'] if (root / 'api_usage.json').exists() else []
    ledger = {e['id']: e for e in entries}
    if len(ledger) != len(entries):
        raise RuntimeError('Duplicate local request identity')
    ids = {x['question_id'] for x in data}; expected_folders = {question(root, sid).name for sid in ids}
    actual_folders = {p.name for p in (root / 'questions').iterdir()} if (root / 'questions').exists() else set()
    if actual_folders - expected_folders:
        raise RuntimeError('Unexpected question directory')
    qa_count = judged = correct = 0; selected_requests = set(); by_type = {}
    for item in data:
        folder = question(root, item['question_id']); records = {}
        for stage in ('qa', 'judge'):
            path = folder / (stage + '.json')
            if not path.exists():
                continue
            r = read(path)
            if r.get('question_id') != item['question_id'] or r.get('config_hash') != config_hash or r.get('stage') != stage:
                raise RuntimeError('Question stage identity/config mismatch')
            if r['status'] == 'complete':
                records[stage] = r
                rid = r['local_request_id']
                if rid in selected_requests:
                    raise RuntimeError('Request reused across stages')
                selected_requests.add(rid)
                response = read(root / 'responses' / (rid + '.json'))
                if (response['question_id'], response['stage'], response['local_request_id'],response['settlement_succeeded']) != (item['question_id'], stage, rid,True):
                    raise RuntimeError('Response identity/settlement mismatch')
                with gzip.open(root / 'requests' / (rid + '.json.gz'), 'rt') as f:
                    request = json.load(f)
                body = request['body']; raw = response['response']
                if (request['question_id'],request['stage'],request['local_request_id']) != (item['question_id'],stage,rid):
                    raise RuntimeError('Raw request identity mismatch')
                if (request['request_sha256'] != canonical(body) or r['messages_sha256'] != canonical(body['messages'])
                        or body['model'] != MODEL or body['max_tokens'] != (official.GEN_LENGTH if stage == 'qa' else 10)
                        or body['n'] != 1 or body['temperature'] != 0 or body['stream'] is not False):
                    raise RuntimeError('Request body differs from frozen stage')
                if stage == 'qa' and proof_rows is not None and r['messages_sha256'] != proof_rows[item['question_id']]['request_messages_sha256']:
                    raise RuntimeError('QA request differs from all-ID preflight')
                if stage == 'judge':
                    answer = records['qa']['text'] if 'qa' in records else read(folder / 'qa.json')['text']
                    expected = [{'role':'user','content':official.build_judge_prompt(item,answer,official=op)}]
                    if body['messages'] != expected:
                        raise RuntimeError('Judge input is not linked to the real QA/gold')
                choice = raw['choices'][0]
                if len(raw['choices']) != 1 or choice['message']['content'].strip() != r['text'] or choice['finish_reason'] != r['finish_reason']:
                    raise RuntimeError('Stage text/finish reason differs from actual SDK response')
                paid = ledger.get(rid)
                usage = raw['usage']; cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
                expected_usage = {'prompt_tokens':usage['prompt_tokens'],'completion_tokens':usage['completion_tokens'],'cached_prompt_tokens':cached}
                if (not paid or paid['status'] != 'success' or paid['stage'] != stage
                        or paid['usage'] != expected_usage or paid['response_model'] != raw['model']
                        or paid['request_id'] != response['provider_request_id']
                        or paid['actual_nusd'] != (usage['prompt_tokens']-cached)*150+cached*75+usage['completion_tokens']*600):
                    raise RuntimeError('Raw response and settled local ledger differ')
                if not r['started_at'] <= paid['started_at'] <= paid['ended_at'] <= r['completed_at']:
                    raise RuntimeError('Settled request lies outside its actual stage interval')
        qa_count += int('qa' in records)
        if 'judge' in records:
            if 'qa' not in records or type(records['judge'].get('correct')) is not bool:
                raise RuntimeError('Judge lacks actual QA or bool label')
            if records['judge']['correct'] != official.official_score(records['judge']['text'], official=op):
                raise RuntimeError('Official score mismatch')
            judged += 1; correct += int(records['judge']['correct'])
            b = by_type.setdefault(item['question_type'], {'correct': 0, 'judged': 0})
            b['judged'] += 1; b['correct'] += int(records['judge']['correct'])
    return {'method': 'FullText', 'target': 500, 'actual_QA': qa_count,
        'actual_judged': judged, 'accounted': judged, 'paper_excluded': 0, 'correct': correct,
        'complete': qa_count == judged == 500, 'accuracy': correct / 500 if judged == 500 else None,
        'author_accuracy': .568, 'accuracy_difference_percentage_points': (correct / 500 - .568) * 100 if judged == 500 else None,
        'by_question_type': by_type, 'selected_request_ids': sorted(selected_requests),
        'memory_construction_LLM_calls': 0, 'memory_construction_LLM_tokens': 0,
        'config_hash': config_hash}


def verify_global(root, selected_ids):
    local = {e['id']:e for e in read(root/'api_usage.json')['entries']}
    db = sqlite3.connect((root/'global_api_budget.sqlite').as_uri()+'?mode=ro',uri=True)
    try:
        db.row_factory = sqlite3.Row;db.execute('PRAGMA query_only=ON');db.execute('BEGIN')
        rows = {r['id']:dict(r) for r in db.execute('SELECT * FROM requests')}
        matched = set()
        for rid in selected_ids:
            with gzip.open(root/'requests'/(rid+'.json.gz'),'rt') as f: req=json.load(f)
            gid=req['global_request_id'];r=rows.get(gid);e=local[rid]
            if gid in matched or not r or (r['status'],r['stage'],r['model'],r['run_tag']) != ('success',e['stage'],MODEL,str(root)):
                raise RuntimeError('Global request identity/status mismatch')
            if r['actual_nusd'] != e['actual_nusd'] or json.loads(r['usage_json']) != e['usage']:
                raise RuntimeError('Per-request global/local fee mismatch')
            matched.add(gid)
        if matched != set(rows):
            raise RuntimeError('Global request rows not exactly the selected actual calls')
    finally:
        db.close()


def execute(args, data, protocol, config_hash, op):
    import tiktoken, httpx
    from openai import OpenAI
    import api_meter as metering
    import api_global_budget as gate
    root = args.phase_root
    deadline = datetime.fromisoformat(DEADLINE).timestamp()
    if time.time() >= deadline:
        raise RuntimeError('Compute deadline reached')
    if not args.key_stdin or sys.stdin.isatty():
        raise RuntimeError('Protected credential stdin required')
    key = sys.stdin.readline().strip()
    if not key.startswith('sk-') or len(key) < 20:
        raise RuntimeError('Missing protected credential')
    os.environ['OPENAI_API_KEY'] = key
    for name in ('OPENAI_BASE_URL', 'OPENAI_API_BASE', 'OPENROUTER_API_KEY', 'OPENAI_LOG'):
        os.environ.pop(name, None)
    # Override any inherited LightMem gate. Never open/initialize its ledger.
    os.environ['HW3_GLOBAL_API_LEDGER'] = str(root / 'global_api_budget.sqlite')
    os.environ['HW3_GLOBAL_API_CAP_USD'] = str(CAP)
    root.mkdir(parents=True, exist_ok=True)
    with lock(root / 'controller.lock'):
        plan_path = root / 'plan.json'
        if plan_path.exists():
            if read(plan_path) != {'config_hash': config_hash, 'protocol': protocol}:
                raise RuntimeError('Existing FullText protocol differs')
            previous = read(root / 'status.json')
            if previous['status'] != 'pilot_complete' or args.mode == 'pilot':
                raise RuntimeError('Previous failed/interrupted FullText requires review; no automatic replay')
        else:
            if any(p.name != 'controller.lock' for p in root.iterdir()):
                raise RuntimeError('Existing output without protocol')
            write(plan_path, {'config_hash': config_hash, 'protocol': protocol})
            write(root / 'preflight.json', read(args.preflight_file))
            bundle = root / 'implementation'; bundle.mkdir()
            for name, expected in protocol['source_sha256'].items():
                if sha(args.root / 'reproduction' / name) != expected:
                    raise RuntimeError('Source changed')
                shutil.copy2(args.root / 'reproduction' / name, bundle / name)
            shutil.copytree(official.DEFAULT_SOURCE_ROOT, bundle / 'official_sources')
        gate.GlobalBudgetGate(root / 'global_api_budget.sqlite', CAP).assert_healthy()
        audit = Audit(root, metering); enc = tiktoken.get_encoding('o200k_base')
        proof = read(args.preflight_file)
        rows = {r['question_id']: r for r in proof['rows']}
        progress = aggregate(root,data,config_hash,op=op,proof_rows=rows)
        last_qa = 0.0
        header_limit = {}
        def header_hook(response):
            nonlocal header_limit
            allowed = ['x-request-id', 'x-ratelimit-limit-tokens', 'x-ratelimit-remaining-tokens',
                       'x-ratelimit-reset-tokens', 'x-ratelimit-limit-requests', 'x-ratelimit-remaining-requests']
            header_limit = {k: response.headers[k] for k in allowed if k in response.headers}
            write(root / 'headers' / (uuid.uuid4().hex + '.json'), {'received_at': utc(), 'status_code': response.status_code, 'headers': header_limit})
        def save(status, error_type=None):
            r = progress
            write(root / 'status.json', {'status': status, 'controller_pid': os.getpid(),
                'updated_at': utc(), 'config_hash': config_hash, 'coverage': {k: r[k] for k in (
                    'actual_QA','actual_judged','accounted','paper_excluded','correct','complete')},
                'API': gate.read_summary(root / 'global_api_budget.sqlite'),
                'deadline': DEADLINE, 'error_type': error_type, 'last_rate_headers': header_limit,
                'LightMem_unchanged': True, 'pod_shutdown': 'manual'})
            return r
        try:
            save('running')
            http = httpx.Client(timeout=300, event_hooks={'response': [header_hook]})
            with OpenAI(api_key=key, max_retries=0, timeout=300, http_client=http) as client, audit.installed(), metering.metered_openai(root / 'api_usage.json', float(CAP)) as meter:
                selected = data[:3] if args.mode == 'pilot' else data
                for item in selected:
                    folder = question(root, item['question_id']);folder.mkdir(parents=True, exist_ok=True)
                    for stage, cap in (('qa', official.GEN_LENGTH), ('judge', 10)):
                        path = folder / (stage + '.json')
                        if path.exists():
                            r = read(path)
                            if r.get('status') != 'complete' or r.get('config_hash') != config_hash:
                                raise RuntimeError('Unfinished stage requires reviewed recovery')
                            continue
                        if time.time() >= deadline - 310:
                            raise TimeoutError('Insufficient time before compute cutoff')
                        if stage == 'qa':
                            messages, _ = messages_and_count(item, enc, op)
                            if canonical(messages) != rows[item['question_id']]['request_messages_sha256']:
                                raise RuntimeError('QA payload differs from zero-API preflight')
                            wait = max(0, QA_INTERVAL - (time.monotonic() - last_qa))
                            # Leave headroom for the active LightMem model quota.
                            if header_limit.get('x-ratelimit-remaining-tokens', '').isdigit() and int(header_limit['x-ratelimit-remaining-tokens']) < 300000:
                                wait = max(wait, 60)
                            if wait:
                                time.sleep(min(wait, max(0, deadline - time.time() - 310)))
                            if time.time() >= deadline - 310:
                                raise TimeoutError('Compute cutoff after quota wait')
                            last_qa = time.monotonic()
                        else:
                            answer = read(folder / 'qa.json')['text']
                            messages = [{'role': 'user', 'content': official.build_judge_prompt(item, answer, official=op)}]
                        marker = {'question_id': item['question_id'], 'dataset_index': rows[item['question_id']]['dataset_index'],
                            'config_hash': config_hash, 'stage': stage, 'status': 'in_progress', 'started_at': utc(),
                            'messages_sha256': canonical(messages)}
                        write(path, marker); audit.current = (item['question_id'], stage)
                        begin = time.monotonic()
                        try:
                            with metering.stage(stage):
                                response = client.chat.completions.create(model=MODEL, messages=messages, n=1, temperature=0, max_tokens=cap, stream=False)
                                meter.assert_healthy()
                            text = response.choices[0].message.content
                            if not isinstance(text, str) or not text.strip():
                                raise RuntimeError('Empty response; no fabricated score')
                            text = text.strip()
                            completed = {**marker, 'status': 'complete', 'completed_at': utc(),
                                'wall_seconds': time.monotonic() - begin, 'text': text,
                                'finish_reason': response.choices[0].finish_reason,
                                'local_request_id': audit.last_response_id}
                            if stage == 'judge':
                                completed['correct'] = official.official_score(text, official=op)
                            write(path, completed)
                            if stage == 'qa':
                                progress['actual_QA'] += 1
                            else:
                                progress['actual_judged'] += 1; progress['accounted'] += 1
                                progress['correct'] += int(completed['correct'])
                            progress['complete'] = progress['actual_QA'] == progress['actual_judged'] == 500
                        except BaseException as exc:
                            write(path, {**marker, 'status': 'infra_failure', 'failed_at': utc(), 'error_type': type(exc).__name__,
                                'recovery': 'Preserve request/response/fees. No automatic retry or false label.'})
                            raise
                    save('running')
                result = aggregate(root, data, config_hash,op=op,proof_rows=rows)
                api = gate.read_summary(root / 'global_api_budget.sqlite')
                result['API'] = api
                result['pilot_only'] = args.mode == 'pilot'
                if api['unknown_requests'] or api['in_flight_requests'] or api['hard_stop_reason']:
                    raise RuntimeError('Fees unresolved')
                verify_global(root,result['selected_request_ids'])
                if args.mode != 'pilot':
                    entries = read(root / 'api_usage.json')['entries']
                    success = [e for e in entries if e['status'] == 'success']
                    if (not result['complete'] or len(success) != 1000
                        or set(result['selected_request_ids']) != {e['id'] for e in success}
                        or sum(e['actual_nusd'] for e in success) != round(api['spent_usd'] * 1e9)):
                        raise RuntimeError('Fixed 500-ID coverage/1000 actual calls/billing reconciliation failed')
                write(root / 'results.json', result)
                save('pilot_complete' if args.mode == 'pilot' else 'complete')
                print(json.dumps({'status': 'pilot_complete' if args.mode == 'pilot' else 'complete',
                    'actual_judged': result['actual_judged'], 'accuracy': result['accuracy'], 'API': api}), flush=True)
        except BaseException as exc:
            save('infra_failure', type(exc).__name__)
            raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/workspace/hw3-lightmem'))
    p.add_argument('--phase-root', type=Path)
    p.add_argument('--mode', choices=['inspect','pilot','run'], default='inspect')
    p.add_argument('--preflight-file', type=Path, default=Path('/tmp/hw3-fulltext-preflight.json'))
    p.add_argument('--execute', action='store_true');p.add_argument('--key-stdin', action='store_true')
    a = p.parse_args(argv);a.root = a.root.resolve()
    a.phase_root = (a.phase_root or a.root / 'artifacts/fulltext-gpt-lme-v1').resolve()
    if not a.phase_root.is_relative_to(a.root / 'artifacts') or a.phase_root == a.root / 'artifacts':
        raise RuntimeError('FullText output must be an isolated artifacts directory')
    if 'openai-first-main' in a.phase_root.as_posix():
        raise RuntimeError('Never use the LightMem output tree')
    data, protocol, config_hash, op = prepare(a.root)
    if a.mode == 'inspect':
        proof = preflight(data, protocol, config_hash, op)
        write(a.preflight_file, proof)
        print(json.dumps({k: v for k,v in proof.items() if k not in {'rows','protocol'}}, indent=2))
        return 0
    if not a.execute:
        raise RuntimeError('Explicit execution required')
    proof = read(a.preflight_file)
    if proof['status'] != 'zero_API_preflight' or proof['config_hash'] != config_hash or len(proof['rows']) != 500:
        raise RuntimeError('Matching zero-API all-500 preflight required')
    execute(a, data, protocol, config_hash, op)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            raise
        print(json.dumps({'status':'refused_or_failed','error_type':type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2)
