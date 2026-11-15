#!/usr/bin/env python3
"""Zero-API token/cost bounds using pinned public formatting and QA definitions."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--official-root', type=Path, required=True)
    parser.add_argument('--snap-root', type=Path, required=True)
    parser.add_argument('--tokenizer-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root.resolve() / 'reproduction'))
    import locomo_baselines_official as official
    os.environ['TIKTOKEN_CACHE_DIR'] = str(args.tokenizer_cache.resolve())
    import tiktoken
    with official.no_network():
        encoding = tiktoken.get_encoding('o200k_base')
    data = official.load_data(args.data)
    renderer = official.load_renderer(args.snap_root, encoding)
    rows, all_tokens = [], []
    full_sum = rag_sum = judge_input_sum = 0
    for index, item in enumerate(data):
        records = official.formatted_history(item, renderer)
        packet = official.render_full_context(item, args.snap_root, encoding)
        if not packet['no_truncation'] or packet['raw_message_count'] != len(records):
            raise RuntimeError('Original full-context renderer omitted speeches')
        retrieved = [{'used_content': packet['context']}]
        # Sum of the largest60 encoded raw chunks plus generous header/boundary
        # allowance bounds any top60 result; actual retrieval is not executed.
        chunk_sizes = sorted((len(encoding.encode('Memory: ' + row['rendered_content']))
                              for row in records), reverse=True)
        top60_bound = sum(chunk_sizes[:60]) + 60 * 32
        tokens = []
        for qa_index, qa in official.selected_qa(item):
            messages = official.build_qa_messages(args.official_root, qa['question'], retrieved)
            count = sum(len(encoding.encode(m['content'])) for m in messages) + 32
            if count + 800 >= 128000:
                raise RuntimeError('FullText prompt exceeds unchanged128k context')
            tokens.append(count)
            full_sum += count
            overhead = official.build_qa_messages(args.official_root, qa['question'], [{'used_content': 'x'}])
            fixed = sum(len(encoding.encode(m['content'])) for m in overhead) + 32
            rag_sum += fixed + top60_bound
            judge_base = official.judge_prompt(args.official_root, qa['question'], qa['answer'], '')
            judge_input_sum += len(encoding.encode(judge_base)) + 800 + 128
        rows.append({'history_index': index, 'sample_id': item['sample_id'],
            'raw_speeches': len(records), 'captions': sum(r['BLIP_present'] for r in records),
            'QA': len(tokens), 'full_context_packet_sha256': packet['context_sha256'],
            'no_truncation': packet['no_truncation'],
            'FullText_input_min': min(tokens), 'FullText_input_max': max(tokens),
            'FullText_input_sum': sum(tokens), 'any_top60_chunk_and_header_bound': top60_bound})
        all_tokens.extend(tokens)
    if len(all_tokens) != 1540:
        raise RuntimeError('Fixed1540 denominator mismatch')
    output_reserve = 1540 * (800 + 256) * 600
    def cost_nusd(inputs):
        return (inputs + judge_input_sum) * 150 + output_reserve
    report = {'status': 'zero_API_full_prompt_preflight',
        'at_utc': datetime.now(timezone.utc).isoformat(), 'dataset_SHA256': official.DATA_SHA256,
        'helper_SHA256': hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest(),
        'source_proof': official.source_proof(args.official_root, args.snap_root),
        'API_requests': 0, 'model_or_embedding_inference': 0,
        'pure_original_snap_whole_context_renderer_executed': True,
        'FullText_uses_toolkit_FullContext_class': False,
        'histories': 10, 'raw_speeches': sum(x['raw_speeches'] for x in rows),
        'captions': sum(x['captions'] for x in rows), 'QA': len(all_tokens), 'rows': rows,
        'FullText': {'all_speeches_retained': True, 'all1540_prompts_fit128k_with800_output': True,
            'min_estimated_input': min(all_tokens), 'max_estimated_input': max(all_tokens),
            'mean_estimated_input': full_sum / 1540, 'total_estimated_input': full_sum,
            'uncached_input_USD': full_sum * 150 / 10**9,
            'conservative_QA800_judge256_all_requests_cost_USD': cost_nusd(full_sum) / 10**9,
            'operating_cap_USD': 15,
            'QA_start_interval_seconds': official.settings('FullText')['QA_start_interval_seconds'],
            'all_QA_start_slots_hours': 1540 * official.settings('FullText')['QA_start_interval_seconds'] / 3600},
        'NaiveRAG': {'top_k': 60, 'any_top60_total_input_bound': rag_sum,
            'conservative_QA800_judge256_all_requests_cost_USD': cost_nusd(rag_sum) / 10**9,
            'operating_cap_USD': 5,
            'QA_start_interval_seconds': official.settings('NaiveRAG')['QA_start_interval_seconds'],
            'all_QA_start_slots_hours': 1540 * official.settings('NaiveRAG')['QA_start_interval_seconds'] / 3600,
            'actual_retrieval_not_run': True},
        'judge_input_token_reserve': judge_input_sum,
        'boundary': 'Token-based estimates use locked0.15/0.60USD perM uncached rates. '
            'All QA800/judge256 output reserves included. API usage ledgers remain authoritative. '
            'No model, embedding, HTTP inference or original network CLI was executed.'}
    if cost_nusd(full_sum) >= 15 * 10**9 or cost_nusd(rag_sum) >= 5 * 10**9:
        raise RuntimeError('Proposed independent operating cap does not cover token bounds')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in {'rows', 'source_proof'}}))


if __name__ == '__main__':
    main()
