#!/usr/bin/env python3
"""Display recorded completed results, not a rerun or model inference."""
import json
from pathlib import Path

def main():
    v=json.loads((Path(__file__).resolve().parents[1]/'results/results.json').read_text())
    assert len(v['rows'])==13
    print('Recorded GPT-4o-mini reproduction results (no inference)')
    print('benchmark\tmethod\tconfig\tvariant\tcorrect/denominator\taccuracy %\tpaper %')
    for x in v['rows']:
        assert x['scientific_coverage_verified']
        assert abs(x['correct']/x['accounted_denominator']*100-x['observed_accuracy_percent'])<1e-9
        config=f"r={x['r']},th={x['th']}" if 'r' in x else '-'
        print(f"{x['benchmark']}\t{x['method']}\t{config}\t{x['variant']}\t"
              f"{x['correct']}/{x['accounted_denominator']}\t{x['observed_accuracy_percent']:.2f}\t{x['paper_accuracy_percent']:.2f}")
    return 0
if __name__=='__main__': raise SystemExit(main())
