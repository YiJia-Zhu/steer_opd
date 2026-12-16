"""Paired outcomes on held-out DAPO questions, clustered over four rollouts per question."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'outputs/step_6_summary/v7'


def read(method):
    data = json.loads((OUT / f'generate32_{method}.json').read_text())
    assert data['update']['method'] == method
    rows = data['rows']
    assert len(rows) == 128 and len(set(r['q'] for r in rows)) == 32
    assert all(len({r['q'] for r in block}) == 1 and [r['seed'] for r in block] == [42,43,44,45]
               for block in [rows[i:i+4] for i in range(0,128,4)])
    assert data['correct'] == sum(r['correct'] for r in rows)
    assert data['stops'] == Counter(r['stop'] for r in rows)
    scores = np.array([int(r['correct']) for r in rows]).reshape(-1,4)
    status = dict(correct=data['correct'], stops=data['stops'], any_correct=int((scores.max(1)>0).sum()),
                  mean_tokens=float(np.mean([r['length'] for r in rows])),
                  per_seed_pct=(100*scores.mean(0)).tolist(), gradient_norm=data['update']['norm'])
    metadata = (data['update']['update_ids'], data['sampling'], data['repetition'],
                [(r['q'],r['seed'],r['gold']) for r in rows])
    return scores, status, metadata, rows


def compare(method):
    a, x, meta, before = read('vanilla')
    b, y, new, after = read(method)
    if meta != new:
        raise ValueError('Unmatched training data, sampling, questions or seeds')
    delta = 100*(b-a).mean(1)
    boot = np.random.default_rng(42).choice(delta,(100000,len(delta))).mean(1)
    flips = [dict(q=u['q'],seed=u['seed'],gold=u['gold'],win=v['correct'],
                  original=[u['stop'],u['answer'],u['length']],new=[v['stop'],v['answer'],v['length']])
             for u,v in zip(before,after,strict=True) if u['correct']!=v['correct']]
    return dict(vanilla=x, **{method:y}, delta_pp=float(delta.mean()),
                variance_of_difference_pp2=float(delta.var(ddof=1)/len(delta)),
                ci95_pp=np.quantile(boot,[.025,.975]).tolist(), better=int((delta>0).sum()),
                worse=int((delta<0).sum()), flips=flips)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=['v7','v71','v72'])
    args = parser.parse_args()
    report = compare(args.method)
    (OUT / f'holdout_{args.method}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='flips'})
    print(report['flips'][:4])
