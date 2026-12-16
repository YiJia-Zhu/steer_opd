"""Verify and compare one-step runs. Split GPUs before estimating differences."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from v76_items import PANEL, BASE, questions, reserve_questions, read
from v7_pilot import sha
from steer_opd.resumable_core import atomic_json
from steer_opd.sft_baseline import final_boxed_answer
from steer_opd.training.verl_entry import activate_verl
from steer_opd.training.p0_protocol import graded_correct
from steer_opd.generation_policy import student_sampling, REPETITION_DETECTION

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapo_compare import paired


def compare(a, b, ids):
    d = np.array([int(y['correct']) - int(x['correct']) for x, y in zip(a, b, strict=True)]).reshape(-1, 4)
    delta = d.mean(1)
    result = paired([delta], np.random.default_rng(42))
    normal = np.array([x['stop'] == y['stop'] == 'stop' for x, y in zip(a, b, strict=True)]).reshape(-1, 4)
    result.update(
        mean_var_pp2=float((delta * 100).var(ddof=1) / len(delta)),
        better=int((delta > 0).sum()),
        worse=int((delta < 0).sum()),
        slot_delta_pp=(d.mean(0) * 100).tolist(),
        slot_delta_var_pp2=float((d.mean(0) * 100).var(ddof=1)),
        both_stopped=int(normal.sum()),
        net_both_stopped=int(d[normal].sum()),
        net_other=int(d[~normal].sum()),
        by_question=dict(zip(ids, delta.tolist(), strict=True)),
    )
    result['flips'] = [
        dict(
            q=ids[i // 4],
            index=i,
            seed=x['seed'],
            gold=x['gold'],
            win=y['correct'],
            before=[x['stop'], x['answer'], x['length']],
            after=[y['stop'], y['answer'], y['length']],
        )
        for i, (x, y) in enumerate(zip(a, b, strict=True))
        if x['correct'] != y['correct']
    ]
    return result


def verify(panel, start=0, *, reserve=False):
    activate_verl()
    ids = read(panel / 'ids.json')
    items = read(panel / 'items.json')
    qs = (reserve_questions() if reserve else questions())[start : start + len(ids)]
    assert ids == [q['id'] for q in qs]
    assert items['qset'] == [
        dict(id=f'q{i:03d}', question=q['question'], answer=q['answer']) for i, q in enumerate(qs)
    ]
    assert items['sha'] == sha(BASE / 'v76_checks/controls/inputs.pt')
    assert items['model'] == read(BASE / 'v7/quick_pair.json')['training_conditions']['models']['student']
    out = dict(n=len(ids), reserve=reserve, start=start, methods={}, contrasts={})
    records = {}
    for path in sorted(panel.glob('*/results.json')):
        result = read(path)
        u = result['update']
        assert u == read(path.with_name('updated.json'))
        assert u['sha'] == items['sha'] and u['original'] == items['model'] and u['lr'] == 1e-5
        assert u['denominator'] == (
            293881 if u['arm'] in ('vanilla', 'restore', 'residual', 'residual_shuffled') else 191811
        )
        assert result['items'] == sha(panel / 'items.json') and result['repetition'] == REPETITION_DETECTION
        assert result['sampling'] == dict(
            **student_sampling(), max_tokens=16384, repetition_penalty=1.0, ignore_eos=False
        )
        rows = result['rows']
        assert len(rows) == len(qs) * 4
        for i, r in enumerate(rows):
            assert (
                r['q'] == f'q{i // 4:03d}' and r['seed'] == 42 + i % 4 and r['gold'] == qs[i // 4]['answer']
            )
            assert 0 < r['length'] <= 16384 and (r['stop'] != 'length' or r['length'] == 16384)
            assert r['correct'] == (r['stop'] == 'stop' and graded_correct(r['text'], str(r['gold'])))
            r['answer'] = final_boxed_answer(r['text'])
        name = path.parent.name
        assert name in (u['arm'], 'remote_' + u['arm'])
        records[name] = rows
        a = np.array([int(r['correct']) for r in rows]).reshape(-1, 4)
        out['methods'][name] = dict(
            update=u,
            correct=int(a.sum()),
            rate_pct=100 * float(a.mean()),
            stops=dict(Counter(r['stop'] for r in rows)),
            any_correct=int(a.max(1).sum()),
            slot_pct=(a.mean(0) * 100).tolist(),
            slot_var_pp2=float((a.mean(0) * 100).var(ddof=1)),
            mean_var_pp2=float((a.mean(1) * 100).var(ddof=1) / len(ids)),
            mean_tokens=float(np.mean([r['length'] for r in rows])),
        )
    order = [
        'vanilla',
        'external',
        'average',
        'half_shuffled',
        'average_shuffled',
        'half',
        'double',
        'double_shuffled',
        'self_control',
        'self_reverse',
        'placebo',
        'reverse',
        'common',
        'centered',
        'discount',
        'discount_shuffled',
        'restore',
        'residual_shuffled',
        'residual',
    ]
    for x, y in combinations(
        sorted(records, key=lambda k: order.index(out['methods'][k]['update']['arm'])), 2
    ):
        ux, uy = [out['methods'][k]['update'] for k in (x, y)]
        if ux['gpu'] != uy['gpu'] and ux['arm'] != uy['arm']:
            continue
        out['contrasts'][y + '_minus_' + x] = compare(records[x], records[y], ids)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', type=Path, default=PANEL)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--reserve', action='store_true')
    args = ap.parse_args()
    result = verify(args.panel, args.start, reserve=args.reserve)
    atomic_json(args.panel / 'comparison.json', result)
    for k, r in result['methods'].items():
        print(k, r['correct'], r['any_correct'], r['stops'], round(r['mean_tokens']), r['slot_pct'])
    for k, v in result['contrasts'].items():
        print(k, {n: x for n, x in v.items() if n not in ['flips', 'by_question']})
