"""Audit whole-text benchmark grades against the last boxed answer on normal completions."""

from collections import Counter, defaultdict
import argparse
import json

import numpy as np

from v76_report import D, ROOT, read
from v76_benchmarks import responses
from v7_compare import compare_scores, PILOT, variances
from steer_opd.training.verl_entry import activate_verl
from steer_opd.training.p0_protocol import graded_correct
from steer_opd.sft_baseline import final_boxed_answer
from steer_opd.resumable_core import atomic_json


def gold_answers():
    def records(rel):
        return [json.loads(line) for line in (ROOT / 'assets/datasets' / rel).read_text().splitlines()]
    gold = {}
    for path in ['MATH-500/test.jsonl', 'AIME2025/aime2025-I.jsonl', 'AIME2025/aime2025-II.jsonl']:
        for i, row in enumerate(records(path)):
            gold[f'{path}:{i}'] = str(row['answer']).strip()
    assert len(gold) == 530
    return gold


def method(rows, gold):
    counts, examples = {}, {}
    metrics = defaultdict(dict)
    for b, (nq, slots) in PILOT.items():
        c, by_q, diffs = Counter(), defaultdict(list), []
        for (bench, q, slot), row in rows.items():
            if bench != b:
                continue
            answer = final_boxed_answer(row['text'])
            normal = row['finish_reason'] == 'stop' and row['stop_reason'] != 'repetition_detected'
            tag = '</think>' in row['text']
            hit = row['correct']
            boxed = bool(answer and graded_correct(row['text'], gold[q]))
            group = 'normal' if normal else 'unfinished'
            c['total'] += 1
            c[group] += 1
            c['official'] += hit
            c[group + '_official'] += hit
            c[group + '_last_box'] += boxed
            c[group + '_official_no_box'] += hit and answer is None
            c[group + '_disagree'] += hit != boxed
            c['closing_tag'] += tag
            c['closing_tag_normal'] += tag and normal
            c['closing_tag_official'] += tag and hit
            c['closing_tag_normal_box'] += tag and normal and boxed
            by_q[q].append([hit, normal and hit, boxed, normal and boxed])
            if hit != boxed or (hit and not normal):
                diffs.append(dict(q=q, slot=slot, official=hit, last=boxed, normal=normal, tag=tag,
                                  box=answer, gold=gold[q], end=row['text'][-100:]))
        assert len(by_q) == nq and all(len(v) == slots for v in by_q.values())
        scores = np.array([by_q[q] for q in sorted(by_q)], dtype=float).mean(1)
        for j, key in enumerate(['official', 'normal', 'last_box', 'normal_last_box']):
            metrics[key][b] = scores[:, j]
            c[key + '_covered'] = int((scores[:, j] > 0).sum())
        counts[b], examples[b] = c, diffs
    return counts, examples, metrics


def main(formal, step=None, *, base=D):
    activate_verl()
    step = (step or 24) if formal else 2
    suffix = str(step) if formal else ''
    data, methods, metrics = read(base / f'benchmarks{suffix}.json'), {}, defaultdict(dict)
    assert data['vs_vanilla']['step'] == step
    gold = gold_answers()
    for m in data['folders']:
        c, diffs, results = method(responses(ROOT / data['folders'][m]), gold)
        methods[m] = dict(counts=c, differences=diffs)
        print(m, c, flush=True)
        for name, values in results.items():
            metrics[name][m] = values
    report = dict(methods=methods, comparisons={})
    for name, scores in metrics.items():
        result = compare_scores(step, scores)
        for m, v in result['comparisons'].items():
            v['var_pp2'] = variances({b: scores[m][b] - scores['vanilla'][b] for b in PILOT})
            print(name, m, v['delta_pp'], v['ci95_pp'], v['var_pp2'])
        report['comparisons'][name] = result
    assert report['comparisons']['official']['methods'] == data['vs_vanilla']['methods']
    atomic_json(base / f'answer_audit{suffix}.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--formal', action='store_true')
    parser.add_argument('--step', type=int, choices=range(3, 65))
    args = parser.parse_args()
    if args.step and not args.formal:
        parser.error('--step requires --formal')
    main(args.formal, args.step)
