"""Pair methods on each machine, then estimate the balanced mean on disjoint sets of questions."""

from fractions import Fraction
from math import comb

import numpy as np
from v76_items import BASE, read
from v76_compare import compare, graded_correct, paired, verify
from steer_opd.resumable_core import atomic_json


def combine(panels):
    groups = []
    all_ids = set()
    for summary, prefix in panels:
        assert summary['reserve'] and len({m['update']['gpu'] for m in summary['methods'].values()}) == 1
        contrasts = {k.replace(prefix, ''): v for k, v in summary['contrasts'].items()}
        if not contrasts:
            raise ValueError('Need at least two methods per panel')
        ids = set(next(iter(contrasts.values()))['by_question'])
        assert all(ids == set(v['by_question']) for v in contrasts.values())
        assert not ids.intersection(all_ids)
        all_ids.update(ids)
        groups.append(contrasts)
    result = {}
    for key in sorted(set.intersection(*(set(a) for a in groups))):
        pairs = [g[key] for g in groups]
        ds = [np.array(list(pair['by_question'].values())) for pair in pairs]
        assert len(set(map(len, ds))) == 1
        summary = paired(ds, np.random.default_rng(42))
        summary['paired_var_pp2'] = sum(q['mean_var_pp2'] for q in pairs) / len(ds) ** 2
        summary['within_device_pp'] = [q['delta_pp'] for q in pairs]
        for k in ('better', 'worse', 'net_both_stopped', 'net_other', 'both_stopped'):
            summary[k] = sum(q[k] for q in pairs)
        slots = np.mean([q['slot_delta_pp'] for q in pairs], axis=0)
        summary.update(slot_delta_pp=slots.tolist(), slot_delta_var_pp2=float(slots.var(ddof=1)))
        result[key] = summary
    return result


def order_statistic(n, count, largest_rank):
    """Expectation of the given descending rank in a uniform subset, without replacement."""
    assert 1 <= largest_rank <= count <= n
    total = sum(
        x * comb(x - 1, count - largest_rank) * comb(n - x, largest_rank - 1)
        for x in range(1, n + 1)
    )
    return Fraction(total, comb(n, count))


def sensitivity(panel, local, remote):
    """Post-hoc sensitivity only. Do not modify stored results or the primary estimand."""
    item = read(panel / 'items.json')['qset'][7]
    assert item == dict(
        id='q007', answer='606',
        question='We randomly choose 5 distinct positive integers less than or equal to 90. '
        'What is the floor of 10 times the expected value of the fourth largest number?',
    )
    gold = str(int(10 * order_statistic(90, 5, 4)))
    ids = read(panel / 'ids.json')
    rows, totals = {}, {}
    for name in local['methods']:
        records = read(panel / name / 'results.json')['rows']
        assert sum(r['correct'] for r in records) == local['methods'][name]['correct']
        for r in records:
            r['answer'] = None
            if r['q'] == item['id']:
                r.update(gold=gold, correct=r['stop'] == 'stop' and graded_correct(r['text'], gold))
        rows[name] = records
        totals[name] = sum(r['correct'] for r in records)
    contrasts = {}
    for key in local['contrasts']:
        second, first = key.split('_minus_')
        contrasts[key] = compare(rows[first], rows[second], ids)
    summary = combine([(dict(local, contrasts=contrasts), ''), (remote, 'remote_')])
    return dict(original=item, adjusted_answer=gold, local_correct=totals, combined=summary)


if __name__ == '__main__':
    path = BASE / 'v76_checks'
    reports = [
        (verify(path / 'reserve32', reserve=True), ''),
        (verify(path / 'reserveB', start=32, reserve=True), 'remote_'),
    ]
    assert all(r['n'] == 32 for r, _ in reports)
    contrasts = combine(reports)
    atomic_json(path / 'reserve_contrasts.json', contrasts)
    adjusted = sensitivity(path / 'reserve32', reports[0][0], reports[1][0])
    atomic_json(path / 'reserve_sensitivity.json', adjusted)
    for k, v in contrasts.items():
        print(k, v)
