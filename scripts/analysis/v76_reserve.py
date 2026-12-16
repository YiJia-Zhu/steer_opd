"""Pair methods on each machine, then estimate the balanced mean on disjoint sets of questions."""

import numpy as np
from v76_items import BASE
from v76_compare import paired, verify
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


if __name__ == '__main__':
    path = BASE / 'v76_checks'
    reports = [
        (verify(path / 'reserve32', reserve=True), ''),
        (verify(path / 'reserveB', start=32, reserve=True), 'remote_'),
    ]
    assert all(r['n'] == 32 for r, _ in reports)
    contrasts = combine(reports)
    atomic_json(path / 'reserve_contrasts.json', contrasts)
    for k, v in contrasts.items():
        print(k, v)
