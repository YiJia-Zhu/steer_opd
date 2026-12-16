"""Compare repeated near-single-step runs on exactly the same 68 questions."""

import numpy as np

from steer_opd.resumable_core import atomic_json
from v76_compare import verify, paired
from v76_items import read, BASE


def estimate(d):
    assert d.ndim == 2 and d.shape[1] == 4
    deltas = d.mean(1)
    slots = d.mean(0) * 100
    return dict(
        **paired([deltas], np.random.default_rng(42)),
        mean_var_pp2=float((deltas * 100).var(ddof=1) / len(deltas)),
        slot_delta_pp=slots.tolist(),
        slot_delta_var_pp2=float(slots.var(ddof=1)),
        better=int((deltas > 0).sum()), worse=int((deltas < 0).sum()),
    )


def repeat(first, second):
    for file in ('ids.json', 'items.json'):
        assert read(first / file) == read(second / file)
    for panel in (first, second):
        assert verify(panel, start=32)['n'] == 68
    results = {}
    changes = {}
    for arm in ('vanilla', 'placebo'):
        a, b = [read(p / ('remote_' + arm) / 'results.json') for p in (first, second)]
        for key in ('sampling', 'rollout', 'items', 'repetition'):
            assert a[key] == b[key]
        for key in ('gpu', 'arm', 'denominator', 'original', 'sha', 'lr', 'binding'):
            assert a['update'][key] == b['update'][key]
        assert a['update']['job'] != b['update']['job']
        pairs = list(zip(a['rows'], b['rows'], strict=True))
        changes[arm] = np.array([int(y['correct']) - int(x['correct']) for x, y in pairs]).reshape(-1, 4)
        results[arm] = dict(
            same_text=sum(x['text'] == y['text'] for x, y in pairs),
            outcome_flips=int(abs(changes[arm]).sum()),
            same_model=a['update']['model'] == b['update']['model'],
            norms=[x['update']['norm'] for x in (a, b)],
            scores=[sum(r['correct'] for r in x['rows']) for x in (a, b)],
            **estimate(changes[arm]),
        )
    results['change_in_gap'] = estimate(changes['placebo'] - changes['vanilla'])
    return results


if __name__ == '__main__':
    base = BASE / 'v76_checks'
    results = repeat(base / 'confirm', base / 'verify68')
    atomic_json(base / 'replication68.json', results)
    for key, value in results.items():
        print(key, value)
