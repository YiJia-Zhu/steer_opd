"""Matched-slot behavior checks, counting question clusters and not pooling GPU runs."""

import json
import re
import numpy as np
from v76_report import read, stats, D
from v76_compare import paired


def per_pair(base, trial):
    assert len(base) == len(trial) and len(base) % 4 == 0
    assert all(
        (x['q'], x['seed'], x['gold']) == (y['q'], y['seed'], y['gold'])
        for x, y in zip(base, trial, strict=True)
    )
    flags = {
        'accuracy': lambda r: r['correct'],
        'normal': lambda r: r['stop'] == 'stop',
        'length': lambda r: r['length'],
        'boxed': lambda r: '\\boxed{' in r['text'],
        'revision': lambda r: (
            re.search(
                r'\b(wait|actually|recheck|reconsider|mistake)\b|等等|重新检查|不对|出错', r['text'], re.I
            )
            is not None
        ),
    }
    change = {}
    for name, f in flags.items():
        a, b = [np.array([float(f(r)) for r in rows]).reshape(-1, 4) for rows in (base, trial)]
        change[name] = dict(base=float(a.mean()), trial=float(b.mean()), difference=stats((b - a).mean(1)))
        if name == 'accuracy':
            change['any_correct'] = stats(b.max(1) - a.max(1))
            change['all_correct'] = stats(b.min(1) - a.min(1))
            delta = (b - a).mean(1)
            change['accuracy'].update(paired([delta], np.random.default_rng(42)))
    both = [(x, y) for x, y in zip(base, trial, strict=True) if x['stop'] == y['stop'] == 'stop']
    change['both_normal'] = {}
    for k, check in [
        ('all', lambda x, y: True),
        ('gain', lambda x, y: not x['correct'] and y['correct']),
        ('loss', lambda x, y: x['correct'] and not y['correct']),
        ('both_right', lambda x, y: x['correct'] and y['correct']),
    ]:
        pairs = [(x, y) for x, y in both if check(x, y)]
        if not pairs:
            continue
        d = np.array([y['length'] - x['length'] for x, y in pairs])
        change['both_normal'][k] = dict(
            n=len(d), shorter=int((d < 0).sum()), mean=float(d.mean()), median=float(np.median(d))
        )
    return change


def audit():
    ans = {}
    for panel in ('pilot', 'confirm'):
        p = D / panel
        arms = read(p / 'comparison.json')['methods']
        values = {k: read(p / k / 'results.json')['rows'] for k in arms}
        for name, meta in arms.items():
            for base in ('vanilla', 'external'):
                ref = ('remote_' if name.startswith('remote_') else '') + base
                if ref == name or ref not in arms:
                    continue
                if arms[ref]['update']['gpu'] != meta['update']['gpu']:
                    continue
                x = per_pair(values[ref], values[name])
                key = f'{panel}_{name}_minus_{ref}'
                ans[key] = x
                print(
                    key,
                    round(x['accuracy']['delta_pp'], 2),
                    {k: [v['n'], v['shorter'], round(v['median'])] for k, v in x['both_normal'].items()},
                    'revision pp',
                    round(x['revision']['difference']['mean'] * 100, 1),
                )
    return ans


if __name__ == '__main__':
    (D / 'behavior.json').write_text(json.dumps(audit(), indent=1, allow_nan=False) + '\n')
