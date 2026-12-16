"""Audit the bounded negative shift and compare two actual teacher caches on identical responses."""

import json

import numpy as np
import torch

from v76_report import D, read, stats
from v7_gradient import discount_batch


def cpu_batch():
    data = discount_batch()
    baseline, other = [D.parent / 'v7' / f'corrected_{m}_1' for m in ('vanilla', 'g2')]
    assert read(baseline / 'outcomes.json') == read(other / 'outcomes.json')
    original, new = [next(p.glob('*.npz')) for p in (baseline, other)]
    with np.load(original) as x, np.load(new) as y:
        assert set(x) == set(y)
        assert all(np.array_equal(x[k], y[k]) for k in x if k != 'metadata_utf8')
        left, right = [json.loads(v['metadata_utf8'].tobytes()) for v in (x, y)]
        for r, t in zip(left['rows'], right['rows'], strict=True):
            assert r['alignment'] == t['alignment']
            assert all(
                r['source'].get(k) == t['source'].get(k) for k in ('question_id', 'question', 'sampled_stop_id')
            )
    outcomes = read(baseline / 'outcomes.json')['rows']

    def logps(p):
        return (
            torch.cat(torch.load(p / 'observed_logps.pt', map_location='cpu', weights_only=True))
            .double()
            .numpy()
        )

    scores = logps(baseline)
    delta = np.abs(scores - logps(other))
    comparison = dict(
        count=len(scores),
        exact=int((delta == 0).sum()),
        mae=float(delta.mean()),
        p999=float(np.quantile(delta, 0.999)),
        maximum=float(delta.max()),
    )
    old = (
        torch.load(D.parent / 'v7/replay.pt', map_location='cpu', weights_only=True)['single']
        .double()
        .numpy()
    )
    lengths = np.array([len(row['token_ids']) for row in data['rows']])
    group = np.repeat(np.arange(len(lengths)), lengths)
    starts = np.r_[0, np.cumsum(lengths)]
    eos = starts[1:] - 1
    wrong = np.array([i for i, row in enumerate(outcomes) if row['wrong']])
    mask = np.isin(group, wrong)
    seq = np.concatenate([r['token_ids'] for r in data['rows']])
    box = np.concatenate(
        [np.convolve(np.asarray(r['token_ids']) == 79075, np.ones(33), mode='same') > 0 for r in data['rows']]
    )
    assert np.sum(mask) == 136649 and np.unique(seq[eos[wrong]]).size == 1
    fmt = np.isin(seq, [1654, 3070, 1447])
    raw = torch.cat(data['inputs']['external']).double().numpy()
    results = dict(teacher=comparison)
    for name in ('external', 'discount', 'discount_shuffled'):
        v = torch.cat(data['inputs'][name]).double().numpy()
        change = v - raw
        assert (v[~mask] == 0).all() and (v * raw >= 0).all()
        assert (change <= 1e-6).all() and (np.abs(change) <= np.abs(raw) + 1e-6).all()
        energy = (v * (1 - np.exp(old))) ** 2
        shift = (change * (1 - np.exp(old))) ** 2

        def summary(e):
            if not e.sum():
                return {}
            z = e / e.sum()
            rows = np.bincount(group, weights=z)
            return dict(
                total=float(e.sum()),
                markers=float(z[fmt].sum()),
                near_box=float(z[box].sum()),
                eos=float(z[eos].sum()),
                peak_row=int(np.argmax(rows)),
                peak_ratio=float(rows.max()),
                first128=float(z[(np.arange(len(z)) - starts[group]) < 128].sum()),
                peak_tokens=[
                    [
                        int(seq[i]),
                        int(group[i]),
                        int(i - starts[group[i]]),
                        float(raw[i]),
                        float(v[i]),
                        float(z[i]),
                    ]
                    for i in np.argsort(z)[-8:][::-1]
                ],
            )

        results[name] = dict(
            changed=int((change < -1e-6).sum()),
            changed_positive=int(((raw > 0) & (change < -1e-6)).sum()),
            changed_negative=int(((raw < 0) & (change < -1e-6)).sum()),
            avg=float(v[mask].mean()),
            avg_eos=float(v[eos[wrong]].mean()),
            energy=summary(energy),
            shift=summary(shift),
        )
    return results


def check():
    result = cpu_batch()
    measured = read(D / 'report.json')
    rows = measured['details']
    for k in ('C', 'D'):
        effect = np.array([r['discount'][k] - r['discount_shuffled'][k] for r in rows])
        j = np.argmax(effect)
        result[k] = dict(
            effect=stats(effect),
            max_gain=rows[j]['index'],
            without_largest=stats(np.delete(effect, j)),
            lower_ambiguity=stats(effect[[not r['sensitive'] for r in rows]]),
            student=stats(effect[[r['source'] == 'S' for r in rows]]),
            fallback=stats(effect[[r['source'] == 'T' for r in rows]]),
        )
    return result


if __name__ == '__main__':
    values = check()
    (D / 'discount_checks.json').write_text(json.dumps(values, indent=1, allow_nan=False) + '\n')
    for key, value in values.items():
        print(key, {k: v for k, v in value.items() if not isinstance(v, dict)})
        for k, v in value.items():
            if isinstance(v, dict):
                print(k, {x: y for x, y in v.items() if x != 'peak_tokens'})
