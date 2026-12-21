"""Compare offline answer rates by success in the other three initial samples."""

import argparse
from collections import Counter, defaultdict

import numpy as np

from v76_acceptance import offline_screen, offline_rows
from v76_paths import BASE, LOW_KEYS
from v76_update_repeat import delta
from steer_opd.resumable_core import atomic_json, read_json


def stratify(initial, vanilla, trial, draws=25000):
    """Keep all slots for each question together when resampling the conditional ratio."""
    scores = np.stack([initial, vanilla, trial]).astype(int)
    assert scores.ndim == 3 and scores.shape[-1] == 4 and np.isin(scores, [0, 1]).all()
    other = scores[0].sum(1, keepdims=True) - scores[0]
    n = other.shape[0]
    rng = np.random.default_rng(42)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    out = {}
    for count in range(4):
        sel = other == count
        if not sel.any():
            continue
        totals = sel.sum(1)
        diff = ((scores[2] - scores[1]) * sel).sum(1)
        unique = np.flatnonzero(totals)
        size = weights @ totals
        valid = size > 0
        deltas = 100 * (weights @ diff)[valid] / size[valid]
        out[str(count)] = dict(n=int(sel.sum()), questions=len(unique),
                               correct=scores[:, sel].sum(1).tolist(),
                               delta_pp=100 * float(diff.sum() / sel.sum()),
                               ci95_pp=np.quantile(deltas, [.025, .975]).tolist(),
                               bootstrap_variance_pp2=float(deltas.var(ddof=1)),
                               draws=int(valid.sum()))
    assert sum(x['n'] for x in out.values()) == scores[0].size
    return out


def decompose(before, after):
    """Attribute net flips to paired stop outcomes using the full denominator."""
    stops, hits = [], []
    for rows in (before, after):
        stops.append(np.array([r['stop'] for r in rows]).reshape(-1, 4))
        hits.append(np.array([r['correct'] for r in rows], dtype=bool).reshape(-1, 4))
        if (hits[-1] & (stops[-1] != 'stop')).any():
            raise ValueError('Unexpected credit for unfinished response')
    x, y = stops
    a, b = hits
    if a.shape != b.shape or not np.isin(stops, ['stop', 'length', 'repeat']).all():
        raise ValueError('Expected paired normal, length or repetition outcomes')
    masks = {'normal': (x == 'stop') & (y == 'stop'),
             'length': (x == 'length') | (y == 'length'),
             'repeat': (x == 'repeat') | (y == 'repeat')}
    # A length-to-repeat change cannot flip a score. Exclude all unfinished
    # pairs from the length and repetition counts to avoid double counting.
    out = {}
    for label, raw in masks.items():
        mask = raw & ((x == 'stop') | (y == 'stop'))
        out[label] = dict(n=int(mask.sum()), **delta(a & mask, b & mask))
    overall = delta(a, b)
    for field in ['wins', 'losses']:
        assert sum(v[field] for v in out.values()) == overall[field]
    return dict(all=overall, contributions=out,
                transitions=Counter(f'{i}_to_{j}' for i, j in zip(x.flat, y.flat, strict=True)))


def normal_flips(before, after):
    """Check if the boxed conclusion changed between reasoning and final prose."""
    from steer_opd.sft_baseline import final_boxed_answer

    def unchanged(r):
        start, sep, end = r['text'].partition('</think>')
        first = final_boxed_answer(start)
        return bool(sep and first and first == final_boxed_answer(end))

    out = {}
    for name, win in [('wins', True), ('losses', False)]:
        selected = [(a, b) for a, b in zip(before, after, strict=True)
                    if a['stop'] == b['stop'] == 'stop' and a['correct'] != b['correct'] and b['correct'] == win]
        lengths = [(a['length'], b['length']) for a, b in selected]
        out[name] = dict(n=len(selected), longer_after=sum(y > x for x, y in lengths),
                         median_lengths=np.median(lengths, axis=0).tolist() if lengths else None,
                         matching_thought_and_final_both=sum(unchanged(a) and unchanged(b) for a, b in selected))
    return out


def run(key, arm):
    root = BASE / key
    info = offline_screen(key, arm)
    assert info['panels']
    records = defaultdict(list)
    for folder in info['panels']:
        reference = None
        for name in info['methods']:
            actual = read_json(root / folder / name / 'results.json')
            reference, _ = offline_rows(actual, reference)
            records[name].extend(actual['rows'])
    rows = [records[m] for m in info['methods']]
    scores = [np.array([r['correct'] for r in sample]).reshape(-1, 4) for sample in rows]
    comparisons = {label: decompose(rows[i], rows[j]) for label, i, j in (
        ('vanilla_vs_initial', 0, 1), ('trial_vs_initial', 0, 2), ('trial_vs_vanilla', 1, 2))}
    report = dict(screen=info, by_other_slot_count=stratify(*scores),
                  paired_stops=comparisons,
                  normal_flips_vs_vanilla=normal_flips(rows[1], rows[2]),
                  correct_slots_per_question={m: np.bincount(v.sum(1), minlength=5).tolist()
                                              for m, v in zip(info['methods'], scores, strict=True)})
    atomic_json(root / f'slots_{arm}.json', report)
    print(key, arm, report['by_other_slot_count'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key', choices=list(LOW_KEYS.values()))
    parser.add_argument('arms', nargs='+')
    args = parser.parse_args()
    for arm in args.arms:
        run(args.key, arm)
