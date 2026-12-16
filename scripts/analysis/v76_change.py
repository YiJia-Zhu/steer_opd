"""Compare changes in each arm and the paired gap across two schedules."""

import argparse

import numpy as np

from v76_benchmarks import responses
from v76_report import D, ROOT, read
from v7_compare import PILOT, panel, training_receipts, variances
from dapo_compare import paired
from steer_opd.resumable_core import atomic_json


def changes(before, after):
    """Preserve all four AIME responses per question when differencing the paired gaps."""
    diff = {m: {b: after[m][b] - before[m][b] for b in PILOT} for m in ('vanilla', 'v76g')}
    diff['gap'] = {b: diff['v76g'][b] - diff['vanilla'][b] for b in PILOT}
    rng = np.random.default_rng(42)
    return {
        m: dict(
            **paired(list(d.values()), rng),
            var_pp2=variances(d),
            benchmarks={b: dict(**paired([v], rng), better=int((v > 0).sum()), worse=int((v < 0).sum()))
                        for b, v in d.items()},
        )
        for m, d in diff.items()
    }


def results(step, prompts):
    suffix = '' if step == 2 else str(step)
    data = read(D / f'benchmarks{suffix}.json')
    audit = read(D / f'answer_audit{suffix}.json')
    assert data['vs_vanilla']['step'] == step
    metrics = {k: {} for k in ('official', 'normal_last_box', 'normal', 'over8k')}
    for arm in ('vanilla', 'v76g'):
        path = ROOT / data['folders'][arm]
        values, inputs, _, _, summary = panel(path, step)
        assert data['conditions'] == training_receipts(summary['run_dir'], step)
        assert prompts.setdefault('expected', inputs) == inputs
        rows = responses(path)
        for metric in metrics.values():
            metric[arm] = {}
        for b, (nq, samples) in PILOT.items():
            mismatches = {(x['q'], x['slot']): x for x in audit['methods'][arm]['differences'][b]}
            qids = sorted(q for bench, q in inputs if bench == b)
            assert len(qids) == nq
            flags = []
            for q in qids:
                for i in range(samples):
                    r = rows[b, q, i]
                    normal = r['finish_reason'] == 'stop' and r['stop_reason'] != 'repetition_detected'
                    strict = normal and mismatches.get((q, i), {}).get('last', r['correct'])
                    flags.append([r['correct'], strict, normal, r['token_count'] > 8192])
            means = np.array(flags, dtype=float).reshape(nq, samples, -1).mean(axis=1)
            for k, metric in enumerate(metrics.values()):
                metric[arm][b] = means[:, k]
            np.testing.assert_equal(means[:, 0], values[b])
            strict_pct = audit['comparisons']['normal_last_box']['methods'][arm]['accuracy_pct'][b]
            np.testing.assert_allclose(means[:, 1].mean() * 100, strict_pct)
    return metrics


def main(start, end):
    if not 2 <= start < end <= 64:
        raise ValueError('Expected increasing steps in [2, 64]')
    prompts = {}
    a, b = (results(s, prompts) for s in (start, end))
    report = {key: changes(a[key], b[key]) for key in a}
    atomic_json(D / f'change_{start}_{end}.json', report)
    for key, rows in report.items():
        print(key, {m: (v['delta_pp'], v['ci95_pp']) for m, v in rows.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('start', type=int)
    parser.add_argument('end', type=int)
    args = parser.parse_args()
    main(args.start, args.end)
