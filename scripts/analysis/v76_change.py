"""Compare changes in each arm and the paired gap across two schedules."""

import argparse

import numpy as np

from v76_benchmarks import responses
from v76_report import D, ROOT, read
from v7_compare import PILOT, panel, training_receipts, variances
from dapo_compare import paired
from steer_opd.resumable_core import atomic_json


def changes(before, after, method='v76g'):
    """Preserve all four AIME responses per question when differencing the paired gaps."""
    diff = {m: {b: after[m][b] - before[m][b] for b in PILOT} for m in ('vanilla', method)}
    diff['gap'] = {b: diff[method][b] - diff['vanilla'][b] for b in PILOT}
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


def results(step, prompts, *, directory=D, method='v76g', quick_receipts=None):
    suffix = '' if step == 2 else str(step)
    data = read(directory / f'benchmarks{suffix}.json')
    audit = read(directory / f'answer_audit{suffix}.json')
    assert data['vs_vanilla']['step'] == step
    metrics = {k: {} for k in ('official', 'normal_last_box', 'normal', 'over8k')}
    for arm in ('vanilla', method):
        path = ROOT / data['folders'][arm]
        values, inputs, _, _, summary = panel(path, step)
        assert data['conditions'] == training_receipts(summary['run_dir'], step)
        if quick_receipts is not None:
            prefix = training_receipts(summary['run_dir'], 2)
            assert quick_receipts.setdefault(arm, prefix) == prefix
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


def main(start, end, student=None, method='v76g'):
    if not 2 <= start < end <= 64:
        raise ValueError('Expected increasing steps in [2, 64]')
    prompts = {}
    if student:
        from v76_stage import stage_dir
        assert (start, end) == (2, 24)
        receipts = {}
        a, b = (
            results(s, prompts, directory=stage_dir(student, s, s == 2), method=method, quick_receipts=receipts)
            for s in (start, end)
        )
        output = stage_dir(student, end) / f'change_{start}_{end}_{method}.json'
    else:
        assert method == 'v76g'
        a, b = (results(s, prompts) for s in (start, end))
        output = D / f'change_{start}_{end}.json'
    report = {key: changes(a[key], b[key], method) for key in a}
    atomic_json(output, report)
    for key, rows in report.items():
        print(key, {m: (v['delta_pp'], v['ci95_pp']) for m, v in rows.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('start', type=int)
    parser.add_argument('end', type=int)
    parser.add_argument('--student')
    parser.add_argument('--method', choices=['v76g', 'projected', 'retained', 'bounded',
                                             'weighted_positive', 'soft_vote', 'weighted_vote', 'mixed_opd',
                                             'opd_plus', 'scaled_bonus', 'reference_discount'], default='v76g')
    args = parser.parse_args()
    main(args.start, args.end, args.student, args.method)
