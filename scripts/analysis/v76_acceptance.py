"""Require a gain over both matched vanilla and the exact pre-OPD student."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from v76_paths import ROOT, BASE, TAGS, original_key, student
from v76_stage import locations, stage_dir, read, contrast
from v7_compare import PILOT, panel, variances, transition_counts
from dapo_compare import DRAWS, paired
from steer_opd.resumable_core import atomic_json


def decision(vanilla_delta, initial_delta):
    vanilla_ok = bool(vanilla_delta >= 1 - 1e-10)
    initial_ok = bool(initial_delta > 1e-10)
    return dict(
        vanilla_at_least_1pp=vanilla_ok,
        above_step0=initial_ok,
        passed=vanilla_ok and initial_ok,
    )


def joint_support(candidate, vanilla, initial, draws=DRAWS):
    """Resample paired questions once for both comparisons, preserving AIME slots."""
    rng = np.random.default_rng(42)
    gaps = np.zeros((draws, 2))
    loo = []
    for name, scores in candidate.items():
        d = np.column_stack((scores - vanilla[name], scores - initial[name]))
        values, counts = np.unique(d, return_counts=True, axis=0)
        n = len(d)
        freq = rng.multinomial(n, counts / n, size=draws)
        gaps += (freq @ values) * (100 / len(candidate) / n)
        loo.append((d.mean(0) - d) * (100 / len(candidate) / (n - 1)))
    mean = 100 * np.mean([[x.mean() - ref[k].mean() for ref in (vanilla, initial)]
                          for k, x in candidate.items()], axis=0)
    return dict(
        draws=draws, unit='question', seed=42,
        both_positive_fraction=float(np.mean((gaps > 1e-10).all(axis=1))),
        target_fraction=float(np.mean((gaps[:, 0] >= 1 - 1e-10) & (gaps[:, 1] > 1e-10))),
        min_leave_one_out_pp=dict(zip(('vanilla', 'step0'), (mean + np.vstack(loo).min(0)).tolist())),
    )


def offline_rows(actual, reference=None):
    """Bind paired scores to the same rollout settings, questions, golds and seeds."""
    setup = {k: actual[k] for k in ('rollout', 'sampling', 'repetition')}
    rows = actual['rows']
    slots = [(r['q'], r['gold'], r['seed'], r.get('prompt_token_ids')) for r in rows]
    if 'engine_audit' in setup['rollout'] and any(
        not r.get('prompt_token_ids') or not r.get('token_ids') or len(r['token_ids']) != r['length']
        for r in rows
    ):
        raise ValueError('Missing token evidence in audited offline rollout')
    if reference is not None and (setup, slots) != reference:
        raise ValueError('Inconsistent paired offline rollout settings or sample order')
    hits = np.array([r['stop'] == 'stop' and r['correct'] for r in rows], dtype=float)
    return (setup, slots), hits.reshape(-1, 4).mean(axis=1)


def panel_decision(panels):
    """Distinguish a pooled gain from a gain reproduced on the additional questions."""
    starts, controls, trials = [sum(row[i] for row in panels.values()) for i in range(3)]
    pooled = bool(panels and trials > max(starts, controls))
    failed = [name for name, (start, control, trial) in panels.items() if trial <= max(start, control)]
    return dict(pooled_ahead=pooled, failed_panels=failed,
                replicated=(not failed if len(panels) > 1 else None),
                passed=pooled and not failed)


def offline_screen(key, arm):
    """Pool all available disjoint, same-LR one-update panels with both controls."""
    pilot = {'v76g': 'reverse'}.get(arm, arm) + '_lr1e6'
    names = ['initial', 'vanilla_lr1e6', pilot]
    seen, panels, models = set(), {}, {}
    changes = {'step0': [], 'vanilla': []}
    root = BASE / key
    meta = read(root / 'score_meta.json')
    packet = sha256((root / 'inputs.pt').read_bytes()).hexdigest()
    for path in sorted((BASE / key).glob('panel_*_*/comparison.json')):
        summary = read(path)
        records = summary['methods']
        if not all(m in records for m in names):
            continue
        ids = read(path.with_name('ids.json'))
        assert summary['reserve'] and len(ids) == len(set(ids)) == summary['n']
        assert seen.isdisjoint(ids)
        seen.update(ids)
        updates = [records[m]['update'] for m in names]
        models[path.parent.name] = {u['arm']: u['model'] for u in updates}
        for k in ('sha', 'original', 'binding', 'gpu'):
            assert len({u[k] for u in updates}) == 1
        assert updates[0]['original'] == updates[0]['model'] == meta['model']
        assert updates[0]['binding'] == meta['request'] and updates[0]['sha'] == packet
        assert [u['lr'] for u in updates] == [0, 1e-6, 1e-6]
        assert [u['arm'] for u in updates] == names
        item_sha = sha256(path.with_name('items.json').read_bytes()).hexdigest()
        reference, by_question = None, {}
        for m in names:
            actual = read(path.parent / m / 'results.json')
            assert actual['items'] == item_sha and actual['update'] == records[m]['update']
            assert len(actual['rows']) == 4 * len(ids)
            assert sum(x['stop'] == 'stop' and x['correct'] for x in actual['rows']) == records[m]['correct']
            reference, by_question[m] = offline_rows(actual, reference)
        for label, ref in zip(changes, names[:2], strict=True):
            diff = summary['contrasts'][pilot + '_minus_' + ref]['by_question']
            assert diff.keys() == set(ids)
            np.testing.assert_array_equal([diff[q] for q in ids], by_question[pilot] - by_question[ref])
            assert 4 * sum(diff.values()) == records[pilot]['correct'] - records[ref]['correct']
            changes[label].extend(diff[q] for q in ids)
        panels[path.parent.name] = [records[m]['correct'] for m in names]
    contrasts = {}
    for label, values in changes.items():
        if values:
            d = np.asarray(values)
            contrasts[label] = dict(**paired([d], np.random.default_rng(42)),
                                    variance_pp2=float((100 * d).var(ddof=1) / len(d)))
    distinct = {name: len({row[name] for row in models.values()}) for name in names}
    return dict(panels=panels, questions=len(seen), methods=names, contrasts=contrasts,
                checkpoints=models, distinct_checkpoints=distinct,
                same_weights_across_panels=(all(n == 1 for n in distinct.values()) if len(panels) > 1 else None),
                **panel_decision(panels))


def delta(before, after):
    assert before[1] == after[1] and before[3].keys() == after[3].keys()
    diff = {b: after[0][b] - before[0][b] for b in PILOT}
    rng = np.random.default_rng(42)
    return dict(
        **paired(list(diff.values()), rng),
        benchmarks={k: paired([v], rng) for k, v in diff.items()},
        variance_of_paired_mean_pp2=variances(diff),
        normal_stop_transitions=transition_counts(before[3], after[3]),
        aime_slot_delta_var_pp2=float(np.var(100 * (after[2]['AIME2025'] - before[2]['AIME2025']), ddof=1)),
    )


def audit(key, steps, arm, low_lr):
    folder = stage_dir(key, steps, low_lr)
    pair = read(folder / f'pair_{arm}.json')
    assert pair['step'] == steps and pair['matched_teacher_context']
    methods = pair['methods']
    packs = {}
    for label, model in [('raw', original_key(key)), ('step0', key), ('vanilla', key), (arm, key)]:
        trained = label in ('vanilla', arm)
        path = (locations(key, label, steps, low_lr)[2] if trained else
                ROOT / 'outputs/step_5_eval/transfer' / TAGS[model] / 'initial')
        data = panel(path, steps if trained else 0)
        plan = read(Path(data[4]['run_dir']) / 'metadata/plan.json')
        assert plan['student'] == student(model)
        if label != 'raw':
            assert plan['assets']['model_content_ids']['student'] == pair['training_conditions']['models']['student']
        if trained:
            assert methods[label]['run_dir'] == data[4]['run_dir']
        packs[label] = data
    gaps = {f'{m}_vs_{b}': delta(packs[b], packs[m]) for m in ('vanilla', arm)
            for b in ('vanilla', 'step0', 'raw') if m != b}
    control = gaps[f'{arm}_vs_vanilla']['delta_pp']
    assert np.isclose(control, pair['comparisons'][arm]['delta_pp'])
    result = dict(
        student=key, candidate=arm, steps=steps, formal=steps == 24,
        macro_pct={k: float(100 * np.mean([x.mean() for x in p[0].values()])) for k, p in packs.items()},
        contrasts=gaps,
        joint_support=joint_support(packs[arm][0], packs['vanilla'][0], packs['step0'][0]),
        decision=decision(control, gaps[f'{arm}_vs_step0']['delta_pp']),
    )
    atomic_json(folder / f'acceptance_{arm}.json', result)
    print(key, steps, arm, result['macro_pct'], result['decision'], flush=True)
    return result


def screen(key, arm):
    """Check the actual two-step evaluation and stricter grading before a new long run."""
    folder = stage_dir(key, 2, True)
    paths = [locations(key, label, 2, True)[2] for label in ('vanilla', arm)]
    pair = contrast(2, *paths, arm)
    if pair != read(folder / f'pair_{arm}.json'):
        raise ValueError('Two-step evidence changed')
    assert pair['training_conditions']['models']['student'] == read(BASE / key / 'score_meta.json')['model']
    assert pair['training_conditions']['teacher_context_by_step'] == [49152] * 2
    assert pair['training_conditions']['settings']['learning_rate'] == 1e-6
    result = audit(key, 2, arm, True)
    initial = read(BASE / key / 'initial_comparison.json')
    grades = read(folder / 'answer_audit.json')['comparisons']
    for label in ('vanilla', arm):
        assert np.isclose(grades['official']['methods'][label]['macro_pct'], result['macro_pct'][label])
    assert np.isclose(initial['methods']['sft54']['macro_pct'], result['macro_pct']['step0'])
    strict = grades['normal_last_box']['methods']
    strict_gain = strict[arm]['macro_pct'] - max(strict['vanilla']['macro_pct'],
                                                  initial['strict']['methods']['sft54']['macro_pct'])
    support = result['joint_support']
    checks = dict(offline=offline_screen(key, arm), quick=result['decision'],
                  normal_last_box_gain_pp=strict_gain, joint_support=support)
    # A robustness screen for the sign of the gains, not a forecast of training success.
    checks['eligible_for_review'] = (
        checks['offline']['passed'] and checks['quick']['passed'] and strict_gain > 1e-10
        and min(support['min_leave_one_out_pp'].values()) > 1e-10
    )
    atomic_json(folder / f'screen_{arm}.json', checks)
    return checks


def require_screen(key, arms, steps):
    candidates = [m for m in arms if m != 'vanilla']
    if steps == 24 and not candidates:
        raise ValueError('A formal run requires a screened candidate alongside vanilla')
    from v76_paths import COMMON_LOW, QWEN_LOW
    for arm in candidates:
        if steps == 2:
            if not offline_screen(key, arm)['passed']:
                raise ValueError(f'{key}/{arm} did not pass the one-update screen')
        elif key in COMMON_LOW:
            from v76_common import compare
            result = compare(arm, include_qwen=key == QWEN_LOW)
            if not result['ready_for_review']:
                failed = {k: r['status'] for k, r in result['students'].items() if r['status'] != 'review'}
                raise ValueError(f'{arm} not ready across students: {failed}')
        elif not screen(key, arm)['eligible_for_review']:
            raise ValueError(f'{key}/{arm} did not pass offline and two-step screening')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key', choices=[k for k in TAGS if k.endswith('_sft54')])
    parser.add_argument('steps', type=int, choices=(2, 24))
    parser.add_argument('arms', nargs='+', choices=['v76g', 'projected', 'bounded', 'retained',
                                                    'weighted_positive', 'soft_vote', 'weighted_vote', 'mixed_opd',
                                                    'opd_plus', 'scaled_bonus', 'reference_discount'])
    parser.add_argument('--screen', action='store_true', help='Check eligibility without starting any training')
    args = parser.parse_args()
    if args.screen and args.steps != 2:
        parser.error('Only the two-step audit supports --screen')
    for arm in args.arms:
        if args.screen:
            print(screen(args.key, arm))
        else:
            audit(args.key, args.steps, arm, args.steps == 2)
