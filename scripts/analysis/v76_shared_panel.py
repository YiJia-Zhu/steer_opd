"""Offline sensitivity to resampling the same DAPO questions across all students."""

import argparse
from hashlib import sha256

import numpy as np

from steer_opd.resumable_core import atomic_json, read_json
from v76_acceptance import offline_rows
from v76_paths import BASE, LOW_KEYS


def paired_support(diffs, draws=100_000):
    """Question by student by control. Keep all four samples and all contrasts paired."""
    d = np.asarray(diffs)
    if d.ndim != 3 or min(d.shape) < 1 or len(d) < 2 or not np.isfinite(d).all():
        raise ValueError('Expected finite differences for two or more questions')
    if (np.abs(d) > 1).any() or (4*d != np.rint(4*d)).any():
        raise ValueError('Expected four binary grades per question and method')
    n, students, arms = d.shape
    freq = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    boot = (freq @ d.reshape(n, -1)).reshape(draws, students, arms) * (100/n)
    positive = boot > 0
    leave = (d.sum(axis=0) - d) * (100/(n-1))
    return dict(seed=42, draws=draws, questions=n, delta_pp=(d.mean(0)*100).tolist(),
                mean_difference_variance_pp2=((d*100).var(0, ddof=1)/n).tolist(),
                ci95_pp=np.quantile(boot, [.025, .975], axis=0).tolist(),
                min_leave_one_out_pp=leave.min(0).tolist(),
                positive_by_student=positive.all(2).mean(0).tolist(),
                positive_all_students_by_control=positive.all(1).mean(0).tolist(),
                positive_everywhere=float(positive.all((1, 2)).mean()))


def collect(key, arms):
    root = BASE / key
    panel = root / 'panel_0_64'
    ids = read_json(panel / 'ids.json')
    items = read_json(panel / 'items.json')
    summary = read_json(panel / 'comparison.json')
    meta = read_json(root / 'score_meta.json')
    assert len(ids) == len(set(ids)) == len(items['qset']) == summary['n'] == 64
    assert summary['reserve'] and summary['start'] == 0
    assert items['sha'] == sha256((root/'inputs.pt').read_bytes()).hexdigest()
    assert items['model'] == meta['model']
    ref, scores, receipts = None, {}, {}
    for name in arms:
        tag = name if name == 'initial' else name + '_lr1e6'
        data = read_json(panel / tag / 'results.json')
        entry = summary['methods'][tag]
        u = data['update']
        assert u == entry['update'] == read_json(panel / tag / 'updated.json')
        assert data['items'] == sha256((panel / 'items.json').read_bytes()).hexdigest()
        assert u['arm'] == tag and u['original'] == items['model'] and u['sha'] == items['sha']
        assert u['binding'] == meta['request'] and u['job'] == 'local' and 'H200' in u['gpu']
        if name == 'initial':
            assert u['lr'] == 0 and u['model'] == items['model']
        else:
            assert u['lr'] == 1e-6 and u['flash_attention_deterministic']
        ref, y = offline_rows(data, ref)
        assert len(y) == len(ids) and 4*y.sum() == entry['correct']
        for j, row in enumerate(data['rows']):
            q = items['qset'][j//4]
            assert (row['q'], row['seed'], row['gold']) == (q['id'], 42+j%4, q['answer'])
        receipts[name] = u
        scores[name] = y
    assert len({v['denominator'] for k, v in receipts.items() if k != 'initial'}) == 1
    assert ref[0]['rollout']['engine_audit']['flash_attention_deterministic']
    return (ids, items['qset'], ref[0]), scores, receipts


def compare(candidate):
    controls = ['initial', 'vanilla']
    if candidate in ('reference_lift', 'reference_discount'):
        controls.append(candidate + '_null')
    schema, gaps, receipts, counts = None, [], {}, {}
    for key in LOW_KEYS.values():
        protocol, scores, receipts[key] = collect(key, [*controls, candidate])
        if schema is not None and protocol != schema:
            raise ValueError(f'Different evaluation set or rollout for {key}')
        schema = protocol
        gaps.append(np.column_stack([scores[candidate] - scores[k] for k in controls]))
        counts[key] = {k: int(4*v.sum()) for k, v in scores.items()}
    d = np.stack(gaps, axis=1)
    result = dict(candidate=candidate, students=list(LOW_KEYS.values()), controls=controls,
                  offline_only=True, counts=counts, updates=receipts, ids=schema[0],
                  both=paired_support(d[:, :, :2]))
    if len(controls) == 3:
        result['including_shuffled'] = paired_support(d)
    atomic_json(BASE/'common_low'/f'panel_0_64_{candidate}.json', result)
    print(candidate, counts, result['both']['positive_by_student'], result['both']['positive_everywhere'])
    if len(controls) == 3:
        print('Including shuffled', result['including_shuffled']['positive_everywhere'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms', nargs='+', choices=['scaled_bonus', 'question_bonus',
                                                   'reference_lift', 'reference_discount'])
    for candidate in parser.parse_args().arms:
        compare(candidate)
