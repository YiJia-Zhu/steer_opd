"""Separate correct, wrong and invalid contributions before the optimizer step."""

from collections import Counter

import numpy as np
import torch

from v76_paths import BASE, FIRST, LOW_KEYS


def groups(labels):
    right = Counter(r['q'] for r in labels if r['correct'])
    totals = Counter(r['q'] for r in labels)
    assert set(totals.values()) == {4}
    for row in labels:
        good, bad = row['correct'], row['wrong']
        assert not (good and bad)
        k = right[row['q']]
        if good:
            yield 'unanimous' if k == 4 else 'mixed_correct'
        elif bad:
            yield 'wrong_s' if k else 'wrong_t'
        elif row['eos']:
            yield 'ungraded_stop'
        else:
            yield 'unfinished'


def measure(key):
    from v76_signal import packet

    _, rows, data = packet(key)
    from v7_pilot import advantages
    from steer_opd.resumable_core import atomic_json, read_json

    dest = BASE / key
    labels = read_json(FIRST[key] / 'outcomes.json')['rows']
    scores = torch.load(dest / 'plain.pt', map_location='cpu', weights_only=True)
    assert data['binding'] == scores['request']
    tag = np.array(list(groups(labels)))
    length = np.array([len(row['token_ids']) for row in rows])
    prob = torch.cat([scores['scores'][i] for i in range(len(rows))]).double().exp().numpy()
    assert np.isfinite(prob).all() and np.all(prob <= 1)
    valid = np.isin(tag, ['mixed_correct', 'unanimous', 'wrong_s', 'wrong_t'])
    regions = {name: tag == name for name in np.unique(tag)}
    regions.update(invalid=~valid, correct=np.isin(tag, ['mixed_correct', 'unanimous']),
                   wrong=np.isin(tag, ['wrong_s', 'wrong_t']), all=np.ones(len(tag), bool))
    masks = {k: np.repeat(v, length) for k, v in regions.items()}
    report = dict(binding=data['binding'], methods={})
    changes = {}
    for arm in ['vanilla', 'retained', 'projected', 'soft_vote', 'weighted_vote', 'mixed_opd',
                'opd_plus', 'opd_plus_null', 'opd_plus_positive']:
        values, denom = advantages(data, arm + '_lr1e6')
        a = torch.cat(values).double().numpy()
        if arm == 'vanilla':
            vanilla = a
            vanilla_denom = denom
        elif arm == 'retained':
            assert np.array_equal(a[~masks['wrong']], vanilla[~masks['wrong']])
        elif arm.startswith('opd_plus'):
            assert denom == vanilla_denom
            keep = masks['invalid'] | masks.get('unanimous', False)
            assert np.array_equal(a[keep], vanilla[keep])
            changes[arm] = (a - vanilla) * (1 - prob) / denom
        else:
            assert not a[masks['invalid']].any()
        force = a * (1 - prob) / denom
        total = np.abs(force).sum()
        squared = force @ force
        result = {}
        for name, m in masks.items():
            f = force[m]
            result[name] = dict(
                rows=int(regions[name].sum()), nonzero=int(np.count_nonzero(a[m])),
                absolute=float(np.abs(f).sum()), share=float(np.abs(f).sum() / total),
                squared_share=float(f @ f / squared), signed=float(f.sum()),
            )
        for field in ['share', 'squared_share']:
            assert np.isclose(sum(result[name][field] for name in ('correct', 'wrong', 'invalid')), 1)
        report['methods'][arm] = dict(denominator=denom, groups=result)
        print(key, arm, {k: (round(x['share'] * 100, 2), round(x['squared_share'] * 100, 2))
                         for k, x in result.items() if k in ('correct', 'wrong', 'invalid', 'unanimous')})
    full, shuffled, pos = (changes[k] for k in ('opd_plus', 'opd_plus_null', 'opd_plus_positive'))
    assert np.array_equal(full[~masks['wrong']], pos[~masks['wrong']])
    assert np.array_equal(shuffled[~masks['wrong']], pos[~masks['wrong']])
    assert not pos[masks['wrong']].any()
    reference = full - pos
    null_reference = shuffled - pos
    norm = np.linalg.norm
    report['opd_plus_increment'] = dict(
        relative_to_vanilla=float(norm(full)/norm(vanilla * (1-prob) / vanilla_denom)),
        positive_squared_share=float((norm(pos) / norm(full))**2),
        reference_squared_share=float((norm(reference) / norm(full))**2),
        reference_null_cosine=float(reference @ null_reference / (norm(reference) * norm(null_reference))),
        relative_shuffle_change=float(norm(full - shuffled) / norm(full)),
    )
    print(key, report['opd_plus_increment'], flush=True)
    atomic_json(dest / 'retained_audit.json', report)


if __name__ == '__main__':
    for key in LOW_KEYS.values():
        measure(key)
