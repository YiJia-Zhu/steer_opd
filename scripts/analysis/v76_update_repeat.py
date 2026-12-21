"""Measure paired answer changes under independent one-update replicas and fixed weights."""

import argparse
from hashlib import sha256

import numpy as np

from dapo_compare import paired
from steer_opd.resumable_core import atomic_json, read_json
from v76_acceptance import offline_rows
from v76_paths import BASE, LOW_KEYS


def delta(before, after):
    if before.shape != after.shape or before.ndim != 2 or before.shape[1] != 4:
        raise ValueError('Expected the same questions and four slots')
    diff = after.astype(int) - before.astype(int)
    values = diff.mean(1)
    return dict(**paired([values], np.random.default_rng(42)),
                wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                variance_pp2=float((100 * values).var(ddof=1) / len(values)),
                slot_delta_pp=(100 * diff.mean(0)).tolist())


def audit(key):
    root = BASE / key
    first, repeat, second = [root / name for name in ('panel_0_32', 'repeat_0_32', 'panel_32_32')]
    ids = [read_json(p / 'ids.json') for p in [first, repeat, second]]
    assert ids[0] == ids[1] and len(set(ids[0] + ids[2])) == 64
    names = ['initial', 'vanilla_lr1e6', 'soft_vote_lr1e6', 'weighted_vote_lr1e6', 'mixed_opd_lr1e6']
    reference = {}
    packet = sha256((root / 'inputs.pt').read_bytes()).hexdigest()
    meta = read_json(root / 'score_meta.json')

    def collect(folder, arm):
        result = read_json(folder / arm / 'results.json')
        update = result['update']
        assert update == read_json(folder / arm / 'updated.json')
        proof = read_json(folder / 'comparison.json')['methods'][arm]
        assert proof['update'] == update and update['arm'] == arm
        assert result['items'] == sha256((folder / 'items.json').read_bytes()).hexdigest()
        assert update['sha'] == packet and update['original'] == meta['model'] and update['binding'] == meta['request']
        index = 1 if folder == second else 0
        reference[index], _ = offline_rows(result, reference.get(index))
        rows = result['rows']
        assert len(rows) == 128
        hits = np.array([x['stop'] == 'stop' and x['correct'] for x in rows]).reshape(32, 4)
        assert hits.sum() == proof['correct']
        return hits, rows, update

    variants, control, all_scores = {}, {}, {}
    for arm in names:
        repeated = arm in ('vanilla_lr1e6', 'soft_vote_lr1e6')
        a, old, prev = collect(first, arm)
        b, new, fixed = collect(repeat, arm) if repeated else (a, old, prev)
        c, _, held = collect(second, arm)
        if held != fixed:
            raise ValueError('Two holdout panels must use the same frozen update')
        if repeated:
            assert prev['model'] != fixed['model']
            changed = [(x['text'] != y['text']) for x, y in zip(old, new, strict=True)]
            variants[arm] = dict(
                old=prev['model'], repeat=fixed['model'], old_hits=int(a.sum()), repeat_hits=int(b.sum()),
                text_changed=sum(changed), grade_delta=delta(a, b),
                relative_norm_change=float(fixed['norm'] / prev['norm'] - 1),
            )
        all_scores[arm] = np.vstack([b, c])
        control[arm] = dict(model=fixed['model'], panels=[int(b.sum()), int(c.sum())],
                            total=int(all_scores[arm].sum()))
    assert reference[0][0] == reference[1][0]
    for arm in names[2:]:
        control[arm]['vs_vanilla'] = delta(all_scores[names[1]], all_scores[arm])
        control[arm]['vs_initial'] = delta(all_scores[names[0]], all_scores[arm])
    report = dict(independent_updates_on_same_questions=variants, fixed_weight_sensitivity=control,
                  unique_questions=64, responses_per_method=256, screening_only=True)
    same = root / 'repeat_same_0_32'
    if (same / 'comparison.json').exists():
        assert read_json(same / 'ids.json') == ids[0]
        x, before, old = collect(repeat, names[1])
        y, after, new = collect(same, names[1])
        assert old == new
        report['identical_weight_replay'] = dict(
            arm=names[1], model=new['model'], first=int(x.sum()), repeat=int(y.sum()),
            text_changed=sum(a['text'] != b['text'] for a, b in zip(before, after, strict=True)),
            stop_changed=sum(a['stop'] != b['stop'] for a, b in zip(before, after, strict=True)),
            grade_delta=delta(x, y),
        )
    atomic_json(root / 'update_repeat.json', report)
    print(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key', choices=list(LOW_KEYS.values()))
    audit(p.parse_args().key)
