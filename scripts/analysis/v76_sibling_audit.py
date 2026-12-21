"""Compare likelihoods where correct and incorrect samples first choose different tokens."""

from collections import Counter, defaultdict
import json
from itertools import product

import numpy as np
import torch

from v76_paths import BASE, FIRST, LOW_KEYS


def first_choice(x, y):
    """Locate a single action in each vocabulary at exactly the same prefix."""
    if not np.array_equal(x['native_teacher_prompt_token_ids'], y['native_teacher_prompt_token_ids']):
        raise ValueError('The pair has different teacher prompts')
    j = next((i for i, (u, v) in enumerate(zip(x['source_token_ids'], y['source_token_ids'])) if u != v), None)
    if j is None:
        return 'no_choice'
    positions, fragments = [], []
    for r in (x, y):
        if not r['alignment_mask'][j]:
            return 'masked'
        unit = r['student_to_unit'][j]
        assert unit >= 0 and r['unit_valid'][unit]
        (a, b), (c, d) = r['unit_ranges'][unit]
        if (a, b) != (j, j+1) or d-c != 1:
            return 'multitoken'
        start, end = r['unit_bytes'][unit]
        if start == end:
            return 'terminal'
        fragments.append(r['response_utf8'][start:end].tobytes().decode(errors='replace'))
        positions.append(c)
    k, l = positions
    p, q = x['native_teacher_token_ids'], y['native_teacher_token_ids']
    if not np.array_equal(p[:k], q[:l]) or p[k] == q[l]:
        return 'different_teacher_context'
    return j, int(k), fragments


def margin(positive, wrong, logp_good, logp_bad):
    """Logit margin direction for the two sampled actions only, before normalization."""
    gap = np.exp(logp_good) - np.exp(logp_bad)
    return float(positive * (1-gap) - wrong * (1+gap))


def summarize(records):
    if not records:
        return dict(n=0, questions=0)
    groups = defaultdict(list)
    for r in records:
        groups[r['q']].append(r['metrics'])
    result = dict(n=len(records), questions=len(groups), metrics={})
    indices = np.random.default_rng(42).integers(len(groups), size=(25000, len(groups)))
    for label in records[0]['metrics']:
        values = np.array([np.mean([s[label] for s in group]) for group in groups.values()])
        result['metrics'][label] = dict(mean=float(values.mean()), positive=int((values > 0).sum()),
                                        ci95=np.quantile(values[indices].mean(1), [.025, .975]).tolist())
    return result


def audit(key):
    from v76_signal import packet

    _, rows, data = packet(key)
    from steer_opd.resumable_core import read_json, atomic_json

    root = BASE / key
    plain = torch.load(root / 'plain.pt', map_location='cpu', weights_only=True)
    assert plain['request'] == data['binding'] == read_json(root / 'score_meta.json')['request']
    teacher = torch.load(FIRST[key] / 'observed_logps.pt', map_location='cpu', weights_only=True)
    lp = plain['scores']
    (archive,) = FIRST[key].glob('*.npz')
    with np.load(archive) as z:
        fields = ('response_utf8', 'source_token_ids', 'native_teacher_prompt_token_ids', 'native_teacher_token_ids',
                  'unit_valid', 'alignment_mask', 'unit_ranges', 'unit_bytes', 'student_to_unit')
        assert json.loads(z['metadata_utf8'].tobytes())['alignment_roles'] == ['student', 'teacher']
        parts = {k: np.split(z[k], z[k + '_offsets'][1:-1]) for k in fields}
    labels = defaultdict(lambda: ([], []))
    raw = []
    for i, r in enumerate(rows):
        raw.append({k: v[i] for k, v in parts.items()})
        assert np.array_equal(raw[-1]['source_token_ids'], r['token_ids'])
        good, bad = labels[r['question_id']]
        if r['sv_student_positive']:
            good.append(i)
        elif r['sv_student_negative']:
            bad.append(i)
    weights = {k: v for k, (v, _) in data['routed'].items()}
    scale = min(1., data['routed']['reverse'][1]/40000)
    excluded = Counter()
    examples = []
    skipped = read_json(root / 'replay.json')['unpermuted_control_rows']
    for q, (good, bad) in labels.items():
        for i, h in product(good, bad):
            assert rows[i]['prompt_token_ids'] == rows[h]['prompt_token_ids']
            if h in skipped:
                excluded['no_shuffle'] += 1
                continue
            choice = first_choice(raw[i], raw[h])
            if isinstance(choice, str):
                excluded[choice] += 1
                continue
            j, k, fragments = choice
            pg, pw = float(lp[i][j]), float(lp[h][j])
            tg, tw = float(teacher[i][k]), float(teacher[h][k])
            a, w = [float(weights['vanilla'][r][j]) for r in (i, h)]
            np.testing.assert_allclose([a, w], [tg-pg, tw-pw], atol=2e-5)
            reverse = float(weights['reverse'][h][j]) / scale
            null = float(weights['placebo'][h][j]) / scale
            metrics = dict(teacher=tg-tw, student=pg-pw, advantage=a-w, wrong_b=w-reverse,
                           wrong_b_minus_null=null-reverse, correct_a=a, wrong_a=w)
            for arm in ('vanilla', 'reverse', 'projected', 'positive', 'external', 'placebo'):
                x, y = (float(weights[arm][r][j]) for r in (i, h))
                metrics['margin_' + arm] = margin(x, y, pg, pw) / (1 if arm == 'vanilla' else scale)
            examples.append(dict(q=q, rows=[i, h], reference_is_good_row=i == good[0],
                                 index=j, teacher_index=k, actions=fragments, metrics=metrics))
    summary = dict(all=summarize(examples),
                   early=summarize([x for x in examples if x['index'] < 16]),
                   later=summarize([x for x in examples if x['index'] >= 16]))
    out = dict(binding=data['binding'], mixed_questions=sum(bool(a and b) for a, b in labels.values()),
               excluded=excluded, examples=examples, **summary)
    atomic_json(root / 'sibling_audit.json', out)
    print(key, 'mixed', out['mixed_questions'], 'excluded', excluded, flush=True)
    for name, item in summary.items():
        print(name, item['n'], item['questions'], {k: (round(v['mean'], 3), v['positive'])
              for k, v in item.get('metrics', {}).items()}, flush=True)


if __name__ == '__main__':
    for key in LOW_KEYS.values():
        audit(key)
