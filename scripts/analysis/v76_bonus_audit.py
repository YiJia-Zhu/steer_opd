"""Measure how much of the extra success signal comes from a few training questions."""

from collections import Counter
from itertools import combinations
from math import log10

import numpy as np
import torch

from v76_paths import BASE, FIRST, LOW_KEYS


def question_scales(groups, power, target):
    """Equalize per-question squared increments, capped at each unscaled value."""
    if len(groups) != len(power) or not np.isfinite(power).all() or min(power, default=0) < 0:
        raise ValueError('Invalid increment energy')
    mass = Counter()
    for group, value in zip(groups, power, strict=True):
        mass[group] += value
    if not 0 <= target <= sum(power):
        raise ValueError('Infeasible total increment energy')
    remaining = target
    cap = 0.
    for count, value in zip(range(len(mass), 0, -1), sorted(mass.values()), strict=True):
        cap = remaining / count
        if cap <= value:
            break
        remaining -= value
    return [min(1., (cap/mass[q])**.5) if mass[q] else 0. for q in groups]


def matched_scale(data, *, per_question=False):
    """Use only the frozen training responses, with no access to evaluation outcomes."""
    from v76_span_control import aligned_positions

    (folder,) = [p for p in FIRST.values() if (p / (data['binding'] + '.json')).exists()]
    scores = torch.load(folder.parent / 'plain.pt', map_location='cpu', weights_only=True)
    assert scores['request'] == data['binding']
    positive, count = data['routed']['positive']
    if not count:
        return [0.] * len(positive) if per_question else 0.
    original, peer = 0., 0.
    energy = []
    for i, (p, valid) in enumerate(zip(positive, aligned_positions(data), strict=True)):
        p = p[valid].double() / min(1., count/40000)
        w = (p * (1 - scores['scores'][i][valid].double().exp())).square()
        energy.append(float(w.sum()))
        original += energy[-1]
        peer += float((w * (((3-2*p).round()/3)**2)).sum())
    if per_question:
        from v7_batch import gather

        groups = [r['question_id'] for r in gather(folder)]
        assert set(Counter(groups).values()) == {4}
        return question_scales(groups, energy, peer)
    return (peer / original)**.5 if original else 0.


def case_checks():
    def linked(a, b):
        i, j = a
        u, v = b
        return (i == u and abs(j-v) in (2, 3)) or (j == v and abs(i-u) in (2, 3))

    grid = [(i, j) for i in (1, 3) for j in range(1, 6)]
    valid = [(i+1, (i+j) % 5 + 1) for i in range(5) for j in (0, 1)]
    width = max(n for n in range(6) for row in combinations(range(1, 6), n)
                if all(abs(x-y) not in (2, 3) for x, y in combinations(row, 2)))
    assert width * 5 == len(valid) == 10 and not any(linked(a, b) for a, b in combinations(valid, 2))
    return dict(grid_max=width*5, example=valid,
                grid_violations=sum(linked(a, b) for a, b in combinations(grid, 2)),
                leading_one_count=sum(str(5**k).startswith('1') for k in range(2005)),
                product=2004*log10(2), cubic_claim_sum=1-1-2, cubic_required_sum=-1)


def reasoning_phases(rows, labels, scores, base, scaled, close_id):
    """Split DeepSeek's observed actions around the first closing token.

    Sum squared derivatives on the sampled logits before dividing by the common
    denominator. Masked suffixes have zero weight. Count raw lengths separately.
    """
    parts = {k: Counter() for k in ('thinking', 'close', 'answer', 'unclosed')}
    closures = Counter()
    for i, (row, label, a, b) in enumerate(zip(rows, labels, base, scaled, strict=True)):
        tokens = row['token_ids']
        assert len(tokens) == len(a) == len(b) == len(scores[i])
        normal = 'normal' if label['eos'] else 'unfinished'
        closed = close_id in tokens
        closures[normal + ('_closed' if closed else '_unclosed')] += 1
        intervals = [('unclosed', slice(None))]
        if closed:
            j = tokens.index(close_id)
            intervals = [('thinking', slice(j)), ('close', slice(j, j+1)), ('answer', slice(j+1, None))]
        factor = 1 - scores[i].double().exp()
        for name, section in intervals:
            x, y, f = a[section].double(), b[section].double(), factor[section]
            parts[name].update(raw_tokens=len(x), negative_vanilla=int((x < 0).sum()),
                               negative_scaled=int((y < 0).sum()), sum_vanilla=float(x.sum()),
                               vanilla_square=float((x*f).square().sum()),
                               bonus_square=float(((y-x)*f).square().sum()))
    assert sum(v['raw_tokens'] for v in parts.values()) == sum(len(r['token_ids']) for r in rows)
    for field in ('vanilla_square', 'bonus_square'):
        total = sum(v[field] for v in parts.values())
        for v in parts.values():
            v[field + '_share'] = v[field] / total if total else None
    return dict(close_id=close_id, closures=closures, parts=parts)


def audit(key):
    from v76_signal import packet

    _, rows, data = packet(key)
    from v7_pilot import advantages
    from steer_opd.resumable_core import read_json, atomic_json

    dest = BASE / key
    logps = torch.load(dest / 'plain.pt', map_location='cpu', weights_only=True)
    assert logps['request'] == data['binding']
    labels = read_json(FIRST[key] / 'outcomes.json')['rows']
    groups = Counter(r['q'] for r in labels)
    assert set(groups.values()) == {4}
    counts = Counter(r['q'] for r in labels if r['correct'])
    with np.load(next(FIRST[key].glob('*.npz'))) as z:
        masks = np.split(z['alignment_mask'].astype(bool), z['alignment_mask_offsets'][1:-1])
    base, denom = data['routed']['vanilla']
    A, n = advantages(data, 'opd_plus_positive_lr1e6')
    B, m = advantages(data, 'peer_bonus_lr1e6')
    C, z = advantages(data, 'scaled_bonus_lr1e6')
    D, t = advantages(data, 'question_bonus_lr1e6')
    factor = matched_scale(data)
    assert n == m == z == t == denom
    records = []
    for i, (r, row, mask) in enumerate(zip(labels, rows, masks, strict=True)):
        assert r['q'] == row['question_id'] and r['correct'] == row['sv_student_positive']
        k = counts[r['q']]
        reward = 2 * (1-k/4) if r['correct'] else 0.
        other = max(k-1, 0) / 3
        active = torch.from_numpy(mask)
        torch.testing.assert_close(A[i], base[i] + active * reward, rtol=0, atol=1e-6)
        torch.testing.assert_close(B[i], base[i] + active * (reward * other), rtol=0, atol=1e-6)
        torch.testing.assert_close(C[i], base[i] + active * (reward * factor), rtol=0, atol=1e-6)
        assert torch.equal(D[i][~active], base[i][~active])
        if not reward:
            assert torch.equal(D[i], base[i])
            continue
        force = (1-logps['scores'][i].double().exp()) * reward * active
        weight = force.square()
        a = base[i].double()
        records.append(dict(
            row=i, q=r['q'], k=k, text_id=r['sha256'], length=r['length'],
            original=float(weight.sum()), peer=float(weight.sum())*other**2,
            question=float(((D[i].double()-a) * (1-logps['scores'][i].double().exp())).square().sum()),
            exp_support=float((weight * (2*a.clamp_max(0)).exp()).sum()),
            hard_support=float(weight[a >= 0].sum()),
        ))
    stats = {}
    for variant in ('original', 'peer', 'question', 'exp_support', 'hard_support'):
        qweights = Counter()
        total = sum(r[variant] for r in records)
        for r in records:
            r[variant+'_share'] = r[variant] / total if total else 0.
            qweights[r['q']] += r[variant+'_share']
        stats[variant] = dict(
            total=total, questions=sum(w > 0 for w in qweights.values()),
            effective_questions=1/sum(w*w for w in qweights.values()) if total else 0.,
            weighted_length=sum(r[variant+'_share']*r['length'] for r in records),
            single_success_share=sum(r[variant+'_share'] for r in records if r['k'] == 1),
            largest=qweights.most_common(3), shares=dict(qweights),
        )
    assert np.isclose(stats['original']['total'] * factor**2, stats['peer']['total'])
    assert np.isclose(stats['question']['total'], stats['peer']['total'])
    if factor:
        common = max(stats['question']['shares'].values())
        for q, share in stats['question']['shares'].items():
            original = stats['original']['shares'][q] / factor**2
            assert np.isclose(share, min(common, original))
    out = dict(binding=data['binding'], rows=records, stats=stats, matched_scale=factor)
    if key == LOW_KEYS['deepseek']:
        from tokenizers import Tokenizer
        from v76_paths import ROOT, student

        tok = Tokenizer.from_file(str(ROOT / student(key) / 'tokenizer.json'))
        close, = tok.encode('</think>', add_special_tokens=False).ids
        out['reasoning_phases'] = reasoning_phases(rows, labels, logps['scores'], base, C, close)
        square = sum(v['bonus_square'] for v in out['reasoning_phases']['parts'].values())
        assert np.isclose(square, stats['peer']['total'])
    if key == LOW_KEYS['granite']:
        reviewed = {26, 88, 89, 113}
        assert {r['row'] for r in records if r['q'].startswith(('dapo-20c46466', 'dapo-20a8d8b1',
                                                                 'dapo-2050fb06'))} == reviewed
        out.update(checked=case_checks(), reviewed_rows=sorted(reviewed),
                   reviewed_share={v: sum(r[v+'_share'] for r in records if r['row'] in reviewed) for v in stats})
    atomic_json(dest / 'bonus_audit.json', out)
    print(key, len(records), {v: (s['questions'], round(s['effective_questions'], 2),
                                  round(s['total']/stats['original']['total'], 3) if stats['original']['total'] else 0.)
                             for v, s in stats.items()},
          out.get('reviewed_share'), flush=True)


if __name__ == '__main__':
    for key in LOW_KEYS.values():
        audit(key)
