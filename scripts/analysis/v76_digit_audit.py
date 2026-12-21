"""Locate wrong integer digits in frozen responses and audit reference-specific scores."""

import argparse
from collections import Counter, defaultdict
from itertools import takewhile
import json
import re

import numpy as np

from v76_paths import BASE, FIRST, LOW_KEYS


def digit_regions(raw, answer, gold):
    """Return byte regions only for canonical nonnegative integers with differing digits."""
    tail = raw.rfind(b'\\boxed')
    if tail < 0 or not re.fullmatch(r'0|[1-9][0-9]*', gold):
        return None
    m = re.compile(rb'\\boxed\s*\{\s*((?:0|[1-9][0-9]*))\s*\}').match(raw, tail)
    if not m:
        return None
    value = m[1]
    if not re.fullmatch(rb'\\boxed\{\s*' + value + rb'\s*\}', answer.encode()):
        raise ValueError('Archived answer and last response box differ')
    first = next((j for j, (x, y) in enumerate(zip(value, gold.encode())) if x != y), None)
    if first is None:
        # Finishing too soon or appending digits is different from choosing a wrong digit.
        return None
    i = m.start(1) + first
    previous = list(re.finditer(rb'[0-9]+', raw[:tail]))
    repeated = bool(previous and previous[-1][0] == value)
    regions = dict(box=m.span(), number=m.span(1), mismatch=(i, i + 1))
    if repeated:
        regions['previous_number'] = previous[-1].span()
    return regions


def masks(raw, bounds, regions):
    """Use only complete aligned spans. Exclude ambiguous boundary spans from syntax."""
    left, right = bounds.T
    text = left < right
    out = dict(text=text, terminal=~text)
    if regions is None:
        return out
    start, end = regions['box']
    lo, hi = regions['number']
    i, j = regions['mismatch']
    out['number'] = text & (left >= lo) & (right <= hi)
    out['mismatch'] = out['number'] & (left <= i) & (right >= j)
    if 'previous_number' in regions:
        a, b = regions['previous_number']
        earlier = a + i - lo
        before = text & (left >= a) & (right <= b) & (left <= earlier) & (right > earlier)
        if before.any() and out['mismatch'].any():
            out['previous_mismatch'] = before
            out['repeated_mismatch'] = out['mismatch']
    else:
        out['other_mismatch'] = out['mismatch']
    out['syntax'] = text & (left >= start) & (right <= end) & ((right <= lo) | (left >= hi))
    digits = np.frombuffer(raw, np.uint8)
    cumulative = np.r_[0, np.cumsum((digits >= 48) & (digits <= 57))]
    count = cumulative[right] - cumulative[left]
    out['body_numbers'] = text & (right <= start) & (count == right - left)
    out['body_no_digits'] = text & (right <= start) & (count == 0)
    return out


def clustered(records):
    """Average actions within each response, responses within question, then questions equally."""
    by_question = defaultdict(list)
    for q, n, vector in records:
        by_question[q].append(vector)
    values = np.array([np.mean(v, axis=0) for v in by_question.values()])
    rng = np.random.default_rng(42)
    draws = rng.integers(len(values), size=(10000, len(values)))
    lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975], axis=0)
    names = ('a', 'b', 'b_minus_shuffled', 'reverse', 'projected', 'abs_reverse', 'abs_logit_force')
    return dict(questions=len(values), rows=len(records), tokens=sum(n for _, n, _ in records),
                metrics={name: dict(mean=float(x), ci95=[float(l), float(h)])
                         for name, x, l, h in zip(names, values.mean(0), lo, hi, strict=True)})


def audit(key):
    import torch
    from v76_signal import packet

    _, rows, data = packet(key)
    from steer_opd.resumable_core import atomic_json, read_json

    folder = FIRST[key]
    labels = read_json(folder / 'outcomes.json')['rows']
    replay = read_json(BASE / key / 'replay.json')
    plain = torch.load(BASE / key / 'plain.pt', map_location='cpu', weights_only=True)
    meta = read_json(BASE / key / 'score_meta.json')
    assert plain['request'] == data['binding'] == meta['request']
    assert plain['model'] == meta['model'] and replay['reference'] == meta['details']
    scale = replay['stats']['denom_scale']
    refs = {}
    for row in rows:
        if row['sv_student_positive']:
            refs.setdefault(row['question_id'], row['token_ids'])
    (archive,) = folder.glob('*.npz')
    with np.load(archive) as z:
        order = json.loads(z['metadata_utf8'].tobytes())['alignment_roles']
        keys = ('response_utf8', 'unit_bytes', 'unit_ranges', 'unit_valid',
                'student_to_unit', 'alignment_mask', 'source_token_ids')
        parts = {k: np.split(z[k], z[k + '_offsets'][1:-1]) for k in keys}
    examples, groups, counts = [], defaultdict(list), Counter()
    source_counts = Counter()
    for i, (r, lab) in enumerate(zip(rows, labels, strict=True)):
        if not lab['wrong']:
            continue
        q = lab['q']
        source = 'student' if q in refs else 'teacher'
        source_counts[source] += 1
        if i in replay['unpermuted_control_rows']:
            counts['unpermuted'] += 1
            continue
        row = {k: v[i] for k, v in parts.items()}
        assert np.array_equal(row['source_token_ids'], r['token_ids'])
        raw = row['response_utf8'].tobytes()
        valid = row['alignment_mask'].astype(bool)
        idx = row['student_to_unit'][valid]
        assert (idx >= 0).all() and row['unit_valid'][idx].all()
        ranges = row['unit_ranges'][:, order.index('student')]
        pos = np.flatnonzero(valid)
        assert (ranges[idx, 0] <= pos).all() and (ranges[idx, 1] > pos).all()
        regions = digit_regions(raw, lab['answer'], lab['gold'])
        selections = {k: m[idx] for k, m in masks(raw, row['unit_bytes'], regions).items()}
        if 'previous_mismatch' in selections and not (
            selections['previous_mismatch'].any() and selections['repeated_mismatch'].any()
        ):
            del selections['previous_mismatch'], selections['repeated_mismatch']
        if q in refs:
            common = len(list(takewhile(lambda xy: xy[0] == xy[1], zip(r['token_ids'], refs[q]))))
            selections['shared_prefix'] = ranges[idx, 1] <= common
        counts['scored'] += len(idx)
        counts['unscored'] += int((~valid).sum())
        counts['digit_eligible'] += int(regions is not None)

        def signal(arm):
            return data['routed'][arm][0][i].double().numpy()[valid]

        a = signal('vanilla')
        reverse = signal('reverse') / scale
        control = signal('placebo') / scale
        projected = signal('projected') / scale
        b = a - reverse
        np.testing.assert_allclose(projected, np.clip(a, np.minimum(b, 0), np.maximum(b, 0)),
                                   rtol=1e-5, atol=2e-6)
        p = np.exp(plain['scores'][i].double().numpy()[valid])
        assert np.all((p >= 0) & (p <= 1))
        values = np.column_stack([a, b, control - reverse, reverse, projected,
                                  np.abs(reverse), np.abs(reverse) * (1 - p)])
        for region, m in selections.items():
            if not m.any():
                continue
            item = (q, int(m.sum()), values[m].mean(0))
            for group in ('both', source):
                groups[group, region].append(item)
            if region == 'mismatch':
                u = np.unique(idx[m])
                assert len(u) == 1
                start, end = row['unit_bytes'][u[0]]
                counts['small_reverse'] += int(abs(item[2][3]) < 0.01)
                counts['same_last_digit_run'] += int('previous_number' in regions)
                examples.append(dict(row=i, q=q, source=source, answer=lab['answer'], gold=lab['gold'],
                                     same_last_digit_run='previous_number' in regions,
                                     abs_logit_force=float(item[2][6]),
                                     span=raw[start:end].decode(), one_to_one=bool(
                                         (np.diff(row['unit_ranges'][u[0]], axis=1) == 1).all()),
                                     a=float(item[2][0]), b=float(item[2][1]),
                                     b_minus_shuffled=float(item[2][2]), reverse=float(item[2][3])))
    assert source_counts == replay['reference']['matched']['sources']
    counts['covered'] = len(examples)
    if not counts['unpermuted']:
        assert counts['scored'] == replay['stats']['neg_opd_tokens']
    result = dict(binding=data['binding'], counts=counts, sources=source_counts, examples=examples)
    for (group, name), records in groups.items():
        result.setdefault(group, {})[name] = clustered(records)
    atomic_json(BASE / key / 'digit_audit.json', result)
    print(key, counts, source_counts, flush=True)
    for name, region in result['both'].items():
        print(name, region['questions'], region['rows'], region['tokens'],
              {k: round(x['mean'], 5) for k, x in region['metrics'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys', nargs='+', choices=list(LOW_KEYS.values()))
    for k in parser.parse_args().keys:
        audit(k)
