"""Audit literal integer equalities inside normal wrong training responses."""

from fractions import Fraction
import json
import re

import numpy as np

from v76_paths import BASE, FIRST, LOW_KEYS


# Limit the grammar to plain integer chains. Left and right context both
# matter, e.g. the suffix "3+4=9" in "2+3+4=9" must never be graded alone.
NUMBER = rb'(?:[0-9]{1,3}(?:(?:,|\\,)[0-9]{3}){1,3}|[0-9]{1,10})'
OP = rb'(?:[+*/-]|\\times|\\cdot|\\div)'
CHAIN = re.compile(
    rb'(?:^|(?<=[=:;$\n])|(?<=\\\[)|(?<=\\\()|(?<=, )|(?<=\*\*))[ \t]*'
    rb'(?P<expr>-?' + NUMBER + rb'(?:[ \t]*' + OP + rb'[ \t]*' + NUMBER + rb'){1,10})'
    rb'[ \t]*=[ \t]*(?P<result>-?' + NUMBER + rb')'
    rb'(?=[ \t]*(?:$|[\n$=;:]|\\[\]\)]|[.,](?![0-9])|\*\*|\\text\{|[ \t]+[a-zA-Z]{2}))')


def plain(number):
    return number.replace(rb'\,', b'').replace(b',', b'')


def value(expr):
    terms = re.split(rb'[ \t]*(' + OP + rb')[ \t]*', expr.lstrip(b'-'))
    factor = Fraction(int(plain(terms[0])) * (-1 if expr.startswith(b'-') else 1))
    total = 0
    for op, raw in zip(terms[1::2], terms[2::2], strict=True):
        number = int(plain(raw))
        if op in (b'+', b'-'):
            total += factor
            factor = Fraction(number if op == b'+' else -number)
        elif op in (b'*', rb'\times', rb'\cdot'):
            factor *= number
        else:
            assert op in (b'/', rb'\div')
            factor /= number
    return total + factor


def equalities(raw):
    for match in CHAIN.finditer(raw):
        try:
            actual = value(match['expr'])
        except ZeroDivisionError:
            continue
        if actual.denominator != 1:
            continue
        result = int(plain(match['result']))
        start, end = match.span('result')
        # "1-3=2" may denote distance between rows. Keep both the literal
        # result and a separate count so context review remains possible.
        difference = bool(actual < 0 and result == -actual and
                          re.fullmatch(rb'\d+[ \t]*-[ \t]*\d+', plain(match['expr'])))
        yield dict(expr=match['expr'].decode(), observed=result, expected=int(actual),
                   correct=result == actual, possible_distance=difference, start=start, end=end)


def mismatch_offset(raw, case):
    """First differing byte, ignoring grouping separators and length-only suffixes."""
    start = case['start']
    result = raw[start:case['end']]
    offsets = [start + i for i, c in enumerate(result) if c in b'-0123456789']
    observed = bytes(raw[i] for i in offsets)
    if observed != str(case['observed']).encode() or case['correct']:
        return None
    return next((i for i, a, b in zip(offsets, observed, str(case['expected']).encode()) if a != b), None)


def action_signal(logp, weights):
    """Signed descent on each sampled logit before division by the batch denominator."""
    lp = np.asarray(logp, dtype=float)
    if lp.ndim != 1 or not len(lp) or not np.isfinite(lp).all() or (lp > 0).any():
        raise ValueError('Expected finite action log probabilities')
    result = {}
    for name, advantage in weights.items():
        a = np.asarray(advantage, dtype=float)
        if a.shape != lp.shape or not np.isfinite(a).all():
            raise ValueError('Expected one finite advantage per action')
        signal = a * -np.expm1(lp)
        result[name] = dict(signed_mean=float(signal.mean()), absolute_mean=float(np.abs(signal).mean()),
                            negative_mean=float(np.maximum(-signal, 0).mean()))
    return result


def score(key):
    import torch
    from v76_signal import packet

    _, rows, data = packet(key)
    from v7_pilot import advantages
    from steer_opd.resumable_core import atomic_json, read_json

    methods = ['vanilla', 'reverse', 'projected', 'soft_vote', 'soft_vote_external', 'soft_vote_null',
               'reference_lift', 'reference_lift_null', 'reference_discount', 'reference_discount_null']
    plain_scores = torch.load(BASE / key / 'plain.pt', map_location='cpu', weights_only=True)
    meta = read_json(BASE / key / 'score_meta.json')
    assert plain_scores['request'] == data['binding'] == meta['request'] and plain_scores['model'] == meta['model']
    weights, denominators = {}, {}
    for name in methods:
        weights[name], denominators[name] = advantages(data, name + '_lr1e6')
    assert all(n == denominators['vanilla'] for name, n in denominators.items() if name.startswith('reference_'))
    refs = {r['question_id'] for r in rows if r['sv_student_positive']}
    (path,) = FIRST[key].glob('*.npz')
    with np.load(path) as z:
        assert json.loads(z['metadata_utf8'].tobytes())['alignment_roles'] == ['student', 'teacher']
        fields = ('response_utf8', 'alignment_mask', 'unit_bytes', 'student_to_unit', 'unit_ranges')
        parts = {k: np.split(z[k], z[k + '_offsets'][1:-1]) for k in fields}
    results = []
    seen = set()
    for i, row in enumerate(rows):
        if not row['sv_student_negative']:
            continue
        raw = parts['response_utf8'][i].tobytes()
        aligned = parts['alignment_mask'][i].astype(bool)
        ids = np.flatnonzero(aligned)
        units = parts['student_to_unit'][i][aligned]
        assert (units >= 0).all()
        left, right = parts['unit_bytes'][i][units].T
        for case in equalities(raw):
            start, end = case['start'], case['end']
            match = (left >= start) & (right <= end) & (left < right)
            if not match.any() or left[match].min() != start or right[match].max() != end:
                continue
            spans = np.unique(np.column_stack((left[match], right[match])), axis=0)
            if not np.array_equal(spans[:-1, 1], spans[1:, 0]):
                continue
            idx = ids[match]
            unique = (i, plain(re.sub(r'\s+', '', case['expr']).encode()), case['observed'])
            if unique in seen:
                continue
            seen.add(unique)
            pos = mismatch_offset(raw, case)
            scores = {m: w[i][idx].double().numpy() for m, w in weights.items()}
            logp = plain_scores['scores'][i][idx].double().numpy()
            adv = {m: float(v.mean()) for m, v in scores.items()}
            first = None
            if pos is not None:
                mask = (left[match] <= pos) & (pos < right[match])
                assert mask.any()
                unit, = np.unique(units[match][mask])
                (s0, s1), (t0, t1) = parts['unit_ranges'][i][unit]
                assert np.array_equal(idx[mask], np.arange(s0, s1)) and t1 > t0
                first = dict(offset=pos, actions=idx[mask].tolist(),
                             student_tokens=int(s1-s0), teacher_tokens=int(t1-t0),
                             span=[int(left[match][mask].min()), int(right[match][mask].max())],
                             signal=action_signal(logp[mask], {m: v[mask] for m, v in scores.items()}))
            context = raw[max(0, start-60):end+50].decode(errors='replace')
            results.append(dict(row=i, q=row['question_id'], source='S+' if row['question_id'] in refs else 'T+',
                                **case, scores=adv, context=context, signal=action_signal(logp, scores),
                                first_mismatch=first))
    report = dict(binding=data['binding'], denominators=denominators, cases=results, breakdown={})
    wrong = [r for r in results if not r['correct'] and not r['possible_distance']]
    ids = {r['row'] for r in wrong}
    for label, selected in [
        ('true', [r for r in results if r['correct']]),
        ('false', [r for r in results if not r['correct']]),
        ('false_excluding_distance', wrong),
        ('true_same_rows', [r for r in results if r['correct'] and r['row'] in ids]),
    ]:
        agg = dict(count=len(selected), questions=len({r['q'] for r in selected}),
                   rows=len({r['row'] for r in selected}), means={}, penalized={}, signal={})
        for m in methods:
            vals = [r['scores'][m] for r in selected]
            if vals:
                agg['means'][m] = float(np.mean(vals))
                agg['penalized'][m] = int(np.count_nonzero(np.array(vals) < 0))
                neg = np.array([r['signal'][m]['negative_mean'] for r in selected])
                agg['signal'][m] = dict(negative_mean=float(neg.mean()), negative_median=float(np.median(neg)),
                                        max_negative=float(neg.max()))
        report['breakdown'][label] = agg
        print(key, label, agg, flush=True)
    atomic_json(BASE / key / 'arithmetic.json', report)


if __name__ == '__main__':
    for key in LOW_KEYS.values():
        score(key)
