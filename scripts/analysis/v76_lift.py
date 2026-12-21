"""Isolate the conditional student log-probability change on normal wrong answers."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from steer_opd.resumable_core import read_json, atomic_json
from v76_paths import FIRST, BASE, LOW_KEYS


def add_lift(a, old, conditioned, ranges, valid, *, discount=False):
    """Broadcast differences of student span means. Unaligned actions retain vanilla."""
    if a.shape != old.shape or a.shape != conditioned.shape or a.ndim != 1:
        raise ValueError('Inconsistent student action scores')
    intervals = torch.as_tensor(ranges[valid], dtype=torch.long)
    if not len(intervals):
        return a.clone()
    start, end = intervals.T
    widths = end - start
    if (start[1:] < end[:-1]).any() or start[0] < 0 or end[-1] > len(a) or (widths <= 0).any():
        raise ValueError('Malformed student spans')
    offset = widths.cumsum(0) - widths
    index = torch.repeat_interleave(start-offset, widths) + torch.arange(int(widths.sum()))
    raw, ref = [v[index].to(a.dtype) for v in (old, conditioned)]
    if not torch.isfinite(raw).all() or not torch.isfinite(ref).all():
        raise ValueError('Non-finite aligned student score')
    change = torch.segment_reduce(ref, 'mean', lengths=widths) - torch.segment_reduce(raw, 'mean', lengths=widths)
    result = a.clone()
    delta = torch.repeat_interleave(change, widths)
    if discount:
        delta = -torch.minimum(a[index].abs(), (-delta).clamp_min(0))
    result[index] += delta
    return result


def lift(data, *, shuffled, discount=False):
    folder, = [path for path in FIRST.values() if (path / (data['binding'] + '.json')).exists()]
    root = folder.parent
    meta = read_json(root / 'score_meta.json')
    assert data['binding'] == meta['request']
    scores = []
    for mode in ('plain', 'shuffled' if shuffled else 'matched'):
        s = torch.load(root / (mode + '.pt'), weights_only=True, map_location='cpu')
        assert s['request'] == data['binding'] and s['model'] == meta['model']
        scores.append(s['scores'])
    plain, conditional = scores
    labels = read_json(folder / 'outcomes.json')['rows']
    assert set(conditional) == {i for i, x in enumerate(labels) if x['wrong']}
    vanilla, n = data['routed']['vanilla']
    out = list(vanilla)
    spec = read_json(folder / (data['binding'] + '.json'))['payload']
    archive = folder / Path(spec['path']).name
    assert sha256(archive.read_bytes()).hexdigest() == spec['sha256']
    with np.load(archive) as z:
        role = json.loads(z['metadata_utf8'].tobytes())['alignment_roles'].index('student')
        units = np.split(z['unit_ranges'][:, role], z['unit_ranges_offsets'][1:-1])
        masks = np.split(z['unit_valid'].astype(bool), z['unit_valid_offsets'][1:-1])
        tokens = np.split(z['source_token_ids'], z['source_token_ids_offsets'][1:-1])
    assert len(tokens) == len(labels) == len(vanilla)
    for i, ref in conditional.items():
        assert sha256(tokens[i].tobytes()).hexdigest() == labels[i]['sha256']
        assert tokens[i].tolist() == data['rows'][i]['token_ids'] and labels[i]['eos']
        out[i] = add_lift(vanilla[i], plain[i], ref, units[i], masks[i], discount=discount)
    return out, n


def change_shares(external, same, control, masks):
    """Split squared changes to the sampled logit derivative, ahead of parameter backprop."""
    a, b, u = [np.asarray(v, dtype=np.float64) for v in (external, same, control)]
    if b.ndim != 1 or a.shape != b.shape or u.shape != b.shape or not np.isfinite([a, b, u]).all():
        raise ValueError('Expected paired finite derivative vectors')
    valid = masks['all']
    if any(m.dtype != bool or m.shape != a.shape for m in masks.values()):
        raise ValueError('Expected one boolean per action')
    if np.any(b[~valid]) or np.any(u[~valid]):
        raise ValueError('Changed an invalid position or a non-wrong response')
    out = {}
    for name, x in [('matched', b), ('shuffled', u), ('difference', b-u)]:
        mass = x ** 2
        total = float(mass.sum())
        out[name] = dict(total=total, by_region={
            key: float(mass[m & valid].sum() / total) if total else None for key, m in masks.items()})
        if name != 'difference':
            for label, m in [('opposing_vanilla', a*x < 0), ('flips_vanilla', a*(a+x) < 0)]:
                out[name]['by_region'][label] = float(mass[m].sum()/total) if total else None
    return out


def regions(key, lengths, external, same, control):
    """Use whole matched UTF-8 units, including all actions in multi-token units."""
    root = FIRST[key]
    labels = read_json(root / 'outcomes.json')['rows']
    refs = {r['q'] for r in labels if r['correct']}
    archive, = root.glob('*.npz')
    with np.load(archive) as z:
        assert json.loads(z['metadata_utf8'].tobytes())['alignment_roles'] == ['student', 'teacher']
        parts = {k: np.split(z[k], z[k+'_offsets'][1:-1]) for k in (
            'unit_bytes', 'unit_ranges', 'response_utf8', 'student_to_unit', 'alignment_mask', 'unit_valid')}
    chunks, examples = [], []
    for i, (r, n) in enumerate(zip(labels, lengths, strict=True)):
        ids = parts['student_to_unit'][i]
        active = parts['alignment_mask'][i].astype(bool) & r['wrong']
        assert len(ids) == n
        u = ids[active]
        assert (u >= 0).all() and parts['unit_valid'][i][u].all()
        source = r['q'] in refs
        opening = np.arange(n) < 16
        numeric, multi = np.zeros(n, bool), np.zeros(n, bool)
        if len(u):
            spans = parts['unit_ranges'][i][u]
            multi[active] = ((spans[:, :, 1] - spans[:, :, 0]) != 1).any(1)
            raw = parts['response_utf8'][i]
            digits = np.r_[0, np.cumsum((raw >= 48) & (raw <= 57))]
            lo, hi = parts['unit_bytes'][i][u].T
            assert (lo >= 0).all() and (hi >= lo).all() and (hi <= len(raw)).all()
            numeric[active] = digits[hi] != digits[lo]
        chunks.append(dict(all=active, student=active & source, teacher=active & (not source),
                           first16=opening, multi=multi, numeric=numeric))
    masks = {k: np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    signals = [v.numpy() for v in (external, same, control)]
    out = change_shares(*signals, masks)
    out['counts'] = {k: int((a & masks['all']).sum()) for k, a in masks.items()}
    offsets = np.r_[0, np.cumsum(lengths)]
    delta = signals[1] - signals[2]
    for pos in np.argsort(-np.abs(delta))[:12]:
        if not delta[pos]:
            break
        i = int(np.searchsorted(offsets, pos, side='right') - 1)
        t = int(pos - offsets[i])
        idx = parts['student_to_unit'][i][t]
        lo, hi = parts['unit_bytes'][i][idx]
        raw = parts['response_utf8'][i].tobytes()
        a, b, u = [float(v[pos]) for v in signals]
        examples.append(dict(row=i, index=t, source='S+' if labels[i]['q'] in refs else 'T+',
                             text=raw[lo:hi].decode(errors='replace'), before=raw[max(0, lo-70):lo].decode(errors='replace'),
                             after=raw[hi:hi+60].decode(errors='replace'), vanilla=a, matched=a+b, shuffled=a+u))
    out['largest_absolute_differences'] = examples
    return out


def audit(key, *, discount=False):
    root = BASE / key
    packet = torch.load(root / 'inputs.pt', map_location='cpu', weights_only=True)
    scores = torch.load(root / 'plain.pt', map_location='cpu', weights_only=True)
    assert scores['request'] == packet['binding']
    routed = packet['routed']
    vanilla, n = routed['vanilla']
    external, count = routed['external']
    scale = min(1., count / 40000)
    p = torch.cat([scores['scores'][i] for i in range(len(vanilla))]).double().exp()
    a = torch.cat(vanilla)
    v = a.double() * (1-p)
    report = dict(binding=packet['binding'], denominator=n)
    changes = []
    method = 'reference_discount' if discount else 'reference_lift'
    for rule, source in [(method, 'reverse'), (method + '_null', 'placebo')]:
        weights, denom = lift(packet, shuffled=source == 'placebo', discount=discount)
        assert denom == n and routed[source][1] == count
        # Cross-check against the archived a-b branch, which uses a different denominator.
        b = (torch.cat(external) - torch.cat(routed[source][0])) / scale
        if discount:
            from v7 import solution_advantage

            expected = solution_advantage(a, b, 'solution_discount')
        else:
            expected = a + b
        actual = torch.cat(weights)
        torch.testing.assert_close(actual, expected, rtol=0, atol=4e-6)
        if discount:
            assert (actual <= a).all() and not (actual*a < 0).any()
            assert (actual >= 2*a.clamp_max(0)).all()
        change = (actual.double() - a.double()) * (1-p)
        changes.append(change)
        report[rule] = dict(max_error=float((actual-expected).abs().max()), modified=int((actual!=a).sum()),
                            flips=int((actual*a < 0).sum()),
                            increased_penalty=int(((actual < a) & (a < 0)).sum()),
                            decreased_reward=int(((actual < a) & (a > 0)).sum()),
                            negative_mass_ratio=float((v+change).clamp_max(0).sum() / v.clamp_max(0).sum()),
                            relative_norm=float(change.norm()/v.norm()),
                            sampled_logit_cosine=float(v @ (v+change) / (v.norm() * (v+change).norm())))
    x, y = changes
    report['increment_cosine'] = float(x @ y / (x.norm()*y.norm()))
    report['regions'] = regions(key, [len(w) for w in vanilla], v, x, y)
    atomic_json(root / (method + '.json'), report)
    print(key, {k: v for k, v in report.items() if k != 'regions'})


def audit_forks():
    """Revisit historical Qwen forks only as a diagnostic, never as transfer scores."""
    from v76_report import D, compare, stats

    report = compare()
    names = ['external', 'reverse', 'reference_lift', 'reference_lift_null']
    keep = {k: v for k, v in report['contrasts'].items() if k.startswith('reference_lift_minus_')}
    for label, entry in keep.items():
        ref = label.split('_minus_')[1]
        for metric in ['C', 'D']:
            gap = np.array([r['reference_lift'][metric]-r[ref][metric] for r in report['details']])
            entry['raw'][metric+'_without_max'] = stats(np.delete(gap, np.argmax(gap)))
    atomic_json(D / 'reference_lift_forks.json', dict(
        arms={k: report['arms'][k] for k in names}, contrasts=keep))


if __name__ == '__main__':
    for key in LOW_KEYS.values():
        audit(key)
        audit(key, discount=True)
    audit_forks()
