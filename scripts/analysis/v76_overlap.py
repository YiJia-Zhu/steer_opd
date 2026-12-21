"""Measure the overlap of negative action updates with correct on-policy text."""

import argparse
from collections import defaultdict
from itertools import takewhile
import re

import numpy as np
import torch

from v76_paths import BASE, FIRST, LOW_KEYS


def triples(seq):
    return zip([-1, -1] + seq[:-2], [-1] + seq[:-1], seq)


def overlaps(rows):
    """Separate identical histories, same-question trigrams, and cross-question trigrams."""
    refs = defaultdict(list)
    seen = defaultdict(set)
    for r in rows:
        if r['sv_student_positive']:
            q, y = r['question_id'], r['token_ids']
            refs[q].append(y)
            for tri in set(triples(y)):
                seen[tri].add(q)
    for i, r in enumerate(rows):
        if not r['sv_student_negative']:
            continue
        q, y = r['question_id'], r['token_ids']
        length = max((sum(1 for _ in takewhile(lambda t: t[0] == t[1], zip(seq, y)))
                      for seq in refs[q]), default=0)
        hits = [seen.get(t, ()) for t in triples(y)]
        same = np.array([q in qs for qs in hits])
        others = np.array([len(qs) for qs in hits]) - same
        prefix = np.arange(len(y)) < length
        assert same[prefix].all()
        yield i, dict(prefix=prefix, same=same, other=others > 0, frequent=others >= 3)


def summarize(vectors, masks, p):
    """For the sampled logit, the derivative of -A log p is -A(1-p) before reduction."""
    out = {}
    for name, weights in vectors.items():
        force = weights * (1 - p)
        neg = np.maximum(-force, 0)
        pos = np.maximum(force, 0)
        assert np.isfinite(force).all()
        report = {}
        for label, subset in masks.items():
            report[label] = dict(
                n=int(subset.sum()), negative=float(neg[subset].sum()), positive=float(pos[subset].sum()),
                negative_squared=float(neg[subset] @ neg[subset]),
                share_negative=float(neg[subset].sum() / neg.sum()) if neg.sum() else None,
                share_negative_squared=float(neg[subset] @ neg[subset] / (neg @ neg)) if neg.any() else None,
            )
        out[name] = report
    return out


def audit(key):
    from v76_signal import packet

    plan, rows, data = packet(key)
    from transformers import AutoTokenizer
    from steer_opd.compass_alignment import ByteLevelCodec
    from steer_opd.resumable_core import atomic_json, read_json
    from v7_pilot import advantages

    dest = BASE / key
    replay = read_json(dest / 'replay.json')
    scores = torch.load(dest / 'plain.pt', map_location='cpu', weights_only=True)
    assert scores['request'] == data['binding']
    codec = ByteLevelCodec(AutoTokenizer.from_pretrained(plan['student'], local_files_only=True))
    numeric = np.zeros(codec.support_size, dtype=bool)
    for token, value in codec.raw.items():
        numeric[token] = bool(re.search(rb'[0-9]', value))
    (path,) = FIRST[key].glob('*.npz')
    with np.load(path) as z:
        aligned = np.split(z['alignment_mask'].astype(bool), z['alignment_mask_offsets'][1:-1])
    variants = ['vanilla', 'reverse', 'projected', 'placebo', 'soft_vote', 'soft_vote_null', 'soft_vote_external']
    weights = {name: advantages(data, name + '_lr1e6')[0] for name in variants}
    parts, vectors, prob = [], defaultdict(list), []
    by_id = defaultdict(float)
    for i, selection in overlaps(rows):
        ids = np.array(rows[i]['token_ids'])
        m = aligned[i]
        p = scores['scores'][i].double().exp().numpy()[m]
        assert ((p >= 0) & (p <= 1)).all()
        prob.append(p)
        selection.update(all=m, opening=np.arange(len(ids)) < 16, number=numeric[ids],
                         shared_nondigit=selection['frequent'] & ~numeric[ids],
                         novel_number=~selection['other'] & numeric[ids],
                         eos=np.isin(ids, list(codec.eos)))
        parts.append({k: v[m] for k, v in selection.items()})
        for name in variants:
            w = weights[name][i].double().numpy()
            assert not w[~m].any()
            vectors[name].append(w[m])
        force = np.maximum(-vectors['reverse'][-1], 0) * (1 - p)
        for token, value in zip(ids[m], force, strict=True):
            by_id[int(token)] += float(value)
    masks = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    assert masks['all'].sum() == replay['stats']['neg_opd_tokens']
    scores_by_group = summarize({k: np.concatenate(v) for k, v in vectors.items()}, masks, np.concatenate(prob))
    top = sorted(by_id, key=by_id.get, reverse=True)[:20]
    report = dict(binding=data['binding'], regions=scores_by_group, top=[
        dict(id=t, text=codec.raw[t].decode(errors='backslashreplace'), negative=by_id[t]) for t in top
    ])
    atomic_json(dest / 'overlap.json', report)
    print(key, [(x['text'], round(x['negative'], 1)) for x in report['top'][:8]], flush=True)
    for group in masks:
        print(group, int(masks[group].sum()), *(f"{name} {scores_by_group[name][group]['share_negative']:.3%}"
                                               for name in variants), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys', nargs='+', choices=list(LOW_KEYS.values()))
    for key in p.parse_args().keys:
        audit(key)
