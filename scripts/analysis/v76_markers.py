"""Matched effects of reference content on the original wrong actions. Markers are lexical proxies only."""

import json

import numpy as np
import torch
from transformers import AutoTokenizer

from v76_report import D, ROOT, read, stats


def analyze():
    cache = torch.load(D / 'controls/inputs.pt', map_location='cpu', weights_only=True)
    meta = read(D / 'source_audit.json')['corrected_vanilla_1']['by_question']
    sources = {i: x['src'] for x in meta.values() for i in x['wrong']}
    positions = [i for i in range(len(cache['rows'])) if i in sources]
    assert len(positions) == 51

    def flatten(key):
        return torch.cat([cache['inputs'][key][i] for i in positions]).double().numpy()

    a = flatten('external')
    b = 2 * flatten('average') - a
    u = 2 * flatten('average_shuffled') - a
    seq = [cache['rows'][i]['token_ids'] for i in positions]
    loc = np.concatenate([np.arange(len(ids)) for ids in seq])
    # Apply the same row order as the score vectors.
    by_id = {i: k for k, v in enumerate(meta.values()) for i in v['wrong']}
    question = np.repeat([by_id[i] for i in positions], [len(x) for x in seq])
    src = np.repeat([sources[i] for i in positions], [len(x) for x in seq])
    tok = AutoTokenizer.from_pretrained(ROOT / 'assets/models/Qwen3-4B', local_files_only=True)
    ids = np.concatenate(seq)
    vocab = {int(i): tok.decode([int(i)]).strip().casefold() for i in np.unique(ids)}
    terms = ('maybe', 'however', 'therefore', 'consider', 'wait', 'check')
    lexical = np.array([vocab[i] in terms for i in ids])
    digits = set('0123456789')
    masks = dict(
        all=np.ones_like(ids, dtype=bool),
        first128=loc < 128,
        after128=loc >= 128,
        markers=lexical,
        single_digit=np.array([vocab[i] in digits for i in ids]),
        format3=np.isin(ids, [1654, 3070, 1447]),
        eos=ids == seq[0][-1],
        student=src == 'student',
        teacher=src == 'teacher',
    )
    for word in terms:
        masks[word] = np.array([vocab[i] == word for i in ids])
    out = {}
    for k, m in masks.items():
        if m.sum() == 0:
            continue
        qids = np.unique(question[m])
        aligned = m & (abs(b) > 0.05) & (abs(u) > 0.05)

        def by_q(z):
            z = np.asarray(z, dtype=float)
            values = [float(z[m & (question == q)].mean()) for q in qids]
            return stats(values) if len(values) > 1 else dict(mean=values[0], n=1)

        out[k] = dict(
            n=int(m.sum()),
            questions=len(qids),
            b=float(b[m].mean()),
            u=float(u[m].mean()),
            gap=by_q(b - u),
            b_high=float((abs(b[m]) > 0.05).mean()),
            u_high=float((abs(u[m]) > 0.05).mean()),
            overlap=int(aligned.sum()),
            same_sign=float((b[aligned] * u[aligned] > 0).mean()) if aligned.any() else None,
            gap_high=by_q((abs(b) > 0.05).astype(float) - (abs(u) > 0.05).astype(float)),
        )
    return out


if __name__ == '__main__':
    report = analyze()
    (D / 'markers.json').write_text(json.dumps(report, indent=1, allow_nan=False) + '\n')
    for k, v in report.items():
        print(
            k,
            v['n'],
            v['questions'],
            *(
                None if v[x] is None else round(v[x], 4)
                for x in ['b', 'u', 'b_high', 'u_high', 'overlap', 'same_sign']
            ),
            round(v['gap']['mean'], 3),
        )
