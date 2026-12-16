"""Frozen comparison changing only adjacent repetitions of the same final answer box."""

from hashlib import sha256
import os
import re
import sys

import numpy as np
import torch

from v76_report import D, SIDE, ROOT, read, rules
from v7_consensus import reference_scores
from steer_opd.resumable_core import load_model, require_gpu, atomic_json


def collapse(text, answer):
    box = '\\boxed{' + str(answer) + '}'
    term = re.escape(box)
    return re.sub(term + r'(?:\s*' + term + ')+', lambda match: box, text)


@torch.inference_mode()
def main():
    require_gpu()
    sys.path.insert(0, str(SIDE))
    import analysis as x

    target = D / 'repeat_check'
    target.mkdir(exist_ok=True)
    pinned = read(SIDE / 'binding.json')
    rows = []
    before = []
    after = []
    mapping = {}
    positions = []
    for i, prompt in zip(x.ids, x.prompts['same'], strict=True):
        q = x.rows[i]['question_id']
        role, t = x.refs[q]
        assert sha256(t.encode()).hexdigest() == pinned['references'][q]['sha256']
        clean = collapse(t, x.data[i]['gold'])
        if clean == t:
            continue
        p = x.prompt(x.rows[i]['question'], clean)
        mapping[q] = dict(
            source=role, removed_tokens=len(prompt) - len(p), clean_sha=sha256(clean.encode()).hexdigest()
        )
        before.append(prompt)
        after.append(p)
        rows.append(x.rows[i])
        positions.append(i)
    assert len(mapping) > 0
    active = np.isin(x.idx, positions)
    result = dict(references=mapping, rows=positions, tokens=int(active.sum()))
    os.environ['STEER_OPD_HF_ATTENTION'] = 'flash_attention_2'
    torch.cuda.set_per_process_memory_fraction(0.12)
    model = load_model(ROOT / 'assets/models/Qwen3-4B')
    old = x.lp.copy()
    old[x.w] = np.load(SIDE / 'same.npy')
    a = x.a[active]
    b = (x.aligned(old) - x.s)[active]

    def diff(z, ref):
        d = z - ref
        return dict(
            mae=float(abs(d).mean()),
            p99=float(np.quantile(abs(d), 0.99)),
            max=float(abs(d).max()),
            rms=float(np.sqrt(np.mean(d**2))),
            relative=float(np.linalg.norm(d) / np.linalg.norm(ref)),
            flips=int((z * ref < 0).sum()),
        )

    def effects(y):
        return dict(shift=y, d=(a + y) * (a * (a + y) > 0), f=rules(a, y, y)['discount'])

    baseline = effects(b)
    for key, prompts in [('repeated', before), ('collapsed', after)]:
        v = torch.cat(reference_scores(model, rows, prompts)).numpy()
        assert np.isfinite(v).all() and len(v) == active.sum()
        np.save(target / (key + '.npy'), v)
        raw = old.copy()
        raw[active] = v
        current = effects((x.aligned(raw) - x.s)[active])
        result[key] = {k: diff(y, baseline[k]) for k, y in current.items()}
        result[key]['peak_gib'] = torch.cuda.max_memory_allocated() / 2**30
        print(key, result[key], flush=True)
    atomic_json(target / 'summary.json', result)


if __name__ == '__main__':
    main()
