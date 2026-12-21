"""Separate action-level and parameter-level effects on the frozen training batch."""

import argparse
import json
from itertools import takewhile
from pathlib import Path

import numpy as np
import torch

from v76_paths import BASE as DEST, FIRST, TAGS

ARMS = ('vanilla', 'positive', 'external', 'reverse', 'projected', 'placebo')


def wrong_positions(wrong, aligned, eos, expected):
    """Partition exactly the normal wrong actions scored in the replay."""
    # Olmo and Qwen share some EOS strings. Only unmatched terminals are masked.
    scored = wrong & aligned
    assert int(scored.sum()) == expected
    return dict(all=scored, body=scored & ~eos, eos=scored & eos)


def packet(key):
    from v76_freeze import source

    plan, rows, request = source(key)
    dest = DEST / key
    data = torch.load(dest / 'inputs.pt', map_location='cpu', weights_only=True)
    assert data['binding'] == request
    assert all(
        r['token_ids'] == x['token_ids'] and r['prompt_token_ids'] == x['prompt_token_ids']
        for r, x in zip(rows, data['rows'], strict=True)
    )
    return plan, rows, data


def signal(key):
    from transformers import AutoTokenizer

    plan, rows, data = packet(key)
    from steer_opd.compass_alignment import ByteLevelCodec
    from steer_opd.resumable_core import read_json, atomic_json

    dest = DEST / key
    scale = read_json(dest / 'replay.json')['stats']['denom_scale']
    vocab = ByteLevelCodec(AutoTokenizer.from_pretrained(plan['student'], local_files_only=True))
    label = [r['sv_student_positive'] for r in rows]
    first = {}
    for r in rows:
        if r['sv_student_positive']:
            first.setdefault(r['question_id'], r['token_ids'])
    scores = torch.load(dest / 'plain.pt', map_location='cpu', weights_only=True)
    assert scores['request'] == data['binding']
    lp = torch.cat([scores['scores'][i] for i in range(len(rows))]).double().numpy()
    w = {k: torch.cat(v).double().numpy() for k, (v, n) in data['routed'].items()}
    parts = []
    with np.load(next(FIRST[key].glob('*.npz'))) as z:
        aligned = z['alignment_mask'].astype(bool)
        span = z['unit_ranges']
        offset = z['unit_ranges_offsets']
        indices = z['student_to_unit']
        order = json.loads(z['metadata_utf8'].tobytes())['alignment_roles']
    width = span[:, :, 1] - span[:, :, 0]
    simple = (width[:, order.index('student')] == 1) & (width[:, order.index('teacher')] == 1)
    start = 0
    for i, r in enumerate(rows):
        y = r['token_ids']
        n = len(y)
        ref = first.get(r['question_id'], [])
        overlap = len(list(takewhile(lambda pair: pair[0] == pair[1], zip(ref, y))))
        ix = np.arange(n)
        eos = np.array([t in vocab.eos for t in y])
        active = aligned[start : start + n]
        unit = indices[start : start + n][active] + offset[i]
        one = np.zeros(n, dtype=bool)
        one[active] = simple[unit]
        wrong = r['sv_student_negative']
        parts.append(
            dict(
                positive=np.full(n, label[i]),
                wrong=np.full(n, wrong),
                normal=(np.full(n, label[i] or wrong)),
                eos=eos,
                one=one,
                shared=ix < overlap,
                divergence=(ix == overlap) & bool(ref),
                first_quarter=ix < n / 4,
                last_quarter=ix >= 3 * n / 4,
                student_ref=np.full(n, bool(ref)),
                long=np.full(n, n >= 1024),
            )
        )
        start += n
    masks = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    assert start == len(lp) == len(aligned)
    slices = wrong_positions(
        masks['wrong'], aligned, masks['eos'], read_json(dest / 'replay.json')['stats']['neg_opd_tokens']
    )
    neg = slices['all']
    a = w['vanilla']
    g = w['reverse'] / scale
    b = a - g
    null = w['placebo'] / scale

    def metrics(m):
        if not m.any():
            return dict(tokens=0)
        return dict(
            tokens=int(m.sum()),
            a=float(a[m].mean()),
            b=float(b[m].mean()),
            reverse=float(g[m].mean()),
            projected=float(w['projected'][m].mean() / scale),
            null=float(null[m].mean()),
            b_positive=int((b[m] > 0).sum()),
            stronger_penalty=int(((a[m] < 0) & (b[m] > 0)).sum()),
            neg_to_pos=int(((a[m] < 0) & (g[m] > 0)).sum()),
            pos_to_neg=int(((a[m] > 0) & (g[m] < 0)).sum()),
        )

    slices.update(multi=neg & ~masks['one'], teacher=neg & ~masks['student_ref'])
    for k in ('one', 'first_quarter', 'last_quarter', 'shared', 'divergence', 'long', 'student_ref'):
        slices[k] = neg & masks[k]
    results = dict(wrong={k: metrics(m) for k, m in slices.items()}, branches={})
    branches = dict(
        positive=masks['positive'],
        wrong=masks['wrong'],
        invalid=~masks['normal'],
        positive_stop=masks['positive'] & masks['eos'],
        wrong_stop=masks['wrong'] & masks['eos'],
    )
    for k in ARMS:
        weight = w[k]
        n = data['routed'][k][1]

        def contribution(m):
            # A*(1-p_sampled)/N is the negative partial derivative w.r.t. the sampled logit.
            return dict(
                tokens=int(m.sum()),
                nonzero=int(np.count_nonzero(weight[m])),
                aligned=int(aligned[m].sum()),
                sum_advantage=float(weight[m].sum()),
                loss=float(-np.dot(weight[m], lp[m]) / n),
                sampled_logit_force=float(np.dot(weight[m], 1 - np.exp(lp[m])) / n),
            )

        results['branches'][k] = {name: contribution(m) for name, m in branches.items()}
    atomic_json(dest / 'signals.json', results)
    print(results['wrong'])
    for k, v in results['branches'].items():
        print(
            k,
            {b: round(x['loss'], 6) for b, x in v.items()},
            v['positive_stop']['nonzero'],
            v['wrong_stop']['nonzero'],
        )


def gradients(key):
    """Form the Gram matrix before clipping or Adam, retaining only scalar products."""
    plan, rows, data = packet(key)
    from v7_gradient import backward
    from steer_opd.resumable_core import atomic_json, require_gpu
    from transformers import AutoModelForCausalLM
    from actor_linear_backward import configure_actor_rope
    from steer_opd.checkpoint_identity import checkpoint_content_id

    require_gpu()
    assert checkpoint_content_id(Path(plan['student'])) == plan['assets']['model_content_ids']['student']
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.83)
    model = AutoModelForCausalLM.from_pretrained(
        plan['student'],
        local_files_only=True,
        device_map='cuda:0',
        dtype=torch.float32,
        attn_implementation='flash_attention_2',
    )
    configure_actor_rope(model)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    from v7_pilot import advantages

    arms = ARMS + ('reverse_one', 'vanilla_one')
    past = []
    gram = np.zeros((len(arms), len(arms)))
    for i, k in enumerate(arms):
        weights, n = advantages(data, k)
        backward(model, rows, weights, n)
        current = []
        for param in model.parameters():
            assert param.grad is not None and param.grad.dtype == torch.float32
            current.append(param.grad.detach().flatten().cpu())
            param.grad = None
        past.append(current)
        for j, other in enumerate(past):
            gram[i, j] = gram[j, i] = sum(
                torch.dot(a, b).double() for a, b in zip(current, other, strict=True)
            ).item()
        print(k, gram[i, : i + 1].tolist(), 'norm', np.sqrt(gram[i, i]), flush=True)
    assert np.isfinite(gram).all()
    vectors = dict(zip(arms, np.eye(len(arms)), strict=True))
    for k in ('external', 'reverse', 'projected', 'placebo'):
        vectors[k + '_wrong'] = vectors[k] - vectors['positive']
    vectors['reverse_one_wrong'] = vectors['reverse_one'] - vectors['positive']
    for arm in ('vanilla', 'reverse'):
        vectors[arm + '_multi'] = vectors[arm] - vectors[arm + '_one']
    vectors['minus_b'] = vectors['reverse'] - vectors['external']
    vectors['reference_change'] = vectors['reverse'] - vectors['placebo']
    norms = {k: float(np.sqrt(max(0, v @ gram @ v))) for k, v in vectors.items()}
    cosine = {
        k: {
            t: float(v @ gram @ u / (norms[k] * norms[t])) if norms[k] * norms[t] else None
            for t, u in vectors.items()
        }
        for k, v in vectors.items()
    }
    result = dict(binding=data['binding'], arms=list(arms), gram=gram.tolist(), norms=norms, cosine=cosine)
    atomic_json(DEST / key / 'gradients.json', result)
    print(norms)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key', choices=TAGS)
    p.add_argument('--gradients', action='store_true')
    args = p.parse_args()
    (gradients if args.gradients else signal)(args.key)
