"""Compare frozen first batches on the same 32 questions, without model inference."""

from collections import Counter
from hashlib import sha256
import json

import numpy as np
import torch

from v76_paths import BASE, FIRST
from v7_pilot import advantages
from steer_opd.resumable_core import atomic_json, read_json

D = BASE.parent
QWEN = D / 'v7/corrected_vanilla_1'


def parameter_comparison(key, directory, binding):
    """Use the saved pre-clipping Gram matrix. Its basis differs across archives."""
    g = read_json(directory / 'gradients.json')
    assert g['binding'] == binding
    if key == 'qwen':
        order = ['positive', 'external', 'average', 'average_shuffled', 'vanilla']
        gram = np.array([[g['gram'][x][y] for y in order] for x in order])
        p, a, average, shuffled, v = np.eye(5)
        # The Qwen archive stores only wrong actions in a and (a+b)/2.
        w = 2 * (a - average)
        null = p + 2 * (a - shuffled)
    else:
        gram = np.array(g['gram'])
        arms = dict(zip(g['arms'], np.eye(len(gram)), strict=True))
        p, v, null = (arms[k] for k in ('positive', 'vanilla', 'placebo'))
        w = arms['reverse'] - p
        a = arms['external'] - p
    assert np.allclose(gram, gram.T)

    def norm(x):
        return float(np.sqrt(x @ gram @ x))

    def cos(x, y):
        return float((x @ gram @ y) / (norm(x) * norm(y)))

    route = p + a - v
    ref = w - a
    distance = norm(p + w - v) ** 2
    terms = dict(
        routing=norm(route) ** 2 / distance, reference=norm(ref) ** 2 / distance,
        interaction=float(2 * route @ gram @ ref) / distance,
    )
    assert np.isclose(sum(terms.values()), 1)
    return dict(
        positive=norm(p), wrong=norm(w), wrong_over_positive=norm(w) / norm(p),
        cosine_pos_wrong=cos(p, w), reverse=norm(p + w), vanilla=norm(v),
        cosine_reverse_vanilla=cos(p + w, v), cosine_reverse_null=cos(p + w, null),
        external_wrong=norm(a), minus_b=norm(w - a), reference_change=norm(p + w - null),
        cosine_external_reverse=cos(p + a, p + w), by_change=terms,
    )


def changes(vanilla, external, reverse, placebo, correct, wrong):
    """Decompose the squared distance between sampled log-probability derivatives."""
    assert not (correct & wrong).any()
    assert np.array_equal(reverse[~wrong], external[~wrong])
    assert np.array_equal(reverse[~wrong], placebo[~wrong])
    delta = reverse - vanilla
    route = external - vanilla
    ref = reverse - external
    total = float(delta @ delta)
    assert total > 0
    split = dict(correct=correct, wrong=wrong, invalid=~(correct | wrong))
    parts = {k: float(delta[m] @ delta[m]) / total for k, m in split.items()}
    terms = dict(
        routing=float(route @ route) / total,
        reference=float(ref @ ref) / total,
        interaction=float(2 * route @ ref) / total,
    )
    assert np.isclose(sum(parts.values()), 1) and np.isclose(sum(terms.values()), 1)
    return dict(
        by_branch=parts, by_change=terms,
        mismatch_over_total=float(np.linalg.norm(reverse - placebo) / np.sqrt(total)),
    )


def summarize(key, questions):
    is_qwen = key == 'qwen'
    directory = D / 'v76_checks/controls' if is_qwen else BASE / key
    panel = QWEN if is_qwen else FIRST[key]
    pack = torch.load(directory / 'inputs.pt', weights_only=True, map_location='cpu')
    if is_qwen:
        binding = D / 'v76_solution/binding.json'
        assert sha256(binding.read_bytes()).hexdigest() == pack['binding']
        assert read_json(binding)['training_batch'] == sha256(next(panel.glob('*.npz')).read_bytes()).hexdigest()
    else:
        assert read_json(directory / 'score_meta.json')['request'] == pack['binding']
        assert (panel / (pack['binding'] + '.json')).is_file()
    rows = read_json(panel / 'outcomes.json')['rows']
    assert Counter(r['q'] for r in rows) == questions
    sizes = np.array([r['length'] for r in rows])
    with np.load(next(panel.glob('*.npz'))) as data:
        assert np.array_equal(np.diff(data['source_token_ids_offsets']), sizes)
        assert np.array_equal(np.concatenate([r['token_ids'] for r in pack['rows']]), data['source_token_ids'])
    flags = [np.repeat([r[k] for r in rows], sizes) for k in ('correct', 'wrong')]
    coeff, denom = {}, {}
    for name in ('vanilla', 'external', 'reverse', 'placebo'):
        weights, n = advantages(pack, name)
        denom[name] = n
        coeff[name] = torch.cat(weights).double().numpy() / n
    assert denom['external'] == denom['reverse'] == denom['placebo']
    out = dict(
        binding=pack['binding'], denominator=denom,
        logprob=changes(**coeff, correct=flags[0], wrong=flags[1]),
    )
    if (directory / 'gradients.json').is_file():
        out['parameters'] = parameter_comparison(key, directory, pack['binding'])
    return out


if __name__ == '__main__':
    questions = Counter(x['q'] for x in read_json(QWEN / 'outcomes.json')['rows'])
    assert len(questions) == 32 and set(questions.values()) == {4}
    keys = ['qwen', *sorted(p.parent.name for p in BASE.glob('*/inputs.pt'))]
    result = {k: summarize(k, questions) for k in keys}
    print(json.dumps(result, indent=2))
    atomic_json(BASE / 'branch_comparison.json', result)
