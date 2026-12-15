"""Question-held-out tests of L35 outcome and length directions on the original DAPO panel."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import os
import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'outputs/step_6_summary/dapo_v1/sphvmf_centroids'
OUT = ROOT / 'outputs/step_6_summary/v7'


def read_rows(model):
    from steer_opd.resumable_core import digest
    data = json.loads((DATA / f'{model}.json').read_text())
    labels = json.loads((DATA / f'{model}_labels.json').read_text())
    assert labels['binding'] == digest(data)
    assert data['max_tokens'] == 8192
    rows = []
    for row, label in zip(data['rows'], labels['labels'], strict=True):
        if label == 'unfinished':
            label = 'loop' if row['finish'] == 'repetition' or row.get('stop_reason') == 'repetition_detected' else 'length'
        rows.append(dict(row, label=label))
    return rows


def capture_missing(models):
    from centroid_data import batches
    from p1_student import DIAG
    from p1_teacher import collect
    from steer_opd.experiment_runtime import configure_seed
    from steer_opd.p0_reference import TOKENIZER, TEACHER, CONTEXT
    from steer_opd.p0_screen import load_codec
    from steer_opd.resumable_core import atomic_torch, digest
    from steer_opd.training.sleep_engine import create_sleep_engine

    configure_seed(42)
    questions = {q['id']: q['question'] for q in json.loads(DIAG.read_text())[:128]}
    codec = load_codec(TOKENIZER)
    engine = create_sleep_engine(
        ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT, tensor_parallel_size=1,
        memory=float(os.environ.get("V7_MEMORY_FRACTION", "0.60")), enforce_eager=True, disable_autotune=True, startup_seconds=1800,
    )
    for model in models:
        path = OUT / f'{model}_unfinished.pt'
        rows = [r for r in read_rows(model) if r['label'] not in ('right', 'wrong')]
        # The original collector called every unfinished row without stop_reason a length stop.
        # Its hidden states depend on text and prompt only. Preserve this cache identity.
        source = [dict(r, label='length') if r['label'] == 'loop' and not r.get('stop_reason') else r for r in rows]
        binding = digest([source, questions, TEACHER, 35])
        if path.exists():
            assert torch.load(path, weights_only=True)['binding'] == binding
            continue
        means = []
        for b in batches(codec.tokenizer, questions, rows, CONTEXT):
            for h in collect(engine, b):
                means.append(torch.stack([h[:512].mean(0), h.mean(0)]))
            print(model, len(means), '/', len(rows), flush=True)
        assert len(means) == len(rows)
        atomic_torch(path, dict(binding=binding, prefix=torch.stack(means)[:, 0].contiguous(),
                                full=torch.stack(means)[:, 1].contiguous(),
                                index=[{k: r[k] for k in ('id', 'seed', 'label')} for r in rows]))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def contrast(rows, positive, negative, *, match=False):
    grouped = defaultdict(lambda: [[], []])
    for r in rows:
        if positive(r):
            grouped[r['id']][0].append(r)
        elif negative(r):
            grouped[r['id']][1].append(r)
    diffs = {}
    for q, (pos, neg) in sorted(grouped.items()):
        if pos and neg:
            if match:
                gap, i, j = min((abs(np.log(p['length']/n['length'])), i, j)
                                for i, p in enumerate(pos) for j, n in enumerate(neg))
                if gap > np.log(1.25):
                    continue
                pos, neg = [pos[i]], [neg[j]]
            a, b = [unit(np.mean([r['h'] for r in group], axis=0)) for group in [pos, neg]]
            diffs[q] = a - b
    return diffs


def test_axis(fit, target):
    # Each held-out question contributes one pair, irrespective of rollout counts.
    total = sum(fit.values())
    scores = [np.dot(unit(total - fit.get(q, 0.)), v) for q, v in target.items() if len(fit) > (q in fit)]
    if not scores:
        return None
    return dict(n=len(scores), wins=int((np.array(scores) > 0).sum()), mean=float(np.mean(scores)))


def audit(model, pool):
    rows = read_rows(model)
    paths = [DATA / f'{model}_means.pt']
    extra = OUT / f'{model}_unfinished.pt'
    if extra.is_file():
        paths.append(extra)
    by_key = {(r['id'], r['seed']): r for r in rows}
    for path in paths:
        x = torch.load(path, weights_only=True, map_location='cpu')
        for idx, h in zip(x['index'], x[pool].double().numpy(), strict=True):
            r = by_key[idx['id'], idx['seed']]
            assert idx['label'] == r['label'] or (r['label'] == 'loop' and idx['label'] == 'length'
                                                   and not r.get('stop_reason'))
            assert 'h' not in r
            r['h'] = h
    used = [r for r in rows if 'h' in r]
    assert len(used) == (512 if extra.is_file() else sum(r['label'] in ('right','wrong') for r in rows))
    def right(r):
        return r['label'] == 'right'
    def wrong(r):
        return r['label'] == 'wrong'
    def short(r):
        return right(r) and r['length'] <= 4096
    axes = {
        'outcome': contrast(used, right, wrong),
        'matched': contrast(used, right, wrong, match=True),
        'budget4k': contrast(used, short, lambda r: not short(r)),
        'long_correct': contrast(used, short, lambda r: right(r) and not short(r)),
        'within4k': contrast(used, short, lambda r: wrong(r) and r['length'] <= 4096),
    }
    if extra.exists():
        axes.update(
            budget8k=contrast(used, right, lambda r: not right(r)),
            unfinished=contrast(used, right, lambda r: r['label'] in ('length', 'loop')),
            truncation=contrast(used, right, lambda r: r['label'] == 'length'),
            repetition=contrast(used, right, lambda r: r['label'] == 'loop'),
            wrong_vs_unfinished=contrast(used, wrong, lambda r: r['label'] in ('length', 'loop')),
        )
    return dict(used=Counter(r['label'] for r in used), missing=len(rows)-len(used),
                axes={k: {t: test_axis(fit, target) for t, target in axes.items()} for k, fit in axes.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true')
    parser.add_argument('--models', nargs='+', default=['base', 'v24'])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.capture:
        capture_missing(args.models)
    for name in args.models:
        results = {pool: audit(name, pool) for pool in ('prefix', 'full')}
        (OUT / f'{name}_geometry.json').write_text(json.dumps(results, indent=2) + '\n')
        for pool, panel in results.items():
            print(name, pool, panel['used'], 'missing', panel['missing'])
            print('fit → test', list(panel['axes']))
            for tag, row in panel['axes'].items():
                print(tag, [f"{s['wins']}/{s['n']}" if s else '-' for s in row.values()])
