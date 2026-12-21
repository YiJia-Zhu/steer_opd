"""Extract all answer positions for motivation Fig. 3 in the unsteered L35 teacher.

Run this script in the EasySteer environment with src, runtime/training and
.runtime/easysteer-plugin on PYTHONPATH, via scripts/run_on_idle_gpus.py.
Then run scripts/plot_motivation_triangles.py on CPU to draw from the caches.
"""

from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/step_6_summary/motivation_fig3'
DATA = ROOT / 'outputs/step_6_summary/dapo_v1'
CLASSES = ('right', 'wrong', 'teacher')


def frame(means):
    """An orthonormal basis of the affine plane through the three unit prototypes."""
    p, n, t = torch.nn.functional.normalize(means.double(), dim=1)
    origin = (p + n) / 2
    y = torch.nn.functional.normalize(p - n, dim=0)
    v = t - origin
    x = torch.nn.functional.normalize(v - (v @ y) * y, dim=0)
    return origin, torch.stack((x, y), dim=1)


def project(h, basis):
    # Store the two dot products plus the original norm. No hidden-state sampling.
    return torch.cat((h @ basis.float(), h.norm(dim=1, keepdim=True)), dim=1).numpy()


def save(name, means, rows, errors):
    OUT.mkdir(exist_ok=True, parents=True)
    lengths = np.array([len(x) for _, _, x in rows])
    points = np.concatenate([x for _, _, x in rows])
    if not np.isfinite(points).all() or (points[:, 2] <= 0).any():
        raise ValueError('Invalid token vectors')
    np.savez_compressed(
        OUT / f'{name}.npz',
        means=means.numpy(),
        lengths=lengths,
        points=points,
        labels=[k for k, _, _ in rows],
        ids=[i for _, i, _ in rows],
        errors=errors,
    )
    print(name, len(rows), len(set(i for _, i, _ in rows)), len(points), max(errors), flush=True)


def qwen():
    from centroid_data import batches, records, DIAG
    from p1_teacher import collect
    from steer_opd.experiment_runtime import configure_seed
    from steer_opd.p0_reference import TOKENIZER, TEACHER, CONTEXT
    from steer_opd.p0_screen import load_codec
    from steer_opd.training.sleep_engine import create_sleep_engine
    from steer_opd.resumable_core import read_json

    configure_seed(42)
    questions = {r['id']: r['question'] for r in read_json(DIAG)[:128]}
    all_rows = {}
    for name in ('teacher', 'base', 'v24', 'sft'):
        d = DATA / ('sft_coldstart_triangle' if name == 'sft' else 'sphvmf_centroids')
        raw = torch.load(d / f'{name}_means.pt', map_location='cpu', weights_only=True)
        if name == 'sft':
            labels = read_json(d / 'sft_labels.json')['labels']
            responses = read_json(d / 'sft_samples.json')['rows']
            rows = [
                dict(r, label=label) for r, label in zip(responses, labels, strict=True) if label in CLASSES
            ]
            full = raw['means'][:, 1].float()
        else:
            rows, full = records(name), raw['full'].float()
        for r, idx, h, length in zip(rows, raw['index'], full, raw['lengths'], strict=True):
            if any(r[k] != idx[k] for k in ('id', 'label', 'seed')):
                raise ValueError('Trajectory mismatch')
            r.update(mean=h, length=length, groups=[])
        all_rows[name] = rows

    panels = {}
    for name in ('base', 'v24', 'sft'):
        rows = all_rows[name] + all_rows['teacher']
        ids = sorted(
            set.intersection(*({r['id'] for r in rows if r['label'] == label} for label in CLASSES))
        )
        # Use the original full-answer means, with equal question weight.
        by_question = defaultdict(list)
        for row in rows:
            by_question[row['id'], row['label']].append(row['mean'])
        means = torch.stack(
            [
                torch.stack([torch.stack(by_question[qid, label]).mean(0) for qid in ids]).mean(0)
                for label in CLASSES
            ]
        )
        panels[name] = (means, frame(means)[1], [], [])
        for r in rows:
            if r['id'] in ids:
                r['groups'].append(name)
        print(name, len(ids), flush=True)
    todo = [r for rows in all_rows.values() for r in rows if r['groups']]
    print('Replaying', len(todo), 'trajectories with', sum(r['length'] for r in todo), 'tokens', flush=True)
    codec = load_codec(TOKENIZER)
    engine = create_sleep_engine(
        ROOT / TEACHER,
        codec.support_size,
        max_model_len=CONTEXT,
        tensor_parallel_size=1,
        memory=0.88,
        enforce_eager=True,
        disable_autotune=True,
        startup_seconds=1800,
    )
    offset = 0
    for batch in batches(codec.tokenizer, questions, todo, CONTEXT):
        for h in collect(engine, batch):
            r = todo[offset]
            if len(h) != r['length']:
                raise ValueError('Answer tokenization changed')
            err = ((h.mean(0) - r['mean']).norm() / r['mean'].norm()).item()
            for name in r['groups']:
                _, basis, projected, errors = panels[name]
                projected.append((CLASSES.index(r['label']), r['id'], project(h, basis)))
                errors.append(err)
            offset += 1
        print(offset, '/', len(todo), flush=True)
    assert offset == len(todo)
    for name, (means, _, rows, errors) in panels.items():
        save(name, means, rows, errors)


if __name__ == '__main__':
    qwen()
