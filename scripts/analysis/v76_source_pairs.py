"""Swap only the correct solution source on the historical arithmetic forks, without training."""

from hashlib import sha256
import os
import sys

import numpy as np
import torch

from v76_report import ROOT, D, SIDE, read, stats
from steer_opd.resumable_core import atomic_json, load_model, require_gpu
from steer_opd.training.verl_entry import activate_verl
from steer_opd.training.p0_protocol import graded_correct


def prepare():
    activate_verl()
    sys.path.insert(0, str(SIDE))
    import analysis as x

    raw = read(SIDE / 'fork_scores.json')
    teachers = read(x.OUT.parent / 'sphvmf_p1/refs.json')
    base = read(x.OUT.parent / 'sphvmf_centroids/base.json')
    labels = read(x.OUT.parent / 'sphvmf_centroids/base_labels.json')['labels']
    students = {}
    for r, lab in zip(base['rows'], labels, strict=True):
        if lab == 'right':
            assert r['finish'] == 'stop' and r['stop_reason'] != 'repetition_detected'
            students.setdefault(r['id'], []).append(r['text'])
    questions = read(x.DIAG)
    work = []
    for r, old in zip(x.fork_inputs(), raw, strict=True):
        q = r['id']
        assert all(r[k] == old[k] for k in ['source', 'id', 'index', 'candidates'])
        if r['source'] != 'S' or not teachers[q]['positive']:
            continue
        choices = {'first': students[q][0], 'teacher': teachers[q]['text']}
        if len(students[q]) > 1:
            choices['second'] = students[q][1]
        ps, meta = {}, {}
        for key, text in choices.items():
            assert graded_correct(text, str(questions[r['index']]['answer']))
            ps[key] = x.prompt(r['question'], text) + r['prefix']
            meta[key] = dict(
                ref_sha256=sha256(text.encode()).hexdigest(),
                n=len(x.tok.encode(text, add_special_tokens=False)),
            )
        assert ps['first'] == r['prompts']['same']
        work.append(dict(prompts=ps, meta=meta, old=old))
    assert len(work) == 20 and len({item['old']['id'] for item in work}) == 20
    return work


def delta(good, bad, original):
    ref = np.asarray([good, bad]) - original
    return dict(gap=float(ref[0] - ref[1]), correction=float(-ref[1]*(1+np.exp(original[0])-np.exp(original[1]))))


def compare(rows, name):
    kept = [r for r in rows if name in r['signals']]
    result = {'n': len(kept)}
    for metric in ('gap', 'correction'):
        left, right = [np.array([r['signals'][k][metric] for r in kept]) for k in ('first', name)]
        diff = right - left
        i = int(np.argmax(np.abs(diff)))
        result[metric] = dict(
            first=stats(left), alternate=stats(right), paired=stats(diff),
            max_abs_index=kept[i]['index'], without_largest=stats(np.delete(diff, i)),
            flips=int((left * right < 0).sum()),
        )
    return result


@torch.inference_mode()
def score(work):
    require_gpu()
    torch.cuda.set_per_process_memory_fraction(0.12)
    os.environ['STEER_OPD_HF_ATTENTION'] = 'flash_attention_2'
    model = load_model(ROOT / 'assets/models/Qwen3-4B')
    assert not model.training
    rows = []
    for item in work:
        prev = item['old']
        rec = dict(index=prev['index'], id=prev['id'], meta=item['meta'], scores={}, signals={})
        for key, p in item['prompts'].items():
            assert len(p) <= model.config.max_position_embeddings
            h = model.model(input_ids=torch.tensor([p], device='cuda'), use_cache=False).last_hidden_state[0, -1:]
            pair = model.lm_head(h).float().log_softmax(-1)[0, prev['candidates']].tolist()
            assert np.isfinite(pair).all()
            rec['scores'][key] = pair
            rec['signals'][key] = delta(*pair, np.asarray(prev['original']))
        rec['replay_mae'] = float(np.mean(abs(np.array(rec['scores']['first'])-prev['same'])))
        rows.append(rec)
    return dict(
        teacher=compare(rows, 'teacher'), second=compare(rows, 'second'),
        first_replay_mae=float(np.mean([r['replay_mae'] for r in rows])),
        peak_gib=torch.cuda.max_memory_allocated()/2**30, rows=rows,
    )


if __name__ == '__main__':
    work = prepare()
    print('eligible', len(work), 'multiple', sum('second' in item['prompts'] for item in work))
    for key in ('first', 'teacher', 'second'):
        print(key, 'tokens', sum(len(r['prompts'].get(key, [])) for r in work), flush=True)
    if '--score' in sys.argv:
        report = score(work)
        atomic_json(D / 'source_pairs/summary.json', report)
        print({k: v for k, v in report.items() if k != 'rows'})
