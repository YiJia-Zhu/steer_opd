"""Replay the first update of the last eight Granite steps, on the historical checkpoints."""

from pathlib import Path
import json

import numpy as np
import torch
import torch.distributed.tensor

from v76_transfer import archive, make_batch, replay, equivalence
from v76_sources import ROOT, activate_verl, gather, build_solution_inputs, load_solutions, solution_manifest
from v76_freeze import DEST
from v76_online import second_batch
from steer_opd.training.retention import validate_model_checkpoint
from steer_opd.training.dynamic_sv import build_repetitive_suffix_masks
from steer_opd.compass_alignment import ByteLevelCodec
from steer_opd.resumable_core import read_json, atomic_json, require_gpu, atomic_torch
from dapo_compare import paired


ARMS = ('vanilla', 'v76g')
BASE = DEST.parent / 'granite41_3b/steps24'
OUT = DEST / 'granite/late'


def outcomes():
    out = {}
    for start in (9, 17):
        panels = [second_batch(*(BASE / m / f'{i:02d}' for m in ARMS)) for i in range(start, start + 8)]
        d = np.array([v for x in panels for v in x['by_question'].values()]) / 4
        out[str(start)] = dict(
            **paired([d], np.random.default_rng(42)),
            var_pp2=float((100 * d).var(ddof=1) / len(d)),
            steps=panels,
        )
        for m in ARMS:
            rows = [
                r
                for i in range(start, start + 8)
                for r in read_json(BASE / m / f'{i:02d}/outcomes.json')['rows']
            ]
            counts = {}
            for group in ('correct', 'wrong', 'invalid'):
                sizes = [
                    r['length']
                    for r in rows
                    if (group == 'invalid' and not (r['wrong'] or r['correct'])) or r.get(group)
                ]
                counts[group] = dict(n=len(sizes), mean=float(np.mean(sizes)), median=float(np.median(sizes)))
            out[str(start)][m] = counts
        print(start, out[str(start)]['delta_pp'], out[str(start)]['ci95_pp'], flush=True)
    (run,) = ROOT.glob(
        'outputs/step_4_train/ablation/*/*/shared/formal_granite41_3b_dapo_tpass_v76g_step24_*'
    )
    stats = [json.loads(s) for s in (run / 'logs/training_events.jsonl').read_text().splitlines()]
    pre = [s for s in stats if s['event'] == 'solution_stats' and s['step'] >= 17]
    assert [s['step'] for s in pre] == list(range(17, 24))
    out['steps17_23'] = dict(
        n=896,
        before_resume=sum(s['pos_grpo_trajectories'] + s['pos_allright_skipped'] for s in pre),
        **{m: sum(r['correct'][i] for r in out['17']['steps'][:7]) for i, m in enumerate(ARMS)},
    )
    atomic_json(OUT / 'outcomes.json', out)


def inputs(name):
    path = BASE / name / '17'
    (manifest,) = path.glob('?' * 64 + '.json')
    binding = read_json(manifest)['plan_binding']
    runs = ROOT.glob('outputs/step_4_train/ablation/*/*/shared/formal_granite41_3b_*/metadata/plan.json')
    (plan,) = [p for p in map(read_json, runs) if p['binding'] == binding]
    rows = gather(path)
    for r, o in zip(rows, read_json(path / 'outcomes.json')['rows'], strict=True):
        assert r['student_sha256'] == o['sha256'] and o['q'] == r['question_id']
        r.update(sv_student_positive=o['correct'], sv_student_negative=o['wrong'])
    full, teacher = archive(path)
    if 'solution_cache' not in plan:
        plan['solution_cache'] = solution_manifest('data/opd/dapo_tpass_splits_manifest_v1.json')
    if plan.get('resume_source'):
        prior = read_json(Path(plan['resume_source']['source_plan']))
        assert (
            plan['resume_source']['step'] == 16 and prior['binding'] == plan['resume_source']['plan_binding']
        )
    else:
        prior = plan
    checkpoint = Path(prior['output']) / 'checkpoints/global_step_16'
    return plan, prior, checkpoint, rows, full, teacher


@torch.inference_mode()
def evaluate(name, model, tok):
    plan, prior, ck, rows, full, teacher = inputs(name)
    proof = validate_model_checkpoint(ck, prior)
    assert proof['step'] == 16
    target = OUT / f'{name}.pt'
    if target.exists():
        obj = torch.load(target, map_location='cpu', weights_only=True)
        assert obj['checkpoint'] == proof['binding'] and obj['request'] == plan['binding']
        return
    (file,) = (ck / 'actor').glob('model_world_size_1_rank_0.pt')
    state = torch.load(file, map_location='cpu', weights_only=True, mmap=True)
    weights = {k: (v.to_local() if hasattr(v, 'to_local') else v) for k, v in state.items()}
    assert torch.equal(weights['lm_head.weight'], weights['model.embed_tokens.weight'])
    model.load_state_dict(weights, strict=True)
    gold = {
        q['id']: str(q['answer']) for q in read_json(ROOT / plan['input_data_dir'] / 'questions_source.json')
    }
    cache = load_solutions(plan, gold)
    tasks, info = build_solution_inputs(rows, tok, gold, cache, 4, rule='solution_reverse')
    assert not info['skipped']

    def score(prompt, y):
        ids = torch.tensor([prompt + y], device='cuda')
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(prompt) - 1 : -1]
        v = [
            -torch.nn.functional.cross_entropy(
                (model.lm_head(z) / model.config.logits_scaling).float(), labels, reduction='none'
            )
            for z, labels in zip(h.split(512), ids[0, len(prompt) :].split(512), strict=True)
        ]
        return torch.cat(v).cpu()

    plain = [score(r['prompt_token_ids'], r['token_ids']) for r in rows]
    matched = {i: score(p, y) for i, p, y in tasks}
    print(name, 'plain', len(plain), 'matched', len(matched), info, flush=True)
    atomic_torch(
        target, dict(checkpoint=proof['binding'], request=plan['binding'], plain=plain, matched=matched)
    )


def measure(name, tok):
    plan, prior, ck, rows, full, teacher = inputs(name)
    obj = torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=True)
    assert obj['request'] == plan['binding']
    plain, matched = obj['plain'], obj['matched']
    mask, _ = build_repetitive_suffix_masks(
        make_batch(rows, plain).batch['response_mask'], rows, ByteLevelCodec(tok).eos
    )
    original = replay(rows, full, teacher, plain, matched, mask, skip=False)
    skip = replay(rows, full, teacher, plain, matched, mask, skip=True)
    checks = equivalence(original, skip)
    batch, stats, a, valid = original[:4]
    g = batch.batch['advantages']
    active = batch.batch['response_mask'].bool()
    lp = batch.batch['old_log_probs']
    groups = {}
    for k in ('positive', 'negative', 'invalid'):
        select = torch.tensor(
            [
                r.get('sv_student_' + k, not (r['sv_student_negative'] or r['sv_student_positive']))
                for r in rows
            ]
        )
        group = {}
        for method, w, m in [('vanilla', a, valid.bool()), ('reverse', g, active)]:
            ix = m & select[:, None]
            values = w[ix]
            group[method] = dict(
                tokens=int(ix.sum()),
                mean=float(values.mean()) if ix.any() else None,
                penalty=float(-values.clamp_max(0).sum()),
                reward=float(values.clamp_min(0).sum()),
                loss=float(-(values * lp[ix]).sum() / m.sum()),
            )
        if k == 'negative':
            ix = active & select[:, None]
            group.update(
                neg_to_pos=int(((a[ix] < 0) & (g[ix] > 0)).sum()),
                pos_to_neg=int(((a[ix] > 0) & (g[ix] < 0)).sum()),
            )
        groups[k] = group
    log = Path(plan['output']) / 'logs/training_events.jsonl'
    updates = [
        e
        for e in map(json.loads, log.read_text().splitlines())
        if e['event'] == 'optimizer_update_committed' and e['step'] == 17
    ]
    actual = updates[0]['metrics']['actor/pg_loss'][0]
    recovered = sum(x['reverse' if name == 'v76g' else 'vanilla']['loss'] for x in groups.values())
    print(name, actual, recovered, groups, flush=True)
    atomic_json(
        OUT / f'{name}.json',
        dict(actual_loss=actual, recovered_loss=recovered, checks=checks, stats=stats, groups=groups),
    )


if __name__ == '__main__':
    import sys

    outcomes()
    if '--outcomes-only' not in sys.argv:
        activate_verl()
        require_gpu()
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from actor_linear_backward import configure_actor_rope

        torch.cuda.set_per_process_memory_fraction(0.64)
        path = ROOT / 'assets/models/granite-4.1-3b'
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map='cuda:0',
            attn_implementation='flash_attention_2',
        ).eval()
        configure_actor_rope(model)
        for name in ARMS:
            evaluate(name, model, tok)
            measure(name, tok)
