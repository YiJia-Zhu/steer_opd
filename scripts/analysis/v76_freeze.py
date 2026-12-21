"""Recompute frozen no-reference, matched and mismatched solution scores on the initial student."""

import argparse
from hashlib import sha256

import torch

from v76_sources import ROOT, activate_verl, build_solution_inputs, load_solutions, gather
from steer_opd.resumable_core import read_json, require_gpu, atomic_torch, atomic_json
from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.math_data import prompt_ids

from v76_paths import BASE as DEST, FIRST, TAGS, student


def source(key):
    from v7 import solution_manifest

    path = FIRST[key]
    (manifest,) = path.glob('?' * 64 + '.json')
    binding = read_json(manifest)['plan_binding']
    if (path / 'plan.json').exists():
        plan = read_json(path / 'plan.json')
    else:
        plans = ROOT.glob(f'outputs/step_4_train/ablation/*/*/shared/formal_{TAGS[key]}_*/metadata/plan.json')
        (plan,) = [x for x in map(read_json, plans) if x['binding'] == binding]
    assert plan['binding'] == binding and not plan.get('resume_source') and plan['student'] == student(key)
    if 'solution_cache' not in plan:
        plan['solution_cache'] = solution_manifest('data/opd/dapo_tpass_splits_manifest_v1.json')
    rows = gather(path)
    outcomes = read_json(path / 'outcomes.json')['rows']
    for r, o in zip(rows, outcomes, strict=True):
        assert r['student_sha256'] == o['sha256'] and r['question_id'] == o['q']
        if 'sv_student_positive' in r:
            assert (r['sv_student_positive'], r['sv_student_negative']) == (o['correct'], o['wrong'])
        r.update(sv_student_positive=o['correct'], sv_student_negative=o['wrong'])
    return plan, rows, manifest.stem


@torch.inference_mode()
def main(key):
    activate_verl()
    require_gpu()
    torch.cuda.set_per_process_memory_fraction(0.65)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from actor_linear_backward import configure_actor_rope

    plan, rows, request = source(key)
    dest = DEST / key
    dest.mkdir(parents=True, exist_ok=True)
    model_path = ROOT / plan['student']
    identity = checkpoint_content_id(model_path)
    assert identity == plan['assets']['model_content_ids']['student']
    gold = {
        q['id']: str(q['answer']) for q in read_json(ROOT / plan['input_data_dir'] / 'questions_source.json')
    }
    assert set(list(gold)[:32]) == {r['question_id'] for r in rows}
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    cache = load_solutions(plan, gold)
    prompts = {'plain': {i: r['prompt_token_ids'] for i, r in enumerate(rows)}}
    for r in rows:
        assert r['prompt_token_ids'] == prompt_ids(tok, r['question'], False)
    details = {}
    for mode, rule in [('matched', 'solution_reverse'), ('shuffled', 'solution_control')]:
        tasks, info = build_solution_inputs(rows, tok, gold, cache, 4, rule=rule)
        prompts[mode] = {i: p for i, p, _ in tasks}
        details[mode] = info
        print(mode, info, flush=True)
    assert not details['matched']['skipped']
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        device_map='cuda:0',
        dtype=torch.bfloat16,
        attn_implementation='flash_attention_2',
    ).eval()
    configure_actor_rope(model)

    def score(p, y):
        x = torch.tensor([p + y], device='cuda')
        assert x.shape[1] <= model.config.max_position_embeddings
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, len(p) - 1 : -1]
        scaling = getattr(model.config, 'logits_scaling', 1.0)
        logits = [
            -torch.nn.functional.cross_entropy((model.lm_head(v) / scaling).float(), t, reduction='none')
            for v, t in zip(h.split(512), x[0, len(p) :].split(512), strict=True)
        ]
        lp = torch.cat(logits).cpu()
        assert lp.shape == (len(y),) and torch.isfinite(lp).all()
        return lp

    for mode, group in prompts.items():
        target = dest / f'{mode}.pt'
        signature = sha256(str(group).encode()).hexdigest()
        if target.exists():
            check = torch.load(target, map_location='cpu', weights_only=True)
            assert (check['request'], check['model'], check['prompts']) == (request, identity, signature)
            continue
        logps = {}
        for i, p in group.items():
            logps[i] = score(p, rows[i]['token_ids'])
            if len(logps) % 32 == 0:
                print(mode, len(logps), flush=True)
        atomic_torch(target, dict(request=request, model=identity, prompts=signature, scores=logps))
        print('completed', mode, len(logps), flush=True)
    atomic_json(dest / 'score_meta.json', dict(request=request, model=identity, details=details))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('key', choices=TAGS)
    main(p.parse_args().key)
