"""Collect a frozen initial 32x4 training batch for a student with no previous rollout."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_training_runtime import prepare

sys.path.insert(0, str(prepare(baseline=True, quick=True)))
from steer_opd.resumable_core import atomic_json, atomic_torch, digest, read_json, require_gpu
from steer_opd.training.scoring import codecs_for_plan, prepare_request, validate_assets
from steer_opd.training.scoring_request import write_request, read_native_request
from steer_opd.training.verl_entry import activate_verl
from steer_opd.generation_policy import student_sampling
from v76_stage import BASE, locations
from v76_paths import TAGS


def initial(key, folder):
    cfg, _, _ = locations(key, 'vanilla', 2)
    preview = json.loads(subprocess.check_output([sys.executable, 'scripts/run_opd.py', str(cfg), '--check']))
    plan = preview['plan']
    assert plan['settings']['score_max_model_len'] == 49152 and plan['settings']['gpu_pool'] == [0]
    plan['assets'] = validate_assets(plan)
    plan['binding'] = digest({k: v for k, v in plan.items() if k != 'binding'})
    if (folder / 'plan.json').is_file():
        if read_json(folder / 'plan.json') != plan:
            raise ValueError('Model, tokenizer, or protocol changed since collecting the frozen batch')
    else:
        atomic_json(folder / 'plan.json', plan)
    return plan


def rollout(plan, folder):
    from eval_quick_suite import generate

    if plan['settings']['rollout_memory'] > 0.52:
        raise ValueError('Frozen student rollout exceeds the single-card memory budget')
    questions = read_json(ROOT / plan['input_data_dir'] / 'questions_source.json')[:32]
    qset = [
        dict(question=q['question'], sample_id=q['id'] + '/' + str(i), question_id=q['id'])
        for q in questions
        for i in range(4)
    ]
    seeds = [42, 43, 44, 45] * 32
    roll = dict(
        dtype='bfloat16',
        enforce_eager=True,
        max_model_len=17408,
        max_num_seqs=128,
        max_num_batched_tokens=32768,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        gpu_memory_utilization=plan['settings']['rollout_memory'],
        engine_kwargs=dict(vllm=dict(logprobs_mode='raw_logprobs', max_logprobs=16)),
    )
    sampling = dict(**student_sampling(), max_tokens=16384, repetition_penalty=1.0, ignore_eos=False)
    identity = dict(initial_model_content_id=plan['assets']['model_content_ids']['student'])
    packed = generate(qset, seeds, ROOT / plan['student'], roll, sampling, plan, None, None, identity, 0)
    rows = []
    for q, res in zip(qset, packed, strict=True):
        assert q['sample_id'] == res['question_id']
        item = dict(
            id=q['sample_id'],
            question_id=q['question_id'],
            question=q['question'],
            prompt_token_ids=res['prompt_token_ids'],
            token_ids=res['token_ids'],
        )
        assert 0 < len(item['token_ids']) <= 16384
        if res['finish_reason'] == 'stop' and res['stop_reason'] != 'repetition_detected':
            item['sampled_stop_id'] = item['token_ids'][-1]
        rows.append(item)
    atomic_json(
        folder / 'rollout.json',
        dict(
            binding=plan['binding'],
            sampling=sampling,
            rollout=roll,
            seeds=seeds,
            rows=rows,
            stops=[[x['finish_reason'], x['stop_reason']] for x in packed],
        ),
    )


def score(plan, folder):
    import torch

    if plan['settings']['teacher_memory'] > 0.6:
        raise ValueError('Frozen teacher scoring exceeds the single-card memory budget')
    from steer_opd.easysteer_static import fixed_prefix_scores
    from steer_opd.training.sleep_engine import create_sleep_engine
    from steer_opd.training.scorer_service import scorer_startup_seconds

    record = read_json(folder / 'rollout.json')
    assert record['binding'] == plan['binding'] and record['seeds'] == [42, 43, 44, 45] * 32
    codecs = codecs_for_plan(plan)
    req = write_request(folder, prepare_request(plan, record['rows'], codecs))
    manifest, rows = read_native_request(folder, req['request_id'], plan['binding'], 'teacher')
    assert req == manifest
    payload = Path(req['payload']['path'])
    shutil.copyfile(folder / payload, folder / payload.name)
    limit = plan['settings']['score_max_model_len']
    required = [len(r['token_ids']) + len(r['prompt_token_ids']) + 1 for r in rows]
    print('Teacher contexts', max(required), sum(x > 24576 for x in required), flush=True)
    if max(required) > limit:
        raise ValueError('Teacher context overflow in the frozen batch')
    engine = create_sleep_engine(
        ROOT / plan['teacher'],
        codecs['teacher'].support_size,
        max_model_len=limit,
        tensor_parallel_size=1,
        memory=plan['settings']['teacher_memory'],
        enforce_eager=True,
        disable_autotune=True,
        startup_seconds=scorer_startup_seconds(plan, 'teacher'),
    )
    active = [i for i, r in enumerate(rows) if r['token_ids']]
    scored = fixed_prefix_scores(
        engine, [rows[i] for i in active], [False] * len(active), include_sampled=True
    )
    values = [torch.empty(0) for _ in rows]
    for idx, result in zip(active, scored, strict=True):
        x = result['sampled_logps'].float().cpu()
        assert torch.isfinite(x).all() and x.shape == (len(rows[idx]['token_ids']),)
        values[idx] = x
    atomic_torch(folder / 'observed_logps.pt', values)
    print('Frozen teacher scores', sum(x.numel() for x in values), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key', choices=[k for k in TAGS if k not in ('granite', 'olmo')])
    p.add_argument('--phase', choices=['rollout', 'score'])
    args = p.parse_args()
    folder = BASE / args.key / 'first'
    folder.mkdir(parents=True, exist_ok=True)
    if args.phase == 'rollout':
        activate_verl()
        require_gpu()
        plan = initial(args.key, folder)
        rollout(plan, folder)
    elif args.phase == 'score':
        require_gpu()
        plan = read_json(folder / 'plan.json')
        assert plan['binding'] == digest({k:v for k,v in plan.items() if k!='binding'})
        assert validate_assets(plan) == plan['assets']
        score(plan, folder)
    else:
        from steer_opd.experiment_runtime import child_environment
        for name, file in [('rollout', 'rollout.json'), ('score', 'observed_logps.pt')]:
            if not (folder / file).is_file():
                exe = sys.executable if name == 'rollout' else str(ROOT/'.venv-easysteer/bin/python')
                subprocess.run([exe, '-u', __file__, args.key, '--phase', name],
                               env=child_environment(exe), check=True)
        plan = read_json(folder / 'plan.json')
        subprocess.run(
            [sys.executable, 'scripts/analysis/v7_batch.py', str(folder), '1', '--student', plan['student']],
            check=True,
        )
