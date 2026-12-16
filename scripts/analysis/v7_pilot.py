"""Replay one AdamW update and sample the held-out panel without any solution in the prompts."""

from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import torch

from steer_opd.resumable_core import atomic_json, read_json, require_gpu
from steer_opd.checkpoint_identity import checkpoint_content_id
from v7_gradient import backward


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def advantages(data, arm):
    if arm in ('restore', 'residual', 'residual_shuffled'):
        source = 'half_shuffled' if arm == 'residual_shuffled' else 'half'
        factor = 1 if arm == 'restore' else 2
        # The packet stores the teacher-only wrong branch separately. All
        # non-wrong positions retain vanilla signal, including its suffix mask.
        other = data['inputs']['vanilla']
        wrong = data['inputs']['external']
        weights = [v - a + factor * h for v, a, h in zip(other, wrong, data['inputs'][source], strict=True)]
        count = data['denominators']['vanilla']
    else:
        source = {
            'double': 'half',
            'double_shuffled': 'half_shuffled',
            'centered': 'external',
            'placebo': 'external',
            'reverse': 'external',
            'self_reverse': 'external',
            'self_control': 'external',
            'common': 'external',
            'discount': 'external',
            'discount_shuffled': 'external',
        }.get(arm, arm)
        weights = data['inputs'][source]
        if arm in ('discount', 'discount_shuffled'):
            means = data['inputs']['average' if arm == 'discount' else 'average_shuffled']
            weights = [
                a - torch.minimum(a.abs(), (a - 2 * m).clamp_min(0))
                for a, m in zip(weights, means, strict=True)
            ]
        if arm == 'centered':
            # 2 * (mean - null_mean) cancels both the external and shared baseline terms.
            weights = [
                a + 2 * (m - u)
                for a, m, u in zip(
                    weights, data['inputs']['average'], data['inputs']['average_shuffled'], strict=True
                )
            ]
        if arm in ('placebo', 'reverse'):
            means = data['inputs']['average_shuffled' if arm == 'placebo' else 'average']
            weights = [2 * (a - m) for a, m in zip(weights, means, strict=True)]
        if arm in ('self_reverse', 'self_control'):
            # Eliminate the external action score. Teacher reference fallback is unchanged.
            means = data['inputs']['average_shuffled' if arm == 'self_control' else 'average']
            weights = [a - 2 * m for a, m in zip(weights, means, strict=True)]
        if arm == 'common':
            weights = [
                a - torch.median(torch.stack([torch.zeros_like(a), 2 * m - a, 2 * u - a]), dim=0).values
                for a, m, u in zip(
                    weights, data['inputs']['average'], data['inputs']['average_shuffled'], strict=True
                )
            ]
        if arm in ('double', 'double_shuffled'):
            weights = [2 * v for v in weights]
        count = data['denominators'][source]
        if arm != 'vanilla':
            assert arm != 'positive' and count == data['denominators']['positive']
            positive = data['inputs']['positive']
            assert not any((v * p).any() for v, p in zip(weights, positive, strict=True))
            weights = [v + p for v, p in zip(weights, positive, strict=True)]
    assert all(
        len(w) == len(r['token_ids']) and torch.isfinite(w).all()
        for r, w in zip(data['rows'], weights, strict=True)
    )
    return weights, count


def update(student, path, packet, info, arm):
    from transformers import AutoModelForCausalLM

    assert sha(packet) == info['sha'] and checkpoint_content_id(student) == info['model']
    data = torch.load(packet, map_location='cpu', weights_only=True)
    weights, count = advantages(data, arm)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(float(os.getenv('V7_MEMORY_FRACTION', '.85')))
    model = AutoModelForCausalLM.from_pretrained(
        student,
        dtype=torch.float32,
        device_map='cuda:0',
        local_files_only=True,
        attn_implementation='flash_attention_2',
    )
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    backward(model, data['rows'], weights, count)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    print('gradient norm', arm, float(norm), 'denominator', count, flush=True)
    # At t=1 the bias-corrected moments are the gradient and its square.
    with torch.no_grad():
        for param in model.parameters():
            g = param.grad
            param.mul_(1 - 1e-5 * 0.01).addcdiv_(g, g.abs().add_(1e-8), value=-1e-5)
            param.grad = None
    model.gradient_checkpointing_disable()
    model.eval().bfloat16().save_pretrained(path)
    return dict(
        arm=arm,
        norm=float(norm),
        denominator=count,
        model=checkpoint_content_id(path),
        original=info['model'],
        sha=info['sha'],
        job=os.getenv('SLURM_JOB_ID', 'local'),
        gpu=torch.cuda.get_device_name(),
        lr=1e-5,
        binding=data['binding'],
    )


def sample(student, path, items, dest, arm):
    from steer_opd.training.verl_entry import activate_verl

    activate_verl()
    from steer_opd.generation_policy import student_sampling, REPETITION_DETECTION
    from steer_opd.training.p0_protocol import graded_correct
    from eval_quick_suite import generate

    info = read_json(items)
    meta = read_json(dest / 'updated.json')
    assert meta['arm'] == arm and meta['sha'] == info['sha'] and meta['original'] == info['model']
    plan = dict(student=str(path), seed=42)
    roll = dict(
        dtype='bfloat16',
        enforce_eager=True,
        max_model_len=17408,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        gpu_memory_utilization=float(os.getenv('V7_MEMORY_FRACTION', '.84')),
        engine_kwargs=dict(vllm=dict(logprobs_mode='raw_logprobs', max_logprobs=16)),
    )
    qs = info['qset']
    rows = [dict(question=q['question'], sample_id=q['id'] + '/' + str(i)) for q in qs for i in range(4)]
    seeds = [42, 43, 44, 45] * len(qs)
    sampling = dict(**student_sampling(), max_tokens=16384, repetition_penalty=1.0, ignore_eos=False)
    identity = dict(initial_model_content_id=meta['model'])
    packed = generate(rows, seeds, student, roll, sampling, plan, None, None, identity, 0)
    result = dict(
        update=meta,
        sampling=sampling,
        repetition=REPETITION_DETECTION,
        rollout=roll,
        items=sha(items),
        rows=[],
    )
    for j, (row, res) in enumerate(zip(rows, packed, strict=True)):
        assert res['question_id'] == row['sample_id']
        q = qs[j // 4]
        reason = 'repeat' if res['stop_reason'] == 'repetition_detected' else res['finish_reason']
        passed = reason == 'stop' and graded_correct(res['text'], str(q['answer']))
        result['rows'].append(
            dict(
                q=q['id'],
                seed=seeds[j],
                correct=passed,
                length=len(res['token_ids']),
                stop=reason,
                text=res['text'],
                gold=q['answer'],
            )
        )
    atomic_json(dest / 'results.json', result)
    print('score', arm, sum(x['correct'] for x in result['rows']), len(result['rows']), flush=True)


def main():
    panel = Path(os.environ['PILOT_PANEL']).resolve()
    student = Path(os.environ['PILOT_STUDENT']).resolve()
    packet = Path(os.environ['PILOT_INPUTS']).resolve()
    items = panel / 'items.json'
    if len(sys.argv) == 1:
        for arm in os.environ['PILOT_ARMS'].split(','):
            assert arm in (
                'vanilla',
                'external',
                'average',
                'half',
                'half_shuffled',
                'average_shuffled',
                'double',
                'double_shuffled',
                'centered',
                'placebo',
                'reverse',
                'self_reverse',
                'self_control',
                'common',
                'discount',
                'discount_shuffled',
                'restore',
                'residual',
                'residual_shuffled',
            )
            dest = panel / arm
            dest.mkdir(exist_ok=True)
            if (dest / 'results.json').exists():
                assert read_json(dest / 'results.json')['items'] == sha(items)
                continue
            with tempfile.TemporaryDirectory(prefix='pilot_', dir=panel) as folder:
                for phase in ('step', 'sample'):
                    subprocess.run([sys.executable, '-u', __file__, phase, arm, folder], check=True)
        return
    phase, arm, folder = sys.argv[1:]
    dest = panel / arm
    require_gpu()
    print(phase, arm, torch.cuda.get_device_name(), flush=True)
    if phase == 'step':
        meta = update(student, Path(folder), packet, read_json(items), arm)
        atomic_json(dest / 'updated.json', meta)
    elif phase == 'sample':
        sample(student, Path(folder), items, dest, arm)
    else:
        raise ValueError(phase)


if __name__ == '__main__':
    main()
