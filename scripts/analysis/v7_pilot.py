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


def pilot_lr(arm):
    if arm == 'initial':
        return 0.0
    return 1e-6 if arm.endswith('_lr1e6') else 1e-5


def advantages(data, arm):
    if 'routed' in data:
        if arm in ('reference_lift_lr1e6', 'reference_lift_null_lr1e6',
                   'reference_discount_lr1e6', 'reference_discount_null_lr1e6'):
            from v76_lift import lift

            weights, count = lift(data, shuffled=arm.endswith('_null_lr1e6'),
                                  discount=arm.startswith('reference_discount'))
        elif arm in ('retained_lr1e6', 'bounded_lr1e6', 'bounded_null_lr1e6'):
            # Undo the precomputed SRPO normalization on the wrong branch only.
            # The positive rewards are identical in the two packets and cancel.
            vanilla, count = data['routed']['vanilla']
            external, n = data['routed']['external']
            projected, n_proj = data['routed']['projected_null' if 'null' in arm else 'projected']
            assert n == n_proj and n > 0
            scale = min(1., n / 40000)
            weights = []
            for a, e, m in zip(vanilla, external, projected, strict=True):
                target = torch.where(e == m, a, m / scale)
                weights.append(target if arm == 'retained_lr1e6' else (a + target) * 0.5)
        elif arm in ('opd_plus_lr1e6', 'opd_plus_null_lr1e6', 'opd_plus_positive_lr1e6',
                     'peer_bonus_lr1e6', 'scaled_bonus_lr1e6', 'question_bonus_lr1e6'):
            from v76_span_control import aligned_positions

            vanilla, count = data['routed']['vanilla']
            source = {'opd_plus_null_lr1e6': 'projected_null',
                      'opd_plus_positive_lr1e6': 'positive', 'peer_bonus_lr1e6': 'positive',
                      'scaled_bonus_lr1e6': 'positive', 'question_bonus_lr1e6': 'positive'}.get(arm, 'projected')
            increment, n = data['routed'][source]
            if arm in ('scaled_bonus_lr1e6', 'question_bonus_lr1e6'):
                from v76_bonus_audit import matched_scale

                factors = (matched_scale(data, per_question=True) if arm == 'question_bonus_lr1e6'
                           else [matched_scale(data)] * len(vanilla))
            # Remove the SRPO denominator floor. Both terms use vanilla's valid
            # positions and denominator. An empty SRPO branch adds nothing.
            scale = min(1., n / 40000) if n else 1.
            weights = []
            for i, (a, m, valid) in enumerate(zip(vanilla, increment, aligned_positions(data), strict=True)):
                bonus = m.masked_fill(~valid, 0) / scale
                if arm == 'peer_bonus_lr1e6':
                    # For a verified answer, p=2(1-k/4); k-1 of its three
                    # siblings are correct. The precomputed p is zero elsewhere.
                    bonus = bonus * ((3 - 2 * bonus).round() / 3)
                elif arm in ('scaled_bonus_lr1e6', 'question_bonus_lr1e6'):
                    bonus = (bonus.double() * factors[i]).to(bonus.dtype)
                weights.append(a + bonus)
        elif arm in ('soft_vote_lr1e6', 'soft_vote_null_lr1e6', 'soft_vote_external_lr1e6'):
            # External and reverse have identical positive rows. Subtraction
            # restores the wrong-action scores without touching the packet.
            positive, count = data['routed']['positive']
            external, n = data['routed']['external']
            source = {'soft_vote_null_lr1e6': 'placebo', 'soft_vote_external_lr1e6': 'external'}.get(arm, 'reverse')
            reverse, n_rev = data['routed'][source]
            assert n_rev == n == count > 0
            scale = min(1., count / 40000)
            weights = []
            for p, e, r in zip(positive, external, reverse, strict=True):
                a = (e - p) / scale
                b = (e - r) / scale
                weights.append(p + (scale * .5) * (torch.tanh(.5 * a) + torch.tanh(.5 * b)))
        elif arm == 'mixed_opd_lr1e6':
            vanilla, _ = data['routed']['vanilla']
            positive, count = data['routed']['positive']
            projected, n = data['routed']['projected']
            assert n == count
            scale = min(1., count / 40000)
            weights = [torch.where(p > 0, scale * a, m)
                       for a, p, m in zip(vanilla, positive, projected, strict=True)]
        elif arm in ('weighted_positive_lr1e6', 'weighted_vote_lr1e6'):
            # Reuse the chosen wrong branch and denominator. Downweight a verified
            # action only when its teacher/student likelihood ratio is below one.
            vanilla, _ = data['routed']['vanilla']
            positive, count = data['routed']['positive']
            base = 'soft_vote_lr1e6' if arm == 'weighted_vote_lr1e6' else 'projected_lr1e6'
            wrong, n = advantages(data, base)
            assert n == count
            weights = [
                torch.where(p > 0, p * a.clamp_max(0).exp(), m)
                for a, p, m in zip(vanilla, positive, wrong, strict=True)
            ]
        elif arm in ('reverse_one','vanilla_one'):
            from v76_span_control import one_to_one
            weights, count = one_to_one(data,arm)
        else:
            weights, count = data['routed'][arm.removesuffix('_lr1e6')]
        if count <= 0 or any(len(w) != len(row['token_ids']) or not torch.isfinite(w).all()
                             for row,w in zip(data['rows'], weights, strict=True)):
            raise ValueError('Invalid routed pilot weights')
        return weights, count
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
    lr = pilot_lr(arm)
    if arm == 'initial':
        assert 'routed' in data
        return dict(
            arm=arm, norm=None, denominator=0, model=info['model'], original=info['model'],
            sha=info['sha'], job=os.getenv('SLURM_JOB_ID', 'local'), gpu=torch.cuda.get_device_name(),
            lr=lr, binding=data['binding'],
        )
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
    if 'routed' in data:
        from actor_linear_backward import configure_actor_rope
        configure_actor_rope(model)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    backward(model, data['rows'], weights, count)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    print('gradient norm', arm, float(norm), 'denominator', count, flush=True)
    # At t=1 the bias-corrected moments are the gradient and its square.
    with torch.no_grad():
        for param in model.parameters():
            g = param.grad
            param.mul_(1 - lr * 0.01).addcdiv_(g, g.abs().add_(1e-8), value=-lr)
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
        lr=lr,
        binding=data['binding'],
        **({'flash_attention_deterministic': os.environ['FLASH_ATTENTION_DETERMINISTIC'] == '1'}
           if 'FLASH_ATTENTION_DETERMINISTIC' in os.environ else {}),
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
    audit = {} if os.getenv('PILOT_AUDIT_ENGINE') == '1' else None
    deterministic = os.getenv('FLASH_ATTENTION_DETERMINISTIC', '0') == '1'
    if audit is not None and arm != 'initial' and deterministic != meta.get('flash_attention_deterministic', False):
        raise ValueError('Requested pilot backward setting differs from the saved update')
    packed = generate(rows, seeds, student, roll, sampling, plan, None, None, identity, 0,
                      engine_audit=audit)
    if audit is not None:
        if 'FLASH_ATTENTION_DETERMINISTIC' in os.environ:
            audit['flash_attention_deterministic'] = deterministic
        roll['engine_audit'] = audit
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
        if audit is not None:
            result['rows'][-1].update(prompt_token_ids=res['prompt_token_ids'], token_ids=res['token_ids'])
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
                'initial', 'vanilla_lr1e6', 'reverse_lr1e6', 'external_lr1e6', 'projected_lr1e6',
                'positive_lr1e6', 'weighted_positive_lr1e6', 'weighted_vote_lr1e6', 'mixed_opd_lr1e6',
                'opd_plus_lr1e6', 'opd_plus_null_lr1e6', 'opd_plus_positive_lr1e6', 'peer_bonus_lr1e6',
                'scaled_bonus_lr1e6',
                'question_bonus_lr1e6',
                'reference_lift_lr1e6', 'reference_lift_null_lr1e6',
                'reference_discount_lr1e6', 'reference_discount_null_lr1e6',
                'soft_vote_lr1e6', 'soft_vote_null_lr1e6', 'soft_vote_external_lr1e6',
                'retained_lr1e6', 'bounded_lr1e6', 'bounded_null_lr1e6',
                'vanilla_one', 'reverse_one', 'positive', 'projected', 'anchored', 'projected_null', 'additive',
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
            if arm != 'initial' and os.getenv('PILOT_UPDATE_FROM'):
                from v76_pilot_cache import reuse

                source = Path(os.environ['PILOT_UPDATE_FROM']).resolve()
                folder = reuse(source, dest, packet, student, arm, pilot_lr(arm))
                subprocess.run([sys.executable, '-u', __file__, 'sample', arm, str(folder)], check=True)
                continue
            keep = arm != 'initial' and os.getenv('PILOT_KEEP_UPDATE') == '1'
            if keep and (dest / 'frozen_update').exists():
                from v76_pilot_cache import validate

                meta = read_json(dest / 'updated.json')
                assert meta['sha'] == sha(packet) and meta['original'] == checkpoint_content_id(student)
                assert meta['arm'] == arm and meta['lr'] == pilot_lr(arm)
                validate(dest / 'frozen_update', meta)
                subprocess.run([sys.executable, '-u', __file__, 'sample', arm, str(dest / 'frozen_update')], check=True)
                continue
            with tempfile.TemporaryDirectory(prefix='pilot_', dir=panel) as folder:
                for phase in ('step', 'sample'):
                    subprocess.run([sys.executable, '-u', __file__, phase, arm, folder], check=True)
                    if phase == 'step' and keep:
                        from v76_pilot_cache import preserve

                        preserve(Path(folder), dest)
        return
    phase, arm, folder = sys.argv[1:]
    dest = panel / arm
    require_gpu()
    print(phase, arm, torch.cuda.get_device_name(), flush=True)
    if phase == 'step':
        meta = update(student, Path(folder), packet, read_json(items), arm)
        atomic_json(dest / 'updated.json', meta)
    elif phase == 'sample':
        sample(student, student if arm == 'initial' else Path(folder), items, dest, arm)
    else:
        raise ValueError(phase)


if __name__ == '__main__':
    main()
