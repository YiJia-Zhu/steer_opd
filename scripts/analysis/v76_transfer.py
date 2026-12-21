"""Frozen batch replay, branch isolation and independent one-update screening packets."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import torch

from v76_freeze import DEST, FIRST, TAGS, source
from v76_items import reserve_questions
from steer_opd.resumable_core import read_json, atomic_json, atomic_torch
from steer_opd.training.scoring_request import read_full_request
from steer_opd.training.v7 import scoring_subset, bind_teacher_skips, route_solutions, apply_v7
from steer_opd.training.dynamic_sv import build_repetitive_suffix_masks
from steer_opd.training.verl_adapter import attach_advantages, sampled_policy_loss


def archive(path):
    (manifest,) = path.glob('?' * 64 + '.json')
    info = read_json(manifest)
    with tempfile.TemporaryDirectory() as folder:
        where = Path(folder) / info['payload']['path']
        where.parent.mkdir()
        shutil.copyfile(manifest, Path(folder) / manifest.name)
        shutil.copyfile(path / where.name, where)
        req = read_full_request(folder, manifest.stem, info['plan_binding'])
    teacher = torch.load(path / 'observed_logps.pt', map_location='cpu', weights_only=True)
    return req['rows'], teacher


def make_batch(rows, plain):
    pad = torch.nn.utils.rnn.pad_sequence
    ids = pad([torch.tensor(r['token_ids']) for r in rows], batch_first=True)
    lengths = torch.tensor([len(r['token_ids']) for r in rows])
    mask = torch.arange(ids.size(1))[None, :] < lengths[:, None]
    return SimpleNamespace(
        batch=dict(
            responses=ids,
            attention_mask=mask.long(),
            response_mask=mask.clone(),
            rollout_log_probs=pad([plain[i] for i in range(len(rows))], batch_first=True),
        ),
        meta_info={},
    )


def replay(rows, full, teacher, plain, matched, masks, *, skip, limit=49152):
    batch = make_batch(rows, plain)
    native = [
        dict(
            r['native']['teacher'],
            sv_student_positive=row['sv_student_positive'],
            sv_student_negative=row['sv_student_negative'],
        )
        for r, row in zip(full, rows, strict=True)
    ]
    usable, skipped = scoring_subset(native, 'solution_reverse' if skip else None, limit)
    replies = [
        dict(alignment=r['alignment'], teacher_logps=lp if i in usable else torch.empty(0))
        for i, (r, lp) in enumerate(zip(full, teacher, strict=True))
    ]
    if skip:
        bind_teacher_skips(rows, replies, skipped, 'solution_reverse')
    attach_advantages(batch, replies, training_masks=masks, allow_empty=True)
    raw = batch.batch['advantages'].clone()
    valid = batch.batch['response_mask'].clone()
    stats = route_solutions(batch, rows, replies, matched, 'solution_reverse')
    x = batch.batch['old_log_probs'].clone().requires_grad_()
    loss = sampled_policy_loss(
        x,
        batch.batch['advantages'],
        batch.batch['response_mask'],
        global_valid_tokens=batch.meta_info['steer_opd_valid_tokens'],
    )
    (grad,) = torch.autograd.grad(loss, x)
    return batch, stats, raw, valid, loss.item(), grad, replies


def equivalence(old, new):
    assert old[1] == new[1] and old[0].meta_info == new[0].meta_info
    for k in ('advantages', 'returns', 'response_mask', 'token_level_scores', 'token_level_rewards'):
        torch.testing.assert_close(old[0].batch[k], new[0].batch[k], atol=0, rtol=0)
    diff = float((old[5] - new[5]).abs().max())
    assert old[4] == new[4] and diff == 0
    return dict(
        loss=old[4],
        loss_error=abs(old[4] - new[4]),
        max_logprob_gradient_error=diff,
        valid=old[1]['total_valid_tokens'],
        skipped=old[1]['invalid_trajectories'],
    )


def freeze(key):
    from transformers import AutoTokenizer
    from steer_opd.compass_alignment import ByteLevelCodec

    plan, rows, request = source(key)
    path = FIRST[key]
    dest = DEST / key
    meta = read_json(dest / 'score_meta.json')
    assert request == meta['request']

    def load(mode):
        obj = torch.load(dest / f'{mode}.pt', map_location='cpu', weights_only=True)
        assert (obj['request'], obj['model']) == (request, meta['model'])
        return obj['scores']

    plain, same, shuffled = map(load, ('plain', 'matched', 'shuffled'))
    full, teacher = archive(path)
    assert set(same) == {i for i, r in enumerate(rows) if r['sv_student_negative']}
    # A reference type present for a single question cannot be permuted within type.
    # Keep these rows fixed in both arms, and disclose the exact unpermuted coverage.
    unpermuted = sorted(set(same) - set(shuffled))
    assert set(shuffled) <= set(same)
    assert meta['details']['shuffled']['skipped'] == (
        {'singleton': len(unpermuted)} if unpermuted else {}
    )
    shuffled.update({i: same[i] for i in unpermuted})
    tok = AutoTokenizer.from_pretrained(plan['student'], local_files_only=True)
    mask, _ = build_repetitive_suffix_masks(
        make_batch(rows, plain).batch['response_mask'], rows, ByteLevelCodec(tok).eos
    )
    args = (rows, full, teacher, plain, same, mask)
    old = replay(*args, skip=False)
    new = replay(*args, skip=True)
    checks = equivalence(old, new)
    print('verified', checks, flush=True)
    base, stats, a, valid, _, _, replies = old
    final = base.batch['response_mask'].bool()
    wrong = torch.tensor([r['sv_student_negative'] for r in rows])[:, None] & final
    positive = base.batch['advantages'].masked_fill(wrong, 0)
    count = stats['total_valid_tokens']

    def solution(conditional, rule):
        batch = make_batch(rows, plain)
        batch.batch.update(
            advantages=a.clone(), response_mask=valid.clone(), old_log_probs=batch.batch['rollout_log_probs']
        )
        info = route_solutions(batch, rows, replies, conditional, rule)
        return batch.batch['advantages'], info['total_valid_tokens']

    vanilla = (a, int(valid.sum()))
    routed = dict(
        vanilla=vanilla,
        positive=(positive, count),
        reverse=(base.batch['advantages'], count),
        external=(positive + a.masked_fill(~wrong, 0) * min(1, count / 40000), count),
        placebo=solution(shuffled, 'solution_control'),
        projected=solution(same, 'solution_median'),
        projected_null=solution(shuffled, 'solution_median'),
        additive=solution(same, 'solution_sum'),
    )
    scale = min(1, count / 40000)
    x = a[wrong]
    y = routed['reverse'][0][wrong] / scale
    z = routed['placebo'][0][wrong] / scale
    passed = {r['question_id'] for r in rows if r['sv_student_positive']}
    src = torch.tensor([r['question_id'] in passed for r in rows])[:, None].expand_as(wrong)[wrong]

    def signal(m):
        p, q, w = x[m], y[m], z[m]
        if not len(p):
            return dict(tokens=0)
        return dict(
            tokens=len(p),
            mean_a=float(p.mean()),
            mean_b=float((p - q).mean()),
            mean_reverse=float(q.mean()),
            mean_null=float(w.mean()),
            mean_abs_b=float((p - q).abs().mean()),
            mean_abs_same_minus_null=float((q - w).abs().mean()),
            penalty_mass=float(q.clamp_max(0).abs().sum()),
            reward_mass=float(q.clamp_min(0).sum()),
            neg_to_pos=int(((p < 0) & (q > 0)).sum()),
            pos_to_neg=int(((p > 0) & (q < 0)).sum()),
            same_null_cosine=float(torch.nn.functional.cosine_similarity(q, w, dim=0)),
        )

    summary = dict(
        equivalence=checks,
        stats=stats,
        reference=meta['details'],
        unpermuted_control_rows=unpermuted,
        student=signal(src),
        teacher=signal(~src),
        all=signal(torch.ones_like(src)),
        positive_mass=float(positive.sum()) / scale,
    )
    print(summary, flush=True)
    atomic_json(dest / 'replay.json', summary)
    small = [dict(token_ids=r['token_ids'], prompt_token_ids=r['prompt_token_ids']) for r in rows]

    def ragged(v):
        return [r[: len(item['token_ids'])].clone() for r, item in zip(v, rows, strict=True)]

    packet = dict(rows=small, binding=request, routed={k: (ragged(t), n) for k, (t, n) in routed.items()})
    from v7_pilot import advantages

    # The uniformly scaled bonus has no solution input. Rebuild it straight
    # from the actual batch labels and the student's unconditioned scores.
    trial = make_batch(rows, plain)
    trial.batch.update(advantages=a.clone(), response_mask=valid.clone(),
                       old_log_probs=trial.batch['rollout_log_probs'])
    outcome = apply_v7(trial, rows, group_size=4, rule='scaled_bonus')
    offline, n = advantages(packet, 'scaled_bonus_lr1e6')
    test = torch.nn.utils.rnn.pad_sequence(offline, batch_first=True)
    observed = trial.batch['advantages']
    assert outcome['valid_tokens'] == n == int(valid.sum())
    assert torch.equal(trial.batch['response_mask'], valid)
    assert torch.equal(observed[positive == 0], a[positive == 0])
    torch.testing.assert_close(test, observed, rtol=0, atol=1e-6)
    atomic_json(dest / 'scaled_bonus.json', dict(binding=request, stats=outcome,
                max_error=float((test - observed).abs().max())))

    bonus_checks = {}
    for variant, reference in [('opd_plus', same), ('opd_plus_null', shuffled), ('opd_plus_positive', {})]:
        actual, n = solution(reference, 'solution_opd_plus')
        offline, n_offline = advantages(packet, variant + '_lr1e6')
        test = torch.nn.utils.rnn.pad_sequence(offline, batch_first=True)
        assert n == n_offline == int(valid.sum())
        torch.testing.assert_close(test, actual, rtol=1e-6, atol=1e-7)
        eligible = (positive > 0) & valid.bool()
        assert torch.equal(actual[~(wrong | eligible)], a[~(wrong | eligible)])
        assert (actual[wrong] * a[wrong] >= 0).all()
        assert (actual[wrong].abs() >= a[wrong].abs()).all()
        assert (actual[wrong].abs() <= 2 * a[wrong].abs()).all()
        bonus_checks[variant] = dict(
            denominator=n, positive_sites=int(eligible.sum()),
            positive_changed_sign=int(((a < 0) & eligible & (actual > 0)).sum()),
            positive_still_negative=int(((actual < 0) & eligible).sum()),
            wrong_changed=int(((actual != a) & wrong).sum()),
            cosine=float(torch.nn.functional.cosine_similarity(actual.flatten(), a.flatten(), dim=0)),
            max_error=float((test - actual).abs().max()),
        )
    atomic_json(dest / 'opd_plus.json', dict(binding=request, checks=bonus_checks))

    mixed, n = solution(same, 'solution_mixed_opd')
    offline, n_offline = advantages(packet, 'mixed_opd_lr1e6')
    test = torch.nn.utils.rnn.pad_sequence(offline, batch_first=True)
    assert n == n_offline == count and torch.equal(test, mixed)
    assert torch.equal(mixed[positive == 0], routed['projected'][0][positive == 0])
    assert torch.equal(mixed[positive > 0], scale * a[positive > 0])
    atomic_json(dest / 'mixed_opd.json', dict(
        binding=request, valid=count, mixed=int((positive > 0).sum()), wrong=int(wrong.sum()),
        max_error=float((test - mixed).abs().max()), original_reward=float(positive.sum()),
        mixed_sum=float(mixed[positive > 0].sum()), penalized=int((mixed[positive > 0] < 0).sum()),
    ))

    vote_checks = {}
    for mode, scores in [('soft_vote', same), ('weighted_vote', same), ('soft_vote_null', shuffled),
                         ('soft_vote_external', {i: plain[i] for i in same})]:
        rule = 'solution_weighted_vote' if mode == 'weighted_vote' else 'solution_soft_vote'
        actual, n = solution(scores, rule)
        offline, n_offline = advantages(packet, mode + '_lr1e6')
        test = torch.nn.utils.rnn.pad_sequence(offline, batch_first=True)
        assert n == n_offline == count
        if mode == 'soft_vote':
            original_vote = actual[wrong].clone()
        if mode == 'weighted_vote':
            assert torch.equal(actual[wrong], original_vote)
            assert torch.equal(actual[~wrong], (positive * a.clamp_max(0).exp())[~wrong])
        else:
            assert torch.equal(actual[~wrong], positive[~wrong])
        assert (actual[wrong].abs() <= scale).all()
        torch.testing.assert_close(test, actual, rtol=1e-6, atol=1e-6)
        vote_checks[mode] = dict(
            valid=n, wrong=int(wrong.sum()), max_error=float((test - actual).abs().max()),
            wrong_reward=float(actual[wrong].clamp_min(0).sum()),
            wrong_penalty=float(-actual[wrong].clamp_max(0).sum()),
            positive_reward=float(actual[~wrong].sum()),
        )
    atomic_json(dest / 'soft_vote.json', dict(binding=request, checks=vote_checks))

    weighted, n = solution(same, 'solution_weighted_positive')
    offline, n_offline = advantages(packet, 'weighted_positive_lr1e6')
    test = torch.nn.utils.rnn.pad_sequence(offline, batch_first=True)
    projected = routed['projected'][0]
    assert n == n_offline == count
    torch.testing.assert_close(test, weighted, rtol=1e-6, atol=1e-7)
    assert torch.equal(weighted[positive == 0], projected[positive == 0])
    assert (weighted[positive > 0] >= 0).all() and (weighted[positive > 0] <= positive[positive > 0]).all()
    atomic_json(dest / 'weighted_positive.json', dict(
        valid=count, positive_tokens=int((positive > 0).sum()),
        changed=int((weighted != projected).sum()), max_error=float((test - weighted).abs().max()),
        mass_before=float(positive.sum()), mass_after=float(weighted[positive > 0].sum()),
    ))

    preserved = {}
    for variant in ('retained', 'bounded'):
        actual, n = solution(same, 'solution_' + variant)
        offline, n_offline = advantages(packet, variant + '_lr1e6')
        test = torch.nn.utils.rnn.pad_sequence(offline, batch_first=True)
        assert n == n_offline == int(valid.sum())
        torch.testing.assert_close(test, actual, rtol=1e-6, atol=1e-7)
        assert torch.equal(actual[~wrong], a[~wrong])
        assert (actual * a >= 0).all() and (actual.abs() <= a.abs()).all()
        if variant == 'bounded':
            assert (actual.abs() >= 0.5 * a.abs()).all()
        preserved[variant] = dict(
            valid=n, changed=int((actual != a).sum()), wrong=int(wrong.sum()),
            max_error=float((test - actual).abs().max()),
            cosine=float(torch.nn.functional.cosine_similarity(actual.flatten(), a.flatten(), dim=0)),
        )
    atomic_json(dest / 'preserved.json', preserved)
    target = dest / 'inputs.pt'
    if target.exists():
        prior = torch.load(target, map_location='cpu', weights_only=True)
        assert prior['binding'] == request and prior['rows'] == small
        assert prior['routed'].keys() == packet['routed'].keys()
        for k, (r, n) in packet['routed'].items():
            assert prior['routed'][k][1] == n
            assert all(torch.equal(l, h) for l, h in zip(prior['routed'][k][0], r, strict=True))
    else:
        atomic_torch(target, packet)


def panel(key, start, size):
    out = DEST / key
    questions = reserve_questions()[start : start + size]
    assert len(questions) == size
    items = dict(
        model=read_json(out / 'score_meta.json')['model'],
        sha=sha256((out / 'inputs.pt').read_bytes()).hexdigest(),
        qset=[
            dict(id=f'q{i:03d}', question=q['question'], answer=q['answer']) for i, q in enumerate(questions)
        ],
    )
    folder = out / f'panel_{start}_{size}'
    for name, value in [('items', items), ('ids', [q['id'] for q in questions])]:
        target = folder / f'{name}.json'
        if target.exists():
            assert read_json(target) == value
        else:
            atomic_json(target, value)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('key', choices=TAGS)
    p.add_argument('--panel-only', action='store_true')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--size', type=int, default=32)
    args = p.parse_args()
    if not args.panel_only:
        freeze(args.key)
    panel(args.key, args.start, args.size)
