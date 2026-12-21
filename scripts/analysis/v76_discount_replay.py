"""Replay the new discount rule through the training router against the offline pilot."""

from hashlib import sha256

import torch

# Load the patched training bridge before importing the regular package.
from v76_transfer import (archive, attach_advantages, bind_teacher_skips, build_repetitive_suffix_masks,
                          make_batch, route_solutions, sampled_policy_loss, scoring_subset, source)
from v76_paths import BASE, FIRST, LOW_KEYS
from v7_pilot import advantages
from steer_opd.resumable_core import atomic_json, read_json

RULE = 'solution_reference_discount'


def compare(rows, full, teacher, plain, conditioned, masks, expected, count):
    """Check the real mask, normalizer, policy loss and gradient on sampled log probabilities."""
    batch = make_batch(rows, plain)
    native = [r['native']['teacher'] for r in full]
    usable, skipped = scoring_subset(native, RULE, 49152)
    assert (usable, skipped) == scoring_subset(native, None, 49152) and not skipped
    replies = [dict(alignment=r['alignment'], teacher_logps=p) for r, p in zip(full, teacher, strict=True)]
    bind_teacher_skips(rows, replies, skipped, RULE)
    attach_advantages(batch, replies, training_masks=masks, allow_empty=True)
    tensors = batch.batch
    mask = tensors['response_mask'].clone()
    original = tensors['advantages'].clone()
    assert int(mask.sum()) == batch.meta_info['steer_opd_valid_tokens'] == count
    stats = route_solutions(batch, rows, replies, conditioned, RULE)
    assert stats['total_valid_tokens'] == batch.meta_info['steer_opd_valid_tokens'] == count
    assert torch.equal(mask, tensors['response_mask'])
    actual = tensors['advantages']
    for field in ('returns', 'token_level_scores', 'token_level_rewards'):
        assert torch.equal(actual, tensors[field])
    rescored = torch.tensor([i in conditioned for i in range(len(rows))])[:, None] & mask.bool()
    assert stats['rescored_tokens'] == int(rescored.sum())
    assert stats['modified_tokens'] == int((original != actual).sum())
    assert torch.equal(actual[~rescored], original[~rescored])
    assert (actual <= original).all() and (actual >= 2*original.clamp_max(0)).all()
    assert (actual * original >= 0).all()
    offline = torch.nn.utils.rnn.pad_sequence(expected, batch_first=True)
    torch.testing.assert_close(actual, offline, rtol=0, atol=4e-6)

    def policy(weights):
        x = tensors['old_log_probs'].detach().clone().requires_grad_()
        loss = sampled_policy_loss(x, weights, mask, global_valid_tokens=count)
        return loss.detach(), torch.autograd.grad(loss, x)[0]

    left, lg = policy(actual)
    right, rg = policy(offline)
    torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(lg, rg, rtol=1e-6, atol=4e-6/count)
    return dict(**stats, policy_loss=float(left), loss_error=float((left-right).abs()),
                max_advantage_error=float((actual-offline).abs().max()),
                max_logprob_gradient_error=float((lg-rg).abs().max()),
                unmodified_valid_tokens=int((mask.bool() & ~rescored).sum()))


def audit(key):
    from transformers import AutoTokenizer
    from steer_opd.compass_alignment import ByteLevelCodec

    root = BASE / key
    plan, rows, request = source(key)
    meta = read_json(root/'score_meta.json')
    packet = torch.load(root/'inputs.pt', map_location='cpu', weights_only=True)
    assert meta['request'] == request == packet['binding']
    assert meta['model'] == plan['assets']['model_content_ids']['student']
    for row, stored in zip(rows, packet['rows'], strict=True):
        assert all(row[k] == stored[k] for k in ('token_ids', 'prompt_token_ids'))

    def load(tag):
        obj = torch.load(root/(tag+'.pt'), map_location='cpu', weights_only=True)
        assert (obj['request'], obj['model']) == (request, meta['model'])
        return obj['scores']

    full, teacher = archive(FIRST[key])
    plain = load('plain')
    eos = ByteLevelCodec(AutoTokenizer.from_pretrained(plan['student'], local_files_only=True)).eos
    masks, _ = build_repetitive_suffix_masks(make_batch(rows, plain).batch['response_mask'], rows, eos)
    report = dict(binding=request, rule=RULE, inputs_sha=sha256((root/'inputs.pt').read_bytes()).hexdigest())
    for mode, variant in [('matched', 'reference_discount'), ('shuffled', 'reference_discount_null')]:
        scores = load(mode)
        assert set(scores) == {i for i, row in enumerate(rows) if row['sv_student_negative']}
        offline, count = advantages(packet, variant + '_lr1e6')
        assert count == packet['routed']['vanilla'][1]
        report[mode] = compare(rows, full, teacher, plain, scores, masks, offline, count)
    atomic_json(root/'reference_discount_replay.json', report)
    print(key, report, flush=True)


if __name__ == '__main__':
    for key in LOW_KEYS.values():
        audit(key)
