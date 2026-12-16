"""V7. Pool teacher likelihood ratios with verified on-policy student outcomes."""
from collections import Counter

import torch


def pooled_advantage(raw, reward, success_rate, *, smooth=False):
    """Compute log((exp(raw) + reward) / (1 + success_rate)) on sampled actions.

    reward is binary and success_rate is the within-question rollout mean.
    With smoothing, add one unit of student mass to both numerator and denominator.
    """
    raw = raw.detach()
    if smooth:
        return torch.logaddexp(raw, reward.to(raw.dtype).log1p()) - (2 + success_rate).log()
    return torch.where(reward, torch.logaddexp(raw, torch.zeros_like(raw)), raw) - success_rate.log1p()


def verified_residual(raw, reward, wins, group_size):
    """Logistic residual with one prior success and one prior failure per question.

    The logit is log(smoothed win/loss odds) minus the sampled OPD advantage.
    Evaluate both signs separately to avoid subtracting sigmoid(x) from 1.
    """
    z = wins.log1p() - (group_size - wins).log1p() - raw.detach()
    return torch.where(reward, torch.sigmoid(-z), -torch.sigmoid(z))


def apply_v7(batch, rows, *, group_size, rule=True):
    tensors = batch.batch
    raw = tensors['advantages']
    mask = tensors['response_mask'].bool()
    if raw.ndim != 2 or raw.shape != mask.shape or len(rows) != len(raw):
        raise ValueError('V7 needs one aligned advantage vector per rollout')
    groups = [r['question_id'] for r in rows]
    if group_size < 2 or any(n != group_size for n in Counter(groups).values()):
        raise ValueError('V7 requires complete question groups')
    passed = [r['sv_student_positive'] for r in rows]
    if any(type(y) is not bool for y in passed):
        raise ValueError('Expected binary outcomes from the training verifier')
    successes = Counter(q for q, y in zip(groups, passed, strict=True) if y)
    wins = raw.new_tensor([successes[q] for q in groups])[:, None]
    reward = torch.tensor(passed, dtype=torch.bool, device=raw.device)[:, None]
    if rule == 'odds':
        if not torch.isfinite(raw[mask]).all():
            raise ValueError('Non-finite OPD input')
        adv = verified_residual(raw, reward, wins, group_size)
    elif rule is True or rule == 'smooth':
        adv = pooled_advantage(raw, reward, wins / group_size, smooth=rule == 'smooth')
    else:
        raise ValueError('Unknown V7 rule')
    adv = adv.masked_fill(~mask, 0.)
    if not torch.isfinite(adv).all():
        raise ValueError('Non-finite pooled advantages')
    tensors['advantages'] = adv
    for key in ('returns', 'token_level_scores', 'token_level_rewards'):
        tensors[key] = adv.clone()
    pos = mask & reward
    neg = mask & ~reward
    return dict(
        rule=rule, questions=len(set(groups)), successful_rollouts=sum(passed),
        mixed_questions=sum(n < group_size for n in successes.values()),
        valid_tokens=int(mask.sum()), positive_tokens=int(pos.sum()),
        raw_positive_penalty=float(raw[pos].clamp_max(0).abs().sum()),
        pooled_positive_penalty=float(adv[pos].clamp_max(0).abs().sum()),
        raw_failed_penalty=float(raw[neg].clamp_max(0).abs().sum()),
        pooled_failed_penalty=float(adv[neg].clamp_max(0).abs().sum()),
    )
