"""V7. Pool teacher likelihood ratios with verified on-policy student outcomes."""
from collections import Counter

import torch


def invalid_teacher_indices(rows, rule):
    """Only V7.6g discards these graded rows unconditionally in the final router."""
    if rule != 'solution_reverse':
        return []
    skipped = []
    for i, row in enumerate(rows):
        positive = row.get('sv_student_positive')
        negative = row.get('sv_student_negative')
        if type(positive) is not bool or type(negative) is not bool or (positive and negative):
            raise ValueError('V7.6g requires two unambiguous grade flags per trajectory')
        if not positive and not negative:
            skipped.append(i)
    return skipped


def scoring_subset(rows, rule, limit):
    """Keep original indices for scatter and enforce context on every retained input."""
    skipped = invalid_teacher_indices(rows, rule)
    excluded = set(skipped)
    usable = []
    for i, row in enumerate(rows):
        if i in excluded:
            continue
        required = len(row['prompt_token_ids']) + len(row['token_ids']) + 1
        if required > limit:
            raise ValueError(f'Native scoring context exceeded at row {i}: {required} > {limit}')
        if row['token_ids']:
            usable.append(i)
    return usable, skipped


def bind_teacher_skips(rows, replies, skipped, rule):
    """Recheck scorer decisions against the trainer's grades before consuming any scores."""
    if skipped != invalid_teacher_indices(rows, rule):
        raise ValueError('Teacher skips differ from the verified training grades')
    excluded = set(skipped)
    for i, (row, reply) in enumerate(zip(rows, replies, strict=True)):
        alignment = reply['alignment']
        if alignment['source_token_ids'] != row['token_ids']:
            raise ValueError('Teacher reply changed trajectory order')
        n = 0 if i in excluded else len(alignment['native_response_ids']['teacher'])
        if reply['teacher_logps'].shape != (n,):
            raise ValueError('Unexpected teacher score length')
        if i in excluded:
            reply['teacher_skipped_invalid'] = True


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


def sibling_credit(raw, reward, wins, group_size):
    """Average over the other responses. Use the local teacher vote on ties."""
    if group_size < 2:
        raise ValueError('At least two responses are needed')
    margin = (group_size * reward.to(raw.dtype) - wins) / (group_size - 1)
    return margin + (1 - margin.abs()) * torch.tanh(0.5 * raw.detach())


def apply_v7(batch, rows, *, group_size, rule=True):
    tensors = batch.batch
    raw = tensors['advantages'].detach()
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
    extra = {}
    if rule == 'scaled_bonus':
        # Match the sampled-logit increment norm of the peer-weighted bonus
        # with one batch coefficient, preserving the original reward ratios.
        lp = tensors['old_log_probs'].detach()
        if lp.shape != raw.shape:
            raise ValueError('Expected one old student log probability per action')
        bonus = 2. * (1. - wins / group_size) * reward
        eligible = mask & (bonus > 0.)
        selected = lp[eligible].double()
        if not torch.isfinite(selected).all() or (selected > 1e-5).any():
            raise ValueError('Invalid selected student log probability')
        g = bonus.expand_as(raw)[eligible].double() * (1. - selected.exp())
        support = (wins.expand_as(raw)[eligible].double() - 1.) / (group_size - 1)
        power = g.square().sum()
        factor = float(((g * support).square().sum() / power).sqrt()) if power > 0 else 0.
        adv = raw + (bonus.double() * factor).to(raw.dtype)
        extra = dict(bonus_scale=factor, eligible_positive_tokens=int(eligible.sum()))
    elif rule in ('odds', 'ties'):
        if not torch.isfinite(raw[mask]).all():
            raise ValueError('Non-finite OPD input')
        credit = sibling_credit if rule == 'ties' else verified_residual
        adv = credit(raw, reward, wins, group_size)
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
        **extra,
    )


SOLUTION_RULES = ('solution_median', 'solution_half', 'solution_mean', 'solution_residual', 'solution_sum',
                  'solution_retained', 'solution_bounded', 'solution_weighted_positive',
                  'solution_soft_vote', 'solution_weighted_vote', 'solution_mixed_opd', 'solution_opd_plus',
                  'solution_discount', 'solution_reference_discount', 'solution_control', 'solution_reverse')


def solution_manifest(path):
    """Pin the fallback cache when constructing the plan. Check the file itself at launch."""
    from steer_opd.resumable_core import ROOT, read_json

    meta = read_json(ROOT / path)
    return {
        k: meta[k]
        for k in (
            'teacher_reference_rollouts',
            'teacher_reference_sha256',
            'teacher_model_content_id',
            'output_dir',
        )
    }


def load_solutions(plan, gold):
    """Read only scheduled training questions from the pinned, line-oriented JSON array."""
    from hashlib import sha256
    import json
    from steer_opd.resumable_core import ROOT

    meta = plan['solution_cache']
    if (
        meta['teacher_model_content_id'] != plan['assets']['model_content_ids']['teacher']
        or (ROOT / meta['output_dir']).resolve() != (ROOT / plan['input_data_dir']).resolve()
    ):
        raise ValueError('Teacher model or question pool differs from the pinned solution cache')
    # This recipe is sequential. Retain only the prefix needed by the planned steps.
    s = plan['settings']
    n = int(s['train_batch_size']) * int(s['total_steps'])
    needed = set(list(gold)[:n])
    out = {}
    digest = sha256()
    with (ROOT / meta['teacher_reference_rollouts']).open('rb') as stream:
        for line in stream:
            digest.update(line)
            raw = line.strip().rstrip(b',')
            if raw in (b'[', b']', b''):
                continue
            rec = json.loads(raw)
            q = rec['id']
            if q not in needed:
                continue
            if q in out or rec['model_content_id'] != meta['teacher_model_content_id']:
                raise ValueError('Duplicate solution or changed teacher')
            out[q] = {k: rec.get(k) for k in ('question', 'answer', 'text', 'finish_reason', 'stop_reason')}
    if digest.hexdigest() != meta['teacher_reference_sha256']:
        raise ValueError('The fallback cache has changed')
    return out


def rotate_blocks(refs, tokenizer):
    """Minimum total length range for consecutive pairs/triples within each source."""
    bins = {}
    for q, (source, text) in refs.items():
        length = len(tokenizer.encode(text, add_special_tokens=False))
        bins.setdefault(source, []).append((length, q))
    mapping = {}
    for group in bins.values():
        group.sort()
        if len(group) == 1:
            continue
        parts = {0: (0, [])}
        for i in range(2, len(group) + 1):
            parts[i] = min(
                (parts[i - n][0] + group[i - 1][0] - group[i - n][0],
                 parts[i - n][1] + [group[i - n:i]])
                for n in (2, 3) if i - n in parts
            )
        for block in parts[len(group)][1]:
            for (_, q), (_, other) in zip(block, block[1:] + block[:1], strict=True):
                mapping[q] = other
    return mapping


def build_solution_inputs(rows, tokenizer, gold, fallback, group_size, *, rule=None):
    from steer_opd.math_data import prompt_ids
    from steer_opd.training.p0_protocol import graded_correct

    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r['question_id'], []).append(i)
    tasks, sources, skipped = [], Counter(), Counter()
    refs, eligible = {}, {}
    for q, indices in groups.items():
        question = rows[indices[0]]['question']
        if (
            q not in gold
            or len(indices) != group_size
            or any(
                rows[i]['question'] != question
                or (rows[i]['sv_student_positive'] and rows[i]['sv_student_negative'])
                for i in indices
            )
        ):
            raise ValueError('Inconsistent training group')
        wrong = [i for i in indices if rows[i]['sv_student_negative']]
        if not wrong:
            continue
        pos = next((i for i in indices if rows[i]['sv_student_positive']), None)
        if pos is not None:
            text = tokenizer.decode(
                rows[pos]['token_ids'], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            source = 'student'
        else:
            rec = fallback.get(q)
            if rec is None:
                skipped['missing'] += len(wrong)
                continue
            if rec['question'] != question or str(rec['answer']) != gold[q]:
                raise ValueError('Fallback solution bound to different question or label')
            text = rec['text']
            if (
                rec['finish_reason'] != 'stop'
                or rec['stop_reason'] == 'repetition_detected'
                or not text
                or not graded_correct(text, gold[q])
            ):
                skipped['invalid'] += len(wrong)
                continue
            source = 'teacher'
        refs[q] = (source, text)
        eligible[q] = (question, wrong)
    control = rule == 'solution_control'
    mapping = rotate_blocks(refs, tokenizer) if control else {q: q for q in refs}
    for q, (question, wrong) in eligible.items():
        if q not in mapping:
            skipped['singleton'] += len(wrong)
            continue
        source, text = refs[mapping[q]]
        prompt = list(
            prompt_ids(
                tokenizer,
                question + '\nReference solution:\n' + text.strip() + '\nEnd of reference solution.',
                enable_thinking=False,
            )
        )
        for i in wrong:
            tasks.append((i, prompt, rows[i]['token_ids']))
            sources[source] += 1
    lengths = [len(p) + len(y) for _, p, y in tasks]
    return tasks, dict(
        sources=dict(sources),
        skipped=dict(skipped),
        input_tokens=sum(lengths),
        max_length=max(lengths, default=0),
    )


@torch.no_grad()
def score_solution_suffixes(engine, tasks):
    """Score original actions once per trajectory, with FSDP's normal eval offload."""
    result = {}
    if engine.get_data_parallel_size() != 1:
        raise ValueError('Solution scoring expects a single actor rank')
    with engine.eval_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        model = engine.module
        for i, p, y in tasks:
            if not p or not y or len(p) + len(y) > model.config.max_position_embeddings:
                raise ValueError('Solution scoring cannot truncate prompts or actions')
            ids = torch.tensor([p + y], device='cuda')
            positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
            # Last n+1 hidden states predict the n actions and the unused next token.
            logits = model(
                input_ids=ids, position_ids=positions, use_cache=False, logits_to_keep=len(y) + 1
            ).logits
            scores = logits[0, -len(y) - 1 : -1]
            lp = torch.cat(
                [
                    -torch.nn.functional.cross_entropy(chunk.float(), labels, reduction='none')
                    for chunk, labels in zip(scores.split(512), ids[0, len(p) :].split(512), strict=True)
                ]
            )
            if len(lp) != len(y) or not torch.isfinite(lp).all():
                raise ValueError('Missing or non-finite solution scores')
            result[i] = lp.cpu()
            del scores, logits
    return result


def solution_advantage(a, b, rule):
    """Detached action-level constraints on already aligned student spans."""
    if rule in ('solution_soft_vote', 'solution_weighted_vote'):
        # tanh(d/2) = (exp(d) - 1) / (exp(d) + 1). Each source casts one
        # bounded vote relative to the unconditioned student, with equal weight.
        return 0.5 * (torch.tanh(0.5 * a) + torch.tanh(0.5 * b))
    if rule in ('solution_control', 'solution_reverse'):
        return a - b
    if rule in ('solution_discount', 'solution_reference_discount'):
        return a - torch.minimum(a.abs(), (-b).clamp_min(0))
    if rule in ('solution_median', 'solution_retained', 'solution_bounded', 'solution_weighted_positive',
                'solution_mixed_opd', 'solution_opd_plus'):
        projected = torch.clamp(a, min=b.clamp_max(0), max=b.clamp_min(0))
        if rule == 'solution_opd_plus':
            return a + projected
        return (a + projected) * 0.5 if rule == 'solution_bounded' else projected
    mean = (a + b) * 0.5
    if rule in ('solution_residual', 'solution_sum'):
        return torch.where(a * mean > 0, a + b, 0.0)
    if rule == 'solution_half':
        return torch.where(a * mean > 0, mean, 0.0)
    if rule == 'solution_mean':
        return mean
    raise ValueError('Unknown solution rule')


@torch.no_grad()
def route_solutions(batch, rows, scored, conditional, rule):
    from steer_opd.training.dynamic_sv import apply_v61_srpo_routing
    from steer_opd.training.losses import _span_means

    tensors = batch.batch
    old = tensors['old_log_probs']
    raw = tensors['advantages']
    # The historical solution_discount uses SRPO after scoring. This variant
    # instead keeps vanilla's full mask and normalizer, including valid prefixes.
    residual = rule in ('solution_residual', 'solution_retained', 'solution_bounded',
                        'solution_opd_plus', 'solution_reference_discount')
    modified = 0
    rescored = 0
    for i, (r, reply) in enumerate(zip(rows, scored, strict=True)):
        if i not in conditional:
            if r['sv_student_negative'] and not residual and rule != 'solution_control':
                tensors['response_mask'][i].zero_()
                raw[i].zero_()
            continue
        plan = reply['alignment']
        lp = conditional[i]
        if (
            not r['sv_student_negative']
            or lp.shape != (len(r['token_ids']),)
            or plan['source_token_ids'] != r['token_ids']
        ):
            raise ValueError('Mismatched conditional student scores')
        n = len(lp)

        def span(x):
            return _span_means(plan, x, 'student', torch.zeros_like(raw[i, :n]))

        b = span(lp) - span(old[i, :n])
        mask = tensors['response_mask'][i, :n].bool()
        adv = solution_advantage(raw[i, :n], b, rule)
        if not torch.isfinite(adv[mask]).all():
            raise ValueError('Non-finite solution advantages')
        if residual:
            modified += int(((raw[i, :n] != adv) & mask).sum())
            rescored += int(mask.sum())
        raw[i, :n] = adv.masked_fill(~mask, 0)
    if residual:
        positive_tokens = 0
        if rule == 'solution_opd_plus':
            # Keep vanilla's mask and normalizer, including on mixed successes.
            sizes = Counter(r['question_id'] for r in rows)
            wins = Counter(r['question_id'] for r in rows if r['sv_student_positive'])
            for i, r in enumerate(rows):
                q = r['question_id']
                if not r['sv_student_positive'] or wins[q] == sizes[q]:
                    continue
                active = tensors['response_mask'][i].bool()
                raw[i, active] += 2.0 * (1 - wins[q] / sizes[q])
                positive_tokens += int(active.sum())
        for name in ('returns', 'token_level_scores', 'token_level_rewards'):
            tensors[name] = raw.clone()
        stats = dict(total_valid_tokens=int(tensors['response_mask'].sum()),
                     rescored_trajectories=len(conditional))
        if rule != 'solution_residual':
            stats.update(rescored_tokens=rescored, modified_tokens=modified)
        if rule == 'solution_opd_plus':
            stats['positive_bonus_tokens'] = positive_tokens
        return stats
    stats = apply_v61_srpo_routing(batch, rows, lambda_grpo=2.0, denom_ref=40000)
    if rule == 'solution_mixed_opd':
        # Change only mixed-group successes. In particular, unaligned EOS
        # actions retain zero teacher signal, with the same SRPO denominator.
        pos = torch.tensor([r['sv_student_positive'] for r in rows], device=raw.device)
        selected = pos[:, None] & tensors['response_mask'].bool()
        scores = raw[selected] * min(1., stats['total_valid_tokens'] / 40000)
        if not torch.isfinite(scores).all():
            raise ValueError('Non-finite OPD score on a mixed-group success')
        for name in ('advantages', 'returns', 'token_level_scores', 'token_level_rewards'):
            tensors[name][selected] = scores
        stats['mixed_opd_tokens'] = int(selected.sum())
        stats['mixed_opd_sum'] = float(scores.sum())
    if rule in ('solution_weighted_positive', 'solution_weighted_vote'):
        # SRPO replaces the advantage tensor. The original positive entries
        # of raw still hold the aligned teacher minus student log likelihood.
        pos = torch.tensor([r['sv_student_positive'] for r in rows], device=raw.device)
        valid = pos[:, None] & tensors['response_mask'].bool()
        factors = raw[valid].clamp_max(0).exp()
        if not torch.isfinite(factors).all():
            raise ValueError('Non-finite teacher support for verified actions')
        for name in ('advantages', 'returns', 'token_level_scores', 'token_level_rewards'):
            tensors[name][valid] *= factors
        stats['positive_weight_sum'] = float(factors.sum())
        stats['positive_downweighted'] = int((factors < 1).sum())
    return stats
