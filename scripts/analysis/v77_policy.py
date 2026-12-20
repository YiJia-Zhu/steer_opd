"""Outcome-conditioned token credit for cross-tokenizer on-policy updates."""
from collections import Counter
import math

import torch


THINK = ("deliberate",)
CAPS = ("surprisal", "readcap")
ARMS = ("odds", "difficulty", "peer", "unresolved", "neutral", *THINK, *CAPS)


def selected(arm, reward, bad):
    """Does this response need external action log probabilities?"""
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "unresolved":
        return bad and not bool(reward)
    return bool(reward) or (arm != "odds" and bad)


def peer_score(a, b, count):
    """For a failed response only, estimate consensus weight from the other three."""
    if count not in range(4) or b.shape != a.shape or not torch.isfinite(b).all():
        raise ValueError("Bad self-read score or sibling count")
    if not count:
        return a
    m = torch.stack((torch.zeros_like(a), a, b)).median(dim=0).values
    if count == 3:
        return m
    p = count / 3
    mix = torch.logaddexp(m.double() + math.log(p), a.double() + math.log1p(-p))
    return torch.where(m == a, a, mix.to(a.dtype))


def neutral_correction(h):
    """Retain the largest equal positive and negative masses without amplification."""
    pos, neg = h.clamp_min(0), (-h).clamp_min(0)
    p, n = pos.double().sum(), neg.double().sum()
    if p == 0 or n == 0:
        return torch.zeros_like(h)
    mass = torch.minimum(p, n)
    return pos * (mass/p) - neg * (mass/n)


def floor_penalty(score, log_support):
    """Bound the cost of demotion by the student's surprisal of this action."""
    if (score.shape != log_support.shape or not torch.isfinite(log_support).all()
            or (log_support > 1.e-5).any()):
        raise ValueError("Invalid aligned student log probability")
    return torch.maximum(score, log_support.clamp_max(0))


def credit(arm, flags, scores, self_read=None, *, support=None):
    """Combine verified group outcomes and bounded action feedback."""
    if arm not in ARMS:
        raise ValueError(arm)
    if (arm == "peer") != (self_read is not None) or (self_read is not None and len(self_read) != len(flags)):
        raise ValueError("Self-read score routing mismatch")
    if (arm in CAPS) != (support is not None) or (support is not None and len(support) != len(flags)):
        raise ValueError("Student support routing mismatch")
    wins = Counter(q for q, good, bad in flags if good)
    if set(Counter(q for q, _, _ in flags).values()) != {4}:
        raise ValueError("Expected four samples per problem")
    weights, n = [], 0
    for i, ((q, good, bad), a) in enumerate(zip(flags, scores, strict=True)):
        if good and bad or a.ndim != 1 or a.numel() == 0 or not torch.isfinite(a).all():
            raise ValueError("Invalid row or teacher score")
        reward = 2 * (int(good) - wins[q] / 4) if good or bad else 0.
        # A verified terminal event is native to the student. A matching
        # literal marker need not play the same role in the teacher template.
        w = torch.zeros_like(a)
        if arm == "unresolved" and reward:
            w.fill_(reward)
            n += a.numel()
        elif selected(arm, reward, bad):
            if arm in CAPS:
                a = floor_penalty(a, support[i])
            if arm == "neutral":
                h = torch.tanh(a[:-1]/2)
                w[:-1] = reward + 2 * (1 - wins[q]/4) * neutral_correction(h)
            elif arm == "odds" or good:
                w[:-1] = 2 * reward * torch.sigmoid(a[:-1] if good else -a[:-1])
            else:
                if arm == "peer" and wins[q]:
                    a = peer_score(a, self_read[i], wins[q])
                w[:-1] = reward + 2 * (1 - wins[q]/4) * torch.tanh(a[:-1]/2)
            w[-1] = reward
            n += a.numel()
        weights.append(w)
    return weights, max(40000, n)


def first_support(k, arm, vanilla, flags):
    """Recover absolute student log probabilities from immutable common-span scores."""
    from v77_context import native_scores
    from v77_stage import BASE, MODELS, TEACHER, ByteLevelCodec, tokenizer
    from steer_opd.training.losses import _span_means, training_alignment

    assert arm in CAPS
    folder = BASE / k
    student = ByteLevelCodec(tokenizer(MODELS[k]))
    teacher = ByteLevelCodec(tokenizer(TEACHER))
    native = native_scores(k, folder, [len(a) for a in vanilla["weights"]])
    if arm == "readcap":
        sig = torch.load(folder / "signals.pt", weights_only=True, map_location="cpu")
    out = []
    for i, ((_, good, bad), a, row, (lp, tlp)) in enumerate(zip(
            flags, vanilla["weights"], vanilla["rows"], native, strict=True)):
        zero = torch.zeros_like(a)
        if not (good or bad):
            out.append(zero)
            continue
        y = row["token_ids"]
        assert y[-1] in student.eos
        plan = training_alignment(y, student, teacher, sampled_stop_id=y[-1])
        support = _span_means(plan, lp, "student", zero.clone())
        old = _span_means(plan, tlp, "teacher", zero) - support
        torch.testing.assert_close(old, a, atol=3.e-6, rtol=1.e-6)
        if bad and arm == "readcap":
            assert torch.equal(a, sig["a"][i])
            # b is the cached change in this student's log probability after reading.
            support = support + sig["b"][i]
        out.append(support)
    return out


def first(k, arm):
    from v77_stage import BASE, packet, read, sha

    root = BASE / k
    v, g = [torch.load(root / name / "step1.pt", map_location="cpu", weights_only=True)
            for name in ("vanilla", "grpo")]
    assert v["rows"] == g["rows"] and v["grades"] == g["grades"] == sha(root / "grades1.json")
    flags = read(root / "grades1.json")["flags"]
    scores = v["weights"]
    if arm in THINK:
        from v77_context import replay

        scores = replay(k, collect=True)
        assert all(x.shape == y.shape for x, y in zip(scores, v["weights"], strict=True))
    self_read = None
    if arm == "peer":
        signals = torch.load(root / "signals.pt", map_location="cpu", weights_only=True)
        assert all(not bad or torch.equal(x, y) for (_, _, bad), x, y in
                   zip(flags, scores, signals["a"], strict=True))
        self_read = signals["b"]
    support = first_support(k, arm, v, flags) if arm in CAPS else None
    w, denom = credit(arm, flags, scores, self_read, support=support)
    if arm == "peer":
        plain, old_n = credit("difficulty", flags, scores)
        assert denom == old_n
        wins = {q for q, good, _ in flags if good}
        assert all((bad and q in wins) or torch.equal(x, y) for (q, _, bad), x, y in
                   zip(flags, w, plain, strict=True))
    if arm in CAPS:
        plain, old_n = credit("difficulty", flags, scores)
        assert denom == old_n
        for x, y, z in zip(w, plain, g["weights"], strict=True):
            assert x[-1] == z[-1] and (x >= y).all() and (x <= torch.maximum(y, z)).all()
    elif arm == "neutral":
        plain, old_n = credit("difficulty", flags, scores)
        assert denom == old_n
        for x, y, z in zip(w, plain, g["weights"], strict=True):
            assert x[-1] == z[-1] and abs(float(x.double().mean()) - float(z[0])) < 1e-6
            assert ((x-z).abs() <= (y-z).abs() + 1.e-6).all()
            assert ((x-z)*(y-z) >= -1.e-6).all()
    elif arm == "unresolved":
        plain, old_n = credit("difficulty", flags, scores)
        wins = {q for q, good, _ in flags if good}
        assert denom == old_n
        for (q, _, _), x, y, z in zip(flags, w, plain, g["weights"], strict=True):
            assert torch.equal(x, z if q in wins else y)
    elif arm == "odds":
        assert denom == g["denominator"]
        assert all((x*y >= 0).all() for x, y in zip(w, g["weights"], strict=True))
    else:
        odds, _ = credit("odds", flags, scores)
        assert all(bad or torch.equal(x, y) for (_, _, bad), x, y in zip(flags, w, odds, strict=True))
    packet(k, v["rows"], arm, w, denom, lr=v["lr"])
