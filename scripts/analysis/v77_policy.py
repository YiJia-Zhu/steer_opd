"""Outcome-conditioned token credit for cross-tokenizer on-policy updates."""
from collections import Counter

import torch


THINK = ("deliberate",)
ARMS = ("odds", "difficulty", *THINK)


def selected(arm, reward, bad):
    """A nonzero outcome advantage, or a teacher correction on an all-fail group."""
    if arm not in ARMS:
        raise ValueError(arm)
    return bool(reward) or (arm != "odds" and bad)


def credit(arm, flags, scores):
    """Scale reward magnitude by the equal-prior odds of a teacher vs student action."""
    if arm not in ARMS:
        raise ValueError(arm)
    wins = Counter(q for q, good, bad in flags if good)
    if set(Counter(q for q, _, _ in flags).values()) != {4}:
        raise ValueError("Expected four samples per problem")
    weights, n = [], 0
    for (q, good, bad), a in zip(flags, scores, strict=True):
        if good and bad or a.ndim != 1 or a.numel() == 0 or not torch.isfinite(a).all():
            raise ValueError("Invalid row or teacher score")
        reward = 2 * (int(good) - wins[q] / 4) if good or bad else 0.
        # A verified terminal event is native to the student. A matching
        # literal marker need not play the same role in the teacher template.
        w = torch.zeros_like(a)
        if selected(arm, reward, bad):
            if arm == "odds" or good:
                w[:-1] = 2 * reward * torch.sigmoid(a[:-1] if good else -a[:-1])
            else:
                w[:-1] = reward + 2 * (1 - wins[q]/4) * torch.tanh(a[:-1]/2)
            w[-1] = reward
            n += a.numel()
        weights.append(w)
    return weights, max(40000, n)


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
    w, denom = credit(arm, flags, scores)
    if arm == "odds":
        assert denom == g["denominator"]
        assert all((x*y >= 0).all() for x, y in zip(w, g["weights"], strict=True))
    else:
        odds, _ = credit("odds", flags, scores)
        assert all(bad or torch.equal(x, y) for (_, _, bad), x, y in zip(flags, w, odds, strict=True))
    packet(k, v["rows"], arm, w, denom, lr=v["lr"])
