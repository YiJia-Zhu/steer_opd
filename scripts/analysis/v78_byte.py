"""Frozen coarsening of the existing 16-way JS, without any new teacher scores."""
from collections import Counter
import math

import torch

from v77_stage import BASE, MODELS, ByteLevelCodec, read, save, sha, tokenizer
from v78_js_mass import directions
from v78_standardize import audit


def grouped(student, teacher, groups):
    """Negative logit gradient of half JS on groups, and per-row conditional JS.

    Differentiate through the sum within the group. The raw probability of the
    original candidate set is a detached multiplier, as in u78_half.
    """
    if (student.ndim != 2 or student.shape != teacher.shape or groups.shape != student.shape
            or not torch.isfinite(student).all() or not torch.isfinite(teacher).all()
            or groups.min() < 0):
        raise ValueError("Invalid inputs for grouped JS")
    s = student.double()
    lp, lq = s.log_softmax(-1), teacher.double().log_softmax(-1)
    same = groups.unsqueeze(1) == groups.unsqueeze(2)

    def marginal(logp):
        return logp.unsqueeze(1).masked_fill(~same, -torch.inf).logsumexp(-1)

    a, b = marginal(lp), marginal(lq)
    mix = torch.logaddexp(a, b) - math.log(2.)
    p, q = lp.exp(), lq.exp()
    change = mix - a
    d = p * (change-(p*change).sum(-1, keepdim=True))
    js = .5*(p*(a-mix) + q*(b-mix)).sum(-1)
    return .25*s.logsumexp(-1, keepdim=True).exp()*d, js


def prefix_ids(codec, width):
    if width <= 0:
        raise ValueError("Prefix length must be positive")
    lookup = [-1]*codec.support_size
    seen = {}
    for i, raw in codec.raw.items():
        if raw and i not in codec.special and i not in codec.eos:
            lookup[i] = seen.setdefault(raw[:width], len(seen))
    return torch.tensor(lookup)


def diagnose(k):
    codec = ByteLevelCodec(tokenizer(MODELS[k]))
    first, two = [prefix_ids(codec, w) for w in (1, 2)]
    generator = torch.Generator().manual_seed(42)
    records = []
    pairs = Counter()

    def variants(s, t, ids):
        # The null has exactly the same group cardinalities per row as first.
        order = torch.rand(ids.shape, generator=generator).argsort(-1)
        result, stats = {}, []
        for name, groups in (("half", ids), ("first", first[ids]), ("two", two[ids]),
                             ("permuted", first[ids].gather(1, order))):
            update, js = grouped(s, t, groups)
            result[name] = update
            stats.append(js)
        torch.testing.assert_close(result["half"], .5*directions(s, t)[0], atol=1.e-12, rtol=1.e-10)
        if (stats[1] > stats[2]+1.e-12).any() or (stats[2] > stats[0]+1.e-12).any():
            raise ValueError("JS increased under coarsening")
        sp, tp = s.argmax(-1), t.argmax(-1)
        left, right = (ids.gather(1, ind[:, None]).flatten() for ind in (sp, tp))
        unique = ((s == s.max(-1, keepdim=True).values).sum(1) == 1) & (
            (t == t.max(-1, keepdim=True).values).sum(1) == 1)
        disagree = unique & (left != right)
        for x, y in zip(left[disagree].tolist(), right[disagree].tolist(), strict=True):
            u, v = codec.raw[x], codec.raw[y]
            if u[:1] == v[:1]:
                pairs["space"] += int(u[:1] == b" ")
                pairs["prefix"] += int(u.startswith(v) or v.startswith(u))
                pairs["only_space"] += int(u[:1] == b" " and u[1:2] != v[1:2])
        records.append(torch.column_stack([s.exp().sum(1), *stats, disagree,
                                           disagree & (first[left] == first[right]),
                                           disagree & (two[left] == two[right])]))
        return result

    audit(k, variants_for=variants, use_ids=True, output="prefix_groups1.json")
    root = BASE/k/"u78_half"
    ref = read(root/"prefix_groups1.json")
    mass, full, one, two_js, control, diff, common1, common2 = torch.cat(records).T
    summary = dict(packet=sha(root/"step1.pt"), n=len(mass), disjoint_unique=int(diff.sum()),
                   same_first=int(common1.sum()), same_two=int(common2.sum()),
                   ratios=[float((mass@y)/(mass@full)) for y in (one, two_js, control)])
    assert summary["packet"] == ref["binding"]
    save(root/"prefix_ratios1.json", summary)
    save(root/"prefix_pairs1.json", dict(packet=summary["packet"], counts=dict(pairs)))
    print(k, summary, dict(pairs), flush=True)
    for name, entry in ref["report"].items():
        print(name, round(entry["cosine"], 4), round(entry["factor"], 4),
              {key: round(r["mean" if key != "style" else "magnitude"]*1000, 3)
               for key, r in entry["marks"].items()}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for key in MODELS:
        diagnose(key)
