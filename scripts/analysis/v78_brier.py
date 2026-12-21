"""Brier loss first variation on the student action. Cross-tokenizer spans use geometric means."""
from collections import defaultdict
from statistics import fmean
import sys

import torch

from v77_context import diagnostics, native_scores
from v77_stage import BASE, MODELS, TEACHER, ByteLevelCodec, save, sha, tokenizer
from v78_stage import first
from steer_opd.training.losses import training_alignment, _span_means, distillation_loss


def probability_gap(plan, student, teacher):
    out = distillation_loss(plan, student, teacher)
    s = _span_means(plan, student, "student", torch.zeros_like(out.advantages))
    t = _span_means(plan, teacher, "teacher", torch.zeros_like(out.advantages))
    h = (t.exp()-s.exp()).masked_fill(~out.alignment_mask, 0.)
    if not torch.isfinite(h).all() or h.abs().max() > 1.00001:
        raise ValueError("Invalid probability difference")
    return h, out


def frozen(k, rows, flags, a):
    native = native_scores(k, BASE/k, [len(z) for z in a])
    s, t = ByteLevelCodec(tokenizer(MODELS[k])), ByteLevelCodec(tokenizer(TEACHER))
    values, masks = [], []
    for row, (_, good, bad), (lp, tp), x in zip(rows, flags, native, a, strict=True):
        y = row["token_ids"]
        m = torch.zeros_like(x, dtype=torch.bool)
        v = torch.zeros_like(x)
        if good or bad:
            assert y[-1] in s.eos
            plan = training_alignment(y, s, t, sampled_stop_id=y[-1])
            h, raw = probability_gap(plan, lp, tp)
            n = min(8192, len(y)-1)
            m[:n] = raw.alignment_mask[:n]
            torch.testing.assert_close(raw.advantages[m], x[m], atol=3.e-6, rtol=1.e-6)
            v[m] = h[m]
        masks.append(m)
        values.append(v)
    return values, masks, [s for s, _ in native]


def audit(k):
    rows, flags, g, _, a = first(k)
    new, masks, lp = frozen(k, rows, flags, a)
    old = [(2*torch.tanh(x/2)).masked_fill(~m, 0.) for x, m in zip(a, masks, strict=True)]
    # One constant chosen only for a frozen control of total teacher coefficient energy.
    scale = float(torch.cat(new).double().norm()/torch.cat(old).double().norm())
    report = {}
    for key, values in (("original", old), ("matched", [x*scale for x in old]), ("gap", new)):
        topic = defaultdict(lambda: ([], []))
        flips = 0
        energy = 0.
        for (q, good, bad), u, v, m, r in zip(flags, lp, values, masks, g, strict=True):
            if good or bad:
                assert not v[-1] and not v[8192:].any()
                flips += int(((r+v)*r < 0).sum())
                energy += float((v[m].double()*u[m].double().expm1()).square().sum())
                topic[q][int(good)].append(float(v[m].double().mean()))
        gaps = [fmean(yes)-fmean(no) for no, yes in topic.values() if no and yes]
        marks = {label: dict(n=m["n"], negative=m["negative"], mean=m["mean"], absolute=m["mean_abs"])
                 for label, m in diagnostics(k, values, masks, signed=True).items()}
        report[key] = dict(mixed=len(gaps), higher=sum(x>0 for x in gaps), gap=fmean(gaps),
                           marks=marks, flips=flips, energy=energy)
        print(k, key, round(scale, 4), report[key]["higher"], round(fmean(gaps), 5), flips, round(energy),
              *[round(marks[s]["mean" if s == "error" else "absolute"], 5)
                for s in ("error", "valid", "style")], flush=True)
    save(BASE/k/"u77_brier/frozen1.json", dict(source=sha(BASE/k/"vanilla/step1.pt"), scale=scale, report=report))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for student in sys.argv[1:]:
        audit(student)
