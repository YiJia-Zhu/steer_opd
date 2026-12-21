"""Measure how much of the sampled update could be affected by non-1:1 alignments."""
import torch

from v77_stage import BASE, TEACHER, MODELS, ByteLevelCodec, tokenizer, save, sha
from v78_stage import first


def span_masks(plan, n):
    types = torch.full((n,), -1, dtype=torch.int8)
    for unit in plan["units"]:
        if not unit["valid"]:
            continue
        a, b = unit["ranges"]["student"]
        c, d = unit["ranges"]["teacher"]
        types[a:b] = int(b-a != 1)+2*int(d-c != 1)
    return types


def audit(k, teacher):
    from steer_opd.training.losses import training_alignment
    student = ByteLevelCodec(tokenizer(MODELS[k]))
    rows, flags, rewards, _, a = first(k)
    groups = []
    for row, (_, good, bad), g, lp in zip(rows, flags, rewards, a, strict=True):
        if not (good or bad):
            continue
        y = row["token_ids"]
        assert y[-1] in student.eos
        plan = training_alignment(y, student, teacher, sampled_stop_id=y[-1])
        code = span_masks(plan, len(y))
        n = min(8192, len(y)-1)
        groups.append((code[:n], lp[:n], g[:n]))
    code, lp, g = (torch.cat(v) for v in zip(*groups, strict=True))
    assert not lp[code < 0].any()
    signal = 2*torch.tanh(lp.double()/2)
    neg = (-signal).clamp_min(0)
    flips = ((g > 0) & (signal+g < 0))
    summary = {}
    for idx, name in enumerate(("strict", "many_to_one", "one_to_many", "many_to_many")):
        m = code == idx
        summary[name] = dict(tokens=int(m.sum()), negative=float(neg[m].sum()),
                             energy=float(signal[m].square().sum()), flips=int(flips[m].sum()),
                             raw_energy=float(lp[m].double().square().sum()))
    summary["unscored"] = int((code < 0).sum())
    print(k, summary, flush=True)
    save(BASE/k/"u77_h8/span_audit.json", dict(source=sha(BASE/k/"vanilla/step1.pt"), groups=summary))


if __name__ == "__main__":
    torch.set_num_threads(2)
    teacher = ByteLevelCodec(tokenizer(TEACHER))
    for student in MODELS:
        audit(student, teacher)
