"""Recompute leave-question-out offsets and compare to both frozen update packets."""
from collections import defaultdict
from statistics import fmean

import torch
from v77_stage import BASE, MODELS, TRAIN, read, save, sha, tokenizer
from v78_stage import first, online_scores, outcome


def check(k, step):
    folder = BASE/k/"u77_residual"
    path = folder/f"step{step}.pt"
    data = torch.load(path, weights_only=True, map_location="cpu")
    rows = data["rows"]
    if step == 1:
        original, flags, g, denom, scores = first(k)
        assert rows == original
    else:
        flags = read(folder/"grades2.json")["flags"]
        g, denom = outcome(flags, rows)
        questions = {q["id"]: q["question"] for q in read(TRAIN)[32:64]}
        rr = [dict(r, question=questions[q]) for r, (q, _, _) in zip(rows, flags, strict=True)]
        scores = online_scores(folder, rr, flags, tokenizer(MODELS[k]))
    assert denom == data["denominator"]
    pool = defaultdict(lambda: defaultdict(list))
    work = []
    flips, bound_error = 0, 0.
    for (q, correct, wrong), r, a, reward, update in zip(
            flags, rows, scores, g, data["weights"], strict=True):
        if not (correct or wrong):
            assert not update.any()
            continue
        n = min(8192, len(a)-1)
        assert torch.equal(update[n:], reward[n:])
        x = 2*torch.tanh(a[:n]/2)
        y = update[:n]-reward[:n]
        flips += int(((x+reward[:n])*update[:n] < 0).sum())
        for j, s, z in zip(r["token_ids"][:n], x.tolist(), y.tolist(), strict=True):
            pool[j][q].append(s)
            work.append((j, q, s, z))
    # These frozen Granite and Qwen batches have no invalid byte spans in the body.
    by_q = {j: {q: fmean(vals) for q, vals in bucket.items()} for j, bucket in pool.items()}
    expected = {(j, q): fmean([0.] + [v for other, v in bucket.items() if other != q])
                for j, bucket in by_q.items() for q in bucket}
    residual, raw = [], []
    for j, q, x, observed in work:
        z = x-expected[j, q]
        bound_error = max(bound_error, abs(observed-z))
        raw.append(x)
        residual.append(observed)
    if bound_error > 1e-6:
        raise ValueError(f"Unexpected residual at {k}/{step}: {bound_error}")
    report = dict(packet=sha(path), positions=len(work), mean_before=fmean(raw), mean_after=fmean(residual),
                  max_error=bound_error, sign_flips=flips,
                  energy_before=sum(x*x for x in raw), energy_after=sum(x*x for x in residual))
    save(folder/f"residual_audit{step}.json", report)
    print(k, step, report, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for k in ("granite", "qwen"):
        for step in (1, 2):
            check(k, step)
