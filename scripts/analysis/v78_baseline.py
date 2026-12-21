"""Decompose the signed reward coefficient sum into missing comparisons and lengths."""
from collections import defaultdict
import sys

import torch

from v77_stage import BASE, read, save, sha
from v78_stage import outcome, shared_outcome


def moments(flags, lengths):
    if len(flags) != len(lengths) or not lengths or min(lengths) <= 0:
        raise ValueError("Invalid row lengths")
    by_question = defaultdict(list)
    for j, (q, good, bad) in enumerate(flags):
        if good and bad:
            raise ValueError("Ambiguous verdict")
        by_question[q].append(j)
    groups = {}
    for q, ix in by_question.items():
        if len(ix) != 4:
            raise ValueError("Incomplete group")
        valid = [j for j in ix if flags[j][1] or flags[j][2]]
        k = sum(flags[j][1] for j in valid)
        n = len(valid)
        total = sum(lengths[j] for j in valid)
        pos = sum(lengths[j] for j in valid if flags[j][1])
        b = k/max(n, 1)
        groups[q] = dict(n=n, k=k, length=total, positive=pos, missing=2*total*(b-k/4),
                         length_term=2*(pos-total*b), four=k/4, valid=b, token=pos/max(total, 1))
    return groups


def verify_token(folder, step):
    """Independently check every score, including EOS, long tails and all-invalid groups."""
    return verify_centered(folder, step, "u78_token")


def verify_centered(folder, step, arm):
    field = {"u78_token": "token", "u78_valid": "valid"}[arm]
    packet = folder/f"step{step}.pt"
    job = torch.load(packet, map_location="cpu", weights_only=True)
    grades = (folder if step == 2 else folder.parent)/f"grades{step}.json"
    flags = read(grades)["flags"]
    if job["arm"] != arm or job["step"] != step or sha(grades) != job["grades"]:
        raise ValueError("Incorrect source of centered weights")
    lengths = [len(r["token_ids"]) for r in job["rows"]]
    groups = moments(flags, lengths)
    if job["denominator"] != max(40000, sum(r["length"] for r in groups.values())):
        raise ValueError("Invalid reduction")
    sums = defaultdict(float)
    for j, ((q, good, bad), length, weight) in enumerate(zip(flags, lengths, job["weights"], strict=True)):
        expected = 2*(int(good)-groups[q][field]) if good or bad else 0.
        if (weight.shape != (length,) or weight.dtype != torch.float32 or
                not torch.equal(weight, torch.full_like(weight, expected)) or
                (not good and not bad and j in job["support"])):
            raise ValueError("Inconsistent per-token outcome reward")
        sums[q] += float(weight.double().sum()) if field == "token" else float(weight[0])
    size = "length" if field == "token" else "n"
    if any(abs(sums[q]) > 1.2e-7*groups[q][size] for q in groups):
        raise ValueError("Result weights are not centered within question")
    return max(map(abs, sums.values()))


def audit(k, arm, step):
    root = BASE/k
    folder = root/arm
    packet = folder/f"step{step}.pt"
    job = torch.load(packet, map_location="cpu", weights_only=True)
    grades = (folder if step == 2 else root)/f"grades{step}.json"
    assert job["arm"] == arm and job["step"] == step and sha(grades) == job["grades"]
    flags = read(grades)["flags"]
    original, denom = outcome(flags, job["rows"])
    assert job["denominator"] == denom
    actual, _ = shared_outcome(flags, job["rows"], arm)
    assert all(torch.equal(x, y) for x, y in zip(actual, job["weights"], strict=True))
    if arm in ("u78_token", "u78_valid"):
        verify_centered(folder, step, arm)
    lengths = [len(w) for w in original]
    groups = moments(flags, lengths)
    stats = {}
    for mode in ("four", "valid", "token"):
        x = torch.tensor([2*(int(a)-groups[q][mode]) if a or b else 0.
                          for q, a, b in flags], dtype=torch.double)
        values = torch.repeat_interleave(x, torch.tensor(lengths))
        g = torch.cat(original).double()
        if mode == "four":
            torch.testing.assert_close(values, g)
        if mode == "token":
            assert abs(float(values.sum())) < 1e-7
        assert not ((g*values < 0) | ((g == 0) & (values != 0))).any()
        norms = defaultdict(float)
        single = 0.
        for j, (q, _, _) in enumerate(flags):
            v = float(x[j])**2 * lengths[j]
            norms[q] += v
            single += v if groups[q]["n"] == groups[q]["k"] else 0.
        pos = float(values.clamp_min(0).sum())
        neg = float((-values).clamp_min(0).sum())
        energy = float(values.square().sum())
        stats[mode] = dict(positive=pos, negative=neg, net=pos-neg, energy=energy,
                           no_negative=single/energy if energy else None, peak=max(norms.values())/energy if energy else None,
                           relative=float((values-g).norm()/g.norm()) if g.any() else None,
                           changed=int((abs(values-g) > 1.e-6).sum()))
    missing = sum(r["missing"] for r in groups.values())
    length = sum(r["length_term"] for r in groups.values())
    assert abs(stats["four"]["net"]-missing-length) < 1.e-6
    assert abs(stats["valid"]["net"]-length) < 1.e-6
    save(folder/f"baseline{step}.json", dict(binding=sha(packet), missing=missing, length=length,
                                           report=stats, questions=groups))
    print(k, arm, step, "net,missing,length", [round(v, 2) for v in (stats["four"]["net"], missing, length)],
          "energy / peak / rel / no_neg", [[round(stats[m][f], 4) for f in
          ("energy", "peak", "relative", "no_negative")] for m in stats], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for arg in sys.argv[1:]:
        student, arm, step = arg.split("/")
        audit(student, arm, int(step))
