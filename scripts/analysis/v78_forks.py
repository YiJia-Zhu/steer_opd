"""Matched first choices on a shared prompt, using only the two training batches."""
from collections import Counter, defaultdict
from itertools import combinations
import sys

import numpy as np
import torch

from v77_stage import BASE, read, save, sha
from v78_js_mass import directions


def choice(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)


def contrast(ids, student, teacher, x, y):
    if x == y or len(ids) != len(set(ids)):
        raise ValueError("Need two distinct actions and unique alternatives")
    if x not in ids or y not in ids:
        return None
    a, b = ids.index(x), ids.index(y)
    d = .5*directions(student[None], teacher[None])[0][0]
    return float(d[a]-d[b])


def audit(k, arm, step):
    root = BASE/k
    folder = root/arm
    source = root/"u78_shared" if step == 1 else folder
    packet = folder/f"step{step}.pt"
    flags = (root if step == 1 else folder)/f"grades{step}.json"
    sp, qp = (source/f"{s}{step}.pt" for s in ("support", "query"))
    job, s, q = (torch.load(p, weights_only=True, map_location="cpu") for p in (packet, sp, qp))
    assert job["arm"] == arm and job["grades"] == sha(flags)
    assert s["query"] == sha(qp) and job["support_sources"]["student"] == sha(sp)
    assert s["source"] == q["source"] and s["inputs"].keys() == job["support"].keys()
    labels = read(flags)["flags"]
    groups = defaultdict(list)
    for i, (question, good, bad) in enumerate(labels):
        if good or bad:
            groups[question].append(i)

    def at(i, j):
        if i not in s["inputs"]:
            return None
        r = s["inputs"][i]
        where = torch.where(r["pos"][:, 0] == j)[0]
        if not len(where):
            return None
        u = int(where.item())
        y = q["inputs"][i]
        assert j == job["support"][i]["positions"][u]
        assert torch.equal(r["ids"][u], job["support"][i]["ids"][u])
        return (y["p"]+y["y"][:int(r["pos"][u, 1])], r["ids"][u].tolist(),
                r["lp"][u], job["support"][i]["teacher"][u])

    stats = Counter()
    pairs = []
    for question, ids in groups.items():
        for a, b in combinations(ids, 2):
            if labels[b][1]:
                a, b = b, a
            opposite = labels[a][1] != labels[b][1]
            rows = [job["rows"][i] for i in (a, b)]
            assert rows[0]["prompt_token_ids"] == rows[1]["prompt_token_ids"]
            x, y = (r["token_ids"] for r in rows)
            j = choice(x, y)
            stats["all"] += 1
            stats["opposite"] += int(opposite)
            if j is None:
                stats["undivided"] += 1
                continue
            u, v = at(a, j), at(b, j)
            if u is None or v is None:
                stats["one_missing" if (u is None) != (v is None) else "both_missing"] += 1
                continue
            if u[0] != v[0]:
                stats["different_teacher_prefix"] += 1
                continue
            stats["matched"] += 1
            stats["different_set"] += int(set(u[1]) != set(v[1]))
            if not opposite:
                continue
            d1, d2 = (contrast(*r[1:], x[j], y[j]) for r in (u, v))
            if d1 is None or d2 is None:
                stats["missing_choice"] += 1
                continue
            pairs.append(dict(q=question, a=a, b=b, index=j, x=x[j], y=y[j], left=d1, right=d2))
    by_q = defaultdict(list)
    for r in pairs:
        by_q[r["q"]].append((r["left"]+r["right"])/2)
    means = np.array([np.mean(x) for x in by_q.values()])
    if not len(means):
        raise ValueError("No matched choices")
    high = np.random.default_rng(42).choice(means, (10000, len(means))).mean(1)
    stats.update(usable=len(pairs), favor=sum(r["left"]+r["right"]>0 for r in pairs),
                 flip=sum(r["left"]*r["right"] < 0 for r in pairs),
                 questions=len(means), positive=int((means>0).sum()))
    result = dict(stats=dict(stats), mean=float(means.mean()), ci=np.quantile(high, [.025, .975]).tolist(),
                  median=float(np.median([r["index"] for r in pairs])))
    print(k, arm, step, result)
    save(folder/f"forks{step}.json", dict(packet=sha(packet), pairs=pairs, **result))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for item in sys.argv[1:]:
        student, name, batch = item.split("/")
        audit(student, name, int(batch))
