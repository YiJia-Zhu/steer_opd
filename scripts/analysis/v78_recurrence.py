"""Check which losses recur across previously scored two-update runs. Diagnostic only."""
from collections import Counter

from v77_stage import BASE, read, save, sha


ARMS = ("initial", "vanilla", "grpo", "u78_half", "u78_pure", "u78_full")


def aligned(data, inputs):
    ref = data["initial"]["rows"]
    if len(ref) != 620 or len({r["q"] for r in ref[:500]}) != 500:
        raise ValueError("Invalid suite")
    for bundle in data.values():
        rows = bundle["rows"]
        if bundle["inputs"] != inputs or len(rows) != 620 or any(
                (x["q"], x["seed"]) != (y["q"], y["seed"]) for x, y in zip(rows, ref, strict=True)):
            raise ValueError("Incomparable evaluation rows")
    if len({r["q"] for r in ref[500:]}) != 30:
        raise ValueError("Wrong AIME panel")
    for i in range(500, 620, 4):
        if (len({r["q"] for r in ref[i:i+4]}) != 1
                or [r["seed"] for r in ref[i:i+4]] != [42, 43, 44, 45]):
            raise ValueError("Unmatched seeds")


def summarize(table):
    """Count strict changes in the same direction across all three JS runs."""
    sums = Counter()
    for a, v, g, h, p, f in table:
        sums["delta"] += h-a
        if max(h, p, f) < a:
            name = "all_down" if max(v, g) < a else "js_down"
        elif min(h, p, f) > a:
            name = "all_up" if min(v, g) > a else "js_up"
        else:
            name = "other"
        sums[name] += 1
        sums[name+"_net"] += h-a
    return dict(sums)


def holdout(data, field):
    """Select questions on three AIME seeds and tally the untouched fourth seed."""
    out = []
    for j in range(4):
        selected, total = [], [0]*len(ARMS)
        for i in range(500, 620, 4):
            train = [sum(r[field] for z, r in enumerate(data[a]["rows"][i:i+4]) if z != j) for a in ARMS]
            if max(train[1:]) >= train[0]:
                continue
            selected.append((i-500)//4+1)
            for c, a in enumerate(ARMS):
                total[c] += data[a]["rows"][i+j][field]
        out.append(dict(seed=42+j, selected=selected, correct=total))
    return out


def audit(k):
    root = BASE/k
    paths = {a: root/a/"eval_grades.json" for a in ARMS}
    data = {a: read(p) for a, p in paths.items()}
    inputs = sha(root/"eval.json")
    aligned(data, inputs)
    out = dict(inputs=inputs, sources={a: sha(p) for a, p in paths.items()}, order=list(ARMS))
    for field in ("correct", "strict"):
        for name, lo, hi, n in (("math", 0, 500, 1), ("aime", 500, 620, 4)):
            table = [[sum(r[field] for r in data[a]["rows"][i:i+n]) for a in ARMS]
                     for i in range(lo, hi, n)]
            report = summarize(table)
            out[field+"_"+name] = dict(table=table, report=report)
            print(k, field, name, report)
            if n == 4:
                print([(i+1, r) for i, r in enumerate(table) if max(r[3:]) < r[0] or min(r[3:]) > r[0]])
    control = {field: holdout(data, field) for field in ("correct", "strict")}
    print(k, control["correct"])
    save(root/"u78_half/recurrence_holdout.json", dict(sources=out["sources"], order=out["order"], **control))
    save(root/"u78_half/recurrence.json", out)


if __name__ == "__main__":
    for student in ("deepseek", "olmo"):
        audit(student)
