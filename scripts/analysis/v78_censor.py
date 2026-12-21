"""Quantify lost teacher prefixes and contrast competing choices at their first split."""
from collections import Counter, defaultdict
from statistics import mean

import torch
from steer_opd.compass_alignment import align_response
from v77_stage import BASE, MODELS, TEACHER, ByteLevelCodec, read, save, sha, tokenizer
from v78_forks import choice, contrast
from v78_support import slots


def repeated(y, starts, width=8):
    """Flag a position if its *preceding* n-gram already occurred in this response."""
    if width < 1 or any(j < 0 or j >= len(y) for j in starts):
        raise ValueError("Bad prefix range")
    seen = set()
    n = 0
    for j in range(width, max(starts, default=0)+1):
        key = tuple(y[j-width:j])
        n += int(j in starts and key in seen)
        seen.add(key)
    return n


def audit(k, step, teacher):
    root = BASE/k
    folder = root/"u78_half"
    source = root/"u78_shared" if step == 1 else folder
    path = folder/f"step{step}.pt"
    flags = (root if step == 1 else folder)/f"grades{step}.json"
    sp = source/f"support{step}.pt"
    qp = source/f"query{step}.pt"
    job, s, q = (torch.load(p, weights_only=True, map_location="cpu") for p in (path, sp, qp))
    assert job["arm"] == "u78_half" and job["step"] == step and job["grades"] == sha(flags)
    assert job["support_sources"]["student"] == sha(sp) and s["query"] == sha(qp)
    rows = job["rows"]
    labels = read(flags)["flags"]
    ys = [r["token_ids"] for r in rows]
    student = ByteLevelCodec(tokenizer(MODELS[k]))
    kept = defaultdict(list)
    missing = defaultdict(list)
    for i, (name, good, bad) in enumerate(labels):
        assert (good or bad) == (i in job["support"]) == (i in s["inputs"])
        (kept if good or bad else missing)[name].append(i)
    assert set((Counter(r[0] for r in labels)).values()) == {4}
    detail = []
    groups = defaultdict(Counter)
    status = Counter()
    for i, (name, good, bad) in enumerate(labels):
        y = ys[i]
        if good or bad:
            tag = "kept"
            pos = job["support"][i]["positions"]
        else:
            tag = "missing"
            plan = align_response(y, student, {"teacher": teacher}, invalid_utf8="mask")
            extra = dict(slots(plan, 8192).tolist())
            pos = torch.tensor(list(extra), dtype=torch.long)
            for a in kept.get(name, []):
                assert rows[a]["prompt_token_ids"] == rows[i]["prompt_token_ids"]
                j = choice(ys[a], y)
                z = s["inputs"][a]
                where = torch.where(z["pos"][:, 0] == j)[0] if j is not None else []
                if j not in extra or not len(where):
                    status["no_common_position"] += 1
                    continue
                u = int(where.item())
                if q["inputs"][a]["y"][:int(z["pos"][u, 1])] != plan["native_response_ids"]["teacher"][:extra[j]]:
                    status["different_teacher_prefix"] += 1
                    continue
                col = job["support"][a]
                assert int(col["positions"][u]) == j and torch.equal(col["ids"][u], z["ids"][u])
                d = contrast(z["ids"][u].tolist(), z["lp"][u], col["teacher"][u], ys[a][j], y[j])
                if d is None:
                    status["choice_outside"] += 1
                    continue
                status["matched"] += 1
                detail.append(dict(q=name, valid=a, omitted=i, j=j, delta=d))
        for limit in (2048, 8192):
            starts = set(pos[pos < limit].tolist())
            groups[f"{tag}{limit}"].update(rows=1, n=len(starts), repeat8=repeated(y, starts),
                                           repeat32=repeated(y, starts, 32))
    by_q = defaultdict(list)
    for r in detail:
        by_q[r["q"]].append(r["delta"])
    avg = [mean(ds) for ds in by_q.values()]
    result = dict(binding=sha(path), omitted_questions=len(missing), lost_questions=len(missing.keys()-kept.keys()),
                  positions=groups, pairs=status, questions=len(avg), favor_valid=sum(x > 0 for x in avg),
                  mean_delta=mean(avg) if avg else None)
    save(folder/f"censor{step}.json", {**result, "detail": detail})
    print(k, step, result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    teacher = ByteLevelCodec(tokenizer(TEACHER))
    for key in MODELS:
        for step in (1, 2):
            audit(key, step, teacher)
