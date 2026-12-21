"""Compare teacher components at fixed annotations of the first training batch."""
import argparse
from bisect import bisect_right
from collections import defaultdict

import numpy as np
import torch

from v77_annotations import calculations, layout, manual_marks
from v77_stage import BASE, DEST, MODELS, ByteLevelCodec, read, save, tokenizer, sha
from v78_stage import first


def audit(k, extra=None):
    base = BASE / k
    rows, flags, g, _, _ = first(k)
    codec = ByteLevelCodec(tokenizer(MODELS[k]))
    data = read(DEST / f"{k}_text.json")
    arms = (extra,) if extra else ("u77_h8", "u78_d", "u78_contrast")
    scores, sources = {}, {}
    for arm in arms:
        path = base / arm / "step1.pt"
        obj = torch.load(path, weights_only=True, map_location="cpu")
        assert obj["grades"] == sha(base / "grades1.json") and obj["rows"] == rows and obj["arm"] == arm
        sources[arm] = sha(path)
        scores[arm] = [w-r for w, r in zip(obj["weights"], g, strict=True)]
    inputs = read(base / "u78_contrast/contrast1.json")["inputs"]
    marks = defaultdict(list)
    total, late = {}, {}
    for arm in arms:
        total[arm] = late[arm] = 0.
    for i, (r, f) in enumerate(zip(data, flags, strict=True)):
        assert r["i"] == i and rows[i]["token_ids"] == r["y"]
        if f"{i}.0" not in inputs:
            continue
        assert f[1] or f[2]
        text = r["text"]
        pieces = [codec.raw[t] for t in r["y"][:-1]]
        assert b"".join(pieces) == text.encode()
        offsets = [0]
        for p in pieces:
            offsets.append(offsets[-1]+len(p))
        cut = len(text.split("\\boxed", 1)[0].encode())
        end = min(bisect_right(offsets, cut)-1, 8192)
        seen = set()
        for arm, col in scores.items():
            total[arm] += float(col[i][:end].double().square().sum())
            late[arm] += float(col[i][end*3//4:end].double().square().sum())
        for pos, label, source, _ in list(manual_marks(k, r)) + list(calculations(text)) + list(layout(text)):
            j = bisect_right(offsets, len(text[:pos].encode()))-1
            if j >= end or (j, label) in seen:
                continue
            seen.add((j, label))
            group = "style" if label == "style" else source+"_"+label
            marks[group].append([float(scores[arm][i][j]) for arm in arms])
    report = {}
    for arm_no, arm in enumerate(arms):
        summary = {}
        for group, values in marks.items():
            x = np.asarray(values)[:, arm_no]
            summary[group] = dict(n=len(x), negative=int((x<0).sum()), positive=int((x>0).sum()),
                                  mean=float(x.mean()), mean_abs=float(np.abs(x).mean()))
        report[arm] = dict(squared=total[arm], last_quarter=late[arm]/total[arm] if total[arm] else None,
                           marks=summary)
        print(k, arm, report[arm])
    save(base/(extra or "u78_contrast")/"marks.json", dict(sources=sources, report=report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("student", choices=MODELS)
    p.add_argument("--extra")
    torch.set_num_threads(2)
    args = p.parse_args()
    audit(args.student, args.extra)
