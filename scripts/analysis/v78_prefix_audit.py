"""Within-question discrimination at early and late student prefixes."""
from collections import defaultdict
from itertools import product
import re

import numpy as np

from v77_stage import BASE, TEACHER, bound, read, save, sha, tokenizer
from v78_probe import support
from v78_stage import teacher_id


def paired(values):
    """Give each mixed question one vote, regardless of how many pairs it contributes."""
    margins, auc, flat = [], [], []
    for wrong, correct in values.values():
        if not (wrong and correct):
            continue
        d = np.array([x-y for x, y in product(correct, wrong)])
        margins.append(float(d.mean()))
        auc.append(float(((d > 0) + .5*(d == 0)).mean()))
        flat.extend(d)
    if not margins:
        return dict(n=0, pairs=0)
    return dict(n=len(margins), pairs=len(flat), wins=int(sum(v > 0 for v in flat)),
                ties=int(sum(v == 0 for v in flat)), mean_margin=float(np.mean(margins)),
                median_margin=float(np.median(margins)), auc=float(np.mean(auc)))


def inspect(task, flags, scores, tok):
    by_time = {key: defaultdict(lambda: [[], []])
               for key in ("half", "half_without_numbers", "penultimate", "last", "last_gain")}
    for base, meta in task["layout"].items():
        q = meta["question"]
        for idx, spans in meta["rows"].items():
            name, good, bad = flags[int(idx)]
            assert q == name and good != bad
            if not spans:
                continue
            vs = [support(scores[s]) for _, s in spans]
            by_time["last"][q][int(good)].append(vs[-1])
            if len(vs) < 2:
                continue
            by_time["penultimate"][q][int(good)].append(vs[-2])
            by_time["last_gain"][q][int(good)].append(vs[-1]-vs[-2])
            # floor(n/2) uses the first third for n=3, and excludes a single final segment.
            j = len(vs)//2 - 1
            by_time["half"][q][int(good)].append(vs[j])
            prompt = tok.decode(task["inputs"][spans[j][1]]["p"], skip_special_tokens=False)
            work = prompt.split("Student work so far, which may contain mistakes\n", 1)[1].rsplit(
                "\n\nGiven the problem and the work so far", 1)[0]
            nums = set(re.findall(r"(?<!\d)[+-]?\d+(?!\d)", work))
            if not (nums & set(meta["values"])):
                by_time["half_without_numbers"][q][int(good)].append(vs[j])
    return {key: paired(v) for key, v in by_time.items()}


if __name__ == "__main__":
    tok = tokenizer(TEACHER)
    for k, step in product(("granite", "qwen"), (1, 2)):
        folder = BASE / k / "u78_d"
        src = folder / f"probe{step}.json"
        result = src.with_suffix(".result.json")
        if not result.is_file():
            continue
        flags = read((folder if step == 2 else folder.parent)/f"grades{step}.json")["flags"]
        report = inspect(read(src), flags, bound(src, result, teacher_id())["scores"], tok)
        save(folder/f"prefix_audit{step}.json", dict(source=sha(result), report=report))
        print(k, step, report)
