"""Replay the bounded teacher on the frozen training responses only."""
from bisect import bisect_right
from collections import Counter

import torch
from v77_annotations import calculations, layout
from v77_stage import BASE, DEST, TRAIN, MODELS, ByteLevelCodec, read, save, tokenizer
from v78_stage import first, bounded


def audit(k):
    rows, flags, g, denom, scores = first(k)
    src = read(DEST / f"{k}_text.json")
    train = read(TRAIN)[:32]
    short, full = [bounded(flags, g, scores, h) for h in (8192, 16384)]
    codec = ByteLevelCodec(tokenizer(MODELS[k]))
    stats, pieces = Counter(), Counter()
    for row, f, x, reward, w, long, a in zip(rows, flags, src, g, short, full, scores, strict=True):
        assert row["token_ids"] == x["y"] and f == [train[x["q"]]["id"], x["ok"], x["wrong"]]
        assert torch.equal(w[:8192], long[:8192]) and torch.equal(w[8192:], reward[8192:])
        assert w[-1] == long[-1] == reward[-1]
        stats["changed"] += int((w != long).sum())
        if not (f[1] or f[2]):
            assert not w.any()
            continue
        assert x["y"][-1] in codec.eos
        label = "good" if f[1] else "bad"
        stats[label+"_tokens"] += len(w)
        stats[label+"_original_nonzero"] += int((reward != 0).sum())
        mask = w * reward < 0
        stats[label+"_flips"] += int(mask.sum())
        if reward[0] <= 0:
            continue
        raw = [codec.raw[t] for t in x["y"][:-1]]
        assert b"".join(raw) == x["text"].encode()
        offsets = [0]
        for token in raw:
            offsets.append(offsets[-1]+len(token))
        for j in torch.where(mask)[0].tolist():
            pieces[raw[j].decode("utf-8", "backslashreplace")] += 1
        marks = list(layout(x["text"])) + list(calculations(x["text"]))
        if x["box"]:
            start = x["text"].rindex(x["box"])
            marks.extend((start+i, "box_digit", "box", "") for i, c in enumerate(x["box"]) if c.isdigit())
        seen = set()
        for char, semantic, _, _ in marks:
            j = bisect_right(offsets, len(x["text"][:char].encode())) - 1
            if (j, semantic) in seen:
                continue
            seen.add((j, semantic))
            stats[semantic+"_marks"] += 1
            stats[semantic+"_marks_flipped"] += int(mask[j])
    obj = dict(stats=dict(stats), common_flips=pieces.most_common(12), denominator=denom)
    save(BASE/k/"u77_h8/first_audit.json", obj)
    print(k, obj, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for student in MODELS:
        audit(student)
