"""Audit periodic tails on retokenized, length-capped student responses."""

import csv
import json
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from p1_summary import OUT


def periodic_tail(tokens):
    """Find the shortest exact period covering >=3 cycles and >=512 final tokens."""
    rev = tokens[::-1]
    n = len(rev)
    for p in range(1, n // 3 + 1):
        if rev[p] != rev[0] or rev[: 2 * p] != rev[p : 3 * p]:
            continue
        length = 3 * p
        while length < n and rev[length] == rev[length - p]:
            length += 1
        if length >= 512:
            return p, length
    return 0, 0


def main():
    root = Path(__file__).resolve().parents[2]
    tok = Tokenizer.from_file(str(root / "assets/models/Qwen3-4B/tokenizer.json"))
    source = json.loads((OUT / "student.json").read_text())["rows"]
    rows = []
    for r in source:
        if r["finish"] != "length":
            continue
        ids = tok.encode(r["text"], add_special_tokens=False).ids
        period, tail = periodic_tail(ids)
        rows.append(
            dict(
                id=r["id"],
                seed=r["seed"],
                generated=r["length"],
                encoded=len(ids),
                period=period,
                tail=tail,
            )
        )
    with (OUT / "tails.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "seed", "generated", "encoded", "period", "tail"]
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for name, selected in [
        ("all", rows),
        ("same_length", [r for r in rows if r["generated"] == r["encoded"]]),
    ]:
        long = [r for r in selected if r["period"] > 64]
        summary[name] = dict(
            capped=len(selected),
            short_period=sum(0 < r["period"] <= 64 for r in selected),
            long_period=len(long),
            questions=len({r["id"] for r in long}),
            median_tail=median(r["tail"] for r in long) if long else None,
            tail_tokens=sum(r["tail"] for r in long),
            total_tokens=sum(r["encoded"] for r in selected),
        )
    (OUT / "tails.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
