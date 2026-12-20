"""Compare immediate credit rules on fixed natural labels and verified one-step runs."""
import argparse
import csv
from pathlib import Path

import torch

from v77_context import diagnostics, load
from v77_eval import compare, grade
from v77_grid_report import STUDENTS, verify_signals, verify_update
from v77_stage import BASE, DEST, MIX_GRID, activate_verl, bound, read, sha


def check_panel(k):
    directory = BASE / k
    raw = read(DEST / f"{k}_text.json")
    sig = load(directory / "signals.pt")
    source = directory / "grades1.json"
    flags = read(source)["flags"]
    masks = [torch.full_like(a, bad, dtype=torch.bool) for (_, _, bad), a in zip(flags, sig["a"], strict=True)]
    rows = None
    for arm, (style, merge) in MIX_GRID.items():
        task = load(directory / arm / "step1.pt")
        assert task["arm"] == arm and (task["style"], task["merge"]) == (style, "sum")
        assert task["step"] == 1 and task["lr"] == 1e-5 and task["grades"] == sha(source)
        if rows is None:
            rows = task["rows"]
            for i, (row, src, (_, _, bad)) in enumerate(zip(rows, raw, flags, strict=True)):
                assert row["token_ids"] == src["y"] and src["i"] == i and bad == src["wrong"]
        else:
            assert task["rows"] == rows
        verify_signals(flags, task, sig, style)
        weights = task["weights"]
        labels = diagnostics(k, weights, masks, signed=True)
        w = torch.cat([v for v, (_, _, bad) in zip(weights, flags, strict=True) if bad])
        yield dict(student=k, rule=style, style_n=labels["style"]["n"], style_abs=labels["style"]["mean_abs"],
                   error_n=labels["error"]["n"], error_neg=labels["error"]["negative"],
                   error_mean=labels["error"]["mean"], correct_local_abs=labels["valid"]["mean_abs"],
                   wrong_tokens=w.numel(), below_minus_one=int((w < -1).sum()),
                   min_adv=float(w.min()), max_adv=float(w.max()), rms=float(w.square().mean().sqrt()))


def pilot_panel(k):
    directory = BASE / k
    controls = {name: grade(k, name, "pilot") for name in ("vanilla", "grpo")}
    expected = None
    for arm, (style, _) in MIX_GRID.items():
        path = directory / arm
        receipt = bound(path / "step1.pt", path / "update1.json")
        generation = bound(directory / "pilot.json", path / "pilot.json", receipt["updated_model"])
        checks = (tuple(receipt[key] for key in ("gpu", "backward_source", "optimizer_source", "model")),
                  tuple(generation[key] for key in ("sampling", "repetition", "worker", "binding")))
        if expected is None:
            expected = checks
        assert expected == checks
        geom = verify_update(k, arm, 1)["geometry"]
        assert not geom["projected"] and not geom["capped"]
        result = grade(k, arm, "pilot")
        stats = result["stats"]
        out = dict(student=k, rule=style, job=generation["job"], memory_fraction=generation["fraction"],
                   correct=stats["correct"], stopped=stats["stops"]["stop"], length=stats["length"],
                   cosine=geom["cosine"], ratio=geom["ratio"], K=geom["after_K"])
        controls.setdefault("med", result)
        for name, ref in controls.items():
            diff = compare(result["rows"], ref["rows"], "pilot")
            out[name + "_delta"] = diff["delta_pp"]
            out[name + "_low"], out[name + "_high"] = diff["ci"]
        yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", nargs="+", choices=STUDENTS)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.pilot:
        activate_verl()
    result = []
    for student in args.pilot or STUDENTS:
        offline = list(check_panel(student))
        result.extend(pilot_panel(student) if args.pilot else offline)
    for item in result:
        print(" ".join(f"{key}={val:.4g}" if isinstance(val, float) else f"{key}={val}"
                       for key, val in item.items()))
    if args.csv:
        with args.csv.open("w", newline="") as f:
            fields = list(dict.fromkeys(k for row in result for k in row))
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(result)
