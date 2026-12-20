"""Verify both updates of the V7.7 style by gradient panel, then export one scorecard."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path

import torch

from v77_eval import grade, summary
from v77_report import audit, decision
from v77_stage import BASE, BRANCH_RULES, CACHE, GRID, activate_verl, bound, read, save, sha


STUDENTS = ("qwen", "deepseek", "granite", "olmo")
CONTROLS = ("initial", "vanilla", "grpo")


def verify_geometry(receipt, merge):
    """Reconstruct W in a 2D basis with P along the first axis, independent of the trainer."""
    info = receipt["projection"]
    assert info["merge"] == merge
    p, w = info["positive_norm"], info["wrong_norm"]
    assert p > 0 and w > 0
    x = info["inner"] / p
    y = math.sqrt(max(0., w**2 - x**2))
    adj = max(0., -x) if merge in ("project", "both") else 0.
    u = math.hypot(x + adj, y)
    scale = p / u if merge in ("balance", "both") and u > p else 1.
    vals = dict(cosine=x/w, ratio=w/p, after_ratio=u*scale/p, before_K=1+x/p,
                after_K=1+(x+adj)*scale/p, scale=scale, correction=adj/p)
    for key, val in vals.items():
        assert math.isclose(val, info[key], abs_tol=1e-9), (key, val, info[key])
    total = math.hypot(p + (x+adj)*scale, y*scale)
    assert math.isclose(receipt["norm"], total, rel_tol=1e-4)
    return dict(**vals, projected=adj > 0, capped=scale < 1)


def verify_signals(flags, task, signals, style):
    wins = Counter(q for q, correct, _ in flags if correct)
    assert len(flags) == 128 and set(Counter(q for q, _, _ in flags).values()) == {4}
    assert task["denominator"] == max(40000, signals["n"])
    if "positive" in task:
        assert task["positive"] == [good for q, good, bad in flags]
    counts = Counter()
    for (q, good, bad), row, p, a, b, weight in zip(
            flags, task["rows"], signals["pos"], signals["a"], signals["b"], task["weights"], strict=True):
        assert not (good and bad)
        assert weight.shape == p.shape == a.shape == b.shape == (len(row["token_ids"]),)
        assert all(torch.isfinite(t).all() for t in (p, a, b, weight))
        assert torch.all(p == (2 * (1 - wins[q]/4) if good else 0))
        if bad:
            counts["wrong"] += 1
            assert not p.any()
            if style == "med":
                expected = torch.stack((torch.zeros_like(a), a, b)).median(dim=0).values
            elif style in ("instant", "consensus"):
                m = torch.zeros_like(a)
                if style == "consensus":
                    m = torch.stack((m, a, b)).median(dim=0).values
                # Factor out the larger score. Exponentials are at most one.
                largest = torch.maximum(m, a).double()
                expected = largest + (.9*(m-largest).exp() + .1*(a-largest).exp()).log()
                assert not weight[a == 0].any()
            else:
                assert style == "exp"
                expected = a.double() * (1 - torch.exp(-b.double().abs()))
            torch.testing.assert_close(weight.double(), expected.double(), rtol=2e-6, atol=1e-7)
            assert (weight.abs() <= a.abs()).all() and not ((weight * a) < 0).any()
            counts["nonzero_wrong"] += int(weight.count_nonzero())
            counts["nonzero_a"] += int(a.count_nonzero())
            counts["student_ref" if wins[q] else "teacher_ref"] += 1
        else:
            counts["correct" if good else "masked"] += 1
            assert not a.any() and not b.any() and torch.equal(weight, p)
    return dict(counts)


def verify_update(k, arm, step):
    path = BASE / k / arm
    src = path.parent if step == 1 else path
    packet = path / f"step{step}.pt"
    receipt = bound(packet, path / f"update{step}.json")
    task = torch.load(packet, weights_only=True, map_location="cpu")
    signals = torch.load(src / "signals.pt", weights_only=True, map_location="cpu")
    assert task["arm"] == receipt["arm"] == arm and task["step"] == receipt["step"] == step
    assert task["lr"] == receipt["lr"] == 1e-5
    grade_path = src / f"grades{step}.json"
    assert sha(grade_path) == task["grades"]
    if step == 1 and k in ("qwen", "granite"):
        archived = "v76_checks/controls/inputs.pt" if k == "qwen" else "transfer/granite/inputs.pt"
        assert signals["source"] == sha(CACHE / archived)
    else:
        assert signals["source"] == [sha(src / f"{name}.result.json") for name in ("student", "teacher")]
        if step == 2:
            bound(src / "student.json", src / "student.result.json", task["parent"])
            bound(src / "teacher.json", src / "teacher.result.json")
    style, merge = BRANCH_RULES[arm]
    counts = verify_signals(read(grade_path)["flags"], task, signals, style)
    if arm == "sensitivity":
        assert "merge" not in task and "projection" not in receipt
        geometry = dict(projected=False, capped=False)
        if step == 1:
            orig = read(path / "geometry.json")
            assert orig["binding"] == receipt["binding"]
            geometry.update(cosine=orig["cosine"], ratio=orig["ratio"])
    else:
        assert (task["style"], task["merge"]) == (style, merge)
        geometry = verify_geometry(receipt, merge)
    return dict(geometry=geometry, rows=counts, norm=receipt["norm"], gpu=receipt["gpu"],
                binding=receipt["binding"], signals=sha(src / "signals.pt"))


def cell(k, arm):
    report, scores = audit(k, arm)
    path = BASE / k / arm
    pilot = grade(k, arm, "pilot")
    assert len(pilot["rows"]) == 128 and summary(pilot["rows"], "pilot") == pilot["stats"]
    bound(path.parent / "pilot.json", path / "pilot.json", read(path / "update1.json")["updated_model"])
    stats = report[arm]["stats"]
    steps = [verify_update(k, arm, j) for j in (1, 2)]
    style, merge = GRID[arm]
    stronger = max(CONTROLS[:2], key=scores.get)
    gap = scores[arm] - scores[stronger]
    row = dict(student=k, style=style, merge=merge, pilot_correct=pilot["stats"]["correct"],
               pilot_stop=pilot["stats"]["stops"]["stop"], **stats["correct_suite"],
               normal=stats["stops"]["stop"], strict=stats["strict_suite"]["percent"],
               **{f"vs_{name}_pp": (scores[arm]-scores[name])/60 for name in CONTROLS},
               stronger=stronger, gap_pp=gap/60, passed=gap >= 120)
    for i, data in enumerate(steps, 1):
        for key in ("cosine", "ratio", "projected", "capped"):
            row[f"{key}_{i}"] = data["geometry"].get(key)
    return report, scores, steps, row


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true", help="Audit completed cells without writing a final report")
    mode.add_argument("--started", action="store_true",
                      help="Require both updates and evaluations for every cell with an initial update receipt")
    args = parser.parse_args()
    activate_verl()
    torch.set_num_threads(2)
    cards, detail = [], {}
    for arm in GRID:
        results, scores, checks = {}, {}, {}
        for k in STUDENTS:
            if args.started and not (BASE / k / arm / "update1.json").exists():
                continue
            if args.partial and not (BASE / k / arm / "eval_grades.json").exists():
                continue
            results[k], scores[k], checks[k], row = cell(k, arm)
            print(k, arm, round(row["percent"], 3), round(row["gap_pp"], 3), row["passed"], flush=True)
            cards.append(row)
        if not results:
            continue
        status = decision(scores, arm) if len(results) == 4 else None
        detail[arm] = dict(outcome=status, results=results, checks=checks)
        if status:
            print(arm, status["students"])
    if not args.partial:
        if not cards:
            raise ValueError("No completed runs")
        if not args.started:
            assert len(cards) == 32 and len(detail) == 8
        suffix = f"_started_{len(cards)}" if args.started else ""
        save(BASE / f"grid/audit{suffix}.json", detail)
        csv_path = Path(__file__).parent / f"figures/motivation_DAPO/v77_grid{suffix}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(cards[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()} for row in cards)


if __name__ == "__main__":
    main()
