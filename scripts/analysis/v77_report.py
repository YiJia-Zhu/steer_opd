"""Audit two-step provenance and compare one fixed candidate across all four students."""
import argparse
from collections import Counter
from hashlib import sha256
import json

import torch

from v77_eval import accepted_ids, compare, grade, summary
from v77_stage import BASE, MODELS, activate_verl, bound, read, save, sha


def decision(scores, candidate, *, legacy=False, initial_gain=False):
    """Evaluate the archived and current thresholds without score rounding."""
    if legacy and initial_gain:
        raise ValueError("Incompatible protocols")
    if candidate in ("initial", "vanilla", "grpo"):
        raise ValueError("A separate candidate is required")
    if set(scores) != set(MODELS):
        raise ValueError("Incomplete student panel")
    margins = {}
    for k, panel in scores.items():
        if set(panel) != {"initial", "vanilla", "grpo", candidate}:
            raise ValueError(f"Missing control or inconsistent candidate for {k}")
        margins[k] = panel[candidate] - max(panel["initial"], panel["vanilla"])
    if legacy:
        wins = {k: n > 0 for k, n in margins.items()}
        return dict(students=wins, passed=wins["qwen"] and sum(wins.values()) >= 3)
    # Scores are 6*M + 25*A out of 6000, so 1 percentage point is 60 units.
    required = 2 * 60
    if initial_gain:
        limits = {k: max(p["initial"] + required, p["vanilla"] + 1) for k, p in scores.items()}
        wins = {k: p[candidate] >= limits[k] for k, p in scores.items()}
        return dict(students=wins, passed=all(wins.values()), required_initial_gain_pp=2,
                    strict_vanilla=True, minimum_numerator=limits,
                    shortfall_pp={k: max(0, limits[k] - p[candidate])/60 for k, p in scores.items()},
                    both_plus_two=decision(scores, candidate))
    wins = {k: n >= required for k, n in margins.items()}
    return dict(students=wins, passed=all(wins.values()), required_gain_pp=2,
                shortfall_pp={k: max(0, required-n)/60 for k, n in margins.items()})


def gate_coverage(task, flags, accepted):
    """Rebuild the two potential routes from outcome flags, independent of the training code."""
    sizes = Counter(q for q, _, _ in flags)
    wins = Counter(q for q, good, _ in flags if good)
    assert set(sizes.values()) == {4}
    counts = Counter()
    mass = Counter()
    active_tokens = 0
    for (q, good, bad), row, m, p, w in zip(
            flags, task["rows"], task["weights"], task["anchor"], task["wrong"], strict=True):
        assert not (good and bad)
        assert m.shape == w.shape == p.shape == (len(row["token_ids"]),)
        assert all(torch.isfinite(t).all() for t in (p, w, m))
        reward = 2 * (int(good) - wins[q]/4) if good or bad else 0.
        assert torch.all(p == max(reward, 0.))
        if reward > 0:
            assert (m > 0).all() and abs((m.double()/reward).log().mean()) < 1e-5
            counts["positive"] += 1
        else:
            assert torch.all(m == reward)
        if reward:
            active_tokens += m.numel()
        if bad:
            source = "student" if wins[q] else "teacher"
            counts[source] += 1
            if accepted and w.any():
                counts[source + "_used"] += 1
                mass[source] += float(w.double().square().sum())
            if not accepted and reward:
                counts["penalty"] += 1
        else:
            assert not w.any()
    assert task["denominator"] == max(active_tokens, 40000)
    return dict(rows=dict(counts), wrong_signal_sq=dict(mass))


def provenance(k, arm):
    folder = BASE / k / arm
    history = []
    for step in (1, 2):
        src = folder / f"step{step}.pt"
        task = torch.load(src, weights_only=True, map_location="cpu")
        update = bound(src, folder / f"update{step}.json")
        grades = (folder.parent if step == 1 else folder) / f"grades{step}.json"
        assert update["step"] == task["step"] == step and update["arm"] == task["arm"] == arm
        assert task["lr"] == update["lr"] and update["denominator"] == task["denominator"]
        assert task["grades"] == sha(grades) and update["model"] in accepted_ids(k)
        assert len(task["rows"]) == len(task["weights"]) == 128
        if step == 1:
            first_rows = sha256(json.dumps(task["rows"], sort_keys=True).encode()).hexdigest()
        if arm == "gate":
            route = update["gate"]
            assert route["accepted"] == (route["inner"] > 0)
            assert route["effective_denominator"] == task["dense_denominator" if route["accepted"] else "denominator"]
            if route["cosine"] is not None:
                assert abs(route["cosine"] - route["inner"]/(route["positive_norm"]*route["wrong_norm"])) < 1e-8
            update["coverage"] = gate_coverage(task, read(grades)["flags"], route["accepted"])
        if step == 2:
            assert task["parent"] == history[0]["updated_model"]
            assert history[0]["gradient_sha256"] == task["first_grad"] == update["gradient_sha256"]
            assert update["model"] == history[0]["model"] and history[0]["lr"] == update["lr"]
            batch = bound(folder.parent / "second.json", folder / "second.json", task["parent"])
            inputs = read(folder.parent / "second.json")["inputs"]
            for i, (row, gen, (p, seed)) in enumerate(zip(task["rows"], batch["rows"], inputs, strict=True)):
                assert row == {"token_ids": gen["y"], "prompt_token_ids": p}
                assert seed == 42 + i % 4
        history.append(update)
    result = bound(folder.parent / "eval.json", folder / "eval.json", history[1]["updated_model"])
    assert len(result["rows"]) == 620
    return dict(updates=history, first_rows=first_rows, rollout_job=batch["job"], eval_job=result["job"],
                sampling=result["sampling"], repetition=result["repetition"],
                training_sampling=batch["sampling"], training_repetition=batch["repetition"],
                training_stats=read(grades)["stats"])


def audit(k, candidate):
    arms = ["initial", "vanilla", "grpo", candidate]
    regrade = read(BASE / k / "initial/regrade.json")
    raw = {arm: grade(k, arm, "eval") for arm in arms}
    assert not regrade["differences"] and regrade["source"] == raw["initial"]["source"]
    assert len({x["inputs"] for x in raw.values()}) == 1
    meta = {a: provenance(k, a) for a in arms[1:]}
    for key in ("sampling", "repetition"):
        assert all(r[key] == r["training_" + key] == meta["vanilla"][key] for r in meta.values())
    assert len({h["lr"] for arm in meta.values() for h in arm["updates"]}) == 1
    assert len({arm["updates"][0]["model"] for arm in meta.values()}) == 1
    assert len({arm["first_rows"] for arm in meta.values()}) == 1
    assert len({h["backward_source"] for arm in meta.values() for h in arm["updates"]}) == 1
    report, scores = {}, {}
    for arm, data in raw.items():
        stats = summary(data["rows"], "eval")
        assert stats["n"] == 620 and stats == data["stats"]
        scores[arm] = stats["correct_suite"]["numerator"]
        report[arm] = dict(stats=stats, inputs=data["inputs"], source=data["source"])
        if arm != "initial":
            report[arm]["provenance"] = meta[arm]
        if arm == candidate:
            report[arm]["comparisons"] = {
                ref: {field: compare(data["rows"], raw[ref]["rows"], "eval", field)
                      for field in ("correct", "strict")} for ref in arms[:-1]}
    return report, scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("candidate")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--legacy", action="store_true", help="Reproduce the original Qwen plus two decision and archive")
    mode.add_argument("--initial-gain", action="store_true", help="Require +2 pp over step 0 and a strict vanilla win")
    args = p.parse_args()
    activate_verl()
    scores, report = {}, {}
    for k in MODELS:
        report[k], scores[k] = audit(k, args.candidate)
        print(k, scores[k])
    outcome = decision(scores, args.candidate, legacy=args.legacy, initial_gain=args.initial_gain)
    suffix = "comparison" if args.legacy else "comparison_all4_2pp"
    if args.initial_gain:
        suffix = "comparison_initial2_win"
    save(BASE / f"{args.candidate}_{suffix}.json",
         dict(candidate=args.candidate, outcome=outcome, results=report))
    print(json.dumps(outcome))


if __name__ == "__main__":
    main()
