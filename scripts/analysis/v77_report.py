"""Audit two-step provenance and compare one fixed candidate across all four students."""
import argparse
import json

import torch

from v77_eval import accepted_ids, compare, grade, summary
from v77_stage import BASE, MODELS, activate_verl, bound, read, save, sha


def decision(scores, candidate):
    """Compare exact weighted counts. Fail closed for ties, missing controls or students."""
    if candidate in ("initial", "vanilla", "grpo"):
        raise ValueError("A separate candidate is required")
    if set(scores) != set(MODELS):
        raise ValueError("Incomplete student panel")
    wins = {}
    for k, panel in scores.items():
        if set(panel) != {"initial", "vanilla", "grpo", candidate}:
            raise ValueError(f"Missing control or inconsistent candidate for {k}")
        wins[k] = panel[candidate] > max(panel["initial"], panel["vanilla"])
    return dict(students=wins, passed=wins["qwen"] and sum(wins.values()) >= 3)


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
        if arm == "gate":
            route = update["gate"]
            assert route["accepted"] == (route["inner"] > 0)
            assert route["effective_denominator"] == task["dense_denominator" if route["accepted"] else "denominator"]
            if route["cosine"] is not None:
                assert abs(route["cosine"] - route["inner"]/(route["positive_norm"]*route["wrong_norm"])) < 1e-8
        if step == 2:
            assert task["parent"] == history[0]["updated_model"]
            assert history[0]["gradient_sha256"] == task["first_grad"] == update["gradient_sha256"]
            assert update["model"] == history[0]["model"] and history[0]["lr"] == update["lr"]
            batch = bound(folder.parent / "second.json", folder / "second.json", task["parent"])
            inputs = read(folder.parent / "second.json")["inputs"]
            for i, (row, gen, (p, seed)) in enumerate(zip(task["rows"], batch["rows"], inputs, strict=True)):
                assert row == {"token_ids": gen["y"], "prompt_token_ids": p}
                assert seed == 42 + i % 4
            assert len(task["rows"]) == 128
        history.append(update)
    result = bound(folder.parent / "eval.json", folder / "eval.json", history[1]["updated_model"])
    assert len(result["rows"]) == 620
    return dict(updates=history, rollout_job=batch["job"], eval_job=result["job"],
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
    args = p.parse_args()
    activate_verl()
    scores, report = {}, {}
    for k in MODELS:
        report[k], scores[k] = audit(k, args.candidate)
        print(k, scores[k])
    outcome = decision(scores, args.candidate)
    save(BASE / f"{args.candidate}_comparison.json",
         dict(candidate=args.candidate, outcome=outcome, results=report))
    print(json.dumps(outcome))


if __name__ == "__main__":
    main()
