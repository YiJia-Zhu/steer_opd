"""Check training receipts and outcome changes against the matched FP32 RoPE run."""

import argparse
from collections import Counter
import json

import numpy as np
import torch

from v76_report import D, ROOT, read
from v76_compare import paired
from steer_opd.resumable_core import atomic_json


def routing(batch, event):
    rows = batch['rows']
    correct = Counter(r['q'] for r in rows if r['correct'])
    wrong = Counter(r['q'] for r in rows if r['wrong'])
    assert set(Counter(r['q'] for r in rows).values()) == {4}
    active = [r for r in rows if r['correct'] and correct[r['q']] < 4]
    assert event['pos_grpo_trajectories'] == len(active)
    assert event['pos_allright_skipped'] == sum(correct.values()) - len(active)
    assert event['pos_grpo_tokens'] == sum(r['length'] for r in active)
    assert event['neg_opd_trajectories'] == sum(wrong.values())
    assert event['invalid_trajectories'] == len(rows) - sum(correct.values()) - sum(wrong.values())
    assert event['total_valid_tokens'] == event['pos_grpo_tokens'] + event['neg_opd_tokens']
    return dict(
        positive_tokens=event['pos_grpo_tokens'], negative_tokens=event['neg_opd_tokens'],
        reinforced=len(active), all_correct_skipped=event['pos_allright_skipped'],
        reinforced_without_normal_wrong=sum(not wrong[r['q']] for r in active),
        no_normal_answer=len({r['q'] for r in rows} - set(correct) - set(wrong)),
    )


def first_batch(control, trial):
    with np.load(next(control.glob("*.npz"))) as a, np.load(next(trial.glob("*.npz"))) as b:
        assert set(a.files) == set(b.files)
        assert all(np.array_equal(a[k], b[k]) for k in a.files if k != "metadata_utf8")
        for i, j in zip(*[json.loads(x["metadata_utf8"].tobytes())["rows"] for x in (a, b)], strict=True):
            assert i["alignment"] == j["alignment"]
        count = len(a["source_token_ids"])
        lengths = np.diff(a['native_teacher_token_ids_offsets'])
    outcomes = read(control / "outcomes.json")
    assert outcomes == read(trial / "outcomes.json")
    left, right = [torch.load(p / "observed_logps.pt", weights_only=True, map_location="cpu")
                   for p in (control, trial)]
    parts, skipped = [], 0
    for row, n, x, y in zip(outcomes['rows'], lengths, left, right, strict=True):
        assert x.shape == (n,)
        if n and y.numel() == 0 and not row['correct'] and not row['wrong']:
            skipped += 1
            continue
        assert y.shape == x.shape
        parts.append((y.double() - x).abs())
    diff = torch.cat(parts) if parts else torch.empty(0)
    assert torch.isfinite(diff).all()
    return dict(
        identical_student_tokens=count,
        skipped_invalid=skipped,
        teacher_tokens=diff.numel(),
        teacher_mae=float(diff.mean()) if diff.numel() else None,
        teacher_max=float(diff.max()) if diff.numel() else None,
        teacher_exact=int((diff == 0).sum()),
    )


def second_batch(control, trial):
    a, b = [read(p / "outcomes.json")["rows"] for p in (control, trial)]

    # Workers may repack the batch by length. The scorer records no original seed per row.
    def counts(rows):
        assert len(rows) == 128 and set(Counter(x["q"] for x in rows).values()) == {4}
        return {q: sum(r["correct"] for r in rows if r["q"] == q) for q in sorted({r["q"] for r in rows})}

    assert {(x["q"], x["gold"]) for x in a} == {(x["q"], x["gold"]) for x in b}
    left, right = counts(a), counts(b)
    groups = {q: right[q] - left[q] for q in left}
    d = np.array(list(groups.values())) / 4
    return dict(
        **paired([d], np.random.default_rng(42)),
        by_question=groups,
        mean_var_pp2=float((100 * d).var(ddof=1) / len(d)),
        better=int((d > 0).sum()),
        worse=int((d < 0).sum()),
        correct=[sum(r["correct"] for r in z) for z in (a, b)],
        valid=[sum(r["eos"] for r in z) for z in (a, b)],
    )


def check(name):
    (run,) = ROOT.glob(
        f"outputs/step_4_train/ablation/*/*/shared/quick_dapo_tpass_{name}_step2_*rope32_shared60"
    )
    plan = read(run / "metadata/plan.json")
    assert plan["v7_pool"] == {"v76g": "solution_reverse", "v76null": "solution_control"}[name]
    events = [json.loads(t) for t in (run / "logs/training_events.jsonl").read_text().splitlines()]
    scores = [e for e in events if e["event"] == "solution_stats"]
    results = {}
    base = D.parent / "v7"
    inputs = read(D / "replay_check.json")["control_inputs" if name == "v76null" else "inputs"]
    assert scores and all(scores[0][k] == v for k, v in inputs.items())
    for step, item in enumerate(scores, 1):
        control, trial = [base / f"corrected_{m}_{step}" for m in ("vanilla", name)]
        assert step == item["step"]
        rows = read(trial / "outcomes.json")["rows"]
        wins = Counter(row["q"] for row in rows if row["correct"])
        sources = Counter(("student" if wins[row["q"]] else "teacher") for row in rows if row["wrong"])
        assert not item["skipped"] and item["sources"] == dict(sources)
        results[str(step)] = dict(
            event=item, paired=(first_batch if step == 1 else second_batch)(control, trial)
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["v76g", "v76null"])
    args = p.parse_args()
    audits = check(args.name)
    atomic_json(D / f"{args.name}_training.json", audits)
    for step, result in audits.items():
        print(step, {k: v for k, v in result["paired"].items() if k != "by_question"})
