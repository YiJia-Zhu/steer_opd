"""Small checks for natural action labels and matched diagnostics, without GPUs."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
from v77_annotations import calculations, digit_offset, sibling, layout
from v77_positions import FIELDS, OUT, STEM, classify, controls, pair_stats, pool, read
from v77_forks import verified
from v77_fork_scores import summarize as summarize_forks


def test_integer_chain_labels_are_local_and_signed():
    text = "5 + 2 * 3 = 11.\n8 + 27 + 2 + 2 + 1 = 39.\n4 / 0 = 1.\n1-3=2."
    assert list(calculations(text)) == [
        (text.index("11") + 1, "valid", "calculation", "11"),
        (text.index("39"), "error", "calculation", "40"),
    ]
    assert digit_offset("123", "1234") is None
    assert digit_offset(r"12\,345", 12355) == 5
    assert list(calculations("x^3+4=7.\n2+2=4.1")) == []


def test_sibling_requires_real_normal_same_question_with_shared_content():
    r = dict(i=1, q=3, text="a **square** has")
    other = dict(i=3, q=3, text="a square has", normal=True)
    # A nearby second change falls inside the 16-character check.
    assert not list(sibling(r, [other]))
    r["text"] = "a **triangular prism with a base**"
    other["text"] = "a triangular prism with a base"
    assert list(sibling(r, [other])) == [(2, "style", "sibling", 3)]
    for alternative in (
        dict(other, q=1),
        dict(other, normal=False),
        dict(other, text="a rectangular prism with a base"),
    ):
        assert not list(sibling(r, [alternative]))
    assert any(t[2] == "heading" for t in layout("**Step 1 – Find the root**"))


def point(q=0, row=1, label="style", p=0.8, relative=0.5, score=0.0):
    return dict(q=q, row=row, label=label, p=p, relative=relative, a=score, b=-score, u=score / 2)


def test_match_only_uses_predefined_context_and_probability():
    r = point(label="error", score=-8)
    wrong_q, far_pos, far_p = point(q=2), point(relative=0.78), point(p=0.86)
    assert controls([r, wrong_q, far_pos, far_p], "error") == []
    preferred = point(p=0.82, score=10)
    pairs = controls([r, point(row=2), preferred], "error")
    assert pairs == [(r, preferred)]
    assert len(controls([r, r, preferred], "error")) == 1
    assert not controls([r, preferred], "error", caliper=0.01)
    preferred.update(a=99, b=88, u=77)
    assert controls([r, point(row=2), preferred], "error") == pairs


def test_pair_aggregation_counts_questions_once_and_preserves_ties():
    success = (point(label="error", score=-1), point())
    tie = (point(q=1, label="error"), point(q=1))
    stats = pair_stats([success] * 10 + [tie])
    assert stats["n"] == 11 and stats["questions"] == 2
    assert stats["a"] == {"0": 1.0, "1": 0.5}
    summary = pool(
        {"A": {"matched": {"error": stats}}, "B": {"matched": {"error": pair_stats([success])}}}, "error"
    )
    np.testing.assert_allclose(summary["a_b_u"], [0.75, 0.25, 0.75])
    assert summary["b_minus_u"] == pytest.approx(-0.5)


def test_grouped_classifier_keeps_shared_references_out_of_neighbors():
    # If all controls come from question 10, no independent training sample remains.
    refs = {}
    points = []
    for q in range(7):
        refs[str(q)] = ["teacher", 10]
        for label, score in [("error", -2.0), ("style", 1.0)]:
            row = dict(point(q=q, label=label, score=score), pos=1, width=1, kind="example", fmt=False)
            points.append([row[k] for k in FIELDS])
    model = {"refs": refs, "points": points}
    assert classify({"m": model}) == {}
    for q in range(7):
        refs[str(q)] = ["teacher", q + 20]
    stats = classify({"m": model})
    assert stats["ab"] == 1 and stats["p"] == 0.5
    assert stats["ab_minus_au"]["interval"] == [0, 0]


def test_fork_labels_require_local_corrections_or_preserved_content():
    c = dict(label="error", kind="calculation", detail="40")
    assert verified("deepseek", c, " = 4", "4.", "0.")
    assert not verified("deepseek", c, " = 4", "4.", "8.")
    assert not verified("deepseek", c, " = 4", "4.", "0.01")
    c = dict(label="style")
    assert verified("qwen", c, "", " **a rational number** here", " a rational number here")
    assert not verified("qwen", c, "", " **a rational number** here", " an irrational number here")


def test_published_natural_summary_preserves_fork_denominators():
    points = read(OUT / (STEM + ".json"))
    assert tuple(points["fields"]) == FIELDS
    assert sum(m["wrong"] for m in points["models"].values()) == 202
    assert points["aggregate"]["error"]["pairs"] == 44
    assert points["aggregate"]["error"]["questions"] == 17
    assert points["fusion"]["mask_hits"] == {"style": 30, "error": 0}
    forks = read(OUT / "fig_v77_natural_forks.json")
    stats = summarize_forks(forks["records"])
    assert stats == forks["stats"]
    assert stats["error_coverage"]["all"]["verified"] == [12, 17, 18]
    assert stats["style_coverage"]["all"]["verified"] == [1, 1, 2]
    assert (stats["error"]["b"]["positive"], stats["error"]["b"]["equal"]) == (10, 2)
    assert stats["style"]["n"] == 7
    assert len([r for r in forks["records"] if r["origin"] == "resample"]) == 95
    for r in forks["records"]:
        assert set(r["verified"]) <= set(r["different"])
        assert r["aligned"] == bool(r["verified"])


def test_granite_first_three_preserve_correct_row_and_missing_score():
    from v77_granite_tokens import STEM as trace_stem, check

    data = read(OUT / f"{trace_stem}.json")
    groups = check(data)
    assert [r["row"] for r in groups[""]] == [0, 1, 2]
    assert [r["row"] for r in groups["_wrong"]] == [0, 2, 5]
    assert [r["row"] for r in groups["_forks"]] == [14, 36, 65]
    first, second, third = groups[""]
    assert first["q"] == second["q"] and first["source"] == "student 1"
    assert second["kind"] == "answer" and second["prompt"]["reference"] is None
    assert second["b"] is None and second["full"]["b"] is None
    assert third["kind"] == "final" and third["source"] == "teacher"
    assert [r["center"] for r in groups[""]] == [69, 327, 378]


def test_granite_token_windows_follow_the_original_wrong_branch():
    from v77_granite_tokens import STEM as trace_stem, RADIUS, check

    traces = check(read(OUT / f"{trace_stem}.json"))["_forks"]
    audit = read(OUT / f"{STEM}.json")
    points = [dict(zip(FIELDS, p, strict=True)) for p in audit["models"]["granite"]["points"]]
    assert [r["tokens"][RADIUS] for r in traces] == [" larger", "825", "822"]
    for r in read(OUT / f"{trace_stem}.json")["rows"]:
        if r["kind"] == "answer":
            continue
        (p,) = [p for p in points if p["row"] == r["row"] and p["pos"] == r["center"]]
        assert p["label"] == r["kind"]
        for f in ("a", "b"):
            assert r[f][r["pos"].index(r["center"])] == pytest.approx(p[f])
