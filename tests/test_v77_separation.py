"""Check score alignment, grouped evaluation, and the published transfer results."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
from v77_separation import (
    OUT,
    STEM,
    arithmetic,
    blocks,
    fold_ids,
    neighbors,
    per_question,
    points,
)


def test_action_order_and_score_denominator():
    data = points([-2, -3], [-1, -5], [-4, -2], [-2, -2])
    np.testing.assert_array_equal(data, [[1, -2, 0, -2], [-2, 1, 1, -3]])
    with pytest.raises(ValueError):
        points([0], [1], [0], [0])
    assert arithmetic(r"5 - 2 \times 6 + 2 \cdot 3") == -1
    with pytest.raises(ValueError):
        arithmetic("3 / 0")


def test_references_and_repeated_expressions_stay_together():
    rows = [
        dict(id=i, control=i ^ 1, expr=expr)
        for i, expr in enumerate(["u", "v", "w", "v", "a", "b", "c", "d", "f", "g", "h", "i"])
    ]
    group = blocks(rows)
    assert len(set(group)) == 5
    assert len(set(group[:4])) == 1
    fold = fold_ids(group)
    assert len(set(fold)) == 5
    np.testing.assert_array_equal(fold[::2], fold[1::2])


def test_tied_neighbors_and_macro_recall():
    x = np.array([[1], [0], [1], [1]], float)
    y = np.array([0, 0, 1, 2])
    # The k=1 boundary contains three actions. Order must not decide the vote.
    for idx in (np.arange(4), np.array([2, 3, 1, 0])):
        pred = neighbors(x[idx], y[idx], np.array([[1.0], [0.0]]), 1)
        np.testing.assert_array_equal(pred, [[1, 1], [0, 0]])
    for n in (3, 4):
        always_style = np.zeros((1, 2, n, 2), int)
        np.testing.assert_allclose(per_question(always_style), [[0.5, 1 / 3]])


def test_counts_and_transfer_diagnostics_match_the_plotted_points():
    audit = json.loads((OUT / f"{STEM}.json").read_text())
    data, stats = audit["points"], audit["stats"]
    controlled = np.array(data["controlled"])
    forks = np.array(data["forks"])
    assert controlled.shape == (220, 2, 4, 4)
    assert forks.shape == (27, 2, 4)
    assert sum(data["fork_both_digits"]) == 7
    assert (controlled[:, :, 3, 0] < 0).sum() == 17
    assert (forks[:, 1, 0] < 0).sum() == 24
    assert np.all((np.asarray(data["granite_heading"])[:, :, 0] < -1))
    for name in ("main", "k11", "k51", "student_layout_only"):
        for m in stats[name]["methods"].values():
            for cm, macro in zip(m["confusion"], m["macro_pct"], strict=True):
                cm = np.asarray(cm)
                assert cm.sum() == (1320 if name == "student_layout_only" else 1760)
                assert macro == pytest.approx(100 * (cm.diagonal() / cm.sum(1)).mean())
    ab = stats["main"]["methods"]["ab"]
    assert ab["wrong_as_math"] == [13]
    assert ab["forks_predicted_math"] == [3, 1]
    assert ab["heading_predicted_style"] == [55, 55]
