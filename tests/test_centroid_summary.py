"""Geometry, equal question weights and paired evaluation of teacher centroids."""

from pathlib import Path
import numpy as np
import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts/analysis")
    )
    import centroid_summary

    return centroid_summary


def test_axis_coordinate(api):
    s, t = np.diag([2.0, 3.0])
    assert api.geometry(s, s, t)["position"] == pytest.approx(1)
    assert api.geometry(t, s, t)["raw_position"] == pytest.approx(0)
    assert api.geometry((s + t) / 2, s, t)["raw_position"] == pytest.approx(0.5)
    assert api.geometry(np.ones(2), s, t)["position"] == pytest.approx(0.5)
    assert api.geometry(3 * s, s, t)["position"] == pytest.approx(1)
    with pytest.raises(ValueError, match="Coincident"):
        api.geometry(s, s, 3 * s)


def test_question_weights_and_seed_filter(api):
    d = dict(
        index=[dict(id=q, seed=i, label="wrong") for i, q in enumerate("aab")],
        prefix=torch.tensor([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0]]),
    )
    g = api.grouped(d, "wrong", "prefix")
    np.testing.assert_allclose(api.centroid(g, g.keys()), [1, 1])
    m = api.grouped(d, "wrong", "prefix", {("a", 1)})
    assert list(m) == ["a"]
    np.testing.assert_allclose(m["a"], [3, 0])


def test_shared_wrong_questions(api):
    s, t = np.eye(2)
    teacher = dict.fromkeys(range(10), t)
    right = {k: dict.fromkeys(range(8), s) for k in ("base", "v24", "s24")}
    wrong = dict(
        base=dict.fromkeys(range(6), s + t),
        v24=dict.fromkeys(range(2, 10), t),
        s24=dict.fromkeys(range(9), s),
    )
    c = api.compare(teacher, right, wrong, list(wrong), draws=100)
    assert c["ids"] == [2, 3, 4, 5]
    np.testing.assert_allclose(c["s_minus_v"]["position"], [1, 1, 1])
    np.testing.assert_allclose(c["change"]["v24"]["position"], [-0.5] * 3)


def test_mixed_permutation(api):
    index, states = [], []
    for q in range(16):
        for k in range(2 + q % 3):
            index.append(dict(id=q, label="right" if k == 0 else "wrong"))
            states.append([1.0, float(k == 0)])
    d = dict(index=index, prefix=torch.tensor(states))
    test = api.permutation(d, "prefix", set(range(16)), draws=999)
    assert test["observed"] == pytest.approx(45)
    assert test["p"] < 0.01


def test_length_control_keeps_one_mixed_bin(api):
    d = dict(
        index=[dict(id=i // 2, label="wrong" if i % 2 else "right") for i in range(6)],
        lengths=[400, 420, 520, 550, 530, 1300],
        full=torch.tensor([[1.0, 0.0], [1.0, 1.0]] * 3),
    )
    d["prefix"] = d["full"]
    assert api.length_check(d, "prefix", {0, 1})["n"] == 1
    assert api.length_check(d, "full", {0, 1, 2})["n"] == 2
