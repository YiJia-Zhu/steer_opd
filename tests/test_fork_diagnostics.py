"""Invariants of the frozen fork design and the paired estimands."""

from pathlib import Path
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts/analysis")
    )
    import fork_cases
    import fork_summary

    return fork_cases, fork_summary


def test_divergence(modules):
    c, _ = modules
    assert c.split_tokens([1, 2, 3], [1, 2, 4]) == ([1, 2], [3], [4])
    for x, y in [([1], [1]), ([1], [1, 2])]:
        with pytest.raises(AssertionError):
            c.split_tokens(x, y)


def test_preparation(modules):
    c, _ = modules
    assert len(c.CASES) == len({i for i, *rest in c.CASES}) == 28
    for i, kind, bad, good, reason in c.CASES + c.EXTRA:
        assert bad != good and bad and good and reason
        assert kind in ("model", "compute", "equation", "cases")
        assert "boxed" not in good
        assert i in range(128)


def test_order_swap(modules):
    c, _ = modules

    def enc(s):
        return list(
            s.replace(" A", "α")
            .replace(" B", "β")
            .replace(" Yes", "γ")
            .replace(" No", "δ")
        )

    row = dict(index=42, prefix="x=", good="123", wrong="125", after=".")
    branch, ab, ba, good, bad = list(c.inputs(row, enc))
    assert branch == ("branch", list("x=12"), ["3"], ["5"])
    assert ab[2:] == ba[2:][::-1] == (["α"], ["β"])
    assert good[2:] == bad[2:] == (["γ"], ["δ"])


def test_score_sign_and_check_bias(modules):
    _, s = modules
    probes = {
        "branch": {"x": [-2, -3], "x_span": [[-2, -4], [-3]]},
        "AB": {"x": [-1, -4]},
        "BA": {"x": [-2, -1]},
        "check_good": {"x": [-1, -4]},
        "check_wrong": {"x": [-1, -3]},
    }
    m = s.metrics(probes, "x")
    assert m["choice"] == 1 and m["robust"] == -1
    assert m["first"] == 1 and m["span"] == -3
    assert m["both"] == -2 and m["check"] == 1


def test_reverse_flips_do_not_cancel(modules):
    _, s = modules
    t = s.compare([1, -1], [-1, 1])
    assert t["up"] == t["down"] == 1 and t["mean"] == 0 and t["abs"] == 2
    assert t["ci"] == [-2, 2]


def test_endpoint_pairing(modules):
    from fork_outcomes import paired

    rows = [{"j": 0}, {"j": 1}]
    grades = [
        dict(
            j=j,
            seed=seed,
            arm=arm,
            correct=(arm == "good" and j == 0)
            or (arm == "wrong" and j == 1 and seed == 101),
            finish="stop",
        )
        for j in (0, 1)
        for seed in range(101, 105)
        for arm in ("wrong", "good")
    ]
    r = paired(rows, grades)
    assert (r["better"], r["worse"], r["gained"], r["lost"]) == (1, 1, 4, 1)
    assert r["delta"] == 0.375 and r["both_stop_net"] == 3
