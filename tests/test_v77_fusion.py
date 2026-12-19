"""Small CPU checks for the V7.7 frozen score audit. No private cache needed."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
from v77_fusion import FLOOR, OUT, STEM, audit_ratios, formatting, weights


def test_whole_spans_only():
    assert all(map(formatting, [" ", "\n", "\u202f", " **\n", "$$", r" \(", r"\]"]))
    assert not any(map(formatting, ["", " 12", "$5", "-5", r"\times", " therefore", " =", " **4**"]))


def test_agreement_cannot_flip_or_amplify():
    a = np.array([-5.0, -5.0, -5.0, -5.0, 0.0, 2.0, 2.0, 2.0])
    b = np.array([-8.0, -2.5, 0.0, 3.0, 2.0, 1.0, 8.0, -2.0])
    w = weights(a, b, True)
    np.testing.assert_allclose(w, [1.0, 0.6, 0.2, 0.2, 0.2, 0.6, 1.0, 0.2])
    np.testing.assert_array_equal(weights(a, b, False), np.ones_like(a))
    np.testing.assert_array_equal(np.sign(a * w), np.sign(a))
    assert np.all((w >= FLOOR) & (w <= 1))
    with pytest.raises(ValueError):
        weights(a, np.nan, True)


def test_paired_resampling_keeps_layouts_together():
    # In each pair only one layout is attenuated. Both questions have the same ratio.
    r = audit_ratios(["x", "x", "y", "y"], [1, 1, 3, 3], [0, 1, 3, 0], [1, 1, 3, 3])
    assert r["questions"] == 2 and r["ci_pct"] == [50.0, 50.0]
    assert r["ci_diff_pp"] == [-50.0, -50.0]


def test_plotted_data_and_control():
    data = json.loads((OUT / (STEM + ".json")).read_text())
    q = data["constructed"]
    traces = [q["format_trace"], q["fork_trace"]]
    traces.extend(row["trace"] for row in data["transfer"].values() if "trace" in row)
    assert len(traces) == 4
    for t in traces:
        np.testing.assert_allclose(np.array(t["a"]) * t["w"], t["wa"])
        assert len(t["x"]) == len(t["a"]) == len(t["b"])
    assert q["format_both"]["questions"] == 220
    assert q["format_both"]["n"] == 440 and q["forks"]["n"] == 27
    assert q["forks"]["matched_text_floor"] == pytest.approx(q["format_both"]["abs_c"]["retained_pct"] / 100)
    assert q["forks"]["methods"]["wa"]["retained_count"] == q["forks"]["methods"]["a"]["positive_C"]
