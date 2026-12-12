"""Unit tests for numeric decision boundaries, independent of GPU libraries."""

from pathlib import Path
import importlib.util

path = Path(__file__).resolve().parents[1] / "scripts/analysis/p1_pairs.py"
spec = importlib.util.spec_from_file_location("p1_pairs", path)
pairs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pairs)


class Ascii:
    raw = {i: bytes([i]) for i in range(128)}

    def encode(self, text):
        return list(text.encode("ascii"))

    encode_verbatim = encode

    def bytes(self, ids):
        return bytes(ids)


def sample(*texts):
    rows = [
        dict(id="q", seed=42 + i, text=text, finish="stop")
        for i, text in enumerate(texts)
    ]
    qs = [dict(id="q", question="test", answer="12")]
    return pairs.build(rows, qs, Ascii())


def test_math_grammar():
    assert pairs.arithmetic(r"3 + 5 \times 4 - 2") == 21
    for bad in ("x + 3 + 4 = 7", "0.3 + 4 = 4", "3 + 4 = 7.5", "33 + 44 = 77x"):
        assert not pairs.EQUATION.search(bad)
    assert [pairs.band(i) for i in (511, 512, 2047, 2048)] == [
        "1-512",
        "513-2048",
        "513-2048",
        "2049+",
    ]


def test_same_prefix():
    result = sample(r"$10 + 2 = 12$. \boxed{12}", r"$10 + 2 = 23$. \boxed{23}")
    assert len(result["natural"]) == 2
    assert all(e["context"].endswith(r"\boxed{") for e in result["natural"])
    assert all(e["correct"] == "12" and e["wrong"] == "23" for e in result["natural"])
    arithmetic = [e for e in result["probes"] if e["kind"] == "arithmetic"]
    assert sorted((e["digit"], e["actual_digit"]) for e in arithmetic) == [
        (1, 2),
        (2, 2),
    ]


def test_irregular_width_and_end():
    r = sample(r"\boxed{12}. Wait, instead \boxed{9}")
    assert not any(e["kind"] == "boxed" for e in r["probes"])
    assert len(r["natural"]) == 1 and r["natural"][0]["kind"] == "wrong_only"
    assert {e["kind"] for e in r["probes"]} == {"reopen", "end"}
    assert pairs.final_integer(r"\boxed{12} then \boxed{x}") is None


def test_digit_margin_and_ranking(monkeypatch):
    import math

    monkeypatch.syspath_prepend(str(path.parent))
    from p1_summary import decision

    # The labelled digit beats every single alternative, but not their sum.
    lp = [math.log(0.09)] * 10
    lp[1] = math.log(0.19)
    pos, neg, win = decision(dict(kind="arithmetic", digit=1, vanilla=lp), "vanilla")
    assert win and pos < neg
    assert abs(math.exp(neg) - 0.81) < 1e-10


def test_sequence_margin_and_question_weight(monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    from p1_summary import decision, qmeans

    e = dict(kind="natural", vanilla=[[-1.0, -2.0, -0.3], [-3.0, -0.5]])
    pos, neg, win = decision(e, "vanilla")
    assert win and abs(pos - neg - 0.2) < 1e-10
    assert (
        qmeans([dict(id="a", v=1), dict(id="a", v=3), dict(id="b", v=6)], "v").mean()
        == 4
    )


def test_bounded_score_preserves_pairs(monkeypatch):
    import types

    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.syspath_prepend(str(path.parents[2] / "runtime/training"))
    from p1_control import bounded

    ns = types.SimpleNamespace
    engine = ns(
        llm_engine=ns(vllm_config=ns(scheduler_config=ns(max_num_batched_tokens=16)))
    )

    def fake(engine, codec, chunk, vectors, cap, split=False):
        return [(r[1], split) for r in chunk]

    examples = [
        ([1] * n, i, {"correct": "1", "wrong": "0"}) for i, n in enumerate([1, 1, 7, 1])
    ]
    assert bounded(fake, engine, Ascii(), examples, None, None) == [
        (0, False),
        (1, False),
        (2, True),
        (3, False),
    ]


def test_tail_thresholds(monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    from p1_tails import periodic_tail

    assert periodic_tail([0] * 512) == (1, 512)
    assert periodic_tail(list(range(65)) * 7) == (0, 0)
    assert periodic_tail([-1] + list(range(65)) * 8) == (65, 520)
    assert periodic_tail(list(range(300)) * 2) == (0, 0)
