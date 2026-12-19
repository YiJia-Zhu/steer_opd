"""CPU checks of the training rule, exact Adam state carryover and paired scoring."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from v77_stage import bound, fuse, rewards, save, sha
from v77_eval import compare, summary
from v77_train import advance
from v77_gradient import decompose


def test_positive_projection_identifies_negative_total_component():
    p = torch.tensor([1., 2., 1.])
    w = torch.tensor([3., -6., -1.])
    t = p + w
    stats = decompose(float(p@p), float(p@t), float(t@t))
    assert stats["K"] == pytest.approx(float((p@t)/(p@p))) and stats["K"] < 0
    assert stats["cosine"] == pytest.approx(float(torch.cosine_similarity(p, w, dim=0)))
    assert stats["ratio"] == pytest.approx(float(w.norm()/p.norm()))


def test_two_independent_moment_reconstructions_match_torch_adamw():
    rng = torch.Generator().manual_seed(7)
    base = torch.randn(9, 1024, generator=rng)
    reference = torch.nn.Parameter(base.clone())
    opt = torch.optim.AdamW([reference], lr=1e-5, foreach=False)
    grads = []
    for step in range(2):
        reference.grad = torch.randn(base.shape, generator=rng)
        reference.grad[:4] *= 1e-7
        reference.grad[4:6] = 0
        torch.nn.utils.clip_grad_norm_([reference], 1.0)
        grads.append(reference.grad.clone())
        opt.step()
        actor = base.clone()
        advance(actor, grads[0], 1e-5)
        if step:
            advance(actor, grads[1], 1e-5, grads[0])
        torch.testing.assert_close(reference, actor, atol=0, rtol=0)


def test_bad_shape_fails_before_update():
    with pytest.raises(ValueError):
        advance(torch.ones(4), torch.ones(3), 1e-5)


def test_g1_masks_invalid_keeps_four_slots_and_groups_by_id():
    flags = [("a", 1, 0), ("b", 0, 1), ("a", 0, 1), ("b", 0, 0),
             ("a", 0, 0), ("b", 0, 1), ("b", 0, 1), ("a", 0, 1)]
    rows = [dict(question_id=k, token_ids=[3, 7], sv_student_positive=ok, sv_student_negative=bad)
            for k, ok, bad in flags]
    adv, denom = rewards(rows)
    assert denom == 40000
    assert [w[0].item() for w in adv] == [1.5, 0., -.5, 0., 0., 0., 0., -.5]
    assert all(w[1] == w[0] for w in adv)
    with pytest.raises(ValueError):
        rewards(rows[:-1])
    rows[0]["sv_student_negative"] = 1
    with pytest.raises(ValueError):
        rewards(rows)


def test_sensitivity_uses_abs_b_and_does_not_flip():
    a = torch.tensor([-10., 0., 1., 1., -3., 2.])
    b = torch.tensor([0., 2., np.log(2.), -np.log(2.), 100., 1.e-8], dtype=a.dtype)
    actual = fuse("sensitivity", a, b)
    assert torch.equal(actual, fuse("sensitivity", a, -b))
    assert torch.all(actual * a >= 0) and torch.all(actual.abs() <= a.abs())
    assert list(actual[:-1]) == [0., 0., .5, .5, -3.]
    assert actual[-1] > 0


def test_equal_suite_weighting_and_paired_identity():
    rows = [dict(q=i if i < 500 else 500 + (i - 500)//4, seed=42 if i < 500 else 42 + (i-500)%4,
                 stop="stop", length=1, think_ends=0, correct=i < 500, strict=i < 500) for i in range(620)]
    baseline = [dict(r, correct=False) for r in rows]
    s = summary(rows, "eval")
    assert s["correct_suite"]["percent"] == 50
    assert compare(rows, baseline, "eval")["delta_pp"] == 50
    with pytest.raises(AssertionError):
        compare(rows, baseline[::-1], "eval")


def test_binding_rejects_stale_scores(tmp_path):
    task = tmp_path / "task.json"
    out = tmp_path / "done.json"
    save(task, {"y": [1, 2]})
    save(out, {"model": "v1", "binding": sha(task)})
    assert bound(task, out, "v1")["model"] == "v1"
    with pytest.raises(ValueError):
        bound(task, out, "v2")
    task.write_text("{}")
    with pytest.raises(ValueError):
        bound(task, out)


def test_verifier_worker_errors_cannot_be_cached_as_wrong(monkeypatch):
    import v77_eval

    def failed(*args):
        print("Error in math_verify compute_score: failed to start pool")
        return {"acc": 0}

    monkeypatch.setattr(v77_eval, "compute_score", failed)
    with pytest.raises(RuntimeError):
        v77_eval.verified_answer(dict(data_source="test", sample_id="sample", ground_truth="4"), "4")


def test_one_method_requires_qwen_and_two_other_strict_wins():
    from v77_report import decision

    cases = {k: dict(initial=3151, vanilla=3152, grpo=3350, sensitivity=3153)
             for k in ("qwen", "granite", "olmo", "deepseek")}
    cases["olmo"]["sensitivity"] = 3152
    assert decision(cases, "sensitivity")["passed"]
    cases["deepseek"]["initial"] = 3153
    assert not decision(cases, "sensitivity")["passed"]
    cases["deepseek"]["initial"] = 3151
    cases["olmo"]["sensitivity"] = 3153
    cases["qwen"]["vanilla"] = 3153
    assert not decision(cases, "sensitivity")["passed"]
    del cases["olmo"]["grpo"]
    with pytest.raises(ValueError):
        decision(cases, "sensitivity")
