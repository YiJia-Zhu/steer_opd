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


def test_odds_recovers_group_reward_and_protects_terminal_and_invalid_slots():
    from v77_policy import credit

    flags = [("q", True, False), ("q", False, True), ("q", False, False), ("q", False, True)]
    score = torch.tensor([-10., 0., 10., -11.])
    w, n = credit("odds", flags, [score]*4)
    assert n == 40000 and not w[2].any()
    assert all(x[1] == x[-1] for x in w)
    assert 0 < w[0][0] < w[0][1] == 1.5 < w[0][2] < 3
    assert -1 < w[1][0] < w[1][1] == -.5 < w[1][2] < 0
    assert torch.equal(w[1], w[3])
    for uniform in (True, False):
        flat, _ = credit("odds", [("q", uniform, not uniform)]*4, [score]*4)
        assert not torch.cat(flat).any()


def test_difficulty_credit_matches_closed_form_and_uses_all_wrong_groups():
    from v77_policy import credit

    flags = [(q, i < q, i >= q) for q in range(5) for i in range(4)]
    score = torch.tensor([-4., 0., 1., 3.])
    w, denom = credit("difficulty", flags, [score]*len(flags))
    assert denom == 40000
    for (k, good, _), target in zip(flags, w, strict=True):
        reward = 2*(int(good) - k/4)
        torch.testing.assert_close(target[:-1], reward + (1-k/4)*2*torch.tanh(score[:-1]/2))
        assert target[-1] == reward
    assert w[0].any() and not w[-1].any()


def test_deliberate_changes_only_teacher_context(monkeypatch, tmp_path):
    import v77_policy as policy
    import v77_stage as stage
    import steer_opd.training.losses as losses
    from types import SimpleNamespace

    flags = [("a", True, False), ("a", False, False)] + [("a", False, True)]*2 + [("b", False, True)]*4
    rows = [dict(question_id=q, question=q, token_ids=[1, 2], prompt_token_ids=[3],
                 sv_student_positive=good, sv_student_negative=bad) for q, good, bad in flags]
    monkeypatch.setattr(stage, "BASE", tmp_path)
    monkeypatch.setattr(stage, "ByteLevelCodec", lambda tok: SimpleNamespace(tokenizer=tok))
    monkeypatch.setattr(stage, "tokenizer", lambda name: name)
    monkeypatch.setattr(stage, "prompt_ids", lambda t, q, think: [int(think)])
    monkeypatch.setattr(losses, "training_alignment",
                        lambda *a, **kw: {"native_response_ids": {"teacher": [5, 6]}})
    packets = []
    for arm in ("difficulty", "deliberate"):
        stage.scoring("qwen", rows, "original", {}, arm)
        folder = tmp_path / "qwen" / arm
        s, t = [stage.read(folder / f"{name}.json")["inputs"] for name in ("student", "teacher")]
        assert set(s) == set(t) == set(map(str, [0, 2, 3, 4, 5, 6, 7]))
        assert all(r == dict(p=[3], y=[1, 2], ref=None) for r in s.values())
        assert all(r == dict(p=[int(arm == "deliberate")], y=[5, 6]) for r in t.values())
        packets.append(policy.credit(arm, flags, [torch.tensor([.1, -.4])]*len(flags)))
    torch.testing.assert_close(*packets)
    # Missing sibling solutions are deliberately not replaced by an external
    # demonstration. Only normal mistakes with a verified sibling read one.
    class Student:
        def decode(self, ids, **kwargs):
            return "student solution"

        def apply_chat_template(self, messages, **kwargs):
            assert "student solution" in messages[0]["content"]
            return [7]

    stage.scoring("qwen", rows, Student(), {"a": "0", "b": "1"}, "peer")
    inputs = stage.read(tmp_path / "qwen" / "peer" / "student.json")["inputs"]
    assert set(inputs) == set(s)
    assert {i: x["ref"] for i, x in inputs.items() if x["ref"]} == {"2": [7], "3": [7]}


def test_unresolved_grpo_uses_scores_only_when_no_correct_rollout_exists():
    from v77_policy import credit, selected

    flags = [(q, i < q, i >= q and i != 3) for q in range(5) for i in range(4)]
    scores = [torch.tensor([3., -4., 11.])]*len(flags)
    old, n = credit("difficulty", flags, scores)
    sparse = [x if not q and bad else torch.zeros_like(x)
              for (q, _, bad), x in zip(flags, scores, strict=True)]
    w, m = credit("unresolved", flags, sparse)
    assert n == m
    torch.testing.assert_close((w, m), credit("unresolved", flags, scores))
    for (q, good, bad), a, y in zip(flags, w, old, strict=True):
        g = 2*(int(good)-q/4) if good or bad else 0.
        assert selected("unresolved", g, bad) == (bad and q == 0)
        if q == 0:
            assert torch.equal(a, y) and a[-1] == 0
        else:
            assert torch.all(a == g)


def test_neutral_keeps_outcome_means_and_only_shrinks_the_larger_sign():
    from v77_policy import credit, neutral_correction

    h = torch.tensor([.5, 0., -.75, -.25, -1.])
    target = torch.tensor([.5, 0., -.1875, -.0625, -.25])
    for x in (h, -h):
        torch.testing.assert_close(neutral_correction(x), target if x is h else -target)
    for x in (h.abs(), -h.abs(), torch.zeros_like(h), h[:0]):
        assert not neutral_correction(x).any()
    flags = [(q, i < q, i >= q and i != 3) for i in range(4) for q in range(5)]
    scores = [torch.tensor([3., -4., 0., -8., 25.])]*len(flags)
    base, n = credit("difficulty", flags, scores)
    actual, m = credit("neutral", flags, scores)
    assert n == m
    for (q, good, bad), x, y in zip(flags, actual, base, strict=True):
        g = 2*(int(good)-q/4) if good or bad else 0.
        assert x[-1] == x[2] == g
        assert float(x.double().mean()) == pytest.approx(g, abs=1.e-7)
        assert ((x-g).abs() <= (y-g).abs()+1e-6).all()
        assert ((x-g)*(y-g) >= 0).all()
        if not good and not bad or q == 4:
            assert not x.any()
        else:
            assert x[0] > g and x[1] < g


def test_peer_uses_only_successful_siblings_and_keeps_the_difficulty_control():
    from v77_policy import credit, peer_score

    a = torch.tensor([-5., 0., 3., 1.])
    b = torch.tensor([-1., 1., 4., -3.])
    m = fuse("med_sum", a, b)
    assert torch.equal(peer_score(a, b, 0), a)
    assert torch.equal(peer_score(a, b, 3), m)
    for k in (1, 2):
        score = peer_score(a, b, k)
        torch.testing.assert_close(score.exp(), (k*m.exp() + (3-k)*a.exp())/3)
        assert score[1] == 0 and (score*a >= 0).all()
    flags = [(q, i < q, i >= q) for q in range(5) for i in range(4)]
    raw = [a]*len(flags)
    plain, base = credit("difficulty", flags, raw)
    gated, n = credit("peer", flags, raw, [b]*len(flags))
    assert base == n
    for (q, good, bad), u, v in zip(flags, plain, gated, strict=True):
        assert u[-1] == v[-1]
        assert torch.equal(u, v) == bool(good or not q)
    with pytest.raises(ValueError):
        credit("peer", flags, raw)


def test_credit_med_self_read_only_attenuates_the_external_correction():
    from v77_stage import credit_med, positive_credit

    flags = [("q", True, False), ("q", False, True), ("q", False, False), ("r", False, True)]
    zero = torch.zeros(5)
    a = torch.tensor([2., -1., -4., 0., -11.])
    b = torch.tensor([1., 4., -6., -1., -10.])
    reward = [zero + 1.5, zero - .5, zero, zero]
    scores = [a, a, a, a]
    wrong = [zero, a, zero, a]
    result = credit_med(flags, reward, scores, wrong, [zero, b, zero, b])
    assert torch.equal(result[0], positive_credit(reward, scores)[0])
    assert torch.equal(result[2], zero)
    for i in (1, 3):
        assert (result[i] - reward[i]).tolist() == [1., 0., -4., 0., 0.]
    assert all(torch.equal(x, y) for x, y in zip(credit_med(flags, reward, scores, wrong, [zero]*4),
                                                positive_credit(reward, scores), strict=True))
    with pytest.raises(ValueError):
        credit_med(flags, reward, scores, wrong, [b]*4)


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


def test_seed_check_retains_questions_and_never_selects_the_better_seed():
    from v77_eval import seed_check

    rows = [dict(q=i if i < 500 else 500 + (i-500)//4, seed=42 if i < 500 else 42+i%4,
                 correct=i < 500, strict=False) for i in range(620)]
    shifted = [dict(r, seed=r["seed"]+4, correct=False) for r in rows]
    first = {"gate": dict(source="a", rows=rows), "base": dict(source="b", rows=[dict(r, correct=False) for r in rows])}
    second = {a: dict(source="repeat", rows=shifted) for a in first}
    check = seed_check(first, second, "gate")["results"]
    assert check["gate"]["correct"]["percent"] == 25.
    assert check["base"]["correct"]["ci"] == [25., 25.]
    assert check["base"]["strict"]["candidate_delta_pp"] == 0.
    shifted[0]["seed"] = 42
    with pytest.raises(AssertionError):
        seed_check(first, second, "gate")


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


def test_same_method_needs_two_pp_over_both_baselines_for_every_student():
    from v77_report import decision

    cases = {k: dict(initial=3120, vanilla=3119, grpo=3400, gate=3240)
             for k in ("qwen", "granite", "olmo", "deepseek")}
    assert decision(cases, "gate")["passed"]
    for k in cases:
        for ref in ("initial", "vanilla"):
            before = cases[k][ref]
            cases[k][ref] = 3121
            result = decision(cases, "gate")
            assert not result["passed"] and not result["students"][k]
            assert result["shortfall_pp"][k] == pytest.approx(1/60)
            cases[k][ref] = before
    del cases["granite"]
    with pytest.raises(ValueError):
        decision(cases, "gate")


def test_initial_gain_uses_integer_threshold_and_strict_vanilla():
    from v77_report import decision

    cases = {k: dict(initial=3000, vanilla=3119, grpo=3200, odds=3120)
             for k in ("qwen", "granite", "olmo", "deepseek")}
    r = decision(cases, "odds", initial_gain=True)
    assert r["passed"] and not r["both_plus_two"]["passed"]
    cases["qwen"]["vanilla"] = 3120
    assert not decision(cases, "odds", initial_gain=True)["passed"]
    cases["qwen"]["vanilla"] = 3000
    cases["deepseek"]["initial"] += 1
    assert not decision(cases, "odds", initial_gain=True)["passed"]


def test_legacy_one_method_requires_qwen_and_two_other_strict_wins():
    from v77_report import decision

    cases = {k: dict(initial=3151, vanilla=3152, grpo=3350, sensitivity=3153)
             for k in ("qwen", "granite", "olmo", "deepseek")}
    cases["olmo"]["sensitivity"] = 3152
    assert decision(cases, "sensitivity", legacy=True)["passed"]
    cases["deepseek"]["initial"] = 3153
    assert not decision(cases, "sensitivity", legacy=True)["passed"]
    cases["deepseek"]["initial"] = 3151
    cases["olmo"]["sensitivity"] = 3153
    cases["qwen"]["vanilla"] = 3153
    assert not decision(cases, "sensitivity", legacy=True)["passed"]
    del cases["olmo"]["grpo"]
    with pytest.raises(ValueError):
        decision(cases, "sensitivity")


def test_gate_coverage_distinguishes_reading_a_reference_from_using_it():
    from v77_report import gate_coverage

    flags = [("a", True, False), ("a", False, True)] + [("a", False, False)] * 2
    flags += [("b", False, True)] * 4
    z, one = torch.zeros(2), torch.ones(2)
    task = dict(rows=[dict(token_ids=[1, 2])] * 8, denominator=40000,
                anchor=[1.5*one] + [z]*7, weights=[torch.tensor([3., .75]), -.5*one] + [z]*6,
                wrong=[z, one, z, z] + [-one]*4)
    used = gate_coverage(task, flags, True)
    assert used["wrong_signal_sq"] == {"student": 2., "teacher": 8.}
    assert used["rows"]["teacher_used"] == 4
    skipped = gate_coverage(task, flags, False)
    assert skipped["wrong_signal_sq"] == {} and skipped["rows"]["penalty"] == 1
    task["wrong"][2] = one
    with pytest.raises(AssertionError):
        gate_coverage(task, flags, True)


def test_incremental_filter_keeps_nonnegative_and_invalid_paths():
    from v77_stage import filter_only

    flags = [("q", True, False), ("q", False, True), ("q", False, False)]
    vanilla = [torch.tensor([2., -2.]), torch.tensor([1., -1.]), torch.tensor([.1, 0.])]
    zero = torch.zeros(2)
    ref = torch.tensor([0., .2])
    out = filter_only(flags, vanilla, [zero, vanilla[1], zero], [zero, ref, zero])
    assert torch.equal(out[0], vanilla[0]) and torch.equal(out[2], vanilla[2])
    assert out[1][0] == 0. and -1 < out[1][1] < 0
    with pytest.raises(ValueError):
        filter_only(flags, vanilla, [zero] * 3, [zero, ref, zero])


def test_grid_has_two_token_rules_and_four_gradient_rules():
    from v77_stage import GRID

    x = torch.tensor([2., -2., 2., -2., 4., -4., 0.])
    y = torch.tensor([3., -3., -1., 1., 2., -2., 7.])
    assert len(GRID) == len(set(GRID.values())) == 8
    for arm, (style, _) in GRID.items():
        expected = (torch.stack((x, y, torch.zeros_like(x))).median(dim=0).values
                    if style == "med" else x*(1-torch.exp(-y.abs())))
        torch.testing.assert_close(fuse(arm, x, y), expected)


def test_immediate_teacher_mixtures_use_the_requested_scale_and_preserve_masks():
    from v77_stage import CONSENSUS_MERGES, MIX_GRID
    from v77_topd import proximal

    assert set(MIX_GRID) == {"med_sum", "exp_sum", "instant_sum", "consensus_sum"}
    a = torch.tensor([-1000., -1000., -4., 2., 3., 0., 1000.])
    b = torch.tensor([1000., -1000., -1., .2, -3., 2., 3.])
    m = fuse("med_sum", a, b)
    instant = fuse("instant_sum", a, b)
    consensus = fuse("consensus_sum", a, b)
    torch.testing.assert_close(instant, proximal(a.double()).float())
    torch.testing.assert_close(instant, fuse("instant_sum", a, -b))
    torch.testing.assert_close(consensus[m == 0], instant[m == 0], rtol=0, atol=0)
    torch.testing.assert_close(consensus[m == a], a[m == a], rtol=0, atol=0)
    torch.testing.assert_close(consensus[2:5].exp(), .9*m[2:5].exp() + .1*a[2:5].exp())
    assert instant[0] == pytest.approx(np.log(.9)) and consensus[1] == -1000.
    for name in MIX_GRID:
        x = fuse(name, a, b)
        assert torch.isfinite(x).all() and x[5] == 0 and (x*a >= 0).all() and (x.abs() <= a.abs()).all()
    assert torch.equal(fuse("exp_sum", a, b), fuse("sensitivity", a, b))
    for name in CONSENSUS_MERGES:
        assert torch.equal(fuse(name, a, b), consensus)


def test_grid_audit_checks_both_the_intervention_and_actual_gradient_norm():
    from v77_grid_report import verify_geometry
    from v77_train import fusion_geometry

    # P = (2, 0), W = (-4, 3). The projected, capped sum is (2, 2).
    meta = dict(projection=fusion_geometry(4., -8., 25., "both"), norm=8.**.5)
    stats = verify_geometry(meta, "both")
    assert stats["projected"] and stats["capped"]
    assert stats["scale"] == pytest.approx(2/3)
    with pytest.raises(AssertionError):
        verify_geometry(dict(meta, norm=1.), "both")
    meta["projection"]["scale"] = .4
    with pytest.raises(AssertionError):
        verify_geometry(meta, "both")


def test_grid_audit_rejects_sign_reversals_and_masked_rewards():
    from v77_grid_report import verify_signals

    flags = [(q, i == 0, i == 1) for q in range(32) for i in range(4)]
    pos = [torch.tensor([1.5 if good else 0.]) for _, good, _ in flags]
    a = [torch.tensor([-2. if bad else 0.]) for _, _, bad in flags]
    b = [t / 2 for t in a]
    signals = dict(n=100, pos=pos, a=a, b=b)
    task = dict(rows=[{"token_ids": [7]}]*128, denominator=40000,
                weights=[x+y for x, y in zip(pos, b)])
    assert verify_signals(flags, task, signals, "med")["masked"] == 64
    for index in (1, 2):
        old = task["weights"][index]
        task["weights"][index] = torch.ones(1)
        with pytest.raises(AssertionError):
            verify_signals(flags, task, signals, "med")
        task["weights"][index] = old


@pytest.mark.parametrize("merge", ["sum", "project", "balance", "both"])
@pytest.mark.parametrize("wrong", [[-4., 3., 0.], [0., 0., 0.], [1., 3., 0.], [-4., 0., 0.]])
def test_grid_global_fusion_matches_vectors(merge, wrong):
    from v77_train import project_wrong, fusion_geometry

    model = torch.nn.Linear(2, 1)
    p = torch.tensor([2., 0., 0.])
    w = torch.tensor(wrong)
    model.weight.grad = w[:2].clone().reshape(1, 2)
    model.bias.grad = w[2:].clone()
    stats = project_wrong(model, {"weight": p[:2].reshape(1, 2), "bias": p[2:]}, merge)
    if merge in ("project", "both"):
        w = w - min(0., float((w @ p)/(p @ p))) * p
    if merge in ("balance", "both") and w.norm() > p.norm():
        w = w * p.norm()/w.norm()
    result = torch.cat([param.grad.flatten() for param in model.parameters()])
    torch.testing.assert_close(result, p + w)
    assert stats["after_ratio"] == pytest.approx(float(w.norm()/p.norm()))
    assert fusion_geometry(0., 0., 9., merge)["scale"] == 1.


@pytest.mark.parametrize("wrong", [[-3., 1., 2.], [3., -1., 2.], [0., 0., 0.]])
def test_global_projection_preserves_support_not_each_layer(wrong):
    from v77_train import projected_backward

    model = torch.nn.Linear(2, 1)
    p = torch.tensor([1., -2., 1.])
    w = torch.tensor(wrong)
    task = dict(rows=[p, w, 0*w], weights=[torch.ones(1), torch.ones(1), torch.zeros(1)],
                positive=[True, False, False], denominator=2)
    calls = []

    def backward(model, rows, weights, denom):
        assert len(rows) == len(weights) == 1 and denom == 2
        calls.append(rows[0])
        model(torch.tensor([[rows[0][0], rows[0][1]]])).sum().backward()
        model.bias.grad.copy_(rows[0][2:])
        for param in model.parameters():
            param.grad.div_(denom)

    stats = projected_backward(model, task, backward)
    assert len(calls) == 2
    actual = torch.cat([x.grad.flatten() for x in model.parameters()])
    expected = (p + w - min(0., p@w/(p@p))*p)/2
    torch.testing.assert_close(actual, expected)
    assert (actual @ p) >= (p @ p)/2 - 1.e-6
    assert stats["after_K"] == pytest.approx(max(1, float(1 + p@w/(p@p))))


def test_additive_only_changes_the_mixed_wrong_samples():
    from v77_stage import add_negative
    observed = torch.tensor([.5, 3., -3., 0., 1.5])
    reward = torch.tensor([.5, -1.5, -1.5, 0., 0.])
    assert torch.equal(add_negative([observed], [reward])[0], torch.tensor([.5, 1.5, -4.5, 0., 1.5]))


def test_only_positive_credit_is_geometrically_normalized():
    from v77_stage import positive_credit

    rewards = [torch.full((3,), a) for a in (1.5, -.5, 0.)]
    external = [torch.tensor([-20., -.6, 2.])] * 3
    positive, negative, zero = positive_credit(rewards, external)
    assert positive.prod().item() == pytest.approx(1.5**3)
    assert (positive[2] / positive[0]).item() == pytest.approx(9.)
    assert torch.equal(negative, rewards[1]) and not zero.any()
    with pytest.raises(ValueError):
        positive_credit([torch.tensor([0., 1., 2.])], external[:1])


def test_topd_proximal_is_probability_interpolation():
    from v77_topd import proximal

    x = torch.tensor([-1000., -1., 0., 1., 1000.], dtype=torch.float64, requires_grad=True)
    y = proximal(x)
    assert not y.requires_grad and y.isfinite().all()
    assert y[0] == pytest.approx(np.log(.9))
    assert y[4] == pytest.approx(1000. + np.log(.1))
    torch.testing.assert_close(y[1:-1].exp(), .9 + .1*x[1:-1].exp())
    torch.testing.assert_close(proximal(x, 1.), x.detach())
    for bad in [0., -1., 1.01]:
        with pytest.raises(ValueError):
            proximal(x, bad)


def test_topd_future_excludes_self_and_normalizes_by_question():
    from v77_topd import topd

    scores = [torch.tensor(a, dtype=torch.float64) for a in [[0., np.nan, 3., 1.], [2.], [4., 6.], [1.]]]
    masks = [torch.isfinite(x) for x in scores]
    masks[-1][0] = False
    out = topd(scores, masks, ["a", "b", "a", "c"], alpha=1.)
    # Valid sequences [0, 3, 1] and [4, 6] share one question.
    expected = torch.tensor([2., 4., 1., 10., 6.], dtype=torch.float64)
    expected = (expected - expected.mean()) / (expected.std(unbiased=False) + 1e-6)
    torch.testing.assert_close(torch.cat([out[0][masks[0]], out[2]]), expected)
    assert out[0][1] == 0. and not out[1].any() and not out[-1].any()
    with pytest.raises(ValueError):
        topd(scores, masks[1:], ["a", "b", "a"])


def test_topd_group_diagnostics_excludes_abnormal_and_weights_responses_equally():
    from v77_topd import group_diagnostics

    flags = [("a", True, False), ("a", False, True), ("a", False, True),
             ("b", False, True), ("b", False, False), ("c", False, False)]
    values = [torch.tensor(x) for x in ([1.], [0.], [1.8, 1.8, 1.8], [-2., 2.], [4.], [-2.])]
    masks = [torch.ones_like(v, dtype=torch.bool) for v in values]
    positive = [values[0]] + [torch.zeros_like(v) for v in values[1:]]
    stats = group_diagnostics(flags, masks, values, values, positive)
    assert stats["mixed"]["raw"]["preferred"] == stats["mixed"]["raw"]["total"] == 1
    assert stats["groups_no_pos"] == 2 and stats["nonempty"] == stats["wrong"] == 1
    assert stats["tokens"] == 2 and stats["normal_no_pos"]/stats["topd_no_pos"] == pytest.approx(8/28)


def test_proximal_control_keeps_zero_masks_and_positive_group_rewards():
    from v77_topd import positive_proximal

    p = torch.full((4,), 1.5)
    a = torch.tensor([0., -100., -1e-6, 1e-6])
    empty = torch.zeros_like(p)
    pos, wrong, invalid = positive_proximal([p, empty, empty], [empty, a, empty])
    assert torch.equal(p, pos) and wrong[0] == 0. and not invalid.any()
    assert wrong[1].item() == pytest.approx(np.log(.9)/.1)
    torch.testing.assert_close(wrong[2:], a[2:], atol=1e-11, rtol=1e-6)
    with pytest.raises(ValueError):
        positive_proximal([p], [a])


def test_graded_uses_one_residual_and_only_reweights_positive():
    from v77_stage import graded_weights, positive_credit

    zero = torch.zeros(3)
    x = torch.tensor([-2., 1., -1.])
    b = torch.tensor([-1., 0., -1.])
    g = [zero+1., zero-.5, zero, zero]
    v = [x, x, x, x]
    out = graded_weights(g, v, [zero, x, x, zero], [zero, b, b, zero])
    torch.testing.assert_close(out[0], positive_credit(g, v)[0])
    torch.testing.assert_close(out[1], g[1] + (x-b))
    torch.testing.assert_close(out[2], x-b)
    assert not out[3].any()
    with pytest.raises(ValueError):
        graded_weights(g[:1], v[:1], [x], [b])


def test_topd_outcome_preserves_inactive_trajectories_and_native_terminals():
    from v77_topd import add_outcome

    t = torch.tensor([1., -1., 0.])
    w, v = add_outcome([t, t], [torch.full_like(t, .5), torch.zeros_like(t)])
    assert torch.equal(v, t) and torch.equal(w, torch.tensor([1.5, -.5, .5]))
    with pytest.raises(ValueError):
        add_outcome([t], [t])


@pytest.mark.parametrize("direction", [1., -1., 0.])
def test_gate_checks_native_rewards_then_recomputes_the_entire_update(direction):
    from v77_train import gated_backward
    model = torch.nn.Linear(2, 1, bias=False)
    z = torch.zeros(1)
    task = dict(rows=[torch.tensor([1., 0.]), torch.tensor([direction, 1.])],
                weights=[z+2., z-.5], wrong=[z, z+1.], anchor=[z+1., z],
                dense_denominator=9, denominator=5)

    def backward(model, rows, adv, denom):
        assert model.weight.grad is None
        for r, x in zip(rows, adv, strict=True):
            (model(r)*x/denom).sum().backward()

    stats = gated_backward(model, task, backward)
    assert stats["accepted"] == (direction > 0)
    weight = 1. if direction > 0 else -.5
    target = torch.tensor([[2.+weight*direction, weight]])/(9 if direction > 0 else 5)
    torch.testing.assert_close(model.weight.grad, target)


def test_confirmation_seed_block_is_separate_and_uses_same_prompts(monkeypatch, tmp_path):
    import v77_eval

    monkeypatch.setattr(v77_eval, "BASE", tmp_path)
    original = {"mode": "generate", "inputs": [[[i], 42 + (i % 4 if i >= 500 else 0)] for i in range(620)]}
    save(tmp_path / "student/eval.json", original)
    v77_eval.repeat_inputs("student")
    shifted = v77_eval.read(tmp_path / "student/repeat46/eval.json")
    assert v77_eval.read(tmp_path / "student/eval.json") == original
    assert shifted["inputs"] == [[p, seed + 4] for p, seed in original["inputs"]]
    with pytest.raises(ValueError):
        v77_eval.grade("student", "initial", "pilot", repeat=True)


def test_student_surprisal_caps_only_external_penalties():
    from v77_policy import credit, floor_penalty

    scores = torch.tensor([-20., -3., -.001, 0., .25, -2.])
    logp = torch.tensor([-.01, -5., -.1, -1., -.6, -10.])
    expected = torch.tensor([-.01, -3., -.001, 0., .25, -2.])
    assert torch.equal(floor_penalty(scores, logp), expected)
    for invalid in (logp[:1], -logp, logp*float("nan")):
        with pytest.raises(ValueError):
            floor_penalty(scores, invalid)
    flags = [(k, i < k, k <= i < 3) for i in range(4) for k in range(5)]
    n = len(flags)
    for name in ("surprisal", "readcap"):
        with pytest.raises(ValueError):
            credit(name, flags, [scores]*n)
        w, denom = credit(name, flags, [scores]*n, support=[logp]*n)
        for x, (k, good, bad) in zip(w, flags, strict=True):
            if not (good or bad):
                assert not x.any()
                continue
            outcome = 2*(int(good)-k/4)
            assert x[-1] == outcome
            torch.testing.assert_close(x[:-1], outcome + 2*(1-k/4)*torch.tanh(expected[:-1]/2))
        assert denom == 40000
    with pytest.raises(ValueError):
        credit("difficulty", flags, [scores]*n, support=[logp]*n)
