import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
from v78_probe import candidates, segments, support, progress
from v78_stage import outcome, bounded
from v78_teacher import waves


@pytest.mark.parametrize("temperature", [1., .7])
def test_affinity_gradients_with_missing_mass_and_disjoint_modes(temperature):
    from v78_affinity import affinity

    s = torch.tensor([[-.3, -3., -6.], [-.9, -.9, -5.], [-.2, -20., -99.]], dtype=torch.double)
    t = torch.tensor([[-2., -1., -1.], [-1., -4., -7.], [-99., -20., -.3]], dtype=torch.double)
    result = affinity(s, t, temperature)
    logits = s.clone().requires_grad_()
    p = (logits/temperature).softmax(-1)
    q = (t/temperature).softmax(-1)
    h = .5*(p.sqrt()-q.sqrt()).square().sum(-1)
    b = -(p*q).sqrt().sum(-1).log()
    for actual, divergence in zip(result, [h, b], strict=True):
        obj = .5*temperature*s.exp().sum(-1).dot(divergence)
        expected, = torch.autograd.grad(obj, logits, retain_graph=True)
        torch.testing.assert_close(actual, -expected, rtol=1.e-10, atol=1.e-12)
    for x in affinity(s, s, temperature):
        assert x.abs().max() < 1.e-14


def test_signed_one_hot_js_matches_exact_js():
    from v78_result_js import factors

    x = torch.tensor([[3., 0., -10.], [8., 3., -5.], [-20., -.4, -.4]], dtype=torch.double, requires_grad=True)
    target = torch.tensor([0, 1, 0])
    g = torch.tensor([1.5, -.5, -1.], dtype=torch.double)
    p, logp = x.softmax(-1), x.log_softmax(-1)
    hot = torch.nn.functional.one_hot(target, 3).double()
    mix = ((p+hot)/2).log()
    loss = (p*(logp-mix)-hot*mix).sum(-1)/math.log(2)
    grad, = torch.autograd.grad(g@loss, x)
    factor = factors((p*hot).sum(-1))["js"]
    torch.testing.assert_close(-grad, (g*factor)[:, None]*(hot-p), rtol=1.e-10, atol=1.e-13)
    assert factors(torch.tensor([0., 1.]))["js"].tolist() == [0., 1.]
    with pytest.raises(ValueError):
        factors(torch.tensor([-1.]))


def test_question_exposure_shared_by_both_losses():
    from collections import Counter
    from v78_joint_length import exposure, profile

    flags = [("a", True, False), ("b", False, True), ("c", False, False)]*4
    flags[0] = ("a", False, False)
    factors = exposure(flags, [8, 1, 9]*4)
    assert factors["root"] == {"a": .5, "b": 4.}
    assert factors["mean"] == {"a": .25, "b": 16.}
    r = profile({"a": 8, "b": 1}, factors["root"], Counter(a=3), Counter(b=4))
    assert r["peak"] == r["no_win"] == r["unpaired"] == .5 and r["effective"] == 2.
    with pytest.raises(ValueError):
        exposure(flags[1:], [1]*11)


def test_saved_activations_preserve_checkpointed_gradients():
    from torch.utils.checkpoint import checkpoint
    from v78_offload import SavedActivations

    x = torch.linspace(-1, 1, 210).reshape(1, 30, 7).requires_grad_()
    w = torch.arange(49.).reshape(7, 7).requires_grad_()

    def compute():
        a = checkpoint(lambda h: (h@w).sin(), x, use_reentrant=False)
        b = checkpoint(lambda h: (h@w).square(), a, use_reentrant=False)
        return torch.autograd.grad(b.sum(), (x, w))

    expected = compute()
    saved = SavedActivations(min_bytes=128)
    with saved.hooks():
        actual = compute()
    assert saved.stored == saved.loaded == 2*x.numel()*x.element_size()
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    assert saved.pack(w)[0] is None and saved.pack(x.transpose(1, 2))[0] is None


def test_valid_beta_baseline_with_interleaved_and_missing_rows():
    from v78_posterior import weights
    flags = [("a", 1, 0), ("b", 0, 1), ("c", 0, 0)] * 4
    flags[0], flags[-2] = ("a", 0, 0), ("b", 0, 0)
    assert weights(flags) == [0., -.25, 0., .25, -.25, 0., .25, -.25, 0., .25, 0., 0.]
    flags = [("s", 1, 0)] * 4
    assert weights(flags) == pytest.approx([.2]*4)
    with pytest.raises(ValueError):
        weights(flags[:-1])


def test_native_gradient_bound_includes_hidden_competitors():
    from v78_posterior import native_bounds
    p = torch.tensor([[.25, .4, .23, .12]], dtype=torch.double)
    hit = torch.tensor([[False, True, False, False]])
    expected = (hit.double()-p).square().sum()
    lo, hi = native_bounds(p[:, :2].log(), hit[:, :2])
    assert lo < expected < hi
    with pytest.raises(ValueError):
        native_bounds(p.log(), ~hit)


def test_entropy_constraint_on_binary_and_flat_rows():
    from v78_entropy_constraint import coefficient, factors
    s = torch.tensor([[.1, .8], [.45, .45], [.4, .3]], dtype=torch.double).log().requires_grad_()
    t = s.detach().flip(-1).clone()
    t[1, 0] += .5
    u, h, m = factors(s, t)
    entropy = -(s.log_softmax(-1)*s.softmax(-1)).sum()
    grad, = torch.autograd.grad(entropy, s)
    torch.testing.assert_close(h, grad)
    per_row = u-coefficient(u, h, m, per_row=True)*m*h
    batch = u-coefficient(u, h, m, per_row=False)*m*h
    torch.testing.assert_close(per_row[[0, 2]], torch.zeros_like(per_row[[0, 2]]))
    torch.testing.assert_close(per_row[1], u[1])
    assert batch[0].norm() > 0 and abs((batch*h).sum()) < 1.e-12


def test_recurrence_excludes_held_out_outcome():
    from v78_recurrence import ARMS, holdout, summarize
    data = {a: {"rows": [dict(correct=False) for _ in range(620)]} for a in ARMS}
    data["initial"]["rows"][500]["correct"] = True
    data["initial"]["rows"][501]["correct"] = True
    data["u78_half"]["rows"][503]["correct"] = True
    out = holdout(data, "correct")
    assert out[3]["selected"] == [1] and out[3]["correct"] == [0, 0, 0, 1, 0, 0]
    assert out[0]["selected"] == []
    assert summarize([[4, 2, 2, 2, 1, 3], [3, 3, 2, 1, 2, 2]])["all_down_net"] == -2


def test_teacher_margin_preserves_only_strict_winners():
    from v78_margin import stable
    x = torch.tensor([[.5, .25], [.51, .25], [.19, .20], [.5, .5], [.9, .10001]], dtype=torch.double)
    assert stable(x).tolist() == [False, True, False, False, True]
    assert stable(x.flip(1), .03).tolist() == [False, False, False, False, True]
    with pytest.raises(ValueError):
        stable(x + .1)


def test_grouped_js_gradient_with_unequal_group_sizes():
    from v78_byte import grouped
    s = torch.tensor([[-8., -2., -4., -1.], [-1., -2., -7., -5.]], dtype=torch.double, requires_grad=True)
    t = torch.tensor([[1., 0., 3., -5.], [2., 7., 4., 5.]], dtype=torch.double)
    ids = torch.tensor([[0, 1, 1, 0], [1, 1, 0, 1]])
    d, js = grouped(s.detach(), t, ids)
    p, q = (v.new_zeros((2, 2)).scatter_add(1, ids, v.softmax(-1)) for v in (s, t))
    mix = (p+q)/2
    expected = .5*((p*(p/mix).log()).sum(-1)+(q*(q/mix).log()).sum(-1))
    grad, = torch.autograd.grad(.5*(s.detach().exp().sum(-1)*expected).sum(), s)
    torch.testing.assert_close(js, expected)
    torch.testing.assert_close(d, -grad)
    no_info = grouped(s.detach(), t, ids*0)
    for v in no_info:
        torch.testing.assert_close(v, torch.zeros_like(v))
    with pytest.raises(ValueError):
        grouped(s, t, ids-1)


def test_bernoulli_js_sum_is_order_invariant_even_on_ties():
    from v78_partition import aggregate, split_js
    s = torch.tensor([[50., -120., -5.], [1., 1., -4.]], dtype=torch.double).log_softmax(-1)
    t = torch.tensor([[0., -4., -1.], [3., -1., .4]], dtype=torch.double).log_softmax(-1)
    d = aggregate(s, t)["symmetric"]
    expected = sum(split_js(s, t, torch.full((len(s), 1), i)) for i in range(s.shape[1]))/2
    torch.testing.assert_close(d, expected, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(aggregate(s.flip(1), t.flip(1))["symmetric"], d.flip(1))
    b = aggregate(s[:, :2], t[:, :2])
    torch.testing.assert_close(b["half"], b["symmetric"])


def test_partition_js_matches_binary_and_rest_conditional_derivatives():
    from v78_partition import variants
    s = torch.tensor([[1., -3., -5.], [-3., 1., 1.], [-78., -37., 50.]], dtype=torch.double)
    t = torch.tensor([[5., -2., -1.], [3., -1., .4], [1., -4., 0.]], dtype=torch.double)
    s = s.log_softmax(-1).requires_grad_()
    mass = s.detach().logsumexp(-1).exp()
    t = t.log_softmax(-1)
    split = variants(s.detach(), t)
    ix = s.argmax(-1, keepdim=True)
    rest = torch.ones_like(s, dtype=torch.bool).scatter_(1, ix, False)
    def parts(raw):
        a = raw.log_softmax(-1)
        b = a[rest].reshape(len(a), -1)
        return torch.cat([a.gather(1, ix), b.logsumexp(-1, keepdim=True)], -1), b
    p, a = parts(s)
    q, b = parts(t)
    mix = torch.logaddexp(p, q)-math.log(2.)
    binary = (p.exp()*(p-mix)+q.exp()*(q-mix)).sum(-1)
    conditional_mix = torch.logaddexp(a, b).log_softmax(-1)
    conditional = (a.exp()*(a.log_softmax(-1)-conditional_mix)
                   + b.exp()*(b.log_softmax(-1)-conditional_mix)).sum(-1)
    for name, loss in (("binary", binary), ("rest", conditional)):
        expected, = torch.autograd.grad(-.25*mass@loss, s, retain_graph=True)
        torch.testing.assert_close(split[name], expected, atol=1e-12, rtol=1e-10)
    assert not torch.allclose(split["last_tie"][1], split["binary"][1])


def test_med_scale_matches_full_logit_gradient_energy():
    from v78_med_scale import matched
    ext = torch.tensor([1., 2., 4.])
    energy = torch.tensor([1., .25, 0.])
    row = matched(ext, ext/2, energy)
    assert row["scale"] == pytest.approx(.5) and row["unexplained"] == pytest.approx(0.)
    row = matched(ext, torch.tensor([1., 0., 4.]), energy)
    assert row["scale"] == pytest.approx(2**-.5) and row["unexplained"] == pytest.approx(.5)
    with pytest.raises(ValueError):
        matched(ext, ext, -energy)


def test_med_fresh_scores_never_collide_with_second_batch(tmp_path):
    from v78_med import score_directory
    folder = tmp_path/"u77_med8"
    first = score_directory(folder, 1)
    assert first == folder/"first" and score_directory(folder, 2) == folder
    archive = tmp_path/"u77_read"
    archive.mkdir()
    (archive/"student.result.json").touch()
    assert score_directory(folder, 1) == archive
    first.mkdir(parents=True)
    (first/"student.json").touch()
    assert score_directory(folder, 1) == first and score_directory(folder, 2) == folder


def test_local_action_teacher_obeys_shared_gpu_budget(tmp_path, monkeypatch):
    import json
    from contextlib import contextmanager
    from types import SimpleNamespace
    import v77_worker
    import v78_teacher
    from steer_opd import checkpoint_identity

    order = []

    @contextmanager
    def admitted(fraction):
        order.append(("enter", fraction))
        yield "shared"
        order.append(("exit", fraction))

    def engine(**args):
        assert args["enable_prefix_caching"] and args["mamba_cache_mode"] == "align"
        order.append(("engine", args["gpu_memory_utilization"], args["cpu_offload_gb"]))

    src = tmp_path/"teacher.json"
    src.write_text("{}")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(v77_worker, "admitted", admitted)
    monkeypatch.setattr(checkpoint_identity, "checkpoint_content_id", lambda _: "teacher-id")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=engine))
    monkeypatch.setattr(v78_teacher, "actions", lambda *a, **kw: {"scores": {}})
    monkeypatch.setattr(sys, "argv", ["worker", "--actions", "--fraction", ".44", "--offload", "18", str(src)])
    v78_teacher.main()
    report = json.loads(src.with_suffix(".result.json").read_text())
    assert order == [("enter", .44), ("engine", .44, 18), ("exit", .44)]
    assert (report["model"], report["job"], report["offload"]) == ("teacher-id", "shared", 18)


def test_med_reconstruct_partial_span_at_cut_and_eos():
    from v78_med_check import reconstruct
    units = [{"valid": True, "ranges": {"student": (8191, 8193), "teacher": (0, 1)}},
             {"valid": True, "ranges": {"student": (8193, 8194), "teacher": (1, 2)}}]
    base = [0.]*8191 + [-2., -4., -1.]
    ref = [0.]*8191 + [-1., -3., -3.]
    w = reconstruct(units, base, ref, [-.1, -2.], -.5)
    assert w[8191] == pytest.approx(2*math.tanh(.5)-.5)
    assert w[8192:].tolist() == [-.5, -.5]
    assert reconstruct([{"valid": True, "ranges": {"student": (0, 1), "teacher": (0, 1)}}],
                       [-4.], [-1.], [-1.], .5).tolist() == [.5]
    with pytest.raises(ValueError):
        reconstruct(units, base, ref, [-.1], 0.)


def test_unified_med_agrees_on_both_outcomes_and_preserves_suffix():
    from v78_med import consensus, summary
    a = torch.tensor([3., -3., 3., -1., 1., 2., 2.])
    b = torch.tensor([1., -5., -1., 1., 1., 1., 1.])
    mask = torch.tensor([True, True, True, True, False, False, False])
    med = consensus(a, b, mask)
    assert med.tolist() == [1., -3., 0., 0., 0., 0., 0.]
    flags = [(0, True, False), (0, False, True), (0, False, False)]
    g = [torch.full_like(a, c) for c in (1., -1., 0.)]
    w = bounded(flags, g, [med, med, med], 5)
    torch.testing.assert_close(w[0]-g[0], w[1]-g[1])
    assert torch.equal(w[1][4:], g[1][4:]) and not w[2].any()
    s = summary([med, -med], [mask]*2, flags[:2], g[:2])
    assert s["higher"] == 0 and s["gap"] < 0 and s["kept"] == 4
    a[1] = torch.nan
    with pytest.raises(ValueError):
        consensus(a, b, mask)


@pytest.mark.parametrize("opd", ([-2., 1., 0.], [2., 1., 0.]))
def test_projection_of_full_objectives_uses_matching_gradient_pairs(opd):
    from v78_projection import decompose
    g = torch.tensor([1., 0., 1.], dtype=torch.double)
    d = g.new_tensor(opd)
    for name, pair in [("u78_half", [g, g+d]), ("u77_med8", [g, g+d]), ("u78_pure", [g+d, d])]:
        raw = torch.stack(pair)
        matrix, stats = decompose(raw @ raw.T, name)
        torch.testing.assert_close(matrix @ raw, torch.stack([g, d]))
        orthogonal = d + stats["correction"]*g
        assert stats["correction"] == max(0., -float(g@d)/float(g@g))
        assert g@orthogonal == max(0., float(g@d))


def test_prefix_overlap_zero_pads_and_respects_reordered_candidates():
    from v78_prefix_delta import overlap
    a = torch.tensor([[3, 2], [1, 2]])
    b = torch.tensor([[2, 3], [2, 3]])
    x = torch.tensor([[1., 2.], [3., 4.]])
    y = torch.tensor([[2., 1.], [5., 6.]])
    assert overlap(a, x, b, y).tolist() == [[5, 5, 5, 2, 0], [25, 61, 20, 1, 0]]
    b[0, 0] = 3
    with pytest.raises(ValueError):
        overlap(a, x, b, y)


@pytest.mark.parametrize("arm,loss_name", [("u78_skew", "js_skew"), ("u78_cold", "js_cold"),
                                           ("u78_both", "js_both"), ("u78_loo", "js_cold")])
def test_shared_variants_use_native_outcome_and_conditional_teacher(arm, loss_name):
    from v78_positions import teacher_update
    from v78_shared_loss import contribution
    rng = torch.Generator().manual_seed(136)
    x = torch.randn(8, 29, generator=rng, requires_grad=True)
    labels = torch.arange(8)
    w = torch.tensor([1., -1., 0., 0., 1., 0., -1., 1.])
    pos = torch.tensor([1, 3, 6])
    ids = torch.stack([torch.randperm(29, generator=rng)[:16] for _ in pos])
    t = torch.randn(3, 16, generator=rng, requires_grad=True)
    loss = contribution(x, labels, w, pos, ids, t, loss_name)
    loss.backward()
    with torch.no_grad():
        s = x.double().log_softmax(-1)[pos[:, None], ids]
        direction = teacher_update(s, t, arm)
        expected = w[:, None]*(x.double().softmax(-1)-torch.nn.functional.one_hot(labels, 29))
        if arm == "u78_both":
            from v78_result_js import factors
            expected *= factors(x.double().softmax(-1)[torch.arange(len(x)), labels])["js"][:, None]
        expected[pos[:, None], ids] -= direction
        torch.testing.assert_close(x.grad.double(), expected, atol=2.e-7, rtol=1.e-5)
        assert t.grad is None


def test_generalized_js_matches_full_autograd_including_forward_limit():
    from v78_forward import tilted, alternatives
    rng = torch.Generator().manual_seed(24)
    s = torch.randn(6, 16, dtype=torch.double, generator=rng).log_softmax(-1).requires_grad_()
    t = torch.randn(6, 16, dtype=torch.double, generator=rng)
    s = s - 1.
    p, q = s.log_softmax(-1), t.log_softmax(-1)
    mass = s.detach().exp().sum(-1)
    for beta in (0., .1, .5, .9, 1.):
        m = ((1-beta)*p.exp()+beta*q.exp()).log()
        loss = (q.exp()*(q-p)).sum(-1)/8
        if beta == 1:
            loss = (p.exp()*(p-q)).sum(-1)/8
        elif beta:
            loss = ((q.exp()*(q-m)).sum(-1)/(1-beta)+(p.exp()*(p-m)).sum(-1)/beta)/8
        grad, = torch.autograd.grad((mass*loss).sum(), s, retain_graph=True)
        torch.testing.assert_close(tilted(s, t, beta), -grad)
    torch.testing.assert_close(tilted(s, t, .5), alternatives(s, t)["half"])
    with pytest.raises(ValueError):
        tilted(s, t, 1.01)


def test_repetition_uses_only_tokens_before_decision():
    from v78_censor import repeated
    y = [1, 2, 1, 2, 0]
    assert repeated(y, {0, 2, 3}, 2) == 0
    assert repeated(y, {4}, 2) == 1
    assert repeated(y, set(), 2) == 0
    with pytest.raises(ValueError):
        repeated(y, {5}, 2)


def test_normalized_js_scale_diagnostics_match_autograd():
    from v78_standardize import compare, normalize
    rng = torch.Generator().manual_seed(2)
    s = torch.randn(17, 16, dtype=torch.double, generator=rng).log_softmax(-1).requires_grad_()
    t = torch.randn(17, 16, dtype=torch.double, generator=rng)
    mass = s.detach().exp().sum(-1)
    u, a = normalize(s)
    v, _ = normalize(t)
    predictions = compare(s.detach(), t)
    for name, x, y in (("half", s, t), ("unit", u, v), ("matched", s, a.detach()*v)):
        lp, lq = x.log_softmax(-1), y.log_softmax(-1)
        m = torch.logaddexp(lp, lq)-math.log(2.)
        loss = .25*(mass*((lp-m)*lp.exp()+(lq-m)*lq.exp()).sum(-1)).sum()
        grad, = torch.autograd.grad(loss, s)
        torch.testing.assert_close(predictions[name], -grad)
    with pytest.raises(ValueError):
        compare(s, torch.zeros_like(t))


def test_policy_drift_counts_shared_argmax_once_and_handles_truncation():
    from v78_drift import measures
    z = torch.zeros(2, 25)
    z[0, 1:3] = 100.
    z[1, 0] = 100.
    torch.testing.assert_close(measures(z, z), torch.zeros(2, 5))
    b = z.clone()
    b[0, 1] = 0.
    b[1, 1], b[1, 0] = 100., 0.
    result = measures(z, b)
    torch.testing.assert_close(result[:, 4], torch.tensor([.5, 1.]))
    torch.testing.assert_close(result[:, 3], torch.tensor([0., 1.]))
    assert (result[:, 0] > 0).all()


def test_fork_log_odds_change_is_antisymmetric_and_uses_shared_tokens():
    from v78_forks import choice, contrast
    assert choice([1, 3, 5], [1, 3, 4]) == 2
    assert choice([1, 3], [1, 3, 4]) is None
    p, q = torch.zeros(3), torch.tensor([2., 1., -5.])
    d = contrast([9, 1, 4], p, q, 9, 1)
    assert d > 0 and d == -contrast([9, 1, 4], p, q, 1, 9)
    assert contrast([9, 1, 4], p, q, 0, 9) is None


def test_full_diagnostics_include_suffix_excluding_eos(monkeypatch):
    from types import SimpleNamespace
    import v78_offsets as offsets
    codec = SimpleNamespace(raw={1: b"x"}, bytes=lambda ids: b"x"*len(ids))
    row = dict(i=3, text="x"*8193, y=[1]*8193+[0])
    pos = torch.tensor([8191, 8192])
    marks = [(j, "error", "review", None) for j in (8191, 8192, 8193)]
    monkeypatch.setattr(offsets, "manual_marks", lambda *args: marks)
    monkeypatch.setattr(offsets, "calculations", lambda text: [])
    monkeypatch.setattr(offsets, "layout", lambda text: [])
    args = ("test", 3, row, codec, pos)
    assert list(offsets.cases(*args)) == [("review_error", 0)]
    assert list(offsets.cases(*args, horizon=len(row["y"])-1)) == [("review_error", 0), ("review_error", 1)]


def test_full_horizon_keeps_eos_out_and_old_limit_is_still_default():
    from v78_shared_loss import chunks
    col = dict(positions=torch.tensor([8192]), ids=torch.arange(16)[None], teacher=torch.zeros(1, 16))
    with pytest.raises(ValueError):
        list(chunks(8194, col))
    assert list(chunks(8194, col, horizon=16384))[-1][1].tolist() == [0]
    with pytest.raises(ValueError):
        list(chunks(8193, col, horizon=16384))


def test_reuse_first_depends_only_on_scored_text_length():
    from v78_full import check_first, extend_student
    flags = [(1, True, False), (1, False, True), (1, False, True), (1, False, False)]
    rows = [dict(token_ids=[4]*n) for n in (8193, 10, 10, 16384)]
    weights, denom = outcome(flags, rows)
    job = dict(arm="u78_half", step=1, lr=1.e-5, rows=rows, weights=weights, denominator=denom, support={})
    check_first(job, flags)
    rows[0]["token_ids"].append(4)
    job["weights"], job["denominator"] = outcome(flags, rows)
    with pytest.raises(ValueError, match="Long first"):
        check_first(job, flags)
    pref = {0: dict(pos=torch.tensor([[8191, 8000]]), ids=torch.tensor([[2]]), lp=torch.tensor([[-1.]]))}
    extra = {0: dict(pos=torch.tensor([[8192, 8001]]), ids=torch.tensor([[3]]), lp=torch.tensor([[-2.]]))}
    assert extend_student(pref, extra)[0]["ids"].tolist() == [[2], [3]]
    with pytest.raises(ValueError):
        extend_student(pref, pref)
    extra[0]["pos"][0, 1] = 8000
    with pytest.raises(ValueError):
        extend_student(pref, extra)


def test_horizon_partitions_body_and_native_eos():
    from v78_horizon import regions
    for n in (8192, 8193, 8194, 16384):
        masks = regions(n, torch.tensor([0, 2, 8190]))
        assert (sum(x.long() for x in masks.values()) == 1).all()
        assert masks["suffix"].sum() == max(0, n-8193)
        assert masks["eos"][-1] and masks["shared"].sum() == 3
    for pos in ([8192], [2, 2], [-1]):
        with pytest.raises(ValueError):
            regions(8194, torch.tensor(pos))


def test_other_three_baseline_four_slots_and_unordered_groups():
    from v78_stage import shared_outcome
    flags = [((n, k), i < k, k <= i < n) for i in range(4) for n in range(5) for k in range(n+1)]
    rows = [dict(token_ids=[1]*(8300+i)) for i in range(len(flags))]
    old, count = shared_outcome(flags, rows, "u78_cold")
    new, denom = shared_outcome(flags, rows, "u78_loo")
    assert denom == count > 40000
    for i, ((q, ok, bad), before, after) in enumerate(zip(flags, old, new, strict=True)):
        others = [p for j, (key, p, _) in enumerate(flags) if j != i and key == q]
        assert len(others) == 3
        expected = 2*(int(ok)-sum(others)/3) if ok or bad else 0.
        assert torch.equal(after, torch.full_like(before, expected))
        assert torch.equal(after, before*(4./3.))


def test_pure_js_keeps_denominator_and_has_no_terminal_reward():
    from v78_stage import shared_outcome
    flags = [(1, True, False), (1, False, True), (1, False, True), (1, False, False)]
    rows = [dict(token_ids=[4]*n) for n in (16000, 14321, 13987, 12345)]
    g, denom = shared_outcome(flags, rows, "u78_half")
    pure, normalized = shared_outcome(flags, rows, "u78_pure")
    assert normalized == denom == 44308 and g[0][-1] == 1.5 and g[2][-1] == -.5
    assert all(x.shape == y.shape and not y.any() for x, y in zip(g, pure, strict=True))
    flags[1] = (1, True, False)
    assert not any(w.any() for w in shared_outcome(flags, rows, "u78_pure")[0])


def test_projection_reuses_common_positions_and_covers_every_native_suffix():
    from v78_support_worker import project_rows
    from v78_score_energy import energies
    g = torch.Generator().manual_seed(101)
    h = torch.randn(8200, 32, generator=g)
    labels = list(range(32))*256+[0]*8
    pos = torch.tensor([[0, 1], [2, 2], [4, 3], [8191, 8123]])
    table = torch.stack((torch.arange(29), torch.arange(29)+4), dim=1)
    seen = []

    def project(z):
        seen.append(len(z))
        return z

    with_trace, pair = project_rows(project, h, labels, pos, table, 1.7, True)
    assert sum(seen) == len(h)
    without, ref = project_rows(project, h[:8192], labels, pos, table, 1.7, False)
    assert torch.equal(pair, ref) and torch.equal(without["lp"], with_trace["lp"])
    expected = energies(h/1.7, torch.tensor(labels))[:, 2]
    torch.testing.assert_close(with_trace["trace"], expected)
    with pytest.raises(ValueError):
        project_rows(project, h[:-1], labels, pos, table, 1.7, True)


def test_fisher_multiplier_is_shared_and_keeps_four_slot_baseline():
    from v78_fisher import scaled
    flags = [(q, i == 0 and q != 2, i == 1 and q != 2) for i in range(4) for q in range(3)]
    rows = [dict(token_ids=[0, 2, 3, 5]) for _ in flags]
    traces = {i: torch.full((4,), 1. if q == 0 else .25) for i, (q, a, b) in enumerate(flags) if a or b}
    w, denom, scale = scaled(flags, rows, traces)
    assert denom == 40000 and scale[1] == 2*scale[0]
    torch.testing.assert_close(w[0], torch.full_like(w[0], 1.5*scale[0]), rtol=1.5e-7, atol=0.)
    torch.testing.assert_close(w[3], torch.full_like(w[3], -.5*scale[0]), rtol=1.5e-7, atol=0.)
    assert not any(v.any() for i, v in enumerate(w) if i not in traces)
    for invalid in ({**traces, 0: torch.ones(3)}, {**traces, 2: torch.zeros(4)}, {},
                    {**traces, 0: torch.zeros(4), 3: torch.zeros(4)}):
        with pytest.raises(ValueError):
            scaled(flags, rows, invalid)


def test_full_score_energy_agrees_with_autograd_and_fisher_trace():
    from v78_score_energy import energies
    z = torch.tensor([[1., 2., -3.], [20., 0., 0.], [-1., .6, .7]], requires_grad=True)
    y = torch.tensor([1, 0, 2])
    a, b, c = energies(z.detach(), y).T
    loss = z.log_softmax(-1).gather(1, y[:, None]).sum()
    grad, = torch.autograd.grad(loss, z)
    torch.testing.assert_close(grad.square().gather(1, y[:, None]).flatten(), a)
    torch.testing.assert_close(grad.square().sum(1), b)
    p = z.softmax(-1)
    fisher = (torch.eye(3)[None, :, :]-p[:, None]).square().sum(-1)
    torch.testing.assert_close((p*fisher).sum(-1), c)
    assert (a <= b).all() and (b <= 2*a+1e-7).all()
    with pytest.raises(ValueError):
        energies(z, y[:1])


def test_centering_only_removes_the_invalid_slots_from_the_baseline():
    from v78_centering import alternatives
    flags = [(1, True, False), (1, False, True), (1, True, False), (1, False, False)]
    flags += [(2, False, False)]*4 + [(3, True, False)] + [(3, False, False)]*3
    rows = [dict(token_ids=[1]*(i+3)) for i in range(len(flags))]
    weights, denom = outcome(flags, rows)
    batch = dict(rows=rows, weights=weights, denominator=denom, support={0: {}, 8: {}})
    x = alternatives(flags, batch)
    assert x["repeat"][8][0] == 1.5 and x["valid"][0][0].item() == pytest.approx(2/3)
    assert x["valid"][1][-1].item() == pytest.approx(-4/3)
    assert not any(w.any() for w in x["valid"][3:]+x["teacher"])
    batch["support"][3] = {}
    with pytest.raises(ValueError, match="Invalid row"):
        alternatives(flags, batch)


def test_group_length_control_preserves_question_contrasts():
    from v78_group_length import factors, profile
    flags = [(q, i == 1, i == 2) for i in range(4) for q in range(2)]
    lengths = [999, 900, 2, 8, 2, 8, 90, 1000]
    factors_by_q = factors(flags, lengths)
    assert factors_by_q[0]/factors_by_q[1] == pytest.approx(2.)
    g = outcome(flags, [dict(token_ids=[0]*n) for n in lengths], valid_mean=True)[0]
    result = profile(flags, g, [torch.full_like(w, -.3) for w in g])
    assert result["original"]["peak"] == pytest.approx(.8)
    assert result["root"]["peak"] == pytest.approx(.5)
    assert result["root"]["effective"] == pytest.approx(2.)
    with pytest.raises(ValueError):
        profile(flags, g, [torch.ones_like(w) for w in g])


def test_question_predictor_calibrates_on_other_problems_and_skips_unpaired():
    from v78_group_length import predict_sibling
    flags = [(q, True, False) for q in (0, 0, 1, 1, 2)]
    scores = {i: torch.full((4, 3), float(q+1)) for i, (q, _, _) in enumerate(flags)}
    report = predict_sibling(flags, scores)
    assert report["groups"] == 2 and report["rows"] == 4
    assert report["mae"][0] == report["mae"][1] > 0
    assert report["mae"][2:] == [0., 0., 0.]
    scores[0] *= 2
    assert predict_sibling(flags, scores)["mae"][3] == pytest.approx(math.log(2)/2)


def test_frozen_motion_covers_actor_rounding_and_descent_without_mutating_master():
    from v78_centering import block, summarize
    u = torch.tensor([0., 1., 2., -.3, 0.])
    old = u.clone()
    g = torch.tensor([.01, -.1, .005, .2, .004])
    h = torch.tensor([-.03, -.1, .002, .2, .004])
    dots, counts, new = block(u, [g, g, h, h/2], 1e-5)
    summary = summarize(dots, counts)
    assert torch.equal(u, old) and new[0] < 0 and new[1] == 1.
    assert summary["different"] == dict(archived=0, repeat=0, valid=1, teacher=1)
    assert summary["master"]["repeat"]["relative"] == 0
    assert summary["actor"]["valid"]["cosine"] == pytest.approx(0.)
    expected = (old.bfloat16().float()-new) @ g
    assert sum(v[0] for v in summary["actor_descent"].values()) == pytest.approx(float(expected))


def test_literal_check_uses_only_the_contents_of_the_last_box():
    from v78_pilot_check import literal_match, final_boxed_answer
    text = r"The first was \boxed{12}. Finally \boxed { 123 }."
    assert literal_match(final_boxed_answer(text), 123)
    assert not literal_match(final_boxed_answer(text), 12)
    assert not literal_match(None, "123")
    assert not literal_match(r"\boxed{123.0}", 123)


def test_student_engine_table_keeps_missing_rows_in_the_causal_prefix():
    from v78_student_replay import requests, summarize
    task = dict(rows=[dict(prompt_token_ids=[4, 7], token_ids=[1, 2, 3, 9])],
                support={0: dict(positions=torch.tensor([0, 2]), ids=torch.arange(32).view(2, 16).int())})
    r = requests(task)[0]
    assert r["y"] == [1, 2, 3] and r["table"][:, -1].tolist() == r["y"]
    assert r["table"][1].tolist() == [2]*17 and r["table"][2, 15] == 31
    stats = summarize(torch.tensor([[100., -1., 0., 1., 1., 1., .8, .8, 1.],
                                    [4100., 2., 1., 1., 1., -1., .8, .8, 0.]]))
    assert stats["all"]["observed"] == 1 and stats["all"]["cosine"] == 0
    assert stats["late"]["relative"] == 2 and stats["early"]["mean"] is None


def test_replay_nucleus_bound_is_conservative_with_unseen_scores():
    from v78_replay_support import excluded
    generator = torch.Generator().manual_seed(175)
    z = torch.randn(500, 70, generator=generator, dtype=torch.double)*2
    actual = z[:, 0]
    for margin in (0., 1.):
        ruled_out = excluded(z[:, 1:17], actual, margin)
        u = z.clone()
        u[:, 0] += margin
        top, ix = u.topk(20, dim=1)
        p = (top/.7).softmax(1)
        keep = (p.cumsum(1)-p) < .8
        sampled = ((ix == 0) & keep).any(1)
        assert ruled_out.any() and sampled.any() and not (sampled & ruled_out).any()
    assert not excluded(torch.zeros(1, 16), torch.zeros(1)).item()
    with pytest.raises(ValueError):
        excluded(z, actual, -1.)


def test_resume_checks_first_gradient_and_rejects_overwrite(tmp_path):
    import json
    from v77_train import fingerprint
    from v78_resident import check_resume
    root = tmp_path/"u78_skew"
    root.mkdir()
    (tmp_path/"pilot.json").write_bytes(b"inputs")
    info = dict(arm=root.name, step=1, updated_model="saved")
    for name, path in {"binding": root/"step1.pt", "gradient_sha256": root/"gradient1.pt",
                       "worker": tmp_path/"v77_worker.py", "optimizer_source": tmp_path/"v77_train.py",
                       "backward_source": tmp_path/"v78_shared_loss.py"}.items():
        path.write_bytes(name.encode())
        info[name] = fingerprint(path)
    (root/"update1.json").write_text(json.dumps(info))
    (root/"pilot.json").write_text(json.dumps({"model": "saved", "binding": fingerprint(tmp_path/"pilot.json")}))
    check_resume(root, tmp_path, lambda _: "saved")
    with pytest.raises(ValueError):
        check_resume(root, tmp_path, lambda _: "other")
    (root/"gradient1.pt").write_bytes(b"truncated")
    with pytest.raises(ValueError):
        check_resume(root, tmp_path, lambda _: "saved")
    (root/"second.json").touch()
    with pytest.raises(FileExistsError):
        check_resume(root, tmp_path, lambda _: "saved")


def test_remote_teacher_memory_override_applies_to_actions(monkeypatch):
    from v78_resident import teacher_budget
    for name in ("V78_TEACHER_FRACTION", "V78_TEACHER_OFFLOAD"):
        monkeypatch.delenv(name, raising=False)
    assert teacher_budget(actions=True) == ["--fraction", ".90", "--offload", "16"]
    assert teacher_budget() == ["--fraction", ".96"]
    monkeypatch.setenv("V78_TEACHER_FRACTION", ".87")
    monkeypatch.setenv("V78_TEACHER_OFFLOAD", "19")
    assert teacher_budget(actions=True) == teacher_budget() == ["--fraction", ".87", "--offload", "19"]


def test_remote_space_accounts_for_both_models_and_all_shards(tmp_path):
    from v78_resident import layout, required_space
    assert layout("olmo").name == "Olmo-3-7B-Instruct"
    assert layout("qwen").name == "Qwen3-4B"
    assert layout("deepseek").name == "DeepSeek-R1-Distill-Qwen-1.5B"
    with pytest.raises(ValueError):
        layout("unknown")
    with pytest.raises(FileNotFoundError):
        required_space(tmp_path)
    (tmp_path/"model-00001.safetensors").write_bytes(b"a")
    (tmp_path/"model-00002.safetensors").write_bytes(b"bc")
    assert required_space(tmp_path) == 6 + 3*2**30
    assert required_space(tmp_path, persist=True) == 12 + 3*2**30


def test_frozen_actor_reconstruction_never_uses_optimizer(tmp_path):
    import hashlib
    from zipfile import ZipFile
    from v78_joint_influence import replay
    model = torch.nn.Linear(2, 1, bias=False)
    original = {"weight": model.weight.detach().bfloat16()}
    actual = torch.tensor([[1.5, -1.25]], dtype=torch.bfloat16)
    header = bytes(8) + b'{"weight":{"data_offsets":[0,4]}}'
    raw = actual.view(torch.uint8)
    delta = raw ^ original["weight"].view(torch.uint8)
    digest = hashlib.sha256(header+raw.numpy().tobytes()).hexdigest()
    with ZipFile(tmp_path/"model.bf16delta.zip", "w") as z:
        z.writestr("header", header)
        z.writestr("weight", delta.numpy().tobytes())
        z.writestr("sha256", digest)
    (tmp_path/"original.sha256").write_text(digest)
    result = replay(model, tmp_path, original, None, frozen=True)
    assert result["frozen"] and result["different"] == 0 and result["sha"] == digest
    assert torch.equal(model.weight, actual.float()) and model.weight.grad is None
    (tmp_path/"original.sha256").write_text("wrong")
    with pytest.raises(AssertionError):
        replay(model, tmp_path, original, None, frozen=True)


def test_replay_alignment_preserves_master_where_rounding_matches():
    from v78_joint_influence import align_rounding
    x = torch.tensor([1.00007, 1.25, 1.e-5, -0.99999])
    keep = x.clone()
    target = torch.tensor([1., 1.5, 0., -1.], dtype=torch.bfloat16)
    assert align_rounding(x, target) == 2
    assert torch.equal(x.bfloat16(), target) and x[0] == keep[0] and x[-1] == keep[-1]
    assert align_rounding(x, target) == 0


def test_joint_influence_uses_valid_lengths_and_preserves_fixed_inputs():
    from v78_joint_influence import selected, removed
    flags = [(q, i == 0, 0 < i < 3) for i in range(4) for q in "abc"]
    weights = [torch.ones(n) for n in [10, 12, 1]*3] + [torch.zeros(1), torch.zeros(1), torch.zeros(500)]
    cases = selected(flags, weights)
    assert cases["long"] == (36, "b", [1, 4, 7, 10], 36.)
    assert cases["median"][1] == "a"
    task = dict(weights=weights, support={i: i+1 for i in range(9)}, denominator=40000)
    w, s = removed(task, cases["long"][2], True)
    assert s == task["support"] and w[1].sum() == 0 and weights[1].sum() == 12
    w, s = removed(task, cases["long"][2], False)
    assert set(s) == {0, 2, 3, 5, 6, 8} and w[0].sum() == 10 and not w[7].any()
    with pytest.raises(ValueError):
        selected(flags[:-1], weights[:-1])


def test_descent_interpolation_accounts_for_global_adam_clipping():
    from v78_descent import directions
    g = torch.tensor([1.e-8, -.3, .5], dtype=torch.double)
    js = torch.tensor([-3.e-8, .8, .7], dtype=torch.double)
    raw = torch.stack((g, js, g+.5*js, g+js))
    norms = raw.norm(dim=1)
    for alpha in (1., .5):
        obs, motion = directions(g, g+alpha*js, alpha, norms)
        torch.testing.assert_close(obs, raw[:2])
        for x, y in zip(raw, motion, strict=True):
            p = torch.nn.Parameter(torch.zeros_like(x))
            p.grad = x.clone()
            torch.nn.utils.clip_grad_norm_([p], 1.)
            torch.optim.AdamW([p], lr=1.).step()
            torch.testing.assert_close(-p, y)
    with pytest.raises(ValueError):
        directions(g, g, 0., norms)


def test_valid_token_centering_uses_actual_lengths_and_checks_receipt(tmp_path):
    import json
    from v77_stage import sha
    from v78_baseline import verify_token
    flags = [("a", True, False), ("b", False, False), ("c", True, False),
             ("a", False, True), ("b", False, False), ("c", True, False),
             ("a", False, False), ("b", False, False), ("c", False, False),
             ("a", False, True), ("b", False, False), ("c", True, False)]
    rows = [dict(token_ids=[1]*n) for n in (9000, 60, 3, 2000, 8, 15, 16000, 3, 8, 1000, 1, 88)]
    g, denom = outcome(flags, rows, token_mean=True)
    assert g[0].tolist() == [.5]*9000 and g[3].tolist() == [-1.5]*2000
    assert g[9].tolist() == [-1.5]*1000 and not any(x.any() for j,x in enumerate(g) if j not in (0, 3, 9))
    assert denom == 40000
    folder = tmp_path/"u78_token"
    folder.mkdir()
    grades = tmp_path/"grades1.json"
    grades.write_text(json.dumps(dict(flags=flags)))
    task = dict(arm="u78_token", step=1, grades=sha(grades), rows=rows,
                weights=g, denominator=denom, support={0: {}, 2: {}})
    torch.save(task, folder/"step1.pt")
    assert verify_token(folder, 1) == 0
    task["weights"] = outcome(flags, rows)[0]
    torch.save(task, folder/"step1.pt")
    with pytest.raises(ValueError):
        verify_token(folder, 1)


def test_valid_response_mean_preserves_long_tails_and_teacher_and_checks_both_steps(tmp_path):
    import json
    from v77_stage import sha
    from v78_baseline import verify_centered
    from v78_stage import shared_outcome
    flags = [(q, i == 0 and q != 1, i in (1, 2) and q == 0) for i in range(4) for q in range(3)]
    rows = [dict(token_ids=[2]*n) for n in (16000, 72, 12600, 15000, 1, 1, 1, 1, 1, 10, 1, 1)]
    g, denom = shared_outcome(flags, rows, "u78_valid")
    assert denom == 43601 and g[0][-1].item() == pytest.approx(4/3)
    assert g[3][8193].item() == pytest.approx(-2/3) and torch.all(g[3] == g[6][0])
    assert not any(w.any() for i, w in enumerate(g) if i not in (0, 3, 6))
    with pytest.raises(ValueError):
        outcome(flags, rows, token_mean=True, valid_mean=True)
    folder = tmp_path/"u78_valid"
    folder.mkdir()
    for step in (1, 2):
        grades = (folder if step == 2 else tmp_path)/f"grades{step}.json"
        grades.write_text(json.dumps(dict(flags=flags)))
        task = dict(arm="u78_valid", step=step, grades=sha(grades), rows=rows,
                    weights=g, denominator=denom, support={0: {}, 2: {}})
        packet = folder/f"step{step}.pt"
        torch.save(task, packet)
        assert verify_centered(folder, step, "u78_valid") < 1e-6
        task["weights"] = outcome(flags, rows, token_mean=True)[0]
        torch.save(task, packet)
        with pytest.raises(ValueError):
            verify_centered(folder, step, "u78_valid")


def test_missing_and_length_terms_separate_with_shuffled_rows():
    from v78_baseline import moments
    flags = [("a", True, False), ("b", True, False), ("c", False, False),
             ("a", True, False), ("b", False, True), ("c", False, False),
             ("a", False, False), ("b", False, True), ("c", False, False),
             ("a", True, False), ("b", False, True), ("c", False, False)]
    m = moments(flags, [10, 9, 50, 8, 1, 7, 55, 1, 5, 2, 1, 1])
    assert (m["a"]["missing"], m["a"]["length_term"]) == (10, 0)
    assert (m["b"]["missing"], m["b"]["length_term"]) == (0, 12)
    assert m["c"]["missing"] == m["c"]["length_term"] == m["c"]["valid"] == 0
    with pytest.raises(ValueError):
        moments(flags[1:], [2]*11)


def test_singleton_sufficient_bound_and_gradient_energy_interval():
    from v78_forced import singleton_bound, fraction
    p = torch.tensor([[.73, .27, 0.], [.72, .28, 0.], [.72, .14, .14]], dtype=torch.double)
    bound, threshold = singleton_bound(p[:, 0].log())
    assert .72 < threshold < .73 and bound.tolist() == [True, False, False]
    assert (p.log().div(.7).softmax(-1)[:, 0] > .8).tolist() == [True, False, True]
    e = (torch.tensor([1., 0., 0.])-p).square()
    frac = fraction(float(e[bound, 0].sum()/e[:, 0].sum()))
    assert frac["low"] <= e[bound].sum()/e.sum() <= frac["high"]
    with pytest.raises(ValueError):
        singleton_bound(p[:, 0].log(), 1.1)


def test_triangular_negative_derivative_with_shared_mass():
    from v78_triangular import triangular
    s = torch.tensor([[2., -4., -2.], [-51., -.2, -15.]], dtype=torch.double, requires_grad=True)
    t = s.detach().flip(-1)
    p, q = s.softmax(-1), t.softmax(-1)
    lp = s.detach().log_softmax(-1) - .3
    mass = lp.exp().sum(-1)
    loss = .25 * (mass*((p-q).square()/(p+q)).sum(-1)).sum()
    loss.backward()
    torch.testing.assert_close(triangular(lp, t), -s.grad)
    torch.testing.assert_close(triangular(lp, lp), torch.zeros_like(lp))


def test_top_ties_and_conditional_entropy_derivative():
    from v78_confidence import agreement, entropy, features
    x = torch.tensor([[1., 1., .5], [0., 1., 4.], [0., 1., 2.]], dtype=torch.double)
    y = x.flip(-1)
    same, unique = agreement(x, y)
    assert same.tolist() == [True, False, False]
    assert unique.tolist() == [False, True, True]
    _, exact = torch.autograd.functional.jvp(lambda v: entropy(v.log_softmax(-1)), x, y)
    torch.testing.assert_close(features(x.log_softmax(-1), y, x == 0, y)[:, 3], exact)


def test_candidate_logp_direction_includes_full_normalizer():
    from v78_positions import logp_changes
    x = torch.tensor([[1., 3., -1., 2.], [2., 0., 4., -1.]], dtype=torch.double)
    step = torch.tensor([[.1, -.1, 0., 0.], [-.5, .5, 0., 0.]], dtype=torch.double)
    hit = torch.tensor([[True, False], [False, False]])
    other, sampled = logp_changes(x.log_softmax(-1)[:, :2], step[:, :2], hit)
    _, exact = torch.autograd.functional.jvp(lambda v: v.log_softmax(-1), x, step)
    torch.testing.assert_close(other, exact[:, 3])
    torch.testing.assert_close(sampled, exact[[0, 1], [0, 2]])
    with pytest.raises(ValueError):
        logp_changes(x, step, torch.ones_like(x))


def test_canonical_negatives():
    assert candidates("02", [r"\boxed{ -03 }", r"\boxed{+2}", r"\boxed{+0001}", r"\boxed{1}",
                             r"\boxed{1+0}", None, "12"]) == ["2", "-3", "1"]
    with pytest.raises(ValueError):
        candidates("2+3", [])


def test_js_mass_uses_detached_candidate_priors_and_matches_autograd():
    from v78_js_mass import directions
    s = torch.tensor([[-1., -8.], [-4., -5.]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[-9., -8.], [-3., -1.]], dtype=torch.float64)
    a, b = directions(s.detach(), t)
    for deriv, raw in ((a, False), (b, True)):
        m = s.detach().exp().sum(-1, keepdim=True)
        n = t.exp().sum(-1, keepdim=True) if raw else m
        p, q = s.softmax(-1), t.softmax(-1)
        mix = (m*p+n*q)/(m+n)
        loss = .5*(m*p*(p/mix).log()+n*q*(q/mix).log()).sum()
        torch.testing.assert_close(deriv, -torch.autograd.grad(loss, s)[0])
    assert b[0].norm() < a[0].norm()


def test_training_conditional_js_prior_matches_frozen_direction():
    from v78_js_mass import directions
    from v78_shared_loss import contribution
    x = torch.tensor([[-2., -1., 1., -2.], [5., 0., 0., -5.]], requires_grad=True)
    ids = torch.tensor([[0, 1], [0, 2]])
    p = torch.arange(2)
    t = torch.tensor([[-1., -4.], [-7., -5.]], requires_grad=True)
    _, grad = directions(x.detach().log_softmax(-1)[p[:, None], ids], t.detach())
    loss = contribution(x, p, torch.zeros(2), p, ids, t, "prior")
    loss.backward()
    assert t.grad is None
    torch.testing.assert_close(x.grad, torch.zeros_like(x).scatter_(1, ids, -grad.float()), atol=1e-7, rtol=1e-5)


def test_examples_exclude_self_and_duplicate_text():
    from v78_examples import example_prompt
    choices = [(1, "X", "secret"), (2, "Y", "abc"), (3, "Z", "def")]
    result = example_prompt(1, "X", choices)
    assert "secret" not in result and "abc" in result and "def" in result
    with pytest.raises(ValueError):
        example_prompt(3, "X", choices)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux memory-backed descriptor")
def test_job_memory_keeps_exact_gradient_between_workers(tmp_path):
    import os
    import subprocess
    from v78_resident import memory_file
    from v77_train import fingerprint
    fd = memory_file()
    try:
        source = """
from pathlib import Path
import sys
import torch
from v77_train import gradient_path, fingerprint
step = int(sys.argv[1])
path = gradient_path(Path(sys.argv[2]), dict(arm="u78_prior", step=step))
if step == 1:
    torch.save(dict(w=torch.arange(10).float()), path)
else:
    x = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert torch.equal(x["w"], torch.arange(10).float())
print(fingerprint(path))
"""
        env = dict(os.environ, V78_GRADIENT_FD=str(fd),
                   PYTHONPATH=str(Path(__file__).resolve().parents[1]/"scripts/analysis"))
        for step in ("1", "2"):
            sha = subprocess.check_output([sys.executable, "-c", source, step, tmp_path],
                                          env=env, pass_fds=(fd,), text=True).strip()
            assert fingerprint(Path(f"/proc/self/fd/{fd}")) == sha
        assert not list(tmp_path.iterdir())
    finally:
        os.close(fd)


def test_question_scaling_preserves_sibling_ratios():
    from v78_question import factors, concentration
    flags = [("x", True, False), ("y", True, False), ("x", False, True), ("z", False, False)]
    w = [torch.ones(1), torch.ones(4), -torch.ones(7), torch.zeros(9)]
    assert factors(flags, w, "question", 1.) == [.75, 1.5, .75, 0.]
    scales = factors(flags, w, "question", .5)
    report = concentration(w, flags, scales, [-torch.ones_like(t) for t in w])
    assert report["share"] == pytest.approx(.5)
    assert report["lower"] == pytest.approx(1/3)
    assert report["upper"] == pytest.approx(2/3)


def test_influence_matches_two_wins_and_keeps_shuffled_siblings_together():
    from v78_influence import cases
    flags = [(j, i < 2, i >= 2 and j != 3) for i in range(4) for j in range(4)]
    rows = [dict(token_ids=[0]*(q+1)) for q, _, _ in flags]
    assert cases(flags, rows) == dict(long=(12, 2, [2, 6, 10, 14]), median=(8, 1, [1, 5, 9, 13]))
    with pytest.raises(ValueError):
        cases(flags[:-1], rows[:-1])


def test_influence_compares_independent_adamw_steps_without_changing_model():
    from v78_influence import compare
    model = torch.nn.Linear(3, 1, bias=False)
    start = torch.tensor([[.00001, .00002, .00003]])
    with torch.no_grad():
        model.weight.copy_(start)
    first = {"weight": torch.tensor([[.1, .2, .3]])}
    full = {"weight": torch.tensor([[-.2, .3, .4]])}
    model.weight.grad = torch.tensor([[-.2, .3, -.4]])
    result = compare(model, full, first, 1e-5)
    assert torch.equal(model.weight, start)
    assert result["gradient"]["relative"] == pytest.approx(.8/math.sqrt(.29))
    assert result["changed_counts"] == [3, 3, 1]
    assert result["master_motion"]["cosine"] < 1
    assert result["actor_motion"]["relative"] > 0


def test_boundaries_drop_box_crossing_token_and_incomplete_bytes():
    assert list(segments([b"a", b"b\\box", b"ed{1}"])) == [(1, "a")]
    assert list(segments([b"\\boxed{4}"])) == []
    assert list(segments([b"a", b"\xe4", b"\xb8"])) == [(1, "a")]
    pieces = [b"x"] * 255 + [b"\xe4", b"\xb8", b"\xad"] + [b"y"] * 254
    split = list(segments(pieces))
    assert [end for end, _ in split] == [255, 512]
    assert split[-1][1] == "x"*255 + "中" + "y"*254
    assert [end for end, _ in segments([b"x"] * 16384)] == [4096, 8192, 12288, 16384]


def test_denominator_and_uniform_opd():
    flags = [("a", True, False), ("a", False, True), ("a", False, True), ("a", False, False)]
    rows = [dict(token_ids=[1]*16000) for _ in range(4)]
    g, denom = outcome(flags, rows)
    assert denom == 48000
    assert [float(x[0]) for x in g] == [1.5, -.5, -.5, 0.]
    scores = [torch.ones_like(w) for w in g]
    left, full = (bounded(flags, g, scores, h) for h in (8192, 16384))
    for i in range(3):
        assert torch.equal(left[i][:8192], full[i][:8192])
        torch.testing.assert_close(left[i][:8192]-g[i][:8192], torch.full((8192,), 2*math.tanh(.5)))
        assert torch.equal(left[i][8192:], g[i][8192:])
        assert full[i][-2] != g[i][-2] and full[i][-1] == g[i][-1]
    assert not full[-1].any()


def test_progress_all_wrong_and_terminal_conservation():
    flags = [("a", False, True)] * 4
    rows = [dict(token_ids=[1, 2, 3, 4, 5]) for _ in range(4)]
    g, denom = outcome(flags, rows)
    assert denom == 40000 and all(not a.any() for a in g)
    scores = {"0": [-900., -900.], "0.1.2": [0., -math.log(3)], "0.1.3": [-math.log(3), 0.]}
    task = dict(inputs={k: dict(ys=[[1], [2]]) for k in scores},
                layout={"0": dict(question="a", rows={"1": [[2, "0.1.2"], [3, "0.1.3"]]})})
    out, report = progress(task, scores, rows, flags, g)
    assert all(not x.any() for x in g)
    torch.testing.assert_close(out[1], torch.tensor([.25, .25, -.5, 0., 0.]))
    assert sum(x["d"] for x in report) == pytest.approx(-.25)
    assert support([-999., -999.]) == .5
    with pytest.raises(ValueError):
        support([0, math.nan])
    with pytest.raises(ValueError):
        progress(task, {"0": [0, 1]}, rows, flags, g)


def test_waves_visit_every_pair_after_prior_prefix():
    inputs = {key: {"ys": [[2]] * n} for key, n in [("0", 2), ("0.1.3", 2), ("0.1.8", 2), ("1", 4)]}
    batches = list(waves(inputs, 8))
    assert [p for wave in batches for p in wave if p[0].startswith("0.")] == [
        ("0.1.3", 0), ("0.1.3", 1), ("0.1.8", 0), ("0.1.8", 1)]
    assert sorted(p for wave in batches for p in wave) == sorted((k, i) for k, row in inputs.items()
                                                                 for i in range(len(row["ys"])))


@pytest.mark.parametrize("start,base,target", [(2321, 2234, 2441), (3075, 3503, 3504),
                                               (3122, 3178, 3242), (4066, 3879, 4186)])
def test_exact_gate(start, base, target):
    from v78_report import acceptance
    assert acceptance(target, start, base)["passed"]
    assert not acceptance(target-1, start, base)["passed"]


def test_passing_recipes_require_all_three_in_the_same_arm():
    from v78_index import passing_recipes
    main = {"granite", "qwen", "deepseek"}
    panels = {k: (main - {k}) | {"olmo"} for k in main}
    assert passing_recipes(panels) == []
    panels.update(one=main, two=main | {"olmo"})
    assert passing_recipes(panels) == ["one", "two"]


def test_completion_controls_preserve_full_groups_and_mask_invalid():
    from v78_completion import weights
    flags = [(q, j < p, p <= j < n) for j in range(4)
             for q, p, n in [("x", 1, 1), ("y", 2, 4), ("z", 0, 0), ("w", 1, 2)]]
    out = list(weights(flags))
    assert out[0] == dict(raw=1.5, valid=0., scale=.375, shrink=.375)
    assert set(out[1].values()) == {1.}
    assert set(out[9].values()) == {-1.}
    assert out[3]["shrink"] - out[7]["shrink"] == 2.
    assert all((r is None) == (not (p or m)) for r, (_, p, m) in zip(out, flags, strict=True))
    with pytest.raises(ValueError):
        list(weights(flags[:-1]))


def test_result_scale_projection_and_simulation_do_not_modify_actor():
    from v78_result_scale import moments, summarize
    a = torch.tensor([[1., 0., 0.], [1., 1., 0.], [1., 1., 1.]], dtype=torch.double)
    summary = summarize(a @ a.T)
    assert summary["aligned_fraction"] == pytest.approx(.5)
    assert summary["control_to_js"] == pytest.approx(2**-.5)
    assert summary["fitted_scalar"] == pytest.approx(1.)
    with pytest.raises(ValueError):
        summarize(torch.ones(3, 3))
    actor = torch.nn.Linear(3, 1, bias=False)
    actor.weight.data.zero_()
    original = actor.weight.detach().clone()
    grads = [{"weight": x.float()[None]} for x in a]
    result = moments(actor, grads, 1e-5)
    assert result["gradient"] == summary
    assert result["bf16_update"]["aligned_fraction"] == pytest.approx(.5)
    assert torch.equal(actor.weight, original)


def test_probe_score_rows_reference_and_boundary_retry(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from v78_teacher import query

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    inputs = {"k": {"p": [10, 11], "ys": [[5, 7, 9]]}}
    calls = []

    class Engine:
        def generate(self, prompts, settings, use_tqdm):
            p = settings[0]
            assert p.prompt_logprob_start == 1
            assert p.prompt_logprob_token_ids == [[5], [7], [9]]
            assert prompts[0]["prompt_token_ids"] == [10, 11, 5, 7, 9]
            cold = p.skip_reading_prefix_cache
            calls.append(cold)
            return [SimpleNamespace(prompt_token_ids=prompts[0]["prompt_token_ids"],
                                    num_cached_tokens=0 if cold else 3,
                                    prompt_logprobs=[None, None] + [{i: SimpleNamespace(logprob=-1.)}
                                                                   for i in (5, 7, 9)],
                                    prompt_token_id_logprobs=-np.ones((3, 1)) if cold else None)]
    errors = []
    full, _, _ = query(Engine(), inputs, [("k", 0)], False, reference=True, joint_errors=errors)
    sparse, hits, retry = query(Engine(), inputs, [("k", 0)], True)
    assert errors == [0.] and full == sparse == {("k", 0): -3.}
    assert calls == [True, False, True] and hits == 3 and retry == 5


def test_root_length_keeps_per_trajectory_energy_independent_of_length():
    from v78_stage import root_length
    flags = [("a", True, False), ("a", False, True), ("a", False, True), ("a", False, False)]
    w = [torch.ones(1), -torch.ones(9), -torch.ones(2), torch.zeros(16000)]
    result = root_length(flags, w)
    for a, b in zip(result, w):
        assert torch.equal(a.sign(), b.sign())
    assert [float(x.square().sum()) for x in result] == pytest.approx([4., 4., 4., 0.])


def test_prefix_question_weights_and_no_final_leakage():
    from types import SimpleNamespace
    from v78_prefix_audit import inspect, paired

    result = paired({"a": [[.25], [.75]], "b": [[.75]*3, [.25]], "c": [[.4], [.4]], "d": [[], [.2]]})
    assert (result["n"], result["pairs"], result["ties"], result["auc"]) == (3, 5, 1, .5)
    flags = [("x", True, False), ("x", False, True)]
    task = dict(layout={"0": dict(question="x", values=["7", "8"],
                                    rows={"0": [[1, "a"], [2, "b"], [3, "c"]],
                                          "1": [[1, "d"], [2, "e"]]})},
                inputs={"a": dict(p="17"), "d": dict(p="7")})
    scores = {k: ([-2., 0.] if k in ("a", "e") else [0., -2.]) for k in "abcde"}
    tok = SimpleNamespace(decode=lambda p, **kw: "Student work so far, which may contain mistakes\n"+p+
                          "\n\nGiven the problem and the work so far")
    data = inspect(task, flags, scores, tok)
    assert data["half"]["auc"] == 0.
    assert data["penultimate"]["auc"] == .5
    assert data["last"]["auc"] == data["last_gain"]["auc"] == 1.
    assert data["half_without_numbers"]["n"] == 0


def test_conditional_contrast_same_native_ids_and_unscored_suffix():
    from v78_contrast import evidence

    plan = dict(native_response_ids={"teacher": [4, 5, 6, 7]}, source_token_ids=[9, 10, 11, 12],
                units=[dict(valid=True, ranges=dict(teacher=[0, 2], student=[0, 1])),
                       dict(valid=True, ranges=dict(teacher=[2, 3], student=[1, 3])),
                       dict(valid=False, ranges=dict(teacher=[3, 4], student=[3, 4]))])
    positive = [-1., -2., -5., -3.]
    negative = [[-4., -3., -2., -1.], [-4., -1., -4., -3.]]
    delta = evidence(plan, [positive]+negative, 6)
    assert delta.tolist() == pytest.approx([2*math.tanh(.75), -2*math.tanh(1), -2*math.tanh(1), 0, 0, 0])
    assert torch.equal(evidence(plan, [positive]+negative[::-1], 6), delta)
    assert not evidence(plan, [positive, positive], 6).any()
    with pytest.raises(ValueError):
        evidence(plan, [positive], 6)


def test_token_offsets_leave_siblings_out_and_respect_masks_eos_and_range():
    from v78_stage import remove_token_bias

    flags = [("a", True, False), ("a", False, True), ("b", True, False),
             ("c", False, True), ("c", False, False)]
    rows = [dict(token_ids=[1, 1, 2, 1, 1]) for _ in flags]
    scores = [torch.tensor([x, x, x, 20., 20.]) for x in [1., 3., 4., 6., 100.]]
    masks = [[True, False, True, True, True] for _ in flags]
    masks[2][2] = masks[3][2] = False
    out = remove_token_bias(rows, flags, scores, masks, horizon=3)
    assert [float(a[0]) for a in out] == pytest.approx([1-10/3, 3-10/3, 4-8/3, 6-6/3, 0])
    assert [float(a[2]) for a in out] == [1., 3., 0., 0., 0.]
    assert all(not a[[1, 3, 4]].any() for a in out)
    assert all(not a[-1] for a in remove_token_bias(rows, flags, scores, masks))


def test_shared_mapping_is_bijective_skips_special_and_uses_raw_bytes():
    from types import SimpleNamespace
    from v78_support import shared_ids, top_shared
    a = SimpleNamespace(raw={0: b"a", 1: b"c", 2: b"b", 3: b"c", 4: b"e"}, special=set(), eos={4})
    b = SimpleNamespace(raw={1: b"b", 2: b"c", 3: b"e", 4: b"a"}, special={3}, eos=set())
    table = shared_ids(a, b)
    assert table.tolist() == [[0, 4], [2, 1]]
    logits = torch.tensor([[0., 7., 2., 5., 9.]])
    pair, lp = top_shared(logits, table, 2)
    assert pair.tolist() == [[[2, 1], [0, 4]]]
    torch.testing.assert_close(lp, logits.log_softmax(-1)[:, [2, 0]])


def test_first_common_prefix_only_and_horizon():
    from v78_support import slots
    from v78_spans import span_masks
    plan = dict(units=[dict(valid=True, ranges=dict(student=[0, 2], teacher=[0, 1])),
                       dict(valid=False, ranges=dict(student=[2, 3], teacher=[1, 2])),
                       dict(valid=True, ranges=dict(student=[3, 4], teacher=[2, 3])),
                       dict(valid=True, ranges=dict(student=[4, 5], teacher=[3, 5]))])
    assert slots(plan, 4).tolist() == [[0, 0], [3, 2]]
    assert span_masks(plan, 5).tolist() == [1, 1, -1, 0, 2]


def test_shared_direction_reverse_kl_matches_autograd_and_zero_sum():
    from v78_support_report import direction
    s = torch.tensor([[.4, -.7, -1.2], [5., 3., 1.]], dtype=torch.double, requires_grad=True)
    t = torch.tensor([[-.8, 1.3, -2.4], [1., 1., -1.]], dtype=torch.double)
    kl = (s.softmax(-1)*(s.log_softmax(-1)-t.log_softmax(-1))).sum()
    d = direction(s.detach(), t)
    torch.testing.assert_close(d, -torch.autograd.grad(kl, s)[0])
    torch.testing.assert_close(d.sum(-1), torch.zeros(2, dtype=torch.double))
    torch.testing.assert_close(direction(s, t-30.), d)


def test_shared_loss_with_realized_rewards_matches_unsplit_and_isolated_gradient():
    from v78_shared_loss import chunks, contribution
    from v78_support_report import direction

    gen = torch.Generator().manual_seed(42)
    logits = torch.randn((9, 23), generator=gen, requires_grad=True)
    ids = torch.stack([torch.randperm(23, generator=gen)[:16] for _ in range(4)])
    pos = torch.tensor([0, 2, 3, 7])
    tp = torch.randn((4, 16), generator=gen, requires_grad=True)
    labels = torch.arange(9)
    reward = torch.full((9,), -.5)
    pack = dict(positions=pos, ids=ids, teacher=tp)
    loss = sum(contribution(logits[sl], labels[sl], reward[sl], p, t, w)
               for sl, p, t, w in chunks(9, pack, width=3))
    unsplit = contribution(logits, labels, reward, pos, ids, tp)
    torch.testing.assert_close(loss, unsplit)
    loss.backward()
    assert tp.grad is None
    grad = (logits.detach().softmax(-1)-torch.nn.functional.one_hot(labels, 23))*reward[:, None]
    mass = logits.detach().softmax(-1)[pos[:, None], ids].sum(-1, keepdim=True)
    grad[pos[:, None], ids] -= mass*direction(logits.detach()[pos[:, None], ids], tp.detach()).float()
    torch.testing.assert_close(logits.grad, grad)
    with pytest.raises(ValueError):
        list(chunks(9, dict(pack, positions=torch.tensor([0, 2, 3, 8]))))


def test_shared_worker_audit_rejects_fallback_to_result_only(tmp_path):
    import json
    from pathlib import Path
    import v78_shared_loss
    from v78_report import verify_support
    from v77_stage import sha

    source = sha(Path(v78_shared_loss.__file__))
    hashes = dict(student="a", teacher="b")
    (tmp_path/"coverage1.json").write_text(json.dumps(dict(strict=dict(n=3), other=dict(n=1), hashes=hashes)))
    meta = dict(shared_source=source, backward_source=source, support_sources=hashes, shared_rows=4)
    verify_support(meta, tmp_path, 1)
    for key in meta:
        with pytest.raises(ValueError):
            verify_support(dict(meta, **{key: None}), tmp_path, 1)


def test_reference_rejects_invalid_or_foreign_solution():
    from v78_reference import checked
    row = dict(id="T", question="2 + 4", answer="6")
    ref = dict(row, finish_reason="stop", stop_reason=None, text=r"Result \boxed{6}")
    assert checked(row, ref).startswith("2 + 4\nReference solution")
    for change in (dict(answer="5"), dict(question="2 + 3"), dict(text=r"\boxed{7}"),
                   dict(stop_reason="repetition_detected"), dict(finish_reason="length")):
        with pytest.raises(ValueError):
            checked(row, {**ref, **change})


def test_divergence_audit_matches_autograd():
    from v78_logit_audit import divergence_updates
    s = torch.tensor([[.5, -.1, .3], [.2, -.6, .1]], requires_grad=True, dtype=torch.double)
    t = torch.tensor([[2., -1., -1.], [-1., -3., 2.]], dtype=torch.double)
    logp = s.log_softmax(-1)-.4
    p = s.softmax(-1)
    q = t.softmax(-1)
    m = (p+q)/2
    scale = logp.detach().exp().sum(-1)
    def kl(x, y):
        return torch.dot(scale, (x*(x.log()-y.log())).sum(-1))
    d = divergence_updates(logp.detach(), t)
    torch.testing.assert_close(d["reverse"], -torch.autograd.grad(kl(p, q), s, retain_graph=True)[0])
    torch.testing.assert_close(d["js4"], -torch.autograd.grad(2*(kl(p, m)+kl(q, m)), s)[0])


def test_calibration_against_dense_solve_and_per_prefix_invariance():
    from v78_offsets import bias
    ids = torch.tensor([[0, 1, 4], [2, 1, 4], [1, 2, 0]])
    logits = torch.tensor([[.5, 1., -.1], [1., -.7, -.1], [.2, .8, .1]], dtype=torch.double)
    lp = logits.log_softmax(-1)-torch.tensor([.3, .1, .6])[:, None]
    t = logits.flip(1)
    p = lp.softmax(-1)
    w = lp.exp()
    proj = torch.nn.functional.one_hot(ids, 5).double()
    h = torch.diag_embed(w) - w[:, :, None]*p[:, None, :]
    cov = proj.transpose(1, 2)@h
    expected = torch.linalg.solve((cov@proj).sum(0)+torch.eye(5), (cov@(t-lp)[:, :, None]).sum(0)[:, 0])
    b, _ = bias(ids, lp, t)
    torch.testing.assert_close(b, expected)
    torch.testing.assert_close(bias(ids, lp, t+torch.tensor([.4, .3, -1.])[:, None])[0], expected)
    assert torch.equal(bias(ids, lp, lp)[0], torch.zeros_like(expected))


@pytest.mark.parametrize("criterion,factor", [("js", .25), ("js4", 1.), ("js_half", .125)])
def test_shared_js_has_the_correct_scale_and_masks(criterion, factor):
    from v78_shared_loss import contribution
    from v78_logit_audit import divergence_updates
    gen = torch.Generator().manual_seed(121)
    logits = torch.randn(8, 30, generator=gen, requires_grad=True)
    ref = torch.randn(3, 16, generator=gen, requires_grad=True)
    ids = torch.stack([torch.randperm(30, generator=gen)[:16] for _ in range(3)])
    pos = torch.tensor([0, 4, 5])
    y = torch.arange(len(logits))
    w = torch.full_like(y, .5, dtype=torch.float)
    loss = contribution(logits, y, w, pos, ids, ref, criterion=criterion)
    loss.backward()
    assert ref.grad is None
    lp = logits.detach().log_softmax(-1)
    exp = (lp.exp()-torch.nn.functional.one_hot(y, 30))*w[:, None]
    d = divergence_updates(lp[pos[:, None], ids], ref.detach())["js4"]
    exp[pos[:, None], ids] -= factor*d.float()
    torch.testing.assert_close(logits.grad, exp)
    with pytest.raises(ValueError):
        contribution(logits, y, w, pos, ids, ref, criterion="unknown")


def test_js_requires_its_declared_criterion_and_uses_common_first_batch(tmp_path):
    import json
    import v78_shared_loss
    from v78_report import verify_support
    from v77_stage import sha
    source = sha(Path(v78_shared_loss.__file__))
    shared = tmp_path/"u78_shared"
    shared.mkdir()
    hashes = {"teacher": "t", "student": "s"}
    (shared/"coverage1.json").write_text(json.dumps(dict(strict=dict(n=2), hashes=hashes)))
    meta = dict(arm="u78_js", shared_source=source, backward_source=source,
                support_sources=hashes, shared_rows=2)
    with pytest.raises(ValueError):
        verify_support(meta, tmp_path/"u78_js", 1)
    verify_support(dict(meta, criterion="js"), tmp_path/"u78_js", 1)
    with pytest.raises(ValueError):
        verify_support(dict(meta, arm="u78_prior", criterion="js"), tmp_path/"u78_prior", 1)
    verify_support(dict(meta, arm="u78_prior", criterion="prior"), tmp_path/"u78_prior", 1)
    with pytest.raises(ValueError):
        verify_support(dict(meta, arm="u78_half", criterion="js"), tmp_path/"u78_half", 1)
    verify_support(dict(meta, arm="u78_half", criterion="js_half"), tmp_path/"u78_half", 1)


def test_sampling_js_matches_full_conditional_update_only_at_policy():
    from v78_logit_audit import divergence_updates
    from v78_sampling import expected, js_reward
    lp = torch.tensor([[.95, .04, .01], [.40, .35, .25]], dtype=torch.double).log()
    tp = torch.tensor([[.12, .48, .40], [.20, .32, .48]], dtype=torch.double).log()
    p, full = expected(lp, tp, 1., 1.)
    torch.testing.assert_close(p, lp.exp())
    target = divergence_updates(lp, tp)
    torch.testing.assert_close(full["js"], target["js4"]/4)
    torch.testing.assert_close(full["reverse"], target["reverse"])
    q, trunc = expected(lp, tp, .7, .8)
    assert q[0, 0] == 1 and (q[1] > 0).sum() == 3
    torch.testing.assert_close(trunc["js"][0], (q[0]-p[0])*js_reward(tp[0, 0]-lp[0, 0]))
    assert not torch.allclose(trunc["js"], full["js"])
    with pytest.raises(ValueError):
        expected(lp, tp, .7, 0.)


def test_blind_review_uses_same_prefix_and_verdict_tokens_for_both_outcomes(monkeypatch):
    import v78_review

    class FakeTeacher:
        def apply_chat_template(self, dialogue, **kwargs):
            return dialogue[0]["content"]+"\n"

        def encode(self, text, **kwargs):
            for tag, code in (("Yes", 1), ("No", 2)):
                if text.endswith(tag):
                    return list(text[:-len(tag)].encode())+[code]
            return list(text.encode())

    class Codec:
        eos = {3}
        raw = {0: b"prefix", 1: b"\\boxed{12345}", 2: b"\\boxed{99999}"}

    monkeypatch.setattr(v78_review, "read", lambda _: [{"id": "a", "question": "Task", "answer": 12345}])
    task = v78_review.prepare([dict(token_ids=[0, j, 3]) for j in (1, 2, 2)],
                              [("a", True, False), ("a", False, True), ("a", False, False)],
                              Codec(), FakeTeacher())
    assert set(task["inputs"]) == {"0", "0.0.1", "0.1.1"}
    r = task["inputs"]["0.0.1"]
    assert r == task["inputs"]["0.1.1"] and r["ys"] == [[2], [1]]
    assert b"prefix" in bytes(r["p"]) and b"12345" not in bytes(r["p"])
    with pytest.raises(AssertionError):
        v78_review.matched(task, {"layout": {"0": dict(question="a", rows={})}})


def test_joint_review_schedules_one_row_per_prefix_and_retries_cache_boundary(monkeypatch):
    from types import SimpleNamespace
    from v78_teacher import verdicts
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))

    class Engine:
        def reset_prefix_cache(self):
            self.seen = []

        def generate(self, requests, params, use_tqdm):
            ans = []
            for item, opts in zip(requests, params, strict=True):
                ids = item["prompt_token_ids"]
                assert opts.prompt_logprob_token_ids == [[7, 8]]
                assert opts.prompt_logprob_start == len(ids)-2 and ids[-1] == 7
                if not opts.prompt_logprobs:
                    self.seen.append(ids)
                hit = len(ids)-1 if not opts.skip_reading_prefix_cache and ids[0] == 1 else 0
                logp = torch.tensor([[.75, .25]]).log()
                check = {j: SimpleNamespace(logprob=float(v)) for j, v in zip((7, 8), logp[0])}
                ans.append(SimpleNamespace(prompt_token_ids=ids, num_cached_tokens=hit,
                                           prompt_token_id_logprobs=None if hit else logp, prompt_logprobs=[check]))
            return ans

    engine = Engine()
    data = {str(i): dict(p=[i, 4], ys=[[7], [8]]) for i in range(3)}
    result = verdicts(engine, dict(mode="review", inputs=data), 2)
    assert result["stats"]["requests"] == 3 and result["stats"]["retry_tokens"] == 3
    assert len(engine.seen) == 4 and engine.seen.count([1, 4, 7]) == 2
    assert result["stats"]["comparisons"] == 6
    assert all(support(v) == pytest.approx(.75) for v in result["scores"].values())


def test_teacher_siblings_are_separated_and_scores_are_suffix_only(monkeypatch):
    from types import SimpleNamespace
    from v78_teacher import actions, action_batches
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    items = {str(i): dict(p=[i//4, 9], y=[13, 14, i+1]) for i in range(8)}
    assert list(action_batches(items, 2)) == [["0", "4"], ["1", "5"], ["2", "6"], ["3", "7"]]

    class Engine:
        def generate(self, requests, params, use_tqdm):
            ans = []
            for req, opts in zip(requests, params, strict=True):
                ids = req["prompt_token_ids"]
                assert opts.prompt_logprob_start == 1
                assert opts.prompt_logprob_token_ids == [[j] for j in ids[2:]]
                hit = 0 if opts.skip_reading_prefix_cache else (2 if ids[-1] == 2 else 1)
                ref = [{j: SimpleNamespace(logprob=-j)} for j in ids]
                z = None if hit == 2 else -torch.tensor(ids[2:], dtype=torch.float32)[:, None]
                ans.append(SimpleNamespace(prompt_token_ids=ids, num_cached_tokens=hit,
                                           prompt_token_id_logprobs=z, prompt_logprobs=ref))
            return ans

    res = actions(Engine(), dict(mode="teacher", inputs=items), 2)
    assert res["stats"]["total"] == 40 and res["stats"]["cached"] == 5
    assert res["stats"]["retry_tokens"] == 5 and res["stats"]["prefill"] == 40
    assert res["scores"] == {str(i): [-13, -14, -i-1] for i in range(8)}


def test_reward_temperature_bounds_full_softmax():
    from v78_reward_temperature import coordinate_bounds

    gen = torch.Generator().manual_seed(7721)
    z = torch.randn((100, 439), generator=gen, dtype=torch.double)*3.
    p = z.softmax(-1)
    a = (1-p[:, 0]).square()
    b = a+p[:, 1:].square().sum(-1)
    moments = torch.stack((a, b, 1.-p.square().sum(-1)), dim=1)
    for t in (.5, .7, .9, 1.):
        old, lo, hi = coordinate_bounds(moments, t).T
        exact = 1.-(z/t).softmax(-1)[:, 0]
        torch.testing.assert_close(old, 1.-p[:, 0])
        assert (lo <= exact+1.e-12).all() and (hi >= exact-1.e-12).all()
    with pytest.raises(ValueError):
        coordinate_bounds(torch.tensor([[.2, .6, .1]]))
    with pytest.raises(ValueError):
        coordinate_bounds(moments, 1.1)


def test_reward_temperature_sign_and_zero_crossing():
    from v78_reward_temperature import coordinate_bounds, signed_interval

    # A two-action distribution attains both bounds.
    b = coordinate_bounds(torch.tensor([[0., 0., 0.], [.25, .5, .5], [1., 2., 0.]]))
    torch.testing.assert_close(b, torch.tensor([[0., 0., 0.], [.5, .5, .5], [1., 1., 1.]], dtype=torch.double))
    x = signed_interval(torch.tensor([[.4, .2, .5], [.4, .2, .5]]),
                        torch.tensor([-1., 1.]), torch.tensor([.3, .1]))
    torch.testing.assert_close(x, torch.tensor([[-.1, -.2, .1, .1, 0., .2], [.5, .3, .6, .5, .3, .6]]))
