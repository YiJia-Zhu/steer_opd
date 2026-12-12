"""Check the one-sided map and its first-batch calibration, without model weights."""

import pytest
import torch

from steer_opd.operators import spherical_contraction
from steer_opd.resumable_core import ROOT


@pytest.fixture
def dynamic(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "runtime/training"))
    import dynamic_sv

    return dynamic_sv


@pytest.mark.parametrize("beta", [0.0, 0.2, 0.5, 0.98, 1.0])
def test_contraction_preserves_norm_and_side(beta):
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(256, 64, dtype=torch.float64, generator=rng)
    v = torch.randn(64, dtype=torch.float64, generator=rng)
    u = v / v.norm()
    y = spherical_contraction(x, v, beta)
    z = x @ u
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
    torch.testing.assert_close(y @ u, z - beta * z.clamp_max(0))
    assert torch.equal(x[z >= 0], y[z >= 0])


def test_degenerate_and_bfloat16():
    x = torch.tensor([[-1, 0], [0, 0], [-3, 4], [1, 2]], dtype=torch.bfloat16)
    v = torch.tensor([1.0, 0.0])
    y = spherical_contraction(x, v, 0.5)
    assert y.dtype == x.dtype
    assert torch.equal(x, spherical_contraction(x, v * 0, 0.5))
    assert torch.equal(y[[0, 1, 3]], x[[0, 1, 3]])
    assert y[2, 0].item() == -1.5
    assert y[2].float().norm().item() == pytest.approx(5.0, abs=0.02)


def test_batch_scale_and_restart(dynamic, tmp_path):
    plan = dict(binding="test", output=str(tmp_path), settings=dict(teacher_layer=35))
    t, s = torch.eye(2)
    with pytest.raises(ValueError, match="Missing initial"):
        dynamic.contraction_scale(plan, 2, {35: (t, s)}, {})
    stats = {}
    assert dynamic.contraction_scale(plan, 1, {35: (t, s)}, stats) == 0.5
    assert stats["initial_gap"] == pytest.approx(2**0.5)
    assert dynamic.contraction_scale(plan, 2, {35: (t, 2 * t + s)}, stats) < 0.5
    assert stats["initial_gap"] == pytest.approx(2**0.5)
    assert dynamic.contraction_scale(plan, 2, {}, stats) == 0
    assert not stats["injected"]
    with pytest.raises(ValueError, match="Invalid contraction"):
        dynamic.contraction_scale(dict(plan, binding="other"), 2, {35: (t, s)}, {})


def test_no_borrowed_direction_when_no_paired_positive(dynamic):
    t, s = torch.eye(2)
    settings = dict(operator="spherical_contraction", alpha=1.0, layer=35)
    pair, stats = dynamic.direction_from_batch([[s, s, t], None], **settings)
    assert stats["usable_questions"] == 1
    torch.testing.assert_close(pair[35], (t, s))
    pair, stats = dynamic.direction_from_batch(
        [None], prev_direction=(t, s), **settings
    )
    assert pair == {} and not stats["injected"]
