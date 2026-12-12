"""Regression checks for the isolated angle-budget experiment."""

import math
import torch
import pytest
from pathlib import Path


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts/analysis")
    )
    import theta_probe

    return theta_probe


def unit(deg):
    x = math.radians(deg)
    return torch.tensor([math.cos(x), math.sin(x), 0.0], dtype=torch.float64)


@pytest.mark.parametrize("theta", [0.001, 9.434, 17.19, 60.0, 170.0])
def test_requested_angle_and_norm(api, theta):
    t, s = unit(-theta / 2), unit(theta / 2)
    a = torch.stack([unit(-8), unit(-3), unit(0), unit(8)]) * 7
    result = api.apply_theta(a, 2 * t, 3 * s, 0.2)
    w = torch.tanh(15 * ((a / 7) @ (t - s))).clamp_min(0)
    expected = (
        torch.stack(
            [
                unit(x + 0.2 * y * theta)
                for x, y in zip([-8, -3, 0, 8], w.tolist(), strict=True)
            ]
        )
        * 7
    )
    torch.testing.assert_close(result, expected, atol=2e-10, rtol=2e-10)
    torch.testing.assert_close(result.norm(dim=-1), a.norm(dim=-1))
    assert torch.equal(a[-1], result[-1])


def test_degenerate_inputs(api):
    h = unit(-5)
    t, s = unit(-8), unit(8)
    z = torch.zeros_like(t)
    for a, b, c, d in [
        (h, t, t, 0.2),
        (z, t, s, 0.2),
        (h, t, z, 0.2),
        (h, z, s, 0.2),
        (h, t, s, 0.0),
    ]:
        assert torch.equal(a, api.apply_theta(a, b, c, d))
    out = api.apply_theta(t, t, -t, 0.2)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.norm(), t.norm())


def test_old_rotation_and_side_change(api):
    from steer_opd.operators import slerp

    for theta, cross in [(17.19, True), (9.434, False)]:
        t, s = unit(-theta / 2), unit(theta / 2)
        axis = (s - t) / (s - t).norm()
        phi = math.degrees(math.acos(t @ axis))
        assert abs(phi - (90 + theta / 2)) < 1e-10
        w = math.tanh(15 * float(t @ (t - s)))
        legacy = slerp(t, axis, 0.2 * w)
        exact = api.apply_theta(t, t, s, 0.2)
        approx = slerp(t, axis, 0.2 * w * theta / 90)
        assert (float(legacy @ axis) > 0) == cross
        assert float(exact @ axis) < 0
        assert float(approx @ axis) > float(exact @ axis)


def test_bf16_shape_and_inactive(api):
    h = torch.stack([unit(-10), unit(12)]).bfloat16().unsqueeze(0)
    out = api.apply_theta(h, unit(-5), unit(5), 0.2)
    assert out.dtype == h.dtype and out.shape == h.shape
    assert torch.equal(h[0, 1], out[0, 1]) and not torch.equal(h[0, 0], out[0, 0])
