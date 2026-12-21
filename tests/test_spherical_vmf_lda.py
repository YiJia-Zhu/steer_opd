"""Unit tests for V5 spherical_vmf_lda_axis (dynamic 1D-LDA kappa + theta-scaled SV rotation)."""

import math
import pytest
import torch

from steer_opd.operators import spherical_vmf_lda_axis
from steer_opd.resumable_core import ROOT


@pytest.fixture
def dynamic(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "runtime/training"))
    import dynamic_sv

    return dynamic_sv


def unit(deg):
    rad = math.radians(deg)
    return torch.tensor([math.cos(rad), math.sin(rad), 0.0], dtype=torch.float64)


@pytest.mark.parametrize("theta", [0.001, 9.434, 17.19, 60.0, 170.0])
@pytest.mark.parametrize("kappa", [30.0, 172.0])
def test_exact_theta_rotation_and_norm_preservation(theta, kappa):
    t, s = unit(-theta / 2.0), unit(theta / 2.0)
    angles = [-8.0, -2.3, 0.0, 6.0]
    h = torch.stack([unit(a) for a in angles]) * 7.0
    out = spherical_vmf_lda_axis(h, 2.5 * t, 4.0 * s, alpha=0.25, kappa=kappa)

    m = (h / 7.0) @ (t - s)
    w = torch.tanh(0.5 * kappa * m).clamp_min(0.0)
    expected = torch.stack([unit(a + 0.25 * float(wi) * theta) for a, wi in zip(angles, w, strict=True)]) * 7.0

    torch.testing.assert_close(out, expected, atol=2e-10, rtol=2e-10)
    torch.testing.assert_close(out.norm(dim=-1), h.norm(dim=-1))
    # Dead zone (m <= 0): exact bitwise no-op
    assert torch.equal(h[2], out[2])
    assert torch.equal(h[3], out[3])


def test_degenerate_and_bfloat16():
    h = unit(-4.0)
    t, s = unit(-8.0), unit(8.0)
    z = torch.zeros_like(t)
    for hh, tt, ss, aa, kk in [
        (h, t, t, 0.2, 150.0),
        (z, t, s, 0.2, 150.0),
        (h, z, s, 0.2, 150.0),
        (h, t, z, 0.2, 150.0),
        (h, t, s, 0.0, 150.0),
        (h, t, s, 0.2, 0.0),
    ]:
        assert torch.equal(hh, spherical_vmf_lda_axis(hh, tt, ss, alpha=aa, kappa=kk))

    # Antipodal prototypes remain finite and norm-preserving
    anti = spherical_vmf_lda_axis(t, t, -t, alpha=0.2, kappa=100.0)
    assert torch.isfinite(anti).all()
    torch.testing.assert_close(anti.norm(), t.norm())

    # BF16 3D shape check
    h3 = torch.stack([unit(-6.0), unit(5.0)]).bfloat16().unsqueeze(0)
    out3 = spherical_vmf_lda_axis(h3, unit(-8.0), unit(8.0), alpha=0.2, kappa=170.0)
    assert out3.dtype == h3.dtype and out3.shape == h3.shape
    assert torch.equal(h3[0, 1], out3[0, 1]) and not torch.equal(h3[0, 0], out3[0, 0])


def test_lda_kappa_equal_question_weighting(dynamic):
    t = unit(-8.6)
    s = unit(8.6)
    chord = t - s  # u_t - u_s

    # Question 0 has 3 student rollouts, Question 1 has 1 student rollout; both questions must get equal weight.
    q0_t = torch.stack([unit(-10.0), unit(-7.0)])
    q0_s1 = torch.stack([unit(6.0), unit(10.0)])
    q0_s2 = torch.stack([unit(7.0), unit(9.0)])
    q0_s3 = torch.stack([unit(8.0), unit(8.0)])

    q1_t = torch.stack([unit(-9.0), unit(-8.0)])
    q1_s1 = torch.stack([unit(5.0), unit(11.0)])

    paired_units = [
        [q0_s1, q0_s2, q0_s3, q0_t],
        None,
        [q1_s1, q1_t],
    ]
    kappa, stats = dynamic.lda_kappa_from_units(t, s, paired_units)

    # Hand-compute exact equal-question mixture moments
    tm0 = q0_t @ chord
    tm1 = q1_t @ chord
    mt_mean = 0.5 * (tm0.mean().item() + tm1.mean().item())
    vt = 0.5 * ((tm0 * tm0).mean().item() + (tm1 * tm1).mean().item()) - mt_mean**2

    sm0_list = [r @ chord for r in (q0_s1, q0_s2, q0_s3)]
    sm0_m1 = sum(x.mean().item() for x in sm0_list) / 3.0
    sm0_m2 = sum((x * x).mean().item() for x in sm0_list) / 3.0
    sm1 = q1_s1 @ chord
    ms_mean = 0.5 * (sm0_m1 + sm1.mean().item())
    vs = 0.5 * (sm0_m2 + (sm1 * sm1).mean().item()) - ms_mean**2

    expected_kappa = (mt_mean - ms_mean) / (0.5 * (vt + vs))
    assert kappa == pytest.approx(expected_kappa, rel=1e-6)
    assert stats["lda_kappa"] == pytest.approx(expected_kappa, abs=1e-3)
    assert stats["lda_d_prime"] > 0.0


def test_direction_from_batch_packs_kappa_and_fallback(dynamic):
    t = unit(-8.6).float()
    s = unit(8.6).float()
    q_t = torch.stack([unit(-10.0), unit(-7.0)]).bfloat16()
    q_s = torch.stack([unit(6.0), unit(11.0)]).bfloat16()

    # Must fail loudly if paired_units is omitted
    with pytest.raises(ValueError, match="paired_units"):
        dynamic.direction_from_batch([[s, t]], layer=35, operator="spherical_vmf_lda_axis", alpha=0.2)

    vectors, summary = dynamic.direction_from_batch(
        [[s, t]],
        layer=35,
        operator="spherical_vmf_lda_axis",
        alpha=0.2,
        paired_units=[[q_s, q_t]],
    )
    assert summary["injected"] is True
    assert summary["lda_kappa"] > 0.0
    h1, h2 = vectors[35]
    # h1 carries kappa in its norm and u_t in its direction; h2 is u_s
    assert h1.norm().item() == pytest.approx(summary["lda_kappa"], rel=1e-3)
    torch.testing.assert_close(h1 / h1.norm(), t, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h2, s, atol=1e-5, rtol=1e-5)

    # Empty batch falls back cleanly to prev_direction, preserving kappa
    fb_vectors, fb_summary = dynamic.direction_from_batch(
        [None],
        layer=35,
        operator="spherical_vmf_lda_axis",
        alpha=0.2,
        prev_direction=(h1, h2),
        paired_units=[None],
    )
    assert fb_summary["injected"] is True
    assert fb_summary["fallback_prev_direction"] is True
    assert fb_summary["lda_kappa"] == pytest.approx(summary["lda_kappa"], rel=1e-3)
    torch.testing.assert_close(fb_vectors[35][0], h1)
    torch.testing.assert_close(fb_vectors[35][1], h2)


@pytest.mark.parametrize(
    ("data_dir", "expected_n"),
    [
        ("data/opd/ot3_n1024_all_train_seed42_v1", 1024),
        ("data/opd/dapo_n14336_all_train_v1", 14336),
        ("data/opd/dapo_tpass_n10336_opd_train_v1", 10336),
        ("data/opd/dapo_tpass_n2048_sft_train_v1", 2048),
    ],
)
def test_build_verl_plan_accepts_all_clean_train_pools(data_dir, expected_n):
    from steer_opd.training.verl_plan import VerlSettings, build_verl_plan

    experiment = {
        "student": "assets/models/Qwen3-4B",
        "teacher": "assets/models/Qwen3.5-35B-A3B",
        "tokenizer_paths": {
            "student": "assets/models/Qwen3-4B",
            "teacher": "assets/metadata/Qwen3.5-35B-A3B",
        },
        "input_data_dir": data_dir,
    }
    plan = build_verl_plan(
        experiment,
        settings=VerlSettings(
            run_name=f"test_pool_{expected_n}",
            gpu_profile="single-gpu-shared",
            gpu_pool=(0,),
            operator="spherical_vmf_lda_axis",
            alpha=0.25,
            teacher_layer=35,
        ),
    )
    assert plan["train_questions"] == expected_n
    assert plan["input_data_dir"] == data_dir

