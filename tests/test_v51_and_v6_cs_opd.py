"""Unit tests for V5.1 (spherical_vmf_lda_proj_axis) and V6 (Section 6 BCD + updated CS-OPD LOO binary filter)."""

import math
import pytest
import torch

from steer_opd.operators import spherical_vmf_lda_axis, spherical_vmf_lda_proj_axis
from steer_opd.resumable_core import ROOT, digest


@pytest.fixture
def dynamic(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "runtime/training"))
    import dynamic_sv

    return dynamic_sv


@pytest.fixture
def patched_losses():
    import importlib.util
    from pathlib import Path
    import subprocess
    import sys

    out = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/prepare_training_runtime.py"), "--dynamic-sv"],
        text=True,
    ).strip()
    losses_path = Path(out) / "steer_opd/training/losses.py"
    spec = importlib.util.spec_from_file_location("steer_opd_patched_losses", losses_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unit3(deg, z=0.0):
    rad = math.radians(deg)
    v = torch.tensor([math.cos(rad), math.sin(rad), z], dtype=torch.float64)
    return v / v.norm()


def test_v51_no_history_matches_v5_bitwise(dynamic):
    t = unit3(-8.5)
    s = unit3(8.5)
    q_t = torch.stack([unit3(-10.0), unit3(-7.0)]).bfloat16()
    q_s = torch.stack([unit3(7.0), unit3(10.0)]).bfloat16()

    v5_vecs, v5_sum = dynamic.direction_from_batch(
        [[s.float(), t.float()]], layer=35, operator="spherical_vmf_lda_axis", alpha=0.35, paired_units=[[q_s, q_t]],
    )
    v51_vecs, v51_sum = dynamic.direction_from_batch(
        [[s.float(), t.float()]], layer=35, operator="spherical_vmf_lda_proj_axis", alpha=0.35,
        paired_units=[[q_s, q_t]], history_displacement=None,
    )
    assert v51_sum["history_mode"] == "no_history_fallback_v5"
    assert v51_sum["lda_kappa"] == pytest.approx(v5_sum["lda_kappa"], rel=1e-6)

    h = torch.stack([unit3(-6.0), unit3(-1.5), unit3(0.0), unit3(5.0)]).float() * 12.0
    out_v5 = spherical_vmf_lda_axis(h, v5_vecs[35][0], v5_vecs[35][1], alpha=0.35, kappa=float(v5_vecs[35][0].norm()))
    out_v51 = spherical_vmf_lda_proj_axis(h, v51_vecs[35][0], v51_vecs[35][1], alpha=0.35)
    torch.testing.assert_close(out_v51, out_v5, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_v51.norm(dim=-1), h.norm(dim=-1), atol=1e-5, rtol=1e-5)
    # Dead zone exact no-op
    assert torch.equal(h[2], out_v51[2])
    assert torch.equal(h[3], out_v51[3])


def test_v51_projected_axis_orthogonal_to_history_and_preserves_gate(dynamic):
    t = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    s = torch.tensor([0.2, 0.98, 0.0], dtype=torch.float32)
    s = s / s.norm()
    q_t = torch.stack([t, t]).bfloat16()
    q_s = torch.stack([s, s]).bfloat16()
    # Add tiny spread so LDA variance > 0
    q_t = torch.stack([torch.tensor([-0.01, 1.0, 0.0]), torch.tensor([0.01, 1.0, 0.0])]).bfloat16()
    q_t = q_t / q_t.norm(dim=-1, keepdim=True)
    q_s = torch.stack([s + torch.tensor([0.01, 0.0, 0.0]), s - torch.tensor([0.01, 0.0, 0.0])]).bfloat16()
    q_s = q_s / q_s.norm(dim=-1, keepdim=True)

    # History displacement p_k tilted in x-z plane so residual r_k is strictly orthogonal to p_k
    s0 = {"q1": torch.tensor([1.0, 0.0, 0.0])}
    sk = {"q1": torch.tensor([0.8, 0.0, 0.6])}
    p_k, h_stats = dynamic.history_displacement_from_means(s0, sk)
    assert h_stats["history_common_q"] == 1
    assert h_stats["history_p_norm"] > 0.0

    vecs, summary = dynamic.direction_from_batch(
        [[s, t]], layer=35, operator="spherical_vmf_lda_proj_axis", alpha=0.35,
        paired_units=[[q_s, q_t]], history_displacement=p_k,
    )
    assert summary["injected"] is True
    assert summary["history_mode"] == "projected"
    h1, h2 = vecs[35]
    v_perp = h2 / h2.norm()
    # v_perp must be orthogonal to p_k!
    assert abs(float(torch.dot(v_perp, p_k / p_k.norm()))) < 1e-5
    # Exact angle budget theta stored in ||h2||
    theta_expected = 2.0 * math.atan2(float((s - t).norm()), float((s + t).norm()))
    assert float(h2.norm()) == pytest.approx(theta_expected, rel=1e-5)

    # Check exact rotation angle delta = alpha * w * theta on an active token
    h_tok = (t * 0.9 + torch.tensor([0.0, 0.0, 0.43589])).double()
    h_tok = h_tok / h_tok.norm() * 5.0
    out = spherical_vmf_lda_proj_axis(h_tok, h1.double(), h2.double(), alpha=0.35)
    torch.testing.assert_close(out.norm(), h_tok.norm(), atol=1e-10, rtol=1e-10)
    w_expected = max(0.0, 2.0 * torch.sigmoid((h_tok / 5.0) @ h1.double()).item() - 1.0)
    actual_angle = math.acos(max(-1.0, min(1.0, float((out / 5.0) @ (h_tok / 5.0)))))
    assert actual_angle == pytest.approx(0.35 * w_expected * theta_expected, rel=1e-5)


def test_v6_section6_contrastive_directions_and_wrong_mask(dynamic):
    pos = {"q1": [torch.tensor([1.0, 0.0, 0.0])], "q2": [torch.tensor([0.0, 1.0, 0.0])]}
    neg = {"q1": [torch.tensor([3.0, 0.0, 0.0])], "q2": [torch.tensor([0.0, 5.0, 0.0])]}
    # Expected r_k = mean([(2,0,0), (0,4,0)]) = (1, 2, 0), ||r_k|| = sqrt(5)
    v_m, sum_m = dynamic.contrastive_wrong_right_direction(pos, neg, 100.0, layer=35, mode="measure_only", alpha=0.0)
    assert v_m == {} and sum_m["injected"] is False
    assert sum_m["r_norm"] == pytest.approx(math.sqrt(5.0), rel=1e-5)
    assert sum_m["recommended_alpha_5pct"] == pytest.approx(0.05 * 100.0 / math.sqrt(5.0), rel=1e-4)

    v_c, sum_c = dynamic.contrastive_wrong_right_direction(pos, neg, 100.0, layer=35, mode="wrong_minus_right", alpha=0.5)
    v_d, sum_d = dynamic.contrastive_wrong_right_direction(pos, neg, 100.0, layer=35, mode="right_minus_wrong", alpha=0.5)
    assert sum_c["injected"] is True and sum_d["injected"] is True
    torch.testing.assert_close(v_c[35], -v_d[35])
    torch.testing.assert_close(v_c[35], torch.tensor([0.5, 1.0, 0.0]))

    base_mask = torch.ones((3, 5), dtype=torch.bool)
    rows = [
        {"sv_student_negative": False},
        {"sv_student_negative": True},
        {"sv_student_negative": False},
    ]
    wo_mask, wo_stats = dynamic.build_wrong_only_masks(base_mask, rows)
    assert wo_stats["wrong_only_trajectories"] == 1
    assert wo_mask[0].sum().item() == 0
    assert wo_mask[1].sum().item() == 5
    assert wo_mask[2].sum().item() == 0


def test_v6_cs_opd_loo_direction_excludes_own_question(dynamic):
    pos = {
        "q1": [torch.tensor([1.0, 0.0, 0.0])],
        "q2": [torch.tensor([0.0, 1.0, 0.0])],
    }
    neg = {
        "q1": [torch.tensor([0.0, 0.0, 1.0])],
        "q2": [torch.tensor([0.0, 0.0, 1.0])],
    }
    # d_q1 = (1, 0, -1), d_q2 = (0, 1, -1)
    v_by_q, summary = dynamic.compute_cs_opd_loo_directions(pos, neg, ["q1", "q2", "q3"])
    assert summary["mixed_questions"] == 2
    assert summary["fallback_questions"] == 0
    # q1 uses ONLY q2's d_q2 = (0, 1, -1)/sqrt(2)
    torch.testing.assert_close(v_by_q["q1"], torch.tensor([0.0, 1.0, -1.0]) / math.sqrt(2.0))
    # q2 uses ONLY q1's d_q1 = (1, 0, -1)/sqrt(2)
    torch.testing.assert_close(v_by_q["q2"], torch.tensor([1.0, 0.0, -1.0]) / math.sqrt(2.0))
    # q3 (non-mixed) uses BOTH: d_q1 + d_q2 = (1, 1, -2) / sqrt(6)
    torch.testing.assert_close(v_by_q["q3"], torch.tensor([1.0, 1.0, -2.0]) / math.sqrt(6.0))


def test_v6_cs_opd_binary_masking_preserves_denominator_and_boundaries(patched_losses):
    # 5 aligned 1:1 tokens:
    #   span 0 (t=[0,1), first span): MUST keep original OPD regardless of delta_s
    #   span 1 (t=[1,2), A=+1.0, delta_s=+0.2 > tau=0.1): KEEP (+1.0)
    #   span 2 (t=[2,3), A=+1.0, delta_s=+0.05 <= tau=0.1): ZERO (0.0)
    #   span 3 (t=[3,4), A=-1.0, delta_s=-0.3 < -tau): KEEP (-1.0)
    #   span 4 (t=[4,5), terminal EOS byte_start==byte_end): MUST keep original OPD!
    plan = {
        "source_token_ids": [10, 11, 12, 13, 2],
        "native_response_ids": {"student": [10, 11, 12, 13, 2], "teacher": [10, 11, 12, 13, 2]},
        "alignment_mask": [True, True, True, True, True],
        "units": [
            {"byte_start": 0, "byte_end": 1, "ranges": {"student": [0, 1], "teacher": [0, 1]}, "valid": True},
            {"byte_start": 1, "byte_end": 2, "ranges": {"student": [1, 2], "teacher": [1, 2]}, "valid": True},
            {"byte_start": 2, "byte_end": 3, "ranges": {"student": [2, 3], "teacher": [2, 3]}, "valid": True},
            {"byte_start": 3, "byte_end": 4, "ranges": {"student": [3, 4], "teacher": [3, 4]}, "valid": True},
            {"byte_start": 4, "byte_end": 4, "ranges": {"student": [4, 5], "teacher": [4, 5]}, "valid": True},
        ],
    }
    plan["alignment_id"] = digest(plan)
    s_lp = torch.tensor([-2.0, -2.0, -2.0, -1.0, -2.0], dtype=torch.float32)
    t_lp = torch.tensor([-1.0, -1.0, -1.0, -2.0, -1.0], dtype=torch.float32)
    # Raw A = [+1, +1, +1, -1, +1]
    # s_proj: s[0]=0.0, s[1]=0.2 (ds1=+0.2), s[2]=0.25 (ds2=+0.05), s[3]=-0.05 (ds3=-0.30), s[4]=-0.9 (EOS, ignored)
    s_proj = torch.tensor([0.0, 0.20, 0.25, -0.05, -0.90], dtype=torch.float32)

    out = patched_losses.distillation_loss(plan, s_lp, t_lp, cs_opd_proj=s_proj, cs_opd_tau=0.10)
    # Denominator valid_tokens MUST remain 5 (ALL valid spans!), NOT 4!
    assert out.valid_tokens == 5
    assert out.alignment_mask.sum().item() == 5
    torch.testing.assert_close(out.advantages, torch.tensor([1.0, 1.0, 0.0, -1.0, 1.0]))
