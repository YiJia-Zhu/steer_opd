"""Unit tests for V6.1 (Sample-Routed Spherical CS-OPD: proto-SLERP + FIFO queue + Dr.GRPO/OPD routing)."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "runtime/training") not in sys.path:
    sys.path.insert(0, str(ROOT / "runtime/training"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import dynamic_sv
import prepare_training_runtime
from steer_opd.operators import spherical_vmf_lda_proto


def test_spherical_vmf_lda_proto_deadzone_and_norm_preservation():
    u_src = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    u_dst = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    kappa = 20.0
    alpha = 0.5

    # Token closer to u_src -> Delta > 0 -> rotates toward u_dst preserving norm
    h_src = torch.tensor([[3.0, 1.0, 0.5]], dtype=torch.float64)
    out_src = spherical_vmf_lda_proto(h_src, u_src * kappa, u_dst, alpha=alpha, kappa=kappa)
    assert torch.allclose(out_src.norm(dim=-1), h_src.norm(dim=-1), atol=1e-6)
    u_in = h_src / h_src.norm(dim=-1, keepdim=True)
    u_out = out_src / out_src.norm(dim=-1, keepdim=True)
    # Closer to u_dst and farther from u_src
    assert float((u_out @ u_dst).item()) > float((u_in @ u_dst).item())
    assert float((u_out @ u_src).item()) < float((u_in @ u_src).item())

    # Exact geodesic angle check: t = alpha * tanh(0.5 * kappa * m)
    m = float((u_in @ (u_src - u_dst)).item())
    delta = float(torch.tanh(torch.tensor(0.5 * kappa * m, dtype=torch.float64)).item())
    psi = float(torch.acos((u_in @ u_dst).clamp(-1, 1)).item())
    actual_rot = float(torch.acos((u_in * u_out).sum().clamp(-1, 1)).item())
    assert abs(actual_rot - alpha * delta * psi) < 1e-6

    # Token closer to u_dst -> Delta <= 0 -> exact no-op
    h_dst = torch.tensor([[1.0, 3.0, 0.5]], dtype=torch.float64)
    out_dst = spherical_vmf_lda_proto(h_dst, u_src * kappa, u_dst, alpha=alpha, kappa=kappa)
    assert torch.allclose(out_dst, h_dst, atol=1e-12)

    # bfloat16 3D tensor shape preserved
    h_bf16 = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    out_bf16 = spherical_vmf_lda_proto(
        h_bf16, torch.randn(16, dtype=torch.bfloat16), torch.randn(16, dtype=torch.bfloat16),
        alpha=0.8, kappa=50.0,
    )
    assert out_bf16.shape == h_bf16.shape and out_bf16.dtype == torch.bfloat16


def test_sliding_contrastive_queue_fifo_shrinkage_staleness_and_fallback():
    q = dynamic_sv.SlidingContrastiveQueue(max_questions=4, min_questions=2, m0=4.0, stale_gamma=0.5, max_stale=2)

    def make_q(seed):
        g = torch.Generator().manual_seed(seed)
        base_p = torch.tensor([1.0, 0.2, 0.0, 0.0])
        base_n = torch.tensor([0.8, 0.6, 0.0, 0.0])
        pu = torch.nn.functional.normalize(base_p + 0.05 * torch.randn(8, 4, generator=g), dim=-1)
        nu = torch.nn.functional.normalize(base_n + 0.05 * torch.randn(8, 4, generator=g), dim=-1)
        return pu.mean(0), nu.mean(0), [pu.to(torch.bfloat16)], [nu.to(torch.bfloat16)]

    # Step 1: only 1 question -> below min_questions=2 -> fallback
    mp1, mn1, pu1, nu1 = make_q(1)
    vecs, eff_a, s1 = q.update_and_compute({"q1": [mp1]}, {"q1": [mn1]}, {"q1": pu1}, {"q1": nu1}, layer=35, alpha=0.8)
    assert vecs == {} and eff_a == 0.0 and not s1["injected"]
    assert s1["fallback_reason"] == "queue_below_min_questions"

    # Step 2: add q2, q3 -> N=3 >= 2 -> injected with s_conf = 3 / (3 + 4)
    mp2, mn2, pu2, nu2 = make_q(2)
    mp3, mn3, pu3, nu3 = make_q(3)
    vecs, eff_a, s2 = q.update_and_compute(
        {"q2": [mp2], "q3": [mp3]}, {"q2": [mn2], "q3": [mn3]},
        {"q2": pu2, "q3": pu3}, {"q2": nu2, "q3": nu3},
        layer=35, alpha=0.8,
    )
    assert s2["injected"] and 35 in vecs
    assert s2["queue_size"] == 3 and s2["stale_steps"] == 0
    assert abs(s2["s_conf"] - 3.0 / 7.0) < 1e-4
    assert abs(eff_a - 0.8 * (3.0 / 7.0)) < 1e-4
    # h1 carries kappa_lda via its norm
    h1, h2 = vecs[35]
    assert abs(float(h1.norm().item()) - s2["lda_kappa"]) < 1e-3
    assert abs(float(h2.norm().item()) - 1.0) < 1e-5

    # Step 3: no mixed questions -> stale_steps=1 -> decays by stale_gamma=0.5
    vecs3, eff_a3, s3 = q.update_and_compute({}, {}, {}, {}, layer=35, alpha=0.8)
    assert s3["injected"] and s3["stale_steps"] == 1
    assert abs(eff_a3 - eff_a * 0.5) < 1e-4

    # Step 4 & 5: stale_steps=2 (still ok), stale_steps=3 (> max_stale=2 -> fallback)
    _, _, s4 = q.update_and_compute({}, {}, {}, {}, layer=35, alpha=0.8)
    assert s4["injected"] and s4["stale_steps"] == 2
    vecs5, eff_a5, s5 = q.update_and_compute({}, {}, {}, {}, layer=35, alpha=0.8)
    assert vecs5 == {} and eff_a5 == 0.0 and not s5["injected"]
    assert s5["fallback_reason"] == "queue_stale_expired"

    # FIFO eviction check: push q4, q5 -> max_questions=4 keeps q2,q3,q4,q5 and resets stale_steps=0
    mp4, mn4, pu4, nu4 = make_q(4)
    mp5, mn5, pu5, nu5 = make_q(5)
    _, _, s6 = q.update_and_compute(
        {"q4": [mp4], "q5": [mp5]}, {"q4": [mn4], "q5": [mn5]},
        {"q4": pu4, "q5": pu5}, {"q4": nu4, "q5": nu5},
        layer=35, alpha=0.8,
    )
    assert s6["injected"] and s6["queue_size"] == 4 and s6["stale_steps"] == 0
    assert [e[0] for e in q.entries] == ["q2", "q3", "q4", "q5"]


def test_apply_v61_srpo_routing_and_denom_floor():
    # 2 questions x 4 rollouts = 8 rows:
    # q1: 1 S+, 1 S-, 2 invalid -> r_bar = 0.25 -> S+ gets lambda * 0.75 = 1.5; S- keeps OPD adv; invalid masked
    # q2: 4 S+ (all right) -> r_bar = 1.0 -> all skipped (zero adv & masked out)
    L = 6
    rows = [
        {"question_id": "q1", "sv_student_positive": True, "sv_student_negative": False},
        {"question_id": "q1", "sv_student_positive": False, "sv_student_negative": True},
        {"question_id": "q1", "sv_student_positive": False, "sv_student_negative": False},
        {"question_id": "q1", "sv_student_positive": False, "sv_student_negative": False},
        {"question_id": "q2", "sv_student_positive": True, "sv_student_negative": False},
        {"question_id": "q2", "sv_student_positive": True, "sv_student_negative": False},
        {"question_id": "q2", "sv_student_positive": True, "sv_student_negative": False},
        {"question_id": "q2", "sv_student_positive": True, "sv_student_negative": False},
    ]
    # Simulate attach_advantages after wrong_only_masks: only row 1 (S-) has mask & OPD adv = -0.5 on first 4 tokens
    adv = torch.zeros(8, L)
    mask = torch.zeros(8, L, dtype=torch.bool)
    adv[1, :4] = -0.5
    mask[1, :4] = True
    attn = torch.zeros(8, L, dtype=torch.long)
    attn[:, :4] = 1  # each response has length 4

    batch = SimpleNamespace(
        batch={
            "responses": torch.zeros(8, L, dtype=torch.long),
            "attention_mask": attn,
            "advantages": adv,
            "returns": adv.clone(),
            "token_level_scores": adv.clone(),
            "token_level_rewards": adv.clone(),
            "response_mask": mask.to(torch.long),
        },
        meta_info={"steer_opd_valid_tokens": 4},
    )

    # denom_ref=16 > total_valid=8 (4 pos + 4 neg) -> scale = 8/16 = 0.5
    stats = dynamic_sv.apply_v61_srpo_routing(batch, rows, lambda_grpo=2.0, denom_ref=16)
    assert stats["pos_grpo_trajectories"] == 1 and stats["pos_grpo_tokens"] == 4
    assert stats["pos_allright_skipped"] == 4
    assert stats["neg_opd_trajectories"] == 1 and stats["neg_opd_tokens"] == 4
    assert stats["invalid_trajectories"] == 2
    assert stats["total_valid_tokens"] == 8
    assert abs(stats["denom_scale"] - 0.5) < 1e-6
    assert batch.meta_info["steer_opd_valid_tokens"] == 8

    # Row 0 (S+): 2.0 * 0.75 * 0.5 = 0.75
    assert torch.allclose(batch.batch["advantages"][0, :4], torch.full((4,), 0.75))
    assert batch.batch["response_mask"][0, :4].sum().item() == 4
    # Row 1 (S-): -0.5 * 0.5 = -0.25
    assert torch.allclose(batch.batch["advantages"][1, :4], torch.full((4,), -0.25))
    assert batch.batch["response_mask"][1, :4].sum().item() == 4
    # Rows 2..7 (invalid + all-right S+): strictly masked out
    assert batch.batch["response_mask"][2:].sum().item() == 0
    assert float(batch.batch["advantages"][2:].abs().max().item()) == 0.0


def test_repetition_period_512_vs_default_64():
    # Build a non-EOS sequence ending in 8 repetitions of a 140-token pattern (like observed long cycles)
    prefix = list(range(1000, 1050))
    unit = list(range(2000, 2140))
    tokens = prefix + unit * 8
    # Default max_pattern_size=64 does NOT detect period 140
    assert dynamic_sv.repetitive_suffix_keep_length(tokens, {99999}) == len(tokens)
    # V6.1 max_pattern_size=512 cleanly strips the trailing 8x140 loop back to len(prefix)
    assert dynamic_sv.repetitive_suffix_keep_length(tokens, {99999}, max_pattern_size=512) == len(prefix)


def test_prepare_training_runtime_dynamic_sv_patches_fuzz0():
    # Verify all patch combinations apply cleanly with --fuzz=0
    p1 = prepare_training_runtime.prepare(dynamic_sv=True, quick=False)
    p2 = prepare_training_runtime.prepare(dynamic_sv=True, quick=True)
    p3 = prepare_training_runtime.prepare(dynamic_sv=True, external_evaluation=True)
    p4 = prepare_training_runtime.prepare(dynamic_sv=True, extend=True, external_evaluation=True)
    assert all(Path(p).is_dir() for p in (p1, p2, p3, p4))
