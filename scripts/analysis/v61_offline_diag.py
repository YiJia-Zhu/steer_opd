#!/usr/bin/env python3
"""V6.1 Offline Fast Diagnostic Experiments (Section 7.2 of docs/steer_opd_CS_OPD_改进V6.1.md).

Zero student training, strictly read-only on cached rollouts & 28 math forks.
Stages:
  --stage teacher : Load frozen Qwen3.5-35B-A3B once on GPU 0.
      Exp 1: Per-token L35 capture -> real per-token kappa_LDA, d'_tok, S- active rate
             (overall + early/mid/late thirds), actual rotation angles, and real teacher
             logprob shifts for G2_raw vs OldV6 (+5% additive) vs G3_proto (alpha=0.2..1.0).
      Exp 2: Score the 28 math fork cases (good vs bad continuation) under G2_raw, OldV6,
             and G3_proto (alpha=0.2..1.0), plus check how many of the 28 forks hit Delta > 0.
  --stage grad    : Load bare Qwen3-4B once on GPU 0 (no optimizer step).
      Exp 3: Compute exact 1-step student parameter gradients on the same 128-rollout batch
             for S+ (Dr.GRPO) and S- (OPD under G2_raw, OldV6, G3_proto) and report exact
             gradient cosine similarity and relative L2 gradient diff ||g_G3 - g_G2|| / ||g_G2||.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "src"), str(ROOT / "runtime/training"), str(ROOT / "scripts/analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from steer_opd.easysteer_extraction import capture_budgets
from steer_opd.easysteer_static import _CONCEPT_PAIR_ALGOS, build_spec, fixed_prefix_scores
from steer_opd.experiment_runtime import configure_seed
from steer_opd.generation_policy import vllm_repetition_detection
from steer_opd.math_data import prompt_ids
from steer_opd.p0_reference import CONTEXT, TEACHER, TOKENIZER
from steer_opd.p0_screen import STUDENT, load_codec
from steer_opd.resumable_core import atomic_json, atomic_torch, read_json
from steer_opd.training.losses import distillation_loss, training_alignment
from steer_opd.training.p0_protocol import SEED

from v61_proto_probe import NAME as V61_ALGO_NAME, OUT as DEFAULT_OUT, register as register_v61_probe

ROLLOUT_PT = ROOT / "outputs/step_6_summary/dapo_v1/v6_cs_opd_tau_calib32/student_rollouts.pt"
FORKS_JSON = ROOT / "outputs/step_6_summary/dapo_v1/sphvmf_forks/cases.json"
DIAG_JSON = ROOT / "data/opd/dapo_diag_n1024_v1/questions_source.json"
LAYER = 35
ALPHAS = (0.2, 0.35, 0.5, 0.8, 1.0)


def install_v61_plugin(out_dir: Path) -> None:
    parent = out_dir / "plugin"
    meta = parent / "v61_proto_probe-0.1.dist-info"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "METADATA").write_text("Metadata-Version: 2.1\nName: v61-proto-probe\nVersion: 0.1\n")
    (meta / "entry_points.txt").write_text("[vllm.general_plugins]\nv61_proto_probe = v61_proto_probe:register\n")
    extra_paths = [str(parent), str(ROOT / "scripts/analysis"), str(ROOT / "src")]
    for p in reversed(extra_paths):
        if p not in sys.path:
            sys.path.insert(0, p)
    cur_pp = os.getenv("PYTHONPATH", "")
    parts = [p for p in extra_paths + ([cur_pp] if cur_pp else []) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(parts))
    register_v61_probe()
    _CONCEPT_PAIR_ALGOS["v61_proto_probe"] = V61_ALGO_NAME


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def angle_deg(u: torch.Tensor, v: torch.Tensor) -> float:
    u = unit(u.float())
    v = unit(v.float())
    return float(math.degrees(2.0 * math.atan2(float((u - v).norm()), float((u + v).norm()))))


def run_teacher_stage(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_seed(SEED)
    install_v61_plugin(out_dir)

    from dynamic_sv import repetitive_suffix_keep_length
    from easysteer.capture import capture
    from fork_cases import inputs as fork_inputs
    from steer_opd import easysteer_static
    from steer_opd.training.sleep_engine import create_sleep_engine
    from vllm import SamplingParams
    from vllm.capture import SelectSpec

    saved = torch.load(ROLLOUT_PT, map_location="cpu", weights_only=False)
    records = saved["records"]
    s_codec = load_codec(STUDENT)
    t_codec = load_codec(TOKENIZER)
    hidden_size = read_json(ROOT / TEACHER / "config.json")["text_config"]["hidden_size"]

    original_opts = easysteer_static.engine_options

    def research_options(**kwargs):
        options = original_opts(**kwargs)
        if V61_ALGO_NAME not in options["steer_algorithms"]:
            options["steer_algorithms"].append(V61_ALGO_NAME)
        return options

    os.environ["VLLM_ENGINE_READY_TIMEOUT_S"] = "1800"
    with patch.object(easysteer_static, "engine_options", research_options):
        engine = create_sleep_engine(
            ROOT / TEACHER,
            t_codec.support_size,
            max_model_len=CONTEXT,
            tensor_parallel_size=1,
            memory=0.88,
            multi_vector=False,
            enforce_eager=True,
            disable_autotune=True,
            startup_seconds=1800,
        )
    scheduler = engine.llm_engine.vllm_config.scheduler_config

    # Align all trajectories
    aligned_items = []
    for rec in records:
        if not rec["token_ids"]:
            continue
        aln = training_alignment(rec["token_ids"], s_codec, t_codec, sampled_stop_id=rec["sampled_stop_id"])
        t_prompt = prompt_ids(t_codec.tokenizer, rec["question"], enable_thinking=False)
        t_resp = list(aln["native_response_ids"]["teacher"])
        if not t_resp or len(t_prompt) + len(t_resp) + 1 > CONTEXT:
            continue
        keep_len = repetitive_suffix_keep_length(
            rec["token_ids"], s_codec.eos, sampled_stop_id=rec["sampled_stop_id"]
        )
        aligned_items.append((rec, aln, t_prompt, t_resp, keep_len))

    # 1. Capture unsteered L35 per-token states for all positive & negative rollouts
    pos_means_by_q: dict[str, list[torch.Tensor]] = defaultdict(list)
    neg_means_by_q: dict[str, list[torch.Tensor]] = defaultdict(list)
    pos_units_by_q: dict[str, list[torch.Tensor]] = defaultdict(list)
    neg_units_by_q: dict[str, list[torch.Tensor]] = defaultdict(list)
    neg_items = []
    neg_unit_states = []  # aligned with neg_items (all response prediction positions)
    h_norm_sum = 0.0
    h_norm_cnt = 0

    pn_items = [item for item in aligned_items if item[0]["label"] in ("positive", "negative")]
    for start in range(0, len(pn_items), 12):
        chunk = pn_items[start : start + 12]
        cap_inputs = [{"prompt_token_ids": tp + tr} for _, _, tp, tr, _ in chunk]
        # Capture all response body tokens (and prediction states len(tp)-1 .. len(tp)+len(tr)-2 for scoring match!)
        # For SV prototype & 1D-LDA: response tokens len(tp)..len(tp)+len(tr)-1 (excluding EOS), matching dynamic_sv.py
        cap_selects = [
            SelectSpec(prompt_positions=list(range(len(tp) - 1, len(tp) + len(tr))))
            for _, _, tp, tr, _ in chunk
        ]
        budgets = capture_budgets(
            sum(len(tr) + 1 for _, _, _, tr, _ in chunk),
            hidden_size,
            1,
            scheduler.max_num_batched_tokens,
        )
        cap_res = capture(
            engine,
            cap_inputs,
            max_tokens=1,
            layers=[LAYER],
            dtype="bfloat16",
            steering=False,
            seed=SEED,
            repetition_detection=vllm_repetition_detection(),
            per_prompt_selects=cap_selects,
            **budgets,
        )
        for j, item in enumerate(chunk):
            rec, _, tp, tr, _ = item
            h_all = cap_res.sample(j)[LAYER].detach().cpu().float()  # [len(tr)+1, D]
            # h_pred predicts tr[0..len(tr)-1]: indices 0..len(tr)-1 correspond to positions len(tp)-1..len(tp)+len(tr)-2
            h_pred = h_all[:-1]
            # h_resp corresponds to response tokens tr[0..len(tr)-1]: indices 1..len(tr)
            h_resp = h_all[1:]
            body_end = len(tr)
            while body_end > 0 and tr[body_end - 1] in t_codec.eos:
                body_end -= 1
            if body_end > 0:
                hb = h_resp[:body_end]
                h_norm_sum += float(hb.norm(dim=-1).sum().item())
                h_norm_cnt += int(hb.shape[0])
                mean_vec = hb.mean(0)
                u_tok = unit(hb).to(torch.bfloat16)
                qid = rec["question_id"]
                if rec["label"] == "positive":
                    pos_means_by_q[qid].append(mean_vec)
                    pos_units_by_q[qid].append(u_tok)
                else:
                    neg_means_by_q[qid].append(mean_vec)
                    neg_units_by_q[qid].append(u_tok)
            if rec["label"] == "negative":
                neg_items.append(item)
                neg_unit_states.append(unit(h_pred).to(torch.bfloat16))

    mean_h_norm = h_norm_sum / max(h_norm_cnt, 1)
    mixed_qids = sorted(pos_means_by_q.keys() & neg_means_by_q.keys())
    assert len(mixed_qids) >= 2, f"Expected >=2 mixed questions, got {len(mixed_qids)}"

    # Equal-question-weight unit prototypes (V6.1) + raw difference (Old V6 reference)
    u_pos_q = torch.stack([unit(torch.stack(pos_means_by_q[q]).mean(0)) for q in mixed_qids])
    u_neg_q = torch.stack([unit(torch.stack(neg_means_by_q[q]).mean(0)) for q in mixed_qids])
    u_plus = unit(u_pos_q.mean(0))
    u_minus = unit(u_neg_q.mean(0))

    raw_diffs = [
        torch.stack(neg_means_by_q[q]).mean(0) - torch.stack(pos_means_by_q[q]).mean(0)
        for q in mixed_qids
    ]
    r_raw = torch.stack(raw_diffs).mean(0)
    r_raw_norm = float(r_raw.norm().item())
    alpha_old_v6_5pct = 0.05 * mean_h_norm / max(r_raw_norm, 1e-8)

    # Exact per-token equal-question-weight 1D-LDA kappa
    g = u_plus - u_minus
    m1_p, m2_p, m1_n, m2_n = [], [], [], []
    for q in mixed_qids:
        qp_m1, qp_m2 = [], []
        for ut in pos_units_by_q[q]:
            mv = ut.float() @ g
            qp_m1.append(float(mv.mean().item()))
            qp_m2.append(float((mv * mv).mean().item()))
        qn_m1, qn_m2 = [], []
        for ut in neg_units_by_q[q]:
            mv = ut.float() @ g
            qn_m1.append(float(mv.mean().item()))
            qn_m2.append(float((mv * mv).mean().item()))
        m1_p.append(float(np.mean(qp_m1)))
        m2_p.append(float(np.mean(qp_m2)))
        m1_n.append(float(np.mean(qn_m1)))
        m2_n.append(float(np.mean(qn_m2)))

    mu_p, mu_n = float(np.mean(m1_p)), float(np.mean(m1_n))
    var_p = max(0.0, float(np.mean(m2_p)) - mu_p ** 2)
    var_n = max(0.0, float(np.mean(m2_n)) - mu_n ** 2)
    var_pool = 0.5 * (var_p + var_n)
    delta_mu = mu_p - mu_n
    kappa_tok = delta_mu / max(var_pool, 1e-12)
    d_prime_tok = delta_mu / max(math.sqrt(var_pool), 1e-12)

    # Per-token geometry breakdown on all S- prediction positions (overall + early/mid/late thirds)
    all_deltas, all_psis = [], []
    third_active = {0: [0, 0], 1: [0, 0], 2: [0, 0]}
    for u_pred in neg_unit_states:
        uf = u_pred.float()
        m_val = uf @ g
        d_val = torch.tanh(0.5 * kappa_tok * m_val)
        psi_val = torch.rad2deg(torch.acos((uf @ u_minus).clamp(-1.0, 1.0)))
        all_deltas.append(d_val.numpy())
        all_psis.append(psi_val.numpy())
        n_tok = len(d_val)
        for t_idx, (s0, s1) in enumerate([(0, n_tok // 3), (n_tok // 3, (2 * n_tok) // 3), ((2 * n_tok) // 3, n_tok)]):
            seg = d_val[s0:s1]
            third_active[t_idx][0] += int((seg > 0).sum().item())
            third_active[t_idx][1] += int(seg.numel())

    deltas_cat = np.concatenate(all_deltas)
    psis_cat = np.concatenate(all_psis)
    act = deltas_cat > 0
    geom_stats = {
        "n_mixed_questions": len(mixed_qids),
        "n_neg_trajectories": len(neg_items),
        "n_neg_tokens": int(len(deltas_cat)),
        "mean_h_norm": round(mean_h_norm, 4),
        "theta_global_deg": round(angle_deg(u_plus, u_minus), 3),
        "theta_q_mean_deg": round(float(np.mean([angle_deg(u_pos_q[i], u_neg_q[i]) for i in range(len(mixed_qids))])), 3),
        "old_v6_r_norm": round(r_raw_norm, 6),
        "old_v6_alpha_5pct": round(alpha_old_v6_5pct, 4),
        "tok_lda_kappa": round(kappa_tok, 3),
        "tok_lda_d_prime": round(d_prime_tok, 4),
        "tok_std_m_pos": round(math.sqrt(var_p), 6),
        "tok_std_m_neg": round(math.sqrt(var_n), 6),
        "neg_active_rate_overall": round(float(act.mean()), 4),
        "neg_active_rate_early_mid_late": {
            "early_0_33pct": round(third_active[0][0] / max(third_active[0][1], 1), 4),
            "mid_33_66pct": round(third_active[1][0] / max(third_active[1][1], 1), 4),
            "late_66_100pct": round(third_active[2][0] / max(third_active[2][1], 1), 4),
        },
        "psi_to_u_minus_deg": {
            "all_med": round(float(np.median(psis_cat)), 2),
            "active_med": round(float(np.median(psis_cat[act])), 2) if act.any() else 0.0,
            "active_p90": round(float(np.quantile(psis_cat[act], 0.90)), 2) if act.any() else 0.0,
        },
        "delta_when_active": {
            "med": round(float(np.median(deltas_cat[act])), 4) if act.any() else 0.0,
            "p90": round(float(np.quantile(deltas_cat[act], 0.90)), 4) if act.any() else 0.0,
            "mean": round(float(deltas_cat[act].mean()), 4) if act.any() else 0.0,
        },
        "actual_rot_deg_by_alpha": {},
    }
    for a in ALPHAS:
        rot_all = np.where(act, np.clip(a * deltas_cat, 0.0, 1.0) * psis_cat, 0.0)
        rot_act = rot_all[act] if act.any() else np.array([0.0])
        geom_stats["actual_rot_deg_by_alpha"][f"a={a}"] = {
            "active_med_deg": round(float(np.median(rot_act)), 3),
            "active_p90_deg": round(float(np.quantile(rot_act, 0.90)), 3),
            "all_mean_deg": round(float(rot_all.mean()), 3),
        }

    # 2. Experiment 1: Real frozen teacher scoring on all S- trajectories
    proto_vectors = {LAYER: (u_plus * kappa_tok, u_minus)}
    old_v6_vectors = {LAYER: r_raw * alpha_old_v6_5pct}

    cond_defs = [
        ("G2_raw", "raw", {}, 0.0),
        ("OldV6_add5pct", "additive", old_v6_vectors, 1.0),
    ] + [(f"G3_proto_a{int(round(a*100)):03d}", "v61_proto_probe", proto_vectors, a) for a in ALPHAS]

    neg_score_rows = [
        {"id": rec["id"], "prompt_token_ids": tp, "token_ids": tr}
        for rec, _, tp, tr, _ in neg_items
    ]

    neg_logps_by_cond: dict[str, list[torch.Tensor]] = {}
    for cname, op, vecs, a in cond_defs:
        lps_all = []
        for start in range(0, len(neg_score_rows), 16):
            chunk = neg_score_rows[start : start + 16]
            if op == "raw":
                specs = [False] * len(chunk)
            else:
                specs = [build_spec(r, [True] * len(r["token_ids"]), vecs, operator=op, alpha=a) for r in chunk]
            res = fixed_prefix_scores(engine, chunk, specs, include_sampled=True)
            for sc in res:
                lps_all.append(sc["sampled_logps"].float().cpu())
        neg_logps_by_cond[cname] = lps_all
        print(f"[Exp 1] Scored {cname} on {len(lps_all)} S- trajectories", flush=True)

    # Compare teacher logprob shift & aligned OPD advantage shift vs G2_raw (and vs OldV6 reference)
    raw_lps = neg_logps_by_cond["G2_raw"]
    exp1_scores = {}
    old_v6_abs_shift = None
    for cname, *_ in cond_defs:
        if cname == "G2_raw":
            continue
        cur_lps = neg_logps_by_cond[cname]
        diffs_all, diffs_act, adv_raw_all, adv_cur_all, sign_flips, total_adv_tok = [], [], [], [], 0, 0
        for (rec, aln, _, _, keep_len), r_lp, c_lp, u_pred in zip(
            neg_items, raw_lps, cur_lps, neg_unit_states, strict=True
        ):
            d_lp = (c_lp - r_lp).numpy()
            diffs_all.append(d_lp)
            act_i = (torch.tanh(0.5 * kappa_tok * (u_pred.float() @ g)).numpy()) > 0
            if act_i.any():
                diffs_act.append(d_lp[act_i])
            resp_mask = torch.zeros(len(rec["token_ids"]), dtype=torch.bool)
            resp_mask[:keep_len] = True
            l_raw = distillation_loss(aln, rec["student_logps"].float(), r_lp, response_mask=resp_mask)
            l_cur = distillation_loss(aln, rec["student_logps"].float(), c_lp, response_mask=resp_mask)
            em = l_raw.alignment_mask
            ar = l_raw.advantages[em].numpy()
            ac = l_cur.advantages[em].numpy()
            adv_raw_all.append(ar)
            adv_cur_all.append(ac)
            sign_flips += int(((ar * ac) < 0).sum())
            total_adv_tok += int(len(ar))
        da = np.concatenate(diffs_all)
        dac = np.concatenate(diffs_act) if diffs_act else np.array([0.0])
        ar_cat = np.concatenate(adv_raw_all)
        ac_cat = np.concatenate(adv_cur_all)
        abs_shift = float(np.abs(da).mean())
        if cname == "OldV6_add5pct":
            old_v6_abs_shift = abs_shift
        exp1_scores[cname] = {
            "mean_abs_dlogp_all": round(abs_shift, 6),
            "p90_abs_dlogp_all": round(float(np.quantile(np.abs(da), 0.90)), 6),
            "mean_signed_dlogp_all": round(float(da.mean()), 6),
            "mean_abs_dlogp_active": round(float(np.abs(dac).mean()), 6),
            "mean_abs_dadv": round(float(np.abs(ac_cat - ar_cat).mean()), 6),
            "ratio_dadv_over_raw_adv": round(float(np.abs(ac_cat - ar_cat).mean() / max(np.abs(ar_cat).mean(), 1e-8)), 4),
            "adv_sign_flip_rate": round(sign_flips / max(total_adv_tok, 1), 5),
            "ratio_vs_OldV6_dlogp": round(abs_shift / max(old_v6_abs_shift, 1e-12), 3) if old_v6_abs_shift else None,
        }

    # 3. Experiment 2: 28 Math Forks
    cases = read_json(FORKS_JSON)
    diag_qs = read_json(DIAG_JSON)[:128]
    enc = lambda text: t_codec.tokenizer.encode(text, add_special_tokens=False)
    fork_branches = []
    for c in cases:
        p = prompt_ids(t_codec.tokenizer, diag_qs[c["index"]]["question"], enable_thinking=False)
        for kind, pre, good_t, bad_t in fork_inputs(c, enc):
            if kind == "branch":
                fork_branches.append((c["index"], c["category"], p, pre, good_t, bad_t))
                break

    # Capture L35 state right before each of the 28 fork points to check Delta > 0
    fork_cap_inputs = [{"prompt_token_ids": p + pre} for _, _, p, pre, _, _ in fork_branches]
    fork_cap_selects = [SelectSpec(prompt_positions=[len(p) + len(pre) - 1]) for _, _, p, pre, _, _ in fork_branches]
    fork_budgets = capture_budgets(len(fork_branches), hidden_size, 1, scheduler.max_num_batched_tokens)
    fork_cap_res = capture(
        engine,
        fork_cap_inputs,
        max_tokens=1,
        layers=[LAYER],
        dtype="bfloat16",
        steering=False,
        seed=SEED,
        repetition_detection=vllm_repetition_detection(),
        per_prompt_selects=fork_cap_selects,
        **fork_budgets,
    )
    fork_deltas = []
    fork_psis = []
    for j in range(len(fork_branches)):
        u_f = unit(fork_cap_res.sample(j)[LAYER].detach().cpu().float()[0])
        fork_deltas.append(float(math.tanh(0.5 * kappa_tok * float(u_f @ g))))
        fork_psis.append(float(math.degrees(math.acos(max(-1.0, min(1.0, float(u_f @ u_minus)))))))

    # Score good & bad tails on all 28 forks under every condition
    def score_fork_tails(tail_pairs, op, vecs, a):
        params = SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=1, ignore_eos=True, detokenize=False, seed=42)
        all_vals = []
        for start in range(0, len(tail_pairs), 4):
            chunk = tail_pairs[start : start + 4]
            prompts, specs = [], []
            for p, pre, tail in chunk:
                row = {"id": str(len(prompts)), "prompt_token_ids": p, "token_ids": pre + tail}
                spec = False if op == "raw" else build_spec(row, [True] * len(row["token_ids"]), vecs, operator=op, alpha=a)
                prompts.append({"prompt_token_ids": p + pre + tail})
                specs.append(spec)
            outs = engine.generate(prompts, params, steering=specs, use_tqdm=False)
            for (p, pre, tail), out in zip(chunk, outs, strict=True):
                lp = out.prompt_logprobs
                st = len(p) + len(pre)
                all_vals.append([float(lp[st + i][tok].logprob) for i, tok in enumerate(tail)])
        return all_vals

    good_pairs = [(p, pre, gt) for _, _, p, pre, gt, _ in fork_branches]
    bad_pairs = [(p, pre, bt) for _, _, p, pre, _, bt in fork_branches]
    exp2_forks = {
        "n_forks": len(fork_branches),
        "n_forks_active_delta_gt_0": sum(1 for d in fork_deltas if d > 0),
        "fork_delta_med": round(float(np.median(fork_deltas)), 4),
        "fork_psi_med_deg": round(float(np.median(fork_psis)), 2),
        "conditions": {},
    }
    raw_first_margins = None
    raw_span_margins = None
    for cname, op, vecs, a in cond_defs:
        g_lps = score_fork_tails(good_pairs, op, vecs, a)
        b_lps = score_fork_tails(bad_pairs, op, vecs, a)
        first_m = np.array([gl[0] - bl[0] for gl, bl in zip(g_lps, b_lps, strict=True)])
        span_m = np.array([sum(gl) - sum(bl) for gl, bl in zip(g_lps, b_lps, strict=True)])
        if cname == "G2_raw":
            raw_first_margins = first_m
            raw_span_margins = span_m
        exp2_forks["conditions"][cname] = {
            "first_tok_prefer_good": f"{int((first_m > 0).sum())}/{len(first_m)}",
            "span_prefer_good": f"{int((span_m > 0).sum())}/{len(span_m)}",
            "first_tok_margin_mean": round(float(first_m.mean()), 5),
            "span_margin_mean": round(float(span_m.mean()), 5),
            "delta_first_margin_vs_G2": round(float((first_m - raw_first_margins).mean()), 5),
            "delta_span_margin_vs_G2": round(float((span_m - raw_span_margins).mean()), 5),
            "abs_delta_first_margin_vs_G2": round(float(np.abs(first_m - raw_first_margins).mean()), 5),
            "first_tok_flips_vs_G2": int(((first_m > 0) != (raw_first_margins > 0)).sum()),
        }
        print(f"[Exp 2] Scored 28 forks for {cname}", flush=True)

    teacher_report = {
        "schema": "v61_offline_diag_teacher_v1",
        "exp1_geometry": geom_stats,
        "exp1_teacher_logprob_shifts": exp1_scores,
        "exp2_math_forks_28": exp2_forks,
    }
    atomic_json(out_dir / "teacher_diag.json", teacher_report)

    # Save payload needed by Stage 2 (1-step student gradient diff)
    neg_ids = [item[0]["id"] for item in neg_items]
    atomic_torch(
        out_dir / "teacher_scored_neg.pt",
        {
            "neg_ids": neg_ids,
            "neg_logps_by_cond": neg_logps_by_cond,
            "geom_stats": geom_stats,
        },
    )
    print("\n=== STAGE 1 SUMMARY ===", flush=True)
    print(json.dumps(teacher_report, indent=2, ensure_ascii=False), flush=True)


def run_grad_stage(out_dir: Path, max_resp_tokens: int = 8192, n_ref: int = 40000) -> None:
    """Experiment 3: Exact 1-step student gradient comparison (G3 vs G2 vs OldV6) without updating weights."""
    configure_seed(SEED)
    from dynamic_sv import repetitive_suffix_keep_length
    from transformers import AutoModelForCausalLM

    saved = torch.load(ROLLOUT_PT, map_location="cpu", weights_only=False)
    records = saved["records"]
    t_scored = torch.load(out_dir / "teacher_scored_neg.pt", map_location="cpu", weights_only=False)
    neg_id_to_idx = {rid: i for i, rid in enumerate(t_scored["neg_ids"])}
    neg_logps_by_cond = t_scored["neg_logps_by_cond"]

    s_codec = load_codec(STUDENT)
    t_codec = load_codec(TOKENIZER)

    # Group by question to compute Dr.GRPO r_bar_q = mean(r_i over all 4 rollouts; S+=1, S-/invalid=0)
    by_q = defaultdict(list)
    for rec in records:
        by_q[rec["question_id"]].append(rec)
    r_bar_by_q = {
        q: sum(1.0 for r in rs if r["label"] == "positive") / len(rs)
        for q, rs in by_q.items()
    }

    # Prepare S+ trajectories (Dr.GRPO: only positive trajectories with 1 - r_bar_q > 0)
    pos_examples = []  # (input_ids, resp_start, adv_tensor, valid_mask)
    pos_valid_tokens = 0
    for rec in records:
        if rec["label"] != "positive" or not rec["token_ids"]:
            continue
        adv_scalar = 1.0 - r_bar_by_q[rec["question_id"]]
        if adv_scalar <= 1e-8:
            continue
        toks = list(rec["token_ids"])[:max_resp_tokens]
        p_ids = list(rec["prompt_token_ids"])
        mask = torch.ones(len(toks), dtype=torch.bool)
        adv = torch.full((len(toks),), adv_scalar, dtype=torch.float32)
        pos_examples.append((p_ids + toks, len(p_ids), adv, mask))
        pos_valid_tokens += int(mask.sum().item())

    # Prepare S- aligned advantages for each condition
    neg_base = []  # (rec, aln, keep_len, p_ids, toks_trunc)
    for rec in records:
        if rec["id"] not in neg_id_to_idx or not rec["token_ids"]:
            continue
        aln = training_alignment(rec["token_ids"], s_codec, t_codec, sampled_stop_id=rec["sampled_stop_id"])
        keep_len = repetitive_suffix_keep_length(
            rec["token_ids"], s_codec.eos, sampled_stop_id=rec["sampled_stop_id"]
        )
        neg_base.append((rec, aln, keep_len))

    cond_names = list(neg_logps_by_cond.keys())
    neg_examples_by_cond: dict[str, list] = {}
    neg_valid_tokens = 0
    for cname in cond_names:
        exs = []
        vtok = 0
        for rec, aln, keep_len in neg_base:
            idx = neg_id_to_idx[rec["id"]]
            t_lp = neg_logps_by_cond[cname][idx]
            resp_mask = torch.zeros(len(rec["token_ids"]), dtype=torch.bool)
            resp_mask[:keep_len] = True
            res = distillation_loss(aln, rec["student_logps"].float(), t_lp, response_mask=resp_mask)
            n_use = min(len(rec["token_ids"]), max_resp_tokens)
            toks = list(rec["token_ids"])[:n_use]
            adv = res.advantages[:n_use].float()
            mask = res.alignment_mask[:n_use].bool()
            if bool(mask.any()):
                exs.append((list(rec["prompt_token_ids"]) + toks, len(rec["prompt_token_ids"]), adv, mask))
                vtok += int(mask.sum().item())
        neg_examples_by_cond[cname] = exs
        if cname == "G2_raw":
            neg_valid_tokens = vtok

    denom = max(pos_valid_tokens + neg_valid_tokens, n_ref)
    print(
        f"[Exp 3] Loading bare Qwen3-4B (bf16); pos_ex={len(pos_examples)} ({pos_valid_tokens} tok), "
        f"neg_ex={len(neg_examples_by_cond['G2_raw'])} ({neg_valid_tokens} tok), denom={denom}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(ROOT / STUDENT),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.gradient_checkpointing_enable()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]

    def accumulate_grad_flat(examples, divisor: float) -> torch.Tensor:
        model.zero_grad(set_to_none=True)
        for full_ids, p_len, adv, mask in examples:
            inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, p_len - 1 : len(full_ids) - 1, :]
            target = inp[0, p_len:]
            logp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
            tok_logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            adv_d = adv.to("cuda:0")
            mask_d = mask.to("cuda:0")
            loss = -((adv_d * tok_logp)[mask_d].sum()) / float(divisor)
            loss.backward()
        # Flatten on CPU float32
        grads = [
            (p.grad.detach().float().cpu().reshape(-1) if p.grad is not None else torch.zeros(p.numel()))
            for p in params
        ]
        model.zero_grad(set_to_none=True)
        return torch.cat(grads)

    g_pos = accumulate_grad_flat(pos_examples, denom)
    norm_pos = float(g_pos.norm().item())
    print(f"[Exp 3] Computed S+ Dr.GRPO grad (lambda=1.0): norm={norm_pos:.5f}", flush=True)

    g_neg_by_cond = {}
    for cname in cond_names:
        g_neg_by_cond[cname] = accumulate_grad_flat(neg_examples_by_cond[cname], denom)
        print(f"[Exp 3] Computed S- OPD grad ({cname}): norm={float(g_neg_by_cond[cname].norm().item()):.5f}", flush=True)

    g_neg_raw = g_neg_by_cond["G2_raw"]
    norm_neg_raw = float(g_neg_raw.norm().item())
    matched_lambda = norm_neg_raw / max(norm_pos, 1e-12)
    cos_pos_neg = float(torch.dot(g_pos, g_neg_raw).item() / max(norm_pos * norm_neg_raw, 1e-12))

    def grad_cmp(g_a: torch.Tensor, g_b: torch.Tensor) -> dict:
        na, nb = float(g_a.norm().item()), float(g_b.norm().item())
        diff_n = float((g_a - g_b).norm().item())
        rel_diff = diff_n / max(nb, 1e-12)
        # Compute cosine via law of cosines (avoids float32 precision drift on 4B-element dot product)
        cos = (na * na + nb * nb - diff_n * diff_n) / max(2.0 * na * nb, 1e-12)
        return {
            "norm_steer": round(na, 5),
            "norm_G2": round(nb, 5),
            "cosine_vs_G2": round(max(-1.0, min(1.0, cos)), 6),
            "rel_l2_diff_vs_G2": round(rel_diff, 5),
        }

    grad_report = {
        "schema": "v61_offline_diag_grad_v1",
        "max_resp_tokens": max_resp_tokens,
        "n_ref": n_ref,
        "denom": denom,
        "pos_trajectories_nonzero": len(pos_examples),
        "pos_valid_tokens": pos_valid_tokens,
        "neg_trajectories": len(neg_examples_by_cond["G2_raw"]),
        "neg_valid_tokens": neg_valid_tokens,
        "norm_S_pos_grpo_at_lambda1": round(norm_pos, 5),
        "norm_S_neg_opd_G2": round(norm_neg_raw, 5),
        "recommended_lambda_grpo_equal_norm": round(matched_lambda, 4),
        "cos_S_pos_grpo_vs_S_neg_opd_G2": round(cos_pos_neg, 5),
        "S_neg_branch_only_vs_G2": {},
        "full_V61_step_vs_G2": {},
    }

    lambda_grid = [
        ("lambda=0.15", 0.15),
        ("lambda=0.25", 0.25),
        (f"lambda_matched={matched_lambda:.3f}", matched_lambda),
    ]
    for cname in cond_names:
        if cname == "G2_raw":
            continue
        g_cur = g_neg_by_cond[cname]
        grad_report["S_neg_branch_only_vs_G2"][cname] = grad_cmp(g_cur, g_neg_raw)
        grad_report["full_V61_step_vs_G2"][cname] = {
            tag: grad_cmp(lam * g_pos + g_cur, lam * g_pos + g_neg_raw)
            for tag, lam in lambda_grid
        }

    atomic_json(out_dir / "grad_diag.json", grad_report)
    print("\n=== STAGE 2 (GRADIENT) SUMMARY ===", flush=True)
    print(json.dumps(grad_report, indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["teacher", "grad", "all"], default="all")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-resp-tokens", type=int, default=8192)
    parser.add_argument("--n-ref", type=int, default=40000)
    args = parser.parse_args()

    if args.stage in ("teacher", "all"):
        run_teacher_stage(args.out_dir)
    if args.stage in ("grad", "all"):
        run_grad_stage(args.out_dir, max_resp_tokens=args.max_resp_tokens, n_ref=args.n_ref)


if __name__ == "__main__":
    main()
