#!/usr/bin/env python3
"""CPU-only analysis of V6.1 (G3_proto) vs OldV6 vs G2_raw on saved 63 S- trajectories (171k tokens):
  1. Style suppression vs Math reasoning perturbation (token categories + matched-logprob control)
  2. OPD Advantage |A| reduction & critical error-correction preservation by advantage/confidence regime.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runtime/training"))

from steer_opd.compass_alignment import ByteLevelCodec
from steer_opd.resumable_core import atomic_json
from steer_opd.training.losses import distillation_loss, training_alignment
from dynamic_sv import repetitive_suffix_keep_length

ROLLOUTS_PT = ROOT / "outputs/step_6_summary/dapo_v1/v6_cs_opd_tau_calib32/student_rollouts.pt"
SCORED_PT = ROOT / "outputs/step_6_summary/dapo_v1/v61_offline_diag/teacher_scored_neg.pt"
OUT_JSON = ROOT / "outputs/step_6_summary/dapo_v1/v61_offline_diag/style_vs_reasoning.json"

STUDENT_TOK = ROOT / "assets/models/Qwen3-4B"
TEACHER_TOK = ROOT / "assets/metadata/Qwen3.5-35B-A3B"

# Exact pre-defined rules from outputs/step_6_summary/dapo_v1/style_holdout/teacher.py
LINK = set(
    "so thus therefore hence consequently next now similarly finally then first second third also alternatively however otherwise moreover furthermore additionally instead lastly indeed clearly specifically".split()
)
LOGIC = set(
    "if since because implies imply assuming assume suppose unless whenever follows sufficient necessary contradiction given only either both neither".split()
)
MATH = re.compile(rb"\$\$[^$]+\$\$|(?<!\$)\$(?!\$)[^$\n]+\$(?!\$)")
OPWORDS = {
    b"+", b"-", b"=", b"*", b"/", b"^", b"<", b">",
    b"times", b"cdot", b"div", b"leq", b"geq", b"equiv", b"neq",
    "×".encode(),
}


def annotate_tokens(ids: list[int], codec: ByteLevelCodec) -> list[str]:
    pieces = [codec.raw[t] for t in ids]
    source = b"".join(pieces)
    inside = bytearray(len(source))
    for m in MATH.finditer(source):
        inside[m.start() : m.end()] = b"\1" * (m.end() - m.start())
    labels = ["other"] * len(ids)
    end = 0
    for j, piece in enumerate(pieces):
        start = end
        end += len(piece)
        tok = piece.strip()
        kind = "other"
        if (
            not tok
            and b"\n" in piece
            and (source[:start].endswith(b"$$") or source[end:].startswith(b"$$"))
        ):
            kind = "format"
        elif tok and re.fullmatch(rb"\${1,2}|#{2,4}|\*\*|---", tok):
            kind = "format"
        elif tok and inside[end - 1] and tok.lstrip(b"\\") in OPWORDS:
            kind = "operator"
        elif (
            tok.isdigit()
            and inside[end - 1]
            and re.search(rb"=[ \t]*-?[0-9]{0,5}$", source[max(0, start - 10) : start])
        ):
            kind = "digit"
        elif tok.isalpha() and not inside[end - 1]:
            off = start + piece.find(tok)
            if (off and source[off - 1 : off].isalpha()) or source[
                off + len(tok) : off + len(tok) + 1
            ].isalpha():
                continue
            word = tok.decode(errors="ignore").lower()
            if word in LINK:
                kind = "link"
            elif word in LOGIC:
                kind = "logic"
        labels[j] = kind
    return labels


def greedy_match_pairs(
    pos_a: list[int],
    pos_b: list[int],
    lp_raw: np.ndarray,
    max_dist: int = 64,
    max_lp_diff: float = 0.25,
) -> list[tuple[int, int]]:
    """1-to-1 greedy matching within trajectory controlling proximity and raw teacher logprob."""
    cands = []
    for a in pos_a:
        la = float(lp_raw[a])
        lla = math.log(max(-la, 0.0) + 1e-4)
        for b in pos_b:
            dist = abs(a - b)
            if dist > max_dist:
                continue
            lb = float(lp_raw[b])
            d_lp = abs(la - lb)
            if d_lp > max_lp_diff:
                continue
            llb = math.log(max(-lb, 0.0) + 1e-4)
            cost = dist / max_dist + d_lp / max_lp_diff + abs(lla - llb)
            cands.append((cost, a, b))
    cands.sort()
    used_a, used_b, pairs = set(), set(), []
    for _, a, b in cands:
        if a not in used_a and b not in used_b:
            used_a.add(a)
            used_b.add(b)
            pairs.append((a, b))
    return pairs


def summarize_adv_bucket(ar: np.ndarray, ac: np.ndarray) -> dict:
    if len(ar) == 0:
        return {"n": 0}
    abs_r = np.abs(ar)
    abs_c = np.abs(ac)
    d_a = ac - ar
    abs_da = np.abs(d_a)
    mean_abs_r = float(abs_r.mean())
    mean_abs_c = float(abs_c.mean())
    rel_abs_change_pct = 100.0 * (mean_abs_c - mean_abs_r) / max(mean_abs_r, 1e-12)
    return {
        "n": int(len(ar)),
        "mean_A_raw": round(float(ar.mean()), 5),
        "mean_abs_A_raw": round(mean_abs_r, 5),
        "mean_abs_A_steer": round(mean_abs_c, 5),
        "pct_change_mean_abs_A": round(rel_abs_change_pct, 3),
        "mean_signed_dA": round(float(d_a.mean()), 6),
        "mean_abs_dA": round(float(abs_da.mean()), 6),
        "rel_perturbation_pct": round(100.0 * float(abs_da.mean()) / max(mean_abs_r, 1e-12), 3),
        "frac_abs_A_reduced": round(float((abs_c < abs_r).mean()), 4),
        "frac_sign_flip": round(float(((ar * ac) < 0).mean()), 5),
        "frac_softened_gt20pct": round(float((abs_c < 0.8 * abs_r).mean()), 5),
    }


def main() -> None:
    s_codec = ByteLevelCodec(AutoTokenizer.from_pretrained(STUDENT_TOK, local_files_only=True))
    t_codec = ByteLevelCodec(AutoTokenizer.from_pretrained(TEACHER_TOK, local_files_only=True))

    rollouts = torch.load(ROLLOUTS_PT, map_location="cpu", weights_only=False)["records"]
    by_id = {r["id"]: r for r in rollouts}
    scored = torch.load(SCORED_PT, map_location="cpu", weights_only=False)
    neg_ids = scored["neg_ids"]
    neg_logps = scored["neg_logps_by_cond"]
    raw_lps = neg_logps["G2_raw"]

    conds = ["OldV6_add5pct", "G3_proto_a050", "G3_proto_a080", "G3_proto_a100"]

    # Precompute alignments, token annotations, and matched pairs once
    traj_meta = []
    for idx, nid in enumerate(neg_ids):
        rec = by_id[nid]
        tids = rec["token_ids"]
        keep_len = repetitive_suffix_keep_length(
            tids, s_codec.eos, sampled_stop_id=rec["sampled_stop_id"], max_pattern_size=512
        )
        aln = training_alignment(tids, s_codec, t_codec, sampled_stop_id=rec["sampled_stop_id"])
        t_ids = aln["native_response_ids"]["teacher"]
        r_lp = raw_lps[idx].numpy()
        assert len(t_ids) == len(r_lp), f"len mismatch {len(t_ids)} vs {len(r_lp)}"
        t_labels = annotate_tokens(t_ids, t_codec)
        s_labels = annotate_tokens(tids, s_codec)

        # Matched pairs on teacher tokens: format/link/logic vs math (operator+digit)
        pos_by_kind = defaultdict(list)
        for j, lab in enumerate(t_labels):
            pos_by_kind[lab].append(j)
        math_pos = sorted(pos_by_kind["operator"] + pos_by_kind["digit"])
        matched = {
            k: greedy_match_pairs(pos_by_kind[k], math_pos, r_lp)
            for k in ("format", "link", "logic")
        }

        resp_mask = torch.zeros(len(tids), dtype=torch.bool)
        resp_mask[:keep_len] = True
        l_raw = distillation_loss(aln, rec["student_logps"].float(), raw_lps[idx], response_mask=resp_mask)
        em = l_raw.alignment_mask.numpy()
        ar = l_raw.advantages.numpy()
        s_lp = rec["student_logps"].float().numpy()

        traj_meta.append({
            "id": nid,
            "rec": rec,
            "aln": aln,
            "resp_mask": resp_mask,
            "t_labels": t_labels,
            "s_labels": s_labels,
            "r_lp": r_lp,
            "matched": matched,
            "em": em,
            "ar": ar,
            "s_lp": s_lp,
        })

    report = {
        "n_trajectories": len(traj_meta),
        "teacher_token_counts": {},
        "student_valid_token_counts": {},
        "conditions": {},
    }

    # Count tokens per category
    t_cnt = defaultdict(int)
    s_cnt = defaultdict(int)
    for m in traj_meta:
        for lab in m["t_labels"]:
            t_cnt[lab] += 1
        for lab, valid in zip(m["s_labels"], m["em"], strict=True):
            if valid:
                s_cnt[lab] += 1
    report["teacher_token_counts"] = dict(t_cnt)
    report["student_valid_token_counts"] = dict(s_cnt)

    for cname in conds:
        cur_lps = neg_logps[cname]

        # 1. Teacher-token logprob shifts by category (unmatched)
        t_d_by_cat = defaultdict(list)
        t_raw_by_cat = defaultdict(list)
        # 2. Teacher-token matched pair diffs (category vs math)
        matched_abs_diff = defaultdict(list)   # |d_cat| - |d_math|
        matched_signed_cat = defaultdict(list) # d_cat
        matched_signed_math = defaultdict(list)
        matched_abs_cat = defaultdict(list)
        matched_abs_math = defaultdict(list)

        # 3. Student aligned OPD advantage shifts by category & by regime
        s_ar_by_cat = defaultdict(list)
        s_ac_by_cat = defaultdict(list)
        s_ar_by_reg = defaultdict(list)
        s_ac_by_reg = defaultdict(list)

        for idx, m in enumerate(traj_meta):
            c_lp = cur_lps[idx].numpy()
            d_lp = c_lp - m["r_lp"]
            for j, lab in enumerate(m["t_labels"]):
                t_d_by_cat[lab].append(float(d_lp[j]))
                t_raw_by_cat[lab].append(float(m["r_lp"][j]))
            for k in ("format", "link", "logic"):
                pairs = m["matched"][k]
                if not pairs:
                    continue
                # Per-trajectory equal weighting (same as style_holdout)
                ac_vals = [abs(float(d_lp[a])) for a, _ in pairs]
                am_vals = [abs(float(d_lp[b])) for _, b in pairs]
                sc_vals = [float(d_lp[a]) for a, _ in pairs]
                sm_vals = [float(d_lp[b]) for _, b in pairs]
                matched_abs_cat[k].append(float(np.mean(ac_vals)))
                matched_abs_math[k].append(float(np.mean(am_vals)))
                matched_abs_diff[k].append(float(np.mean(ac_vals) - np.mean(am_vals)))
                matched_signed_cat[k].append(float(np.mean(sc_vals)))
                matched_signed_math[k].append(float(np.mean(sm_vals)))

            l_cur = distillation_loss(
                m["aln"], m["rec"]["student_logps"].float(), cur_lps[idx], response_mask=m["resp_mask"]
            )
            ac = l_cur.advantages.numpy()
            em = m["em"]
            ar = m["ar"]
            s_lp = m["s_lp"]
            for j in np.where(em)[0]:
                lab = m["s_labels"][j]
                rv = float(ar[j])
                cv = float(ac[j])
                sl = float(s_lp[j])
                s_ar_by_cat[lab].append(rv)
                s_ac_by_cat[lab].append(cv)

                # Regime buckets
                if rv < -2.0:
                    reg = "severe_err_A_lt_-2"
                elif rv < -1.0:
                    reg = "moderate_err_-2_to_-1"
                elif rv < -0.2:
                    reg = "mild_neg_-1_to_-0.2"
                elif rv <= 0.2:
                    reg = "near_zero_-0.2_to_0.2"
                else:
                    reg = "positive_A_gt_0.2"
                s_ar_by_reg[reg].append(rv)
                s_ac_by_reg[reg].append(cv)

                # Cross-family style spike vs uncertain reasoning disagreement
                if rv < -0.5 and sl > -0.2:
                    s_ar_by_reg["confident_student_disagree_style_spike"].append(rv)
                    s_ac_by_reg["confident_student_disagree_style_spike"].append(cv)
                elif rv < -0.5 and sl < -0.5:
                    s_ar_by_reg["uncertain_student_disagree_reasoning"].append(rv)
                    s_ac_by_reg["uncertain_student_disagree_reasoning"].append(cv)

        # Aggregate teacher category stats
        t_cat_summary = {}
        for lab in ("format", "link", "logic", "operator", "digit", "other"):
            arr = np.array(t_d_by_cat[lab], dtype=np.float64)
            raw_arr = np.array(t_raw_by_cat[lab], dtype=np.float64)
            t_cat_summary[lab] = {
                "n": int(len(arr)),
                "mean_raw_logp": round(float(raw_arr.mean()), 4) if len(arr) else 0.0,
                "mean_abs_dlogp": round(float(np.abs(arr).mean()), 6) if len(arr) else 0.0,
                "mean_signed_dlogp": round(float(arr.mean()), 6) if len(arr) else 0.0,
                "frac_prob_increased": round(float((arr > 0).mean()), 4) if len(arr) else 0.0,
            }

        # Aggregate matched pair stats
        matched_summary = {}
        for k in ("format", "link", "logic"):
            diffs = np.array(matched_abs_diff[k], dtype=np.float64)
            ac_m = float(np.mean(matched_abs_cat[k])) if matched_abs_cat[k] else 0.0
            am_m = float(np.mean(matched_abs_math[k])) if matched_abs_math[k] else 0.0
            matched_summary[f"{k}_vs_math"] = {
                "matched_trajs": int(len(diffs)),
                "total_pairs": int(sum(len(m["matched"][k]) for m in traj_meta)),
                "mean_abs_dlogp_cat": round(ac_m, 6),
                "mean_abs_dlogp_math": round(am_m, 6),
                "diff_cat_minus_math": round(float(diffs.mean()), 6) if len(diffs) else 0.0,
                "ratio_cat_over_math": round(ac_m / max(am_m, 1e-12), 3),
                "mean_signed_dlogp_cat": round(float(np.mean(matched_signed_cat[k])), 6) if matched_signed_cat[k] else 0.0,
                "mean_signed_dlogp_math": round(float(np.mean(matched_signed_math[k])), 6) if matched_signed_math[k] else 0.0,
                "frac_trajs_cat_gt_math": round(float((diffs > 0).mean()), 4) if len(diffs) else 0.0,
            }

        s_cat_summary = {
            lab: summarize_adv_bucket(
                np.array(s_ar_by_cat[lab], dtype=np.float64),
                np.array(s_ac_by_cat[lab], dtype=np.float64),
            )
            for lab in ("format", "link", "logic", "operator", "digit", "other")
        }
        reg_order = [
            "severe_err_A_lt_-2",
            "moderate_err_-2_to_-1",
            "mild_neg_-1_to_-0.2",
            "near_zero_-0.2_to_0.2",
            "positive_A_gt_0.2",
            "confident_student_disagree_style_spike",
            "uncertain_student_disagree_reasoning",
        ]
        s_reg_summary = {
            reg: summarize_adv_bucket(
                np.array(s_ar_by_reg[reg], dtype=np.float64),
                np.array(s_ac_by_reg[reg], dtype=np.float64),
            )
            for reg in reg_order
        }

        report["conditions"][cname] = {
            "teacher_by_category": t_cat_summary,
            "teacher_matched_vs_math": matched_summary,
            "opd_adv_by_category": s_cat_summary,
            "opd_adv_by_regime": s_reg_summary,
        }

    atomic_json(OUT_JSON, report)
    print(f"Saved -> {OUT_JSON}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
