#!/usr/bin/env python3
r"""Calibrate V6 CS-OPD fixed threshold tau = p25(|Delta s_b|) on an independent 32x4 batch from dapo_probe_n1024_v1.

Follows updated docs/steer_opd_CS_OPD_改进V6.md Section 3.1-3.2 exactly:
  1. --stage student: sample 32 x 4 rollouts from Step-0 Qwen3-4B (same sampling & seeds as training),
     grade each rollout into S+ / S- / invalid, and record exact raw observed student logprobs.
  2. --stage teacher: using frozen unsteered Qwen3.5-35B-A3B at L35 (full-text):
     - Build per-question d_j = N(u_{S+,T}(j)) - N(u_{S-,T}(j)) on mixed questions M.
     - For each question q, build leave-one-question-out v_{-q} = N(sum_{j in M\{q}} d_j).
     - Compute span boundary projection changes Delta s_b = s(h_{r-1}) - s(h_{l-1}) on all valid non-first,
       non-EOS spans (with mask_repetitive_suffix), and take tau = 25th percentile of |Delta s_b|.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from steer_opd.easysteer_extraction import capture_budgets
from steer_opd.easysteer_static import fixed_prefix_scores
from steer_opd.experiment_runtime import configure_seed, engine_startup_guard
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_ids
from steer_opd.p0_reference import CONTEXT, MAX_NEW_TOKENS, TEACHER, TOKENIZER
from steer_opd.p0_screen import STUDENT, load_codec
from steer_opd.resumable_core import atomic_json, atomic_torch, read_json
from steer_opd.sft_baseline import final_boxed_answer
from steer_opd.training.losses import distillation_loss, training_alignment
from steer_opd.training.p0_protocol import SEED, rollout_health
from steer_opd.training.verl_entry import activate_verl


DEFAULT_POOL = ROOT / 'data/opd/dapo_probe_n1024_v1/questions_source.json'
DEFAULT_TRAIN_POOL = ROOT / 'data/opd/dapo_tpass_n10336_opd_train_v1/questions_source.json'
DEFAULT_OUT = ROOT / 'outputs/step_6_summary/dapo_v1/v6_cs_opd_tau_calib32'


def _verify_parse_and_grade(ground_truth_boxed: str, model_output: str) -> str:
    from math_verify.grader import verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse

    gold_targets = (LatexExtractionConfig(),)
    pred_targets = (ExprExtractionConfig(), LatexExtractionConfig())
    extracted_gold = parse(ground_truth_boxed, gold_targets)
    extracted_pred = parse(model_output, pred_targets)
    if not extracted_gold or not extracted_pred:
        return 'invalid'
    for p in extracted_pred:
        if any(verify(g, p) for g in extracted_gold):
            return 'correct'
    return 'wrong'


def grade_answer_status(text: str, gold: str, timeout: float = 10.0) -> str:
    """Return 'correct', 'wrong', or 'invalid' (missing box / unparseable / grader error)."""
    answer = final_boxed_answer(text)
    if answer is None or not gold or not str(gold).strip():
        return 'invalid'
    from concurrent.futures import TimeoutError as FuturesTimeoutError
    from verl.utils.reward_score.math_verify import _get_pool

    ground_truth_boxed = '\\boxed{' + str(gold).strip() + '}'
    try:
        future = _get_pool().submit(_verify_parse_and_grade, ground_truth_boxed, answer)
        return str(future.result(timeout=timeout))
    except (FuturesTimeoutError, Exception):
        return 'invalid'


def run_student_stage(out_dir: Path, n_questions: int, samples_per_q: int) -> None:
    rollout_pt = out_dir / 'student_rollouts.pt'
    if rollout_pt.is_file():
        print(f'Reusing existing {rollout_pt}', flush=True)
        return

    probe_rows = read_json(DEFAULT_POOL)[:n_questions]
    train_ids = {r['id'] for r in read_json(DEFAULT_TRAIN_POOL)}
    overlap = {r['id'] for r in probe_rows} & train_ids
    if overlap:
        raise ValueError(f'Calibration set overlaps training pool on {len(overlap)} questions')

    activate_verl()
    assert grade_answer_status(r'Therefore $\boxed{42}$.', '42') == 'correct'
    assert grade_answer_status(r'Therefore $\boxed{41}$.', '42') == 'wrong'
    assert grade_answer_status('No box here.', '42') == 'invalid'

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    s_codec = load_codec(STUDENT)
    s_tok = AutoTokenizer.from_pretrained(ROOT / STUDENT, local_files_only=True)
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    with engine_startup_guard(1200):
        llm = LLM(
            model=str(ROOT / STUDENT),
            tokenizer=str(ROOT / STUDENT),
            dtype='bfloat16',
            max_model_len=1024 + MAX_NEW_TOKENS,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=False,
            logprobs_mode='raw_logprobs',
            max_logprobs=16,
            generation_config='vllm',
            seed=SEED,
        )

    prompts = []
    sp_list = []
    meta = []
    sampling_kw = student_sampling({'presence_penalty': 0.0})
    for row in probe_rows:
        p_ids = prompt_ids(s_tok, row['question'], enable_thinking=False)
        for slot in range(samples_per_q):
            prompts.append({'prompt_token_ids': p_ids})
            sp_list.append(SamplingParams(
                **sampling_kw,
                n=1,
                seed=SEED + slot,
                max_tokens=MAX_NEW_TOKENS,
                logprobs=1,
                stop_token_ids=sorted(s_codec.eos),
                repetition_detection=vllm_repetition_detection(),
            ))
            meta.append((row, slot, p_ids))

    outputs = llm.generate(prompts, sp_list, use_tqdm=True)
    records = []
    counts = defaultdict(int)
    by_qid_labels = defaultdict(set)
    for (row, slot, p_ids), out in zip(meta, outputs, strict=True):
        res = out.outputs[0]
        toks = list(res.token_ids)
        sampled_stop = toks[-1] if toks and res.finish_reason == 'stop' and toks[-1] in s_codec.eos else None
        health = rollout_health(toks, s_codec.eos, sampled_stop_id=sampled_stop, stop_reason=res.stop_reason)
        if not health['normal_eos'] or health['repeated_without_eos']:
            label = 'invalid'
            reason = 'repeated' if health['repeated_without_eos'] else 'non_eos'
        else:
            status = grade_answer_status(res.text, row['answer'])
            if status == 'correct':
                label, reason = 'positive', 'correct'
            elif status == 'wrong':
                label, reason = 'negative', 'wrong'
            else:
                label, reason = 'invalid', 'unparseable'
        counts[label] += 1
        counts[f'reason_{reason}'] += 1
        by_qid_labels[row['id']].add(label)

        obs_lps = []
        if res.logprobs is None or len(res.logprobs) != len(toks):
            raise ValueError('Missing raw student logprobs in calibration rollout')
        for tok, entry in zip(toks, res.logprobs, strict=True):
            if entry is None or tok not in entry:
                raise ValueError('Observed student token missing from raw logprobs')
            obs_lps.append(float(entry[tok].logprob))

        records.append({
            'id': f"{row['id']}/sample-{slot:02d}",
            'question_id': row['id'],
            'question': row['question'],
            'gold': str(row['answer']).strip(),
            'slot': slot,
            'seed': SEED + slot,
            'prompt_token_ids': p_ids,
            'token_ids': toks,
            'sampled_stop_id': sampled_stop,
            'student_logps': torch.tensor(obs_lps, dtype=torch.float32),
            'text': res.text,
            'label': label,
            'reason': reason,
            'finish_reason': res.finish_reason,
            'stop_reason': res.stop_reason,
        })

    mixed_qids = sorted(q for q, ls in by_qid_labels.items() if 'positive' in ls and 'negative' in ls)
    summary = {
        'schema': 'v6_cs_opd_tau_calib_student_v1',
        'source_pool': str(DEFAULT_POOL.relative_to(ROOT)),
        'n_questions': n_questions,
        'samples_per_question': samples_per_q,
        'total_rollouts': len(records),
        'mixed_questions': len(mixed_qids),
        'counts': dict(counts),
        'mixed_qids': mixed_qids,
    }
    atomic_torch(rollout_pt, {'summary': summary, 'records': records})
    atomic_json(out_dir / 'student_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def run_teacher_stage(out_dir: Path, layer: int, quantile: float) -> None:
    tau_json = out_dir / 'tau_calib.json'
    if tau_json.is_file():
        print(f'Reusing existing {tau_json}', flush=True)
        return

    sys.path.insert(0, str(ROOT / 'runtime/training'))
    from dynamic_sv import repetitive_suffix_keep_length

    saved = torch.load(out_dir / 'student_rollouts.pt', map_location='cpu', weights_only=False)
    records = saved['records']

    s_codec = load_codec(STUDENT)
    t_codec = load_codec(TOKENIZER)
    hidden_size = read_json(ROOT / TEACHER / 'config.json')['text_config']['hidden_size']

    from steer_opd.training.sleep_engine import create_sleep_engine
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '1800'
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

    # Align all trajectories and prepare teacher token sequences
    aligned_items = []
    for rec in records:
        if not rec['token_ids']:
            continue
        aln = training_alignment(
            rec['token_ids'], s_codec, t_codec, sampled_stop_id=rec['sampled_stop_id'],
        )
        t_prompt = prompt_ids(t_codec.tokenizer, rec['question'], enable_thinking=False)
        t_resp = list(aln['native_response_ids']['teacher'])
        if not t_resp or len(t_prompt) + len(t_resp) + 1 > CONTEXT:
            continue
        keep_len = repetitive_suffix_keep_length(
            rec['token_ids'], s_codec.eos, sampled_stop_id=rec['sampled_stop_id'],
        )
        aligned_items.append((rec, aln, t_prompt, t_resp, keep_len))

    # Pass 1: Score raw teacher logprobs and capture per-token L35 unit vectors + body means (chunked)
    # Note: for body mean (SV estimation), exclude terminal EOS token if present in t_resp.
    t_logps_list = []
    unit_states_list = []
    pos_by_q: dict[str, list[torch.Tensor]] = defaultdict(list)
    neg_by_q: dict[str, list[torch.Tensor]] = defaultdict(list)

    for start in range(0, len(aligned_items), 16):
        chunk = aligned_items[start : start + 16]
        score_rows = [
            {'id': rec['id'], 'prompt_token_ids': tp, 'token_ids': tr}
            for rec, _, tp, tr, _ in chunk
        ]
        scores = fixed_prefix_scores(engine, score_rows, [False] * len(chunk), include_sampled=True)

        cap_inputs = [{'prompt_token_ids': tp + tr} for _, _, tp, tr, _ in chunk]
        cap_selects = [SelectSpec(prompt_positions=list(range(len(tp), len(tp) + len(tr)))) for _, _, tp, tr, _ in chunk]
        budgets = capture_budgets(
            sum(len(tr) for _, _, _, tr, _ in chunk), hidden_size, 1, scheduler.max_num_batched_tokens,
        )
        cap_res = capture(
            engine, cap_inputs, max_tokens=1, layers=[layer], dtype='bfloat16',
            steering=False, seed=SEED, repetition_detection=vllm_repetition_detection(),
            per_prompt_selects=cap_selects, **budgets,
        )
        for j, ((rec, aln, _, tr, _), sc) in enumerate(zip(chunk, scores, strict=True)):
            t_logps_list.append(sc['sampled_logps'].float().cpu())
            h = cap_res.sample(j)[layer].detach().cpu().float()
            # Body mean for SV (exclude terminal EOS token if appended)
            body_end = len(tr)
            while body_end > 0 and tr[body_end - 1] in t_codec.eos:
                body_end -= 1
            if body_end > 0:
                mean_vec = h[:body_end].mean(0)
                if rec['label'] == 'positive':
                    pos_by_q[rec['question_id']].append(mean_vec)
                elif rec['label'] == 'negative':
                    neg_by_q[rec['question_id']].append(mean_vec)
            u_h = (h / h.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(torch.bfloat16)
            unit_states_list.append(u_h)

    def _unit(x: torch.Tensor) -> torch.Tensor:
        return x / x.norm().clamp_min(1e-8)

    mixed_qids = sorted(pos_by_q.keys() & neg_by_q.keys())
    if len(mixed_qids) < 2:
        raise RuntimeError(f'Need at least 2 mixed questions for LOO tau calibration, got {len(mixed_qids)}')

    d_by_q = {
        q: _unit(torch.stack(pos_by_q[q]).mean(0)) - _unit(torch.stack(neg_by_q[q]).mean(0))
        for q in mixed_qids
    }
    total_d = torch.stack(list(d_by_q.values())).sum(0)

    # LOO direction per question: v_{-q} = N(sum_{j in M \ {q}} d_j)
    v_loo_by_q: dict[str, torch.Tensor | None] = {}
    all_qids = sorted({rec['question_id'] for rec, *_ in aligned_items})
    for q in all_qids:
        rem = total_d - d_by_q[q] if q in d_by_q else total_d
        rn = float(rem.norm().item())
        v_loo_by_q[q] = (rem / rn).float() if (math.isfinite(rn) and rn >= 1e-8) else None

    # Collect |Delta s_b| and sign-agreement statistics across all filterable valid spans
    abs_deltas = []
    span_records = []  # (label, sign_a, delta_s)
    boundary_kept = 0
    fallback_q_count = 0

    for (rec, aln, _, tr, keep_len), t_lps, u_h_bf16 in zip(
        aligned_items, t_logps_list, unit_states_list, strict=True
    ):
        v_q = v_loo_by_q.get(rec['question_id'])
        if v_q is None:
            fallback_q_count += 1
            continue
        resp_mask = torch.zeros(len(rec['token_ids']), dtype=torch.bool)
        resp_mask[:keep_len] = True
        if not (torch.as_tensor(aln['alignment_mask'], dtype=torch.bool) & resp_mask).any():
            continue
        res_loss = distillation_loss(aln, rec['student_logps'].float(), t_lps, response_mask=resp_mask)
        adv = res_loss.advantages.float()
        eff_mask = res_loss.alignment_mask
        s_proj = (u_h_bf16.float() @ v_q).tolist()
        for unit in aln['units']:
            if not unit['valid']:
                continue
            s0, s1 = unit['ranges']['student']
            if not bool(eff_mask[s0:s1].any()):
                continue
            t0, t1 = unit['ranges']['teacher']
            if unit['byte_start'] == unit['byte_end'] or t0 <= 0 or t1 <= t0 or t1 > len(s_proj):
                boundary_kept += 1
                continue
            delta_s = float(s_proj[t1 - 1] - s_proj[t0 - 1])
            abs_deltas.append(abs(delta_s))
            a_b = float(adv[s0].item())
            sign_a = 1.0 if a_b > 0.0 else (-1.0 if a_b < 0.0 else 0.0)
            span_records.append((rec['label'], sign_a, delta_s))

    if not abs_deltas:
        raise RuntimeError('No eligible spans found for tau calibration')

    abs_t = torch.tensor(abs_deltas, dtype=torch.float64)
    tau = float(abs_t.quantile(quantile).item())

    def _keep_stats(thresh: float) -> dict:
        by_lbl = defaultdict(lambda: {'total': 0, 'kept': 0, 'pos_total': 0, 'pos_kept': 0, 'neg_total': 0, 'neg_kept': 0})
        for lbl, sa, ds in span_records:
            for k in ('all', lbl):
                d = by_lbl[k]
                d['total'] += 1
                kept = (sa * ds) > thresh
                d['kept'] += int(kept)
                if sa > 0:
                    d['pos_total'] += 1
                    d['pos_kept'] += int(kept)
                elif sa < 0:
                    d['neg_total'] += 1
                    d['neg_kept'] += int(kept)
        out = {}
        for k, d in by_lbl.items():
            out[k] = {
                'total': d['total'],
                'kept': d['kept'],
                'keep_rate': round(d['kept'] / max(1, d['total']), 4),
                'pos_keep_rate': round(d['pos_kept'] / max(1, d['pos_total']), 4),
                'neg_keep_rate': round(d['neg_kept'] / max(1, d['neg_total']), 4),
            }
        return out

    summary = {
        'schema': 'v6_cs_opd_tau_calib_v1',
        'layer': layer,
        'extraction': 'fullpool_loo',
        'quantile': quantile,
        'tau': round(tau, 8),
        'mixed_questions': len(mixed_qids),
        'total_questions': len(all_qids),
        'fallback_trajectories': fallback_q_count,
        'eligible_spans': len(abs_deltas),
        'boundary_kept_spans': boundary_kept,
        'abs_delta_s_quantiles': {
            'p10': round(float(abs_t.quantile(0.10).item()), 8),
            'p25': round(float(abs_t.quantile(0.25).item()), 8),
            'p50': round(float(abs_t.quantile(0.50).item()), 8),
            'p75': round(float(abs_t.quantile(0.75).item()), 8),
            'p90': round(float(abs_t.quantile(0.90).item()), 8),
            'mean': round(float(abs_t.mean().item()), 8),
        },
        'keep_stats_at_tau': _keep_stats(tau),
        'keep_stats_at_zero': _keep_stats(0.0),
        'mixed_qids': mixed_qids,
    }
    atomic_json(tau_json, summary)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('student', 'teacher'), required=True)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--n-questions', type=int, default=32)
    parser.add_argument('--samples-per-question', type=int, default=4)
    parser.add_argument('--layer', type=int, default=35)
    parser.add_argument('--quantile', type=float, default=0.25)
    args = parser.parse_args()

    configure_seed(SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == 'student':
        run_student_stage(args.out_dir, args.n_questions, args.samples_per_question)
    else:
        run_teacher_stage(args.out_dir, args.layer, args.quantile)


if __name__ == '__main__':
    main()
