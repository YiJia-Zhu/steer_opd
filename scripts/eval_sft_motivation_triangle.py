#!/usr/bin/env python3
"""Measure motivation.md triangle geometry for the SFT cold-start checkpoint on the exact 128 DAPO diag questions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from steer_opd.experiment_runtime import configure_seed, engine_startup_guard
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_ids, prompt_text
from steer_opd.p0_reference import CONTEXT, TEACHER, TOKENIZER
from steer_opd.p0_screen import load_codec
from steer_opd.resumable_core import atomic_json, atomic_torch, read_json
from steer_opd.training.verl_entry import activate_verl


DIAG = ROOT / 'data/opd/dapo_diag_n1024_v1/questions_source.json'
CENTROIDS_DIR = ROOT / 'outputs/step_6_summary/dapo_v1/sphvmf_centroids'
DEFAULT_SFT_MODEL = ROOT / 'outputs/step_4_train/sft_coldstart/dapo_tpass_n2048_le8k_sft_lr2e5_bs32_ep1_ordered_seed42/hf_model'
DEFAULT_OUT = ROOT / 'outputs/step_6_summary/dapo_v1/sft_coldstart_triangle'


def classify(row: dict, gold: str) -> str:
    from steer_opd.sft_baseline import final_boxed_answer
    from steer_opd.training.p0_protocol import graded_correct

    if row['finish'] != 'stop' or row.get('stop_reason') == 'repetition_detected':
        return 'unfinished'
    if final_boxed_answer(row['text']) is None:
        return 'no_box'
    with redirect_stdout(StringIO()) as messages:
        correct = graded_correct(row['text'], gold)
    if 'Error in math_verify' in messages.getvalue():
        raise RuntimeError(messages.getvalue())
    return 'right' if correct else 'wrong'


def run_sample(out_dir: Path, model_dir: Path, limit: int) -> None:
    sample_path = out_dir / 'sft_samples.json'
    label_path = out_dir / 'sft_labels.json'
    if sample_path.is_file() and label_path.is_file():
        print(f'Reusing {sample_path} and {label_path}', flush=True)
        return

    activate_verl()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    questions = read_json(DIAG)[:128]
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    owners = [(q, seed) for q in questions for seed in range(42, 46)]
    prompts = [{'prompt_token_ids': prompt_ids(tok, q['question'], enable_thinking=False)} for q, _ in owners]
    params = [
        SamplingParams(
            **student_sampling(),
            n=1,
            seed=seed,
            max_tokens=limit,
            repetition_detection=vllm_repetition_detection(),
        )
        for _, seed in owners
    ]
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    configure_seed(42)
    with engine_startup_guard(1200):
        engine = LLM(
            model=str(model_dir),
            tokenizer=str(model_dir),
            dtype='bfloat16',
            seed=42,
            generation_config='vllm',
            max_model_len=limit + 1024,
            gpu_memory_utilization=0.82,
            enable_prefix_caching=True,
            enforce_eager=True,
        )
    rows = []
    for (q, seed), pr, o in zip(owners, prompts, engine.generate(prompts, params, use_tqdm=True), strict=True):
        assert list(o.prompt_token_ids) == pr['prompt_token_ids']
        a, = o.outputs
        rows.append({
            'id': q['id'],
            'seed': seed,
            'finish': a.finish_reason,
            'stop_reason': a.stop_reason,
            'text': a.text,
            'length': len(a.token_ids),
        })

    gold = {q['id']: str(q['answer']).strip() for q in questions}
    labels = [classify(r, gold[r['id']]) for r in rows]
    print('SFT 128x4 counts:', Counter(labels), Counter(r['finish'] for r in rows), flush=True)
    atomic_json(sample_path, {'model': str(model_dir), 'sampling': student_sampling(), 'max_tokens': limit, 'rows': rows})
    atomic_json(label_path, {'labels': labels, 'counts': dict(Counter(labels))})


def run_capture(out_dir: Path) -> None:
    means_path = out_dir / 'sft_means.pt'
    if means_path.is_file():
        print(f'Reusing {means_path}', flush=True)
        return

    from easysteer.capture import capture
    from vllm.capture import SelectSpec
    from steer_opd.easysteer_extraction import capture_budgets
    from steer_opd.extraction import encode_answer
    from steer_opd.training.sleep_engine import create_sleep_engine

    configure_seed(42)
    questions = {q['id']: q['question'] for q in read_json(DIAG)[:128]}
    sample_data = read_json(out_dir / 'sft_samples.json')
    label_data = read_json(out_dir / 'sft_labels.json')
    rows = [
        {'id': r['id'], 'seed': r['seed'], 'label': lb, 'text': r['text']}
        for r, lb in zip(sample_data['rows'], label_data['labels'], strict=True)
        if lb in ('right', 'wrong')
    ]
    print(f'Capturing teacher L35 means for {len(rows)} clean SFT trajectories...', flush=True)

    codec = load_codec(TOKENIZER)
    hidden_size = read_json(ROOT / TEACHER / 'config.json')['text_config']['hidden_size']
    os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '1800'
    engine = create_sleep_engine(
        ROOT / TEACHER,
        codec.support_size,
        max_model_len=CONTEXT,
        tensor_parallel_size=1,
        memory=0.88,
        enforce_eager=True,
        disable_autotune=True,
        startup_seconds=1800,
    )
    scheduler = engine.llm_engine.vllm_config.scheduler_config

    work_batches = []
    cur, tok_sum = [], 0
    for row in rows:
        p = prompt_text(codec.tokenizer, questions[row['id']], enable_thinking=False)
        enc = encode_answer(codec.tokenizer, p, row['text'], CONTEXT - 1)
        assert 0 < len(enc['response_ids']) == enc['original_response_tokens']
        seq = enc['input_ids']
        if cur and tok_sum + len(seq) > 65536:
            work_batches.append(cur)
            cur, tok_sum = [], 0
        cur.append((seq, list(range(len(enc['prompt_ids']), len(seq)))))
        tok_sum += len(seq)
    if cur:
        work_batches.append(cur)

    means = []
    lengths = []
    for batch in work_batches:
        cap_inputs = [{'prompt_token_ids': seq} for seq, _ in batch]
        cap_selects = [SelectSpec(prompt_positions=pos) for _, pos in batch]
        budgets = capture_budgets(
            sum(len(pos) for _, pos in batch), hidden_size, 1, scheduler.max_num_batched_tokens,
        )
        res = capture(
            engine, cap_inputs, max_tokens=1, layers=[35], dtype='bfloat16',
            steering=False, seed=42, repetition_detection=vllm_repetition_detection(),
            per_prompt_selects=cap_selects, **budgets,
        )
        for j in range(len(batch)):
            h = res.sample(j)[35].detach().cpu().float()
            means.append(torch.stack([h[:512].mean(0), h.mean(0)]))
            lengths.append(len(h))
        print(f'captured {len(means)}/{len(rows)} (tokens={sum(lengths)})', flush=True)

    atomic_torch(means_path, {
        'index': [{k: r[k] for k in ('id', 'seed', 'label')} for r in rows],
        'means': torch.stack(means),
        'lengths': lengths,
    })


def angle_deg(a: torch.Tensor, b: torch.Tensor) -> float:
    na = a / a.norm().clamp_min(1e-12)
    nb = b / b.norm().clamp_min(1e-12)
    c = float(torch.dot(na, nb).clamp(-1.0, 1.0).item())
    return math.degrees(math.acos(c))


def _extract_pair(raw: dict) -> torch.Tensor:
    if 'means' in raw:
        return raw['means'].float()
    return torch.stack([raw['prefix'].float(), raw['full'].float()], dim=1)


def analyze_one(name: str, student_pt: Path, teacher_pt: Path, base_pt: Path) -> dict:
    t_raw = torch.load(teacher_pt, map_location='cpu', weights_only=True)
    s_raw = torch.load(student_pt, map_location='cpu', weights_only=True)
    b_raw = torch.load(base_pt, map_location='cpu', weights_only=True)

    t_vecs = _extract_pair(t_raw)
    t_by_q = {item['id']: t_vecs[i] for i, item in enumerate(t_raw['index'])}

    def group_by_q(raw):
        vecs = _extract_pair(raw)
        pos, neg = defaultdict(list), defaultdict(list)
        for i, item in enumerate(raw['index']):
            if item['label'] == 'right':
                pos[item['id']].append(vecs[i])
            elif item['label'] == 'wrong':
                neg[item['id']].append(vecs[i])
        pos_q = {q: torch.stack(v).mean(0) for q, v in pos.items()}
        neg_q = {q: torch.stack(v).mean(0) for q, v in neg.items()}
        return pos_q, neg_q

    s_pos, s_neg = group_by_q(s_raw)
    b_pos, _ = group_by_q(b_raw)

    mixed_q = sorted(t_by_q.keys() & s_pos.keys() & s_neg.keys())
    solved_q = sorted(t_by_q.keys() & s_pos.keys())
    common_base_solved_q = sorted(t_by_q.keys() & s_pos.keys() & b_pos.keys())

    out = {
        'name': name,
        'mixed_questions': len(mixed_q),
        'solved_with_teacher': len(solved_q),
        'common_solved_with_base_and_teacher': len(common_base_solved_q),
        'scopes': {},
    }
    for sc_idx, sc_name in ((0, 'prefix_512'), (1, 'full')):
        # 1. Global prototype triangle on mixed_q (matches motivation.md §3.1)
        S_p = torch.stack([s_pos[q][sc_idx] for q in mixed_q]).mean(0)
        S_n = torch.stack([s_neg[q][sc_idx] for q in mixed_q]).mean(0)
        T_p = torch.stack([t_by_q[q][sc_idx] for q in mixed_q]).mean(0)
        ang_sp_sn = angle_deg(S_p, S_n)
        ang_sp_tp = angle_deg(S_p, T_p)
        ang_sn_tp = angle_deg(S_n, T_p)

        # 2. Per-question triangle on mixed_q (matches motivation.md §3.2)
        pq_sp_sn, pq_sp_tp, pq_sn_tp, rqs, dqs = [], [], [], [], []
        for q in mixed_q:
            a1 = angle_deg(s_pos[q][sc_idx], s_neg[q][sc_idx])
            a2 = angle_deg(s_pos[q][sc_idx], t_by_q[q][sc_idx])
            a3 = angle_deg(s_neg[q][sc_idx], t_by_q[q][sc_idx])
            pq_sp_sn.append(a1)
            pq_sp_tp.append(a2)
            pq_sn_tp.append(a3)
            rqs.append(a2 / max(a1, 1e-8))
            dqs.append(a3 - a2)

        # 3. Matched-question S+ vs T+ comparison against base (same common_base_solved_q)
        S_common = torch.stack([s_pos[q][sc_idx] for q in common_base_solved_q]).mean(0)
        B_common = torch.stack([b_pos[q][sc_idx] for q in common_base_solved_q]).mean(0)
        T_common = torch.stack([t_by_q[q][sc_idx] for q in common_base_solved_q]).mean(0)
        ang_s_t_common = angle_deg(S_common, T_common)
        ang_b_t_common = angle_deg(B_common, T_common)
        ang_s_b_common = angle_deg(S_common, B_common)
        # Projection of unit S_common onto base->teacher axis (T=0, B=1)
        u_s = S_common / S_common.norm()
        u_b = B_common / B_common.norm()
        u_t = T_common / T_common.norm()
        denom = float(((u_b - u_t) @ (u_b - u_t)).item())
        pos_on_bt = float(((u_s - u_t) @ (u_b - u_t)).item()) / denom
        pq_st_common = [angle_deg(s_pos[q][sc_idx], t_by_q[q][sc_idx]) for q in common_base_solved_q]
        pq_bt_common = [angle_deg(b_pos[q][sc_idx], t_by_q[q][sc_idx]) for q in common_base_solved_q]

        out['scopes'][sc_name] = {
            'global_mixed': {
                'angle_S+_S-': round(ang_sp_sn, 2),
                'angle_S+_T+': round(ang_sp_tp, 2),
                'angle_S-_T+': round(ang_sn_tp, 2),
                'ratio_ST_over_SS': round(ang_sp_tp / max(ang_sp_sn, 1e-8), 2),
            },
            'per_question_mixed': {
                'median_S+_S-': round(float(np.median(pq_sp_sn)), 2),
                'median_S+_T+': round(float(np.median(pq_sp_tp)), 2),
                'median_S-_T+': round(float(np.median(pq_sn_tp)), 2),
                'median_Rq': round(float(np.median(rqs)), 2),
                'Rq_gt_1': f"{sum(x > 1.0 for x in rqs)}/{len(rqs)}",
                'median_Delta_q': round(float(np.median(dqs)), 2),
                'Delta_q_gt_0': f"{sum(x > 0.0 for x in dqs)}/{len(dqs)}",
            },
            'matched_solved_vs_base': {
                'n_questions': len(common_base_solved_q),
                'global_angle_this_T+': round(ang_s_t_common, 2),
                'global_angle_base_T+': round(ang_b_t_common, 2),
                'global_angle_this_base': round(ang_s_b_common, 2),
                'proj_on_base_to_T_axis': round(pos_on_bt, 4),  # 1.0=base, 0.0=teacher
                'per_q_median_this_T+': round(float(np.median(pq_st_common)), 2),
                'per_q_median_base_T+': round(float(np.median(pq_bt_common)), 2),
            },
        }
    return out


def run_summary(out_dir: Path) -> None:
    teacher_pt = CENTROIDS_DIR / 'teacher_means.pt'
    base_pt = CENTROIDS_DIR / 'base_means.pt'
    results = {
        'base': analyze_one('base (Step 0)', base_pt, teacher_pt, base_pt),
        'v24': analyze_one('Vanilla OPD (Step 24)', CENTROIDS_DIR / 'v24_means.pt', teacher_pt, base_pt),
        's24': analyze_one('sphVMF (Step 24)', CENTROIDS_DIR / 's24_means.pt', teacher_pt, base_pt),
        'sft_ep1': analyze_one('SFT Coldstart (54 steps)', out_dir / 'sft_means.pt', teacher_pt, base_pt),
    }
    atomic_json(out_dir / 'triangle_summary.json', results)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('sample', 'capture', 'summary'), required=True)
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_SFT_MODEL)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit', type=int, default=8192)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == 'sample':
        run_sample(args.out_dir, args.model_dir, args.limit)
    elif args.stage == 'capture':
        run_capture(args.out_dir)
    else:
        run_summary(args.out_dir)


if __name__ == '__main__':
    main()
