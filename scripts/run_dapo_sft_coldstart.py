#!/usr/bin/env python3
"""Single-GPU H200 full-parameter SFT cold-start on DAPO tpass <=8K teacher-correct trajectories,
followed by apples-to-apples MATH-500 (500x1) + AIME2025 avg@4 (30x4) evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from steer_opd.experiment_runtime import configure_seed, engine_startup_guard
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_ids
from steer_opd.opd_evaluation import pack_outputs
from steer_opd.resumable_core import atomic_json, read_json
from steer_opd.training.p0_protocol import SEED
from steer_opd.training.verl_entry import activate_verl


DEFAULT_DATA = ROOT / 'data/opd/dapo_tpass_n2048_sft_train_v1/sft_teacher_le8k.jsonl'
DEFAULT_BASE_MODEL = ROOT / 'assets/models/Qwen3-4B'
DEFAULT_OUT = ROOT / 'outputs/step_4_train/sft_coldstart/dapo_tpass_n2048_le8k_sft_lr2e5_bs32_ep1_ordered_seed42'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def cosine_lr_multiplier(step_idx: int, warmup_steps: int, total_steps: int) -> float:
    """1-indexed step_idx in [1, total_steps]. Linear warmup then cosine decay to 0."""
    if warmup_steps > 0 and step_idx <= warmup_steps:
        return float(step_idx) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def run_train(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir.resolve()
    hf_dir = out_dir / 'hf_model'
    summary_path = out_dir / 'train_summary.json'
    if summary_path.is_file() and (hf_dir / 'config.json').is_file():
        print(f'Reusing existing trained SFT model at {hf_dir}', flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    configure_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_model_dir: Path = args.base_model.resolve()
    data_path: Path = args.data.resolve()
    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), local_files_only=True)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError('Student tokenizer is missing eos_token_id')

    raw_rows = [json.loads(line) for line in data_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not raw_rows:
        raise ValueError(f'No training samples found in {data_path}')

    # Strictly preserve question order (no shuffle) per user requirement.
    samples: list[tuple[str, list[int], int]] = []
    max_obs_len = 0
    total_resp_tokens = 0
    for row in raw_rows:
        p_ids = prompt_ids(tokenizer, row['question'], enable_thinking=False)
        a_ids = tokenizer.encode(row['response'], add_special_tokens=False) + [eos_id]
        full_ids = p_ids + a_ids
        if len(full_ids) > args.max_length:
            raise ValueError(f"Sample {row['id']} length {len(full_ids)} exceeds max_length {args.max_length}")
        max_obs_len = max(max_obs_len, len(full_ids))
        total_resp_tokens += len(a_ids)
        samples.append((row['id'], full_ids, len(p_ids)))

    bs = int(args.batch_size)
    batches = [samples[i : i + bs] for i in range(0, len(samples), bs)]
    total_steps = len(batches) * int(args.epochs)
    warmup_steps = max(1, int(round(float(args.warmup_ratio) * total_steps))) if args.warmup_ratio > 0 else 0

    print(
        f'Loaded {len(samples)} ordered SFT samples (total_resp_tokens={total_resp_tokens:,}, '
        f'max_seq_len={max_obs_len}, bs={bs}, epochs={args.epochs}, total_steps={total_steps}, '
        f'warmup_steps={warmup_steps})',
        flush=True,
    )

    device = torch.device('cuda:0')
    attn_impl = 'flash_attention_2'
    try:
        import flash_attn  # noqa: F401
    except Exception:
        attn_impl = 'sdpa'

    t_load0 = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        str(base_model_dir),
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        local_files_only=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.to(device)
    model.train()
    print(f'Loaded {base_model_dir.name} ({attn_impl}) in {time.monotonic() - t_load0:.1f}s', flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=float(args.weight_decay),
    )

    metrics_path = out_dir / 'train_metrics.jsonl'
    metrics_path.unlink(missing_ok=True)
    global_step = 0
    t_train0 = time.monotonic()
    step_losses: list[float] = []
    step_gnorms: list[float] = []

    for epoch in range(1, int(args.epochs) + 1):
        for b_idx, batch in enumerate(batches, start=1):
            global_step += 1
            t_step0 = time.monotonic()
            lr_mult = cosine_lr_multiplier(global_step, warmup_steps, total_steps)
            cur_lr = float(args.lr) * lr_mult
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr

            optimizer.zero_grad(set_to_none=True)

            # Exact token-mean over the full global batch (zero gradient-accumulation length bias).
            batch_loss_tokens = sum(len(ids) - p_len for _, ids, p_len in batch)
            batch_loss_val = 0.0
            for _, full_ids, p_len in batch:
                input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
                labels = input_ids.clone()
                labels[0, :p_len] = -100
                outputs = model(input_ids=input_ids, use_cache=False)
                shift_logits = outputs.logits[0, :-1, :].float()
                shift_labels = labels[0, 1:]
                loss_sum = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction='sum')
                scaled = loss_sum / float(batch_loss_tokens)
                scaled.backward()
                batch_loss_val += float(scaled.detach().item())
                del outputs, shift_logits, shift_labels, loss_sum, scaled, input_ids, labels

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.max_grad_norm)).item())
            optimizer.step()

            step_sec = time.monotonic() - t_step0
            max_mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            step_losses.append(batch_loss_val)
            step_gnorms.append(grad_norm)
            rec = {
                'step': global_step,
                'epoch': epoch,
                'batch_size': len(batch),
                'batch_loss_tokens': batch_loss_tokens,
                'loss': round(batch_loss_val, 6),
                'grad_norm': round(grad_norm, 6),
                'lr': cur_lr,
                'step_seconds': round(step_sec, 2),
                'max_mem_gb': round(max_mem_gb, 2),
                'first_qid': batch[0][0],
                'last_qid': batch[-1][0],
            }
            with metrics_path.open('a', encoding='utf-8') as mf:
                mf.write(json.dumps(rec) + '\n')
            print(
                f'step {global_step:3d}/{total_steps} | bs={len(batch):2d} | tok={batch_loss_tokens:6d} | '
                f'loss={batch_loss_val:.5f} | gnorm={grad_norm:.4f} | lr={cur_lr:.2e} | '
                f'{step_sec:.1f}s | mem={max_mem_gb:.1f}GB',
                flush=True,
            )

    train_wall = time.monotonic() - t_train0
    print(f'Training finished in {train_wall / 60:.2f} min. Exporting HF model to {hf_dir}...', flush=True)

    # Atomic HF export
    tmp_hf = out_dir / '.hf_model_tmp'
    if tmp_hf.exists():
        shutil.rmtree(tmp_hf)
    tmp_hf.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(str(tmp_hf), safe_serialization=True)
    tokenizer.save_pretrained(str(tmp_hf))
    for extra in ('chat_template.jinja', 'generation_config.json'):
        src_extra = base_model_dir / extra
        if src_extra.is_file() and not (tmp_hf / extra).is_file():
            shutil.copy2(src_extra, tmp_hf / extra)
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    tmp_hf.replace(hf_dir)

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(ROOT))
        except ValueError:
            return str(p)

    summary = {
        'schema': 'dapo_sft_coldstart_v1',
        'base_model': _rel(args.base_model),
        'data_file': _rel(data_path),
        'data_sha256': sha256_file(data_path),
        'hf_model_dir': _rel(hf_dir),
        'ordered_no_shuffle': True,
        'enable_thinking': False,
        'n_samples': len(samples),
        'total_resp_tokens': total_resp_tokens,
        'max_observed_seq_len': max_obs_len,
        'max_length': int(args.max_length),
        'batch_size': bs,
        'epochs': int(args.epochs),
        'total_steps': total_steps,
        'warmup_steps': warmup_steps,
        'warmup_ratio': float(args.warmup_ratio),
        'lr': float(args.lr),
        'weight_decay': float(args.weight_decay),
        'scheduler': 'cosine',
        'max_grad_norm': float(args.max_grad_norm),
        'seed': int(args.seed),
        'attn_implementation': attn_impl,
        'train_wall_seconds': round(train_wall, 2),
        'loss_first': round(step_losses[0], 6),
        'loss_last': round(step_losses[-1], 6),
        'loss_min': round(min(step_losses), 6),
        'grad_norm_mean': round(sum(step_gnorms) / len(step_gnorms), 6),
        'grad_norm_max': round(max(step_gnorms), 6),
    }
    atomic_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)


def run_eval(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir.resolve()
    hf_dir = out_dir / 'hf_model'
    eval_dir = args.eval_output.resolve() if args.eval_output else (
        ROOT / 'outputs/step_5_eval/math500_suite' / f'{out_dir.name}_eval'
    )
    sum_path = eval_dir / 'summary.json'
    if sum_path.is_file():
        print(f'Reusing existing eval summary at {sum_path}', flush=True)
        print(sum_path.read_text(), flush=True)
        return

    activate_verl()
    sys.path.insert(0, str(ROOT / 'scripts'))
    from eval_quick_suite import EXTRA_SUITES, SUITES, load_benchmark_rows
    from steer_opd.math_data import prompt_text
    from steer_opd.training.verl_reward import compute_score
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    selected_names = tuple(x.strip() for x in args.benchmarks.split(',') if x.strip())
    rows = load_benchmark_rows(selected_names)
    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir), local_files_only=True)
    prompts = [{'prompt_token_ids': prompt_ids(tokenizer, row['question'], enable_thinking=False)} for row in rows]
    sampling = student_sampling({'presence_penalty': float(args.presence_penalty)})
    seeds = [SEED + row['sample_index'] for row in rows]
    params = [
        SamplingParams(
            **sampling,
            n=1,
            seed=sd,
            max_tokens=16384,
            repetition_detection=vllm_repetition_detection(),
        )
        for sd in seeds
    ]

    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    configure_seed(SEED)
    with engine_startup_guard(1200):
        llm = LLM(
            model=str(hf_dir),
            tokenizer=str(hf_dir),
            dtype='bfloat16',
            max_model_len=17408,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.72,
            max_num_batched_tokens=32768,
            max_num_seqs=256,
            enable_prefix_caching=True,
            enforce_eager=True,
            generation_config='vllm',
            seed=SEED,
        )
    outputs = llm.generate(prompts, params, use_tqdm=True)
    packed = []
    for out in outputs:
        cand = out.outputs[0]
        packed.append({
            'text': cand.text,
            'token_ids': list(cand.token_ids),
            'cumulative_logprob': cand.cumulative_logprob,
            'finish_reason': cand.finish_reason,
            'stop_reason': cand.stop_reason,
        })

    by_bench = {'MATH-100': [], 'AIME2025': [], 'MATH-500': []}
    all_responses = []
    for row, res, sd in zip(rows, packed, seeds, strict=True):
        acc = int(compute_score(row['data_source'], res['text'], row['ground_truth'])['acc'])
        rec = {
            **res,
            'benchmark': row['benchmark'],
            'question_id': row['question_id'],
            'sample_id': row['sample_id'],
            'sample_index': row['sample_index'],
            'seed': sd,
            'correct': bool(acc),
            'token_count': len(res['token_ids']),
        }
        all_responses.append(rec)
        by_bench[row['benchmark']].append(rec)

    summary = {
        'run_dir': str(hf_dir),
        'step': 'sft_ep1',
        'presence_penalty': float(args.presence_penalty),
        'benchmarks': {},
    }
    for bname, count, samples, metric in (*SUITES, *EXTRA_SUITES):
        if bname not in selected_names:
            continue
        items = by_bench[bname]
        lens = sorted(x['token_count'] for x in items)
        n = len(items)
        med = lens[n // 2] if n % 2 else 0.5 * (lens[n // 2 - 1] + lens[n // 2])
        correct = sum(x['correct'] for x in items)
        stops = sum(x['finish_reason'] == 'stop' and x.get('stop_reason') != 'repetition_detected' for x in items)
        length_stops = sum(x['finish_reason'] == 'length' for x in items)
        rep_stops = sum(x.get('stop_reason') == 'repetition_detected' for x in items)
        summary['benchmarks'][bname] = {
            'questions': count,
            'samples_per_question': samples,
            'trajectories': n,
            'correct_trajectories': correct,
            metric: correct / n,
            'mean_tokens': sum(lens) / n,
            'median_tokens': med,
            'normal_stops': stops,
            'length_stops': length_stops,
            'repetition_stops': rep_stops,
        }

    eval_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(eval_dir / 'responses.json', all_responses)
    atomic_json(sum_path, summary)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('train', 'eval'), required=True)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--base-model', type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--eval-output', type=Path, default=None)
    parser.add_argument('--benchmarks', default='MATH-500,AIME2025')
    parser.add_argument('--presence-penalty', type=float, default=0.0)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight-decay', type=float, default=1e-6)
    parser.add_argument('--warmup-ratio', type=float, default=0.1)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--max-length', type=int, default=16384)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()

    if args.stage == 'train':
        run_train(args)
    else:
        run_eval(args)


if __name__ == '__main__':
    main()
