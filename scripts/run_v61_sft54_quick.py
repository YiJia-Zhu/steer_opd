#!/usr/bin/env python3
"""Sequential runner & summarizer for the 4-group SFT54 8K 2-step V6.1 quick test on GPU 0."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steer_opd.resumable_core import atomic_json, read_json
from steer_opd.training.paths import training_output_dir
from steer_opd.training.retention import MODEL_RECEIPT
from steer_opd.training.verl_plan import PAIR

SFT54_BASELINE_EVAL = (
    ROOT
    / "outputs/step_5_eval/math500_suite"
    / "dapo_tpass_n2048_le8k_sft_lr2e5_bs32_ep1_ordered_seed42_eval"
    / "summary.json"
)
SUMMARY_OUT = ROOT / "outputs/step_6_summary/dapo_sft54_v61_quick/summary.json"

GROUPS = [
    ("G0_vanilla", "configs/opd/dapo_sft54_quick_vanilla_8k_step2.json"),
    ("G2_grpo_opd", "configs/opd/dapo_sft54_quick_v61_G2_grpo_opd_8k_step2.json"),
    ("G3_a050", "configs/opd/dapo_sft54_quick_v61_G3_a050_8k_step2.json"),
    ("G3_a080", "configs/opd/dapo_sft54_quick_v61_G3_a080_8k_step2.json"),
]


def _parse_training_events(run_dir: Path) -> dict:
    log_path = run_dir / "logs/training_events.jsonl"
    out: dict = {"steps": {}}
    if not log_path.is_file():
        return out
    for line in log_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev = rec.get("event")
        step = rec.get("step")
        if step is None:
            continue
        srec = out["steps"].setdefault(str(step), {})
        if ev == "dynamic_sv_inbatch_grade":
            srec["grade"] = {
                k: rec.get(k)
                for k in (
                    "total_trajectories",
                    "student_positive_trajectories",
                    "student_negative_trajectories",
                    "student_ungraded_trajectories",
                )
            }
        elif ev == "dynamic_sv_direction":
            srec["sv"] = {
                k: rec.get(k)
                for k in (
                    "injected",
                    "fallback_reason",
                    "queue_questions",
                    "new_mixed_questions",
                    "stale_steps",
                    "theta_global_deg",
                    "lda_kappa",
                    "lda_d_prime",
                    "s_conf",
                    "effective_alpha",
                )
                if k in rec
            }
        elif ev == "v61_srpo_routing_stats":
            srec["srpo"] = {
                k: rec.get(k)
                for k in (
                    "lambda_grpo",
                    "denom_scale",
                    "pos_grpo_trajectories",
                    "pos_grpo_tokens",
                    "pos_allright_skipped",
                    "mean_pos_adv",
                    "neg_opd_trajectories",
                    "neg_opd_tokens",
                    "invalid_trajectories",
                    "total_valid_tokens",
                )
            }
        elif ev == "optimizer_update":
            metrics = rec.get("metrics") or {}
            srec["optim"] = {
                k: metrics.get(k)
                for k in ("actor/grad_norm", "actor/pg_loss", "actor/update_skipped")
                if k in metrics
            }
    return out


def _eval_metrics(summary_path: Path) -> dict | None:
    if not summary_path.is_file():
        return None
    data = read_json(summary_path)
    b = data.get("benchmarks", {})
    m500 = b.get("MATH-500")
    aime = b.get("AIME2025")
    res: dict = {"summary_path": str(summary_path)}
    if m500:
        res["math500_acc"] = round(float(m500["accuracy"]) * 100.0, 2)
        res["math500_correct"] = f"{m500['correct_trajectories']}/{m500['trajectories']}"
        res["math500_mean_tok"] = round(float(m500["mean_tokens"]), 1)
        res["math500_stops"] = f"{m500['normal_stops']}/{m500['length_stops']}/{m500['repetition_stops']}"
    if aime:
        res["aime25_avg4"] = round(float(aime["avg@4"]) * 100.0, 2)
        res["aime25_correct"] = f"{aime['correct_trajectories']}/{aime['trajectories']}"
        res["aime25_mean_tok"] = round(float(aime["mean_tokens"]), 1)
        res["aime25_stops"] = f"{aime['normal_stops']}/{aime['length_stops']}/{aime['repetition_stops']}"
    if m500 and aime:
        res["mean_2bench"] = round(0.5 * (res["math500_acc"] + res["aime25_avg4"]), 2)
        res["total_normal_stops"] = int(m500["normal_stops"]) + int(aime["normal_stops"])
        res["total_trajs"] = int(m500["trajectories"]) + int(aime["trajectories"])
    return res


def _run_cmd(cmd: list[str], env: dict[str, str], label: str) -> None:
    t0 = time.time()
    print(f"\n=== [{label}] START: {' '.join(cmd)} ===", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] failed with exit code {proc.returncode} after {dt:.1f}s")
    print(f"=== [{label}] DONE in {dt:.1f}s ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated subset of group tags (G0_vanilla,G2_grpo_opd,G3_a050,G3_a080)",
    )
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--benchmarks", default="MATH-500,AIME2025")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    selected_tags = {t.strip() for t in args.only.split(",") if t.strip()} if args.only else None
    groups = [(tag, cfg) for tag, cfg in GROUPS if selected_tags is None or tag in selected_tags]
    if not groups:
        raise SystemExit(f"No matching groups for --only={args.only!r}")

    py = str(ROOT / ".venv-opd/bin/python")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            p for p in (str(ROOT / "src"), os.environ.get("PYTHONPATH", "")) if p
        ),
    }

    summary_rows: dict = {"baseline_sft54": _eval_metrics(SFT54_BASELINE_EVAL), "groups": {}}

    for tag, cfg_rel in groups:
        cfg_path = ROOT / cfg_rel
        cfg = read_json(cfg_path)
        run_name = cfg["run_name"]
        step = int(cfg["training"]["total_steps"])
        run_dir = training_output_dir(cfg, run_name, PAIR)
        ckpt_receipt = run_dir / "checkpoints" / f"global_step_{step}" / MODEL_RECEIPT
        eval_dir = ROOT / "outputs/step_5_eval/math500_suite" / f"{run_name}_step{step}_16k_eval"
        eval_summary = eval_dir / "summary.json"

        if not args.summary_only:
            if ckpt_receipt.is_file():
                print(f"[{tag}] Training checkpoint already exists: {ckpt_receipt}", flush=True)
            else:
                _run_cmd([py, "scripts/run_opd.py", cfg_rel, "--run"], env, f"{tag}:train")
                if not ckpt_receipt.is_file():
                    raise RuntimeError(f"[{tag}] Expected checkpoint receipt missing: {ckpt_receipt}")

            if not args.skip_eval:
                if eval_summary.is_file():
                    print(f"[{tag}] Eval summary already exists: {eval_summary}", flush=True)
                else:
                    eval_cmd = [
                        py,
                        "scripts/run_on_idle_gpus.py",
                        "--count",
                        "1",
                        "--gpu-ids",
                        str(args.gpu_id),
                        "--wait-seconds",
                        "43200",
                        "--run-dir",
                        str(eval_dir),
                        "--",
                        py,
                        "scripts/eval_quick_suite.py",
                        "--run-dir",
                        str(run_dir),
                        "--step",
                        str(step),
                        "--output",
                        str(eval_dir),
                        "--benchmarks",
                        args.benchmarks,
                    ]
                    _run_cmd(eval_cmd, env, f"{tag}:eval")

        summary_rows["groups"][tag] = {
            "config": cfg_rel,
            "run_name": run_name,
            "run_dir": str(run_dir),
            "step": step,
            "train_events": _parse_training_events(run_dir),
            "eval": _eval_metrics(eval_summary),
        }

    atomic_json(SUMMARY_OUT, summary_rows)
    print(f"\nSaved summary -> {SUMMARY_OUT}", flush=True)
    print(json.dumps(summary_rows, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
