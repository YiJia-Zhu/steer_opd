"""Sample the shared initial student and archived OPD students with the P1 protocol."""

from pathlib import Path
import argparse
import os

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.resumable_core import ROOT, read_json, digest, atomic_json, require_gpu
from steer_opd.sft_opd_baseline import EXPORT_ROOT, model_export
from steer_opd.training.retention import MODEL_RECEIPT, validate_model_checkpoint
from steer_opd.training.verl_entry import activate_verl
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.experiment_runtime import engine_startup_guard
from steer_opd.math_data import prompt_ids
from p1_student import DIAG

OUT = ROOT / os.getenv(
    "CENTROID_OUTPUT", "outputs/step_6_summary/dapo_v1/sphvmf_centroids"
)


def export(name):
    method = {"v": "vanilla", "s": "spherical_vmf_axis_a020"}[name[0]]
    step = int(name[1:])
    run = Path(
        read_json(
            ROOT
            / f"outputs/step_5_eval/math500_suite/dapo_formal_{method}_lr1e6_step24/summary.json"
        )["run_dir"]
    )
    plan = read_json(run / "metadata/plan.json")
    ckpt = run / f"checkpoints/global_step_{step}"
    ident = dict(
        checkpoint=str(ckpt),
        model_receipt_sha256=file_sha256(ckpt / MODEL_RECEIPT),
        verl_revision=plan["verl_revision"],
        format="p0_hf_bfloat16",
    )
    target = EXPORT_ROOT / digest(ident)
    if not target.exists():
        activate_verl()
        receipt = validate_model_checkpoint(ckpt, plan)
        model_export(
            ckpt / "actor",
            target,
            ident,
            sum(r["bytes"] for r in receipt["files"].values()),
            materialize=True,
        )
    model_export(ckpt / "actor", target, ident, 0, materialize=False)
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "name", choices=("base", "s8", "s16", "s24", "v8", "v16", "v24")
    )
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--limit", type=int, default=8192)
    args = parser.parse_args()
    path = ROOT / "assets/models/Qwen3-4B"
    if args.name == "base":
        model = path
        identity = dict(
            source=dict(initial=str(path)), model_content_id=checkpoint_content_id(path)
        )
    else:
        target = export(args.name)
        model = target / "model"
        identity = read_json(target / "complete.json")
    print(model, flush=True)
    if args.export_only:
        return
    require_gpu()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    dest = OUT / f"{args.name}.json"
    if dest.exists():
        raise FileExistsError(dest)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    owners = [(q, seed) for q in read_json(DIAG)[:128] for seed in range(42, 46)]
    prompts = [
        dict(prompt_token_ids=prompt_ids(tok, q["question"], enable_thinking=False))
        for q, _ in owners
    ]
    params = [
        SamplingParams(
            **student_sampling(),
            seed=seed,
            max_tokens=args.limit,
            repetition_detection=vllm_repetition_detection(),
        )
        for _, seed in owners
    ]
    with engine_startup_guard(1200):
        engine = LLM(
            model=str(model),
            tokenizer=str(path),
            dtype="bfloat16",
            seed=42,
            generation_config="vllm",
            max_model_len=9216,
            gpu_memory_utilization=0.82,
            enable_prefix_caching=True,
        )
    rows = []
    for (q, seed), pr, o in zip(
        owners, prompts, engine.generate(prompts, params, use_tqdm=True), strict=True
    ):
        assert list(o.prompt_token_ids) == pr["prompt_token_ids"]
        (a,) = o.outputs
        rows.append(
            dict(
                id=q["id"],
                seed=seed,
                finish=a.finish_reason,
                stop_reason=a.stop_reason,
                text=a.text,
                length=len(a.token_ids),
            )
        )
    atomic_json(
        dest,
        dict(
            model=identity,
            sampling=student_sampling(),
            max_tokens=args.limit,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
