"""Sample the archived Step 24 student on the first four held-out DAPO batches."""

from pathlib import Path
import os

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.experiment_runtime import engine_startup_guard
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_ids
from steer_opd.resumable_core import ROOT, atomic_json, read_json, require_gpu

OUT = ROOT / os.environ.get(
    "SPHVMF_P1_OUTPUT", "outputs/step_6_summary/dapo_v1/sphvmf_p1"
)
SUITE = (
    ROOT
    / "outputs/step_5_eval/math500_suite/dapo_formal_spherical_vmf_axis_a020_lr1e6_step24"
)
DIAG = ROOT / "data/opd/dapo_diag_n1024_v1/questions_source.json"


def main():
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    require_gpu()
    target = OUT / "student.json"
    if target.exists():
        raise FileExistsError(target)
    checkpoint = (
        Path(read_json(SUITE / "summary.json")["run_dir"])
        / "checkpoints/global_step_24"
    )
    (receipt,) = [
        p
        for p in (ROOT / ".runtime/sft_opd_models").glob("*/complete.json")
        if read_json(p)["source"].get("checkpoint") == str(checkpoint)
    ]
    model = receipt.parent / "model"
    identity = read_json(receipt)
    assert identity["model_content_id"] == checkpoint_content_id(model)
    tokenizer = ROOT / "assets/models/Qwen3-4B"
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    qs = read_json(DIAG)[:128]
    owners = [(q, seed) for q in qs for seed in range(42, 46)]
    params = [
        SamplingParams(
            **student_sampling(),
            seed=seed,
            max_tokens=8192,
            repetition_detection=vllm_repetition_detection(),
        )
        for _, seed in owners
    ]
    prompts = [
        dict(prompt_token_ids=prompt_ids(tok, q["question"], enable_thinking=False))
        for q, _ in owners
    ]
    with engine_startup_guard(1200):
        engine = LLM(
            model=str(model),
            tokenizer=str(tokenizer),
            dtype="bfloat16",
            seed=42,
            generation_config="vllm",
            max_model_len=9216,
            gpu_memory_utilization=0.82,
            enable_prefix_caching=True,
        )
    answers = engine.generate(prompts, params, use_tqdm=True)
    data = []
    for (q, seed), prompt, out in zip(owners, prompts, answers, strict=True):
        assert list(out.prompt_token_ids) == prompt["prompt_token_ids"]
        (answer,) = out.outputs
        data.append(
            dict(
                id=q["id"],
                seed=seed,
                finish=answer.finish_reason,
                text=answer.text,
                length=len(answer.token_ids),
                last_token=answer.token_ids[-1],
            )
        )
    atomic_json(
        target,
        dict(model=identity, sampling=student_sampling(), max_tokens=8192, rows=data),
    )
    print("Saved", target, len(data))


if __name__ == "__main__":
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    main()
