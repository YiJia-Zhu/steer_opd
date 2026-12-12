"""Roll out both fixed local continuations with a shared set of fresh seeds."""

from hashlib import sha256
from fork_cases import OUT, ROOT, inputs, P1
from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.experiment_runtime import engine_startup_guard
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_ids
from steer_opd.resumable_core import read_json, atomic_json, require_gpu


def main():
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    require_gpu()
    dest = OUT / "rollout.json"
    if dest.exists():
        raise FileExistsError(dest)
    cases = read_json(OUT / "cases.json")
    cases.extend(read_json(OUT / "aime_cases.json"))
    identity = read_json(P1 / "student.json")["model"]
    (receipt,) = [
        p
        for p in (ROOT / ".runtime/sft_opd_models").glob("*/complete.json")
        if read_json(p)["model_content_id"] == identity["model_content_id"]
    ]
    model = receipt.parent / "model"
    assert checkpoint_content_id(model) == identity["model_content_id"]
    tokpath = ROOT / "assets/models/Qwen3-4B"
    tok = AutoTokenizer.from_pretrained(tokpath, local_files_only=True)
    params, work, rows = [], [], []
    for j, r in enumerate(cases):
        p = prompt_ids(tok, r["question"], enable_thinking=False)
        _, pre, g, b = next(
            inputs(r, lambda s: tok.encode(s, add_special_tokens=False))
        )
        for seed in range(101, 105):
            for arm, tail in [("wrong", b), ("good", g)]:
                answer = pre + tail
                seq = p + answer
                assert len(p) < 1024 and len(answer) < 8192
                work.append(dict(prompt_token_ids=seq))
                # Same total response budget used for P1.
                params.append(
                    SamplingParams(
                        **student_sampling(),
                        max_tokens=8192 - len(answer),
                        seed=seed,
                        repetition_detection=vllm_repetition_detection(),
                    )
                )
                rows.append(
                    dict(
                        j=j,
                        seed=seed,
                        arm=arm,
                        prefix=tok.decode(answer),
                        prefix_length=len(answer),
                    )
                )
    with engine_startup_guard(1200):
        engine = LLM(
            model=str(model),
            tokenizer=str(tokpath),
            dtype="bfloat16",
            seed=42,
            generation_config="vllm",
            max_model_len=9216,
            gpu_memory_utilization=0.82,
            enable_prefix_caching=True,
        )
    outputs = engine.generate(work, params, use_tqdm=True)
    for row, p, o in zip(rows, work, outputs, strict=True):
        assert list(o.prompt_token_ids) == p["prompt_token_ids"]
        (a,) = o.outputs
        row.update(text=a.text, finish=a.finish_reason, length=len(a.token_ids))
    atomic_json(
        dest,
        dict(
            binding=sha256((OUT / "cases.json").read_bytes()).hexdigest(),
            aime_binding=sha256((OUT / "aime_cases.json").read_bytes()).hexdigest(),
            model=identity["model_content_id"],
            sampling=student_sampling(),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
