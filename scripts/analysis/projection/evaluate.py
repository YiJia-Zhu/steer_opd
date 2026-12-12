"""Use the quick-suite prompts, vLLM options and reward function on HF exports."""

import sys

import numpy as np
from study import BASE, OUT, ROOT, SOURCE, digest, read_json

sys.path.insert(0, str(ROOT / "scripts"))
import eval_quick_suite as suite

from steer_opd.experiment_runtime import configure_seed, engine_startup_guard
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_ids
from steer_opd.resumable_core import atomic_json, require_gpu


def main(arm):
    require_gpu()
    suite.activate_verl()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    configure_seed(42)
    path = OUT / ("quick2_" + arm)
    ready = read_json(path / "ready.json")
    rows = suite.load_benchmark_rows(("MATH-500", "AIME2025"))
    assert len(rows) == 620
    rollout = read_json(SOURCE / "metadata/verl_config.json")["actor_rollout_ref"][
        "rollout"
    ]
    opts = (
        "dtype",
        "enforce_eager",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "enable_chunked_prefill",
        "enable_prefix_caching",
        "gpu_memory_utilization",
    )
    sampling = dict(
        **student_sampling(),
        max_tokens=16384,
        repetition_penalty=rollout.get("repetition_penalty", 1.0),
        ignore_eos=rollout.get("ignore_eos", False),
    )
    binding = digest([ready, sampling, rows])
    if (path / "eval.json").exists():
        assert read_json(path / "eval.json")["binding"] == binding
        return
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    prompts = [prompt_ids(tok, r["question"], enable_thinking=False) for r in rows]
    with engine_startup_guard(1200):
        engine = LLM(
            model=str(path / "model"),
            tokenizer=str(BASE),
            tensor_parallel_size=1,
            generation_config="vllm",
            seed=42,
            worker_extension_cls="verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension",
            **{k: rollout[k] for k in opts if k in rollout},
            **rollout["engine_kwargs"]["vllm"],
        )
    added = tok.get_added_vocab()
    banned = [added[t] for t in ("<|image_pad|>", "<|video_pad|>") if t in added]
    engine.collective_rpc(
        "monkey_patch_model",
        kwargs={"vocab_size": len(tok), "banned_token_ids": banned},
    )
    params = [
        SamplingParams(
            n=1,
            seed=42 + r["sample_index"],
            detokenize=True,
            repetition_detection=vllm_repetition_detection(),
            **sampling,
        )
        for r in rows
    ]
    outputs = engine.generate(
        [{"prompt_token_ids": p} for p in prompts], params, use_tqdm=True
    )
    packed = suite.pack_outputs(
        [{"id": r["sample_id"]} for r in rows], prompts, outputs, n=1
    )
    results = []
    for r, v in zip(rows, packed, strict=True):
        correct = suite.compute_score(r["data_source"], v["text"], r["ground_truth"])[
            "acc"
        ]
        results.append(
            dict(
                **v,
                benchmark=r["benchmark"],
                qid=r["question_id"],
                seed=42 + r["sample_index"],
                correct=bool(correct),
            )
        )
    atomic_json(path / "eval_rows.json", results)
    table = {}
    for name in ("MATH-500", "AIME2025"):
        items = [x for x in results if x["benchmark"] == name]
        table[name] = dict(
            n=len(items),
            correct=sum(x["correct"] for x in items),
            normal=sum(
                x["finish_reason"] == "stop"
                and x.get("stop_reason") != "repetition_detected"
                for x in items
            ),
            length=sum(x["finish_reason"] == "length" for x in items),
            repetition=sum(
                x.get("stop_reason") == "repetition_detected" for x in items
            ),
            mean_length=float(np.mean([len(x["token_ids"]) for x in items])),
        )
    atomic_json(
        path / "eval.json", dict(summary=table, binding=binding, sampling=sampling)
    )
    print(arm, table, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
