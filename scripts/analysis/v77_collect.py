"""Isolated Slurm worker for frozen, unmodified student rollouts and prefix scores.

Run in the sanitized project root with scripts/env.sh sourced. Inputs contain
token IDs only. No optimizer, generation of critiques or model updates.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path


def rollout(path, model, inputs):
    from rt_core.gen_policy import student_sampling, vllm_repetition_detection
    from vllm import LLM, SamplingParams

    params = dict(
        **student_sampling(), max_tokens=16384, repetition_penalty=1.0, ignore_eos=False, detokenize=False
    )
    engine = LLM(
        model=str(model),
        dtype="bfloat16",
        generation_config="vllm",
        seed=42,
        enforce_eager=True,
        max_model_len=17408,
        max_num_seqs=128,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.88,
        enable_chunked_prefill=True,
        max_num_batched_tokens=16384,
    )
    prompts = [dict(prompt_token_ids=p) for p in inputs for _ in range(4)]
    cfg = [
        SamplingParams(**params, seed=42 + i % 4, repetition_detection=vllm_repetition_detection())
        for i in range(len(prompts))
    ]
    rows = []
    for i, (prompt, result) in enumerate(zip(prompts, engine.generate(prompts, cfg), strict=True)):
        assert list(result.prompt_token_ids) == prompt["prompt_token_ids"]
        (out,) = result.outputs
        rows.append(
            dict(
                i=i, seed=42 + i % 4, y=list(out.token_ids), finish=out.finish_reason, stop=out.stop_reason
            )
        )
    assert len(rows) == 128
    return dict(rows=rows, params=params)


def fork(path, model, inputs):
    """Sample actual short continuations without the solution or original suffix."""
    from rt_core.gen_policy import student_sampling, vllm_repetition_detection
    from vllm import LLM, SamplingParams

    settings = [student_sampling(), dict(temperature=1.0, top_p=1.0, top_k=-1, presence_penalty=0.0)]
    engine = LLM(
        model=str(model),
        dtype="bfloat16",
        generation_config="vllm",
        seed=42,
        enforce_eager=True,
        max_model_len=17408,
        max_num_seqs=128,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.88,
        enable_chunked_prefill=True,
        max_num_batched_tokens=16384,
    )
    requests, params = [], []
    for i, prefix in enumerate(inputs):
        assert len(prefix) + 24 <= 17408
        for regime, config in enumerate(settings):
            for j in range(8):
                requests.append(dict(prompt_token_ids=prefix))
                params.append(
                    SamplingParams(
                        **config,
                        max_tokens=24,
                        seed=14000 + 16 * i + 8 * regime + j,
                        detokenize=False,
                        repetition_detection=vllm_repetition_detection(),
                    )
                )
    rows = []
    for p, reply in zip(requests, engine.generate(requests, params), strict=True):
        assert reply.prompt_token_ids == p["prompt_token_ids"]
        (out,) = reply.outputs
        rows.append(list(out.token_ids))
    return dict(rows=[rows[i : i + 16] for i in range(0, len(rows), 16)], settings=settings)


def student(path, model, inputs):
    import torch
    from transformers import AutoModelForCausalLM

    # HF computes rotary phases inside its autocast-disabled float32 context.
    # Keep those BMMs IEEE, including Olmo's separate sliding attention path.
    torch.set_float32_matmul_precision("highest")
    m = AutoModelForCausalLM.from_pretrained(
        model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="flash_attention_2",
        local_files_only=True,
    ).eval()
    assert not torch.backends.cuda.matmul.allow_tf32
    assert all(b.dtype == torch.float32 for n, b in m.named_buffers() if "inv_freq" in n)
    scores = {}
    with torch.inference_mode():
        for i, rec in inputs.items():
            scores[i] = {}
            y = rec["y"]
            for name, p in rec["prompts"].items():
                x = torch.tensor([p + y], device="cuda")
                assert x.size(1) <= m.config.max_position_embeddings
                h = m.model(input_ids=x, use_cache=False).last_hidden_state[0, len(p) - 1 : -1]
                ids = torch.tensor(rec["positions"], device="cuda")
                # Granite's native causal LM divides by 10 before computing probabilities.
                logits = m.lm_head(h[ids]) / getattr(m.config, "logits_scaling", 1.0)
                values = -torch.nn.functional.cross_entropy(
                    logits.float(), x[0, len(p) + ids], reduction="none"
                )
                assert torch.isfinite(values).all()
                scores[i][name] = values.tolist()
            print("student", i, len(y), flush=True)
    return dict(scores=scores)


def teacher(path, model, inputs, *, memory=0.92):
    import torch
    from vllm import LLM, SamplingParams

    tp = torch.cuda.device_count()
    assert tp in (1, 2)
    engine = LLM(
        model=str(model),
        tensor_parallel_size=tp,
        dtype="bfloat16",
        limit_mm_per_prompt={"image": 0, "video": 0},
        enable_prefix_caching=False,
        hf_overrides={"head_dtype": "float32"},
        enforce_eager=True,
        max_model_len=49152,
        enable_flashinfer_autotune=False,
        moe_backend="triton",
        generation_config="vllm",
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        logprobs_mode="raw_logprobs",
        max_logprobs=1,
        gpu_memory_utilization=memory,
        cpu_offload_gb=0 if tp == 2 or torch.cuda.get_device_properties(0).total_memory * memory >= 76 * 2**30 else 10,
        seed=42,
    )
    cfg = SamplingParams(
        temperature=0, max_tokens=1, prompt_logprobs=1, detokenize=False, ignore_eos=True, seed=42
    )
    scores = {}
    ids = list(inputs)
    for offset in range(0, len(ids), 6):
        group = ids[offset : offset + 6]
        prompts = [dict(prompt_token_ids=inputs[i]["p"] + inputs[i]["y"]) for i in group]
        outputs = engine.generate(prompts, cfg, use_tqdm=False)
        for i, prompt, out in zip(group, prompts, outputs, strict=True):
            assert out.prompt_token_ids == prompt["prompt_token_ids"]
            y = inputs[i]["y"]
            seen = out.prompt_logprobs[-len(y) :]
            scores[i] = [x[token].logprob for x, token in zip(seen, y, strict=True)]
        print("teacher", len(scores), "of", len(ids), flush=True)
    return dict(scores=scores, tp=tp)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    assert os.environ["SLURM_JOB_ID"] and os.environ["TRITON_F32_DEFAULT"] == "ieee"
    blob = args.task.read_bytes()
    job = json.loads(blob)
    output = args.task.with_suffix(".result.json")
    assert not output.exists()
    print("start", args.task, args.model, flush=True)
    from rt_core.ckpt_hash import checkpoint_content_id

    identity = checkpoint_content_id(args.model)
    result = {"rollout": rollout, "student": student, "teacher": teacher, "fork": fork}[job["mode"]](
        args.task, args.model, job["inputs"]
    )
    result["model"] = identity
    result.update(binding=hashlib.sha256(blob).hexdigest(), job=os.environ["SLURM_JOB_ID"])
    tmp = output.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(output)
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
