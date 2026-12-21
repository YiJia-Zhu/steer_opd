"""Score shared alternatives on complete student prefixes in one causal teacher pass."""
import argparse
import hashlib
import os
from pathlib import Path
import time

import torch


def score(engine, inputs):
    from vllm import SamplingParams

    scores = {}
    errors = []
    order = sorted(inputs, key=lambda i: len(inputs[i]["y"]))
    check = {order[j*len(order)//4] for j in range(4)}
    for start in range(0, len(order), 6):
        keys = order[start:start+6]
        batch, params = [], []
        for key in keys:
            r = inputs[key]
            assert r["table"].shape == (len(r["y"]), 17)
            assert r["table"][:, -1].tolist() == r["y"]
            batch.append(dict(prompt_token_ids=r["p"]+r["y"]))
            params.append(SamplingParams(temperature=0., max_tokens=1, detokenize=False, ignore_eos=True,
                                         prompt_logprob_token_ids=r["table"].numpy(),
                                         prompt_logprob_start=len(r["p"])-1,
                                         prompt_logprobs=1 if key in check else None))
        responses = engine.generate(batch, params, use_tqdm=False)
        for key, req, res in zip(keys, batch, responses, strict=True):
            r = inputs[key]
            assert res.prompt_token_ids == req["prompt_token_ids"]
            z = torch.as_tensor(res.prompt_token_id_logprobs).float().clone()
            assert z.shape == r["table"].shape and torch.isfinite(z).all() and not (z > 1e-5).any()
            if key in check:
                reference = torch.tensor([lp[t].logprob for t, lp in zip(
                    r["y"], res.prompt_logprobs[-len(r["y"]):], strict=True)])
                errors.append(float((reference-z[:, -1]).abs().max()))
                if errors[-1] > .001:
                    raise ValueError(f"Same-pass teacher row mismatch {key} {errors[-1]}")
            scores[key] = z
        print(len(scores), "of", len(inputs), "reference", errors, flush=True)
    return scores, errors


def main():
    from v77_worker import admitted
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--model", type=Path, default=Path("assets/models/Qwen3.5-35B-A3B"))
    p.add_argument("--fraction", type=float, default=.96)
    p.add_argument("--offload", type=int, default=0)
    args = p.parse_args()
    with admitted(args.fraction) as job:
        run(args, job)


def run(args, job):
    if os.getenv("SLURM_JOB_ID"):
        from rt_core.ckpt_hash import checkpoint_content_id
    else:
        from steer_opd.checkpoint_identity import checkpoint_content_id
    from vllm import LLM

    assert torch.cuda.device_count() == 1
    model = checkpoint_content_id(args.model)
    engine = LLM(model=str(args.model), dtype="bfloat16", max_model_len=49152,
                 limit_mm_per_prompt={"image": 0, "video": 0}, hf_overrides={"head_dtype": "float32"},
                 enable_flashinfer_autotune=False, moe_backend="triton", generation_config="vllm",
                 enforce_eager=True, enable_prefix_caching=False, enable_chunked_prefill=True,
                 logprobs_mode="raw_logprobs", max_logprobs=17, max_num_seqs=6, max_num_batched_tokens=8192,
                 gpu_memory_utilization=args.fraction, seed=42, cpu_offload_gb=args.offload)
    for path in args.paths:
        dest = path.with_suffix(".result.pt")
        binding = hashlib.sha256(path.read_bytes()).hexdigest()
        if dest.is_file():
            old = torch.load(dest, map_location="cpu", weights_only=True)
            assert old["binding"] == binding and old["model"] == model
            continue
        begin = time.monotonic()
        task = torch.load(path, map_location="cpu", weights_only=True)
        scores, errors = score(engine, task["inputs"])
        tmp = dest.with_suffix(".tmp")
        torch.save(dict(scores=scores, errors=errors, seconds=time.monotonic()-begin,
                        model=model, binding=binding, job=job, fraction=args.fraction, offload=args.offload,
                        worker=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), tmp)
        tmp.replace(dest)
        print("saved", dest, flush=True)


if __name__ == "__main__":
    main()
