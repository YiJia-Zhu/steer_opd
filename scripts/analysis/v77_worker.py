"""A single, content-bound job on a shared H200 or an allocated Slurm GPU."""
import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time


@contextmanager
def admitted(fraction):
    if os.getenv("SLURM_JOB_ID"):
        if "SLURM_JOB_GPUS" not in os.environ and "CUDA_VISIBLE_DEVICES" not in os.environ:
            raise RuntimeError("Missing Slurm GPU allocation")
        yield os.environ["SLURM_JOB_ID"]
        return
    if not 0 < fraction <= 0.90:
        raise ValueError("Invalid GPU budget")
    with Path(".runtime/v77_h200.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        free_checks = 0
        for i in range(31):
            row = subprocess.check_output([
                "nvidia-smi", "-i", "0", "--query-gpu=name,uuid,memory.free,memory.total",
                "--format=csv,noheader,nounits"], text=True).strip()
            print(row, "memory budget", fraction, flush=True)
            name, uuid, free, total = row.split(", ")
            if "H200" not in name:
                raise RuntimeError("Unexpected local GPU")
            free_checks = free_checks + 1 if int(free) >= fraction * int(total) + 5120 else 0
            if free_checks >= 2:
                break
            if i == 30:
                raise RuntimeError("Insufficient free memory for the requested task plus 5 GiB margin")
            time.sleep(2)
        os.environ["STEER_OPD_GPU_ADMISSION"] = f"v77-{uuid}-{os.getpid()}"
        yield os.environ["STEER_OPD_GPU_ADMISSION"]


def generate(task, model, tokenizer, fraction):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RepetitionDetectionParams
    if os.getenv("SLURM_JOB_ID"):
        from rt_core.engine.train_entry import activate_verl
    else:
        from steer_opd.training.verl_entry import activate_verl
    activate_verl()
    params = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.0,
                  max_tokens=16384, repetition_penalty=1.0, ignore_eos=False)
    rep = dict(min_pattern_size=1, max_pattern_size=64, min_count=8)
    prompts = [dict(prompt_token_ids=p) for p, seed in task["inputs"]]
    seeds = [seed for p, seed in task["inputs"]]
    assert len(prompts) in (128, 620)
    max_len = max(17408, max(len(p["prompt_token_ids"]) for p in prompts) + 16384)
    engine = LLM(model=str(model), tokenizer=str(tokenizer), dtype="bfloat16",
                 generation_config="vllm", seed=42, enforce_eager=True, max_model_len=max_len,
                 max_num_seqs=128, enable_prefix_caching=True, gpu_memory_utilization=fraction,
                 enable_chunked_prefill=True, max_num_batched_tokens=16384,
                 logprobs_mode="raw_logprobs", max_logprobs=16,
                 worker_extension_cls="verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension")
    tok = engine.get_tokenizer()
    added = tok.get_added_vocab()
    banned = [added[t] for t in ("<|image_pad|>", "<|video_pad|>") if t in added]
    engine.collective_rpc("monkey_patch_model", kwargs={"vocab_size": len(tok), "banned_token_ids": banned})
    cfg = [SamplingParams(**params, seed=s, repetition_detection=RepetitionDetectionParams(**rep)) for s in seeds]
    rows = []
    for prompt, res in zip(prompts, engine.generate(prompts, cfg), strict=True):
        assert res.prompt_token_ids == prompt["prompt_token_ids"]
        (out,) = res.outputs
        assert 0 < len(out.token_ids) <= 16384
        rows.append(dict(y=list(out.token_ids), text=out.text, finish=out.finish_reason, stop=out.stop_reason))
    return dict(rows=rows, sampling=params, repetition=rep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--fraction", type=float, required=True)
    args = parser.parse_args()
    assert os.environ["TRITON_F32_DEFAULT"] == "ieee"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    if os.getenv("SLURM_JOB_ID"):
        from rt_core.ckpt_hash import checkpoint_content_id
    else:
        from steer_opd.checkpoint_identity import checkpoint_content_id
    blob = args.task.read_bytes()
    if args.task.suffix == ".pt":
        import io
        import torch
        task = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    else:
        task = json.loads(blob)
    source = sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with admitted(args.fraction) as job:
        assert not args.output.exists()
        identity = checkpoint_content_id(args.model)
        print("start", job, args.task, identity, flush=True)
        if task["mode"] == "generate":
            result = generate(task, args.model, args.tokenizer or args.model, args.fraction)
        elif task["mode"] == "update":
            from v77_train import update
            result = update(task, args.model, args.output.parent, args.fraction, checkpoint_content_id)
        elif task["mode"] == "score":
            from v77_train import score
            result = score(task, args.model, args.fraction)
        elif task["mode"] == "teacher":
            from v77_collect import teacher
            result = teacher(args.task, args.model, task["inputs"], memory=args.fraction)
        else:
            raise ValueError(task["mode"])
        result.update(model=identity, binding=sha256(blob).hexdigest(), job=job, fraction=args.fraction,
                      worker=source)
        tmp = args.output.with_suffix(f".part.{os.getpid()}")
        tmp.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False))
        tmp.replace(args.output)
        print("saved", args.output, flush=True)


if __name__ == "__main__":
    main()
