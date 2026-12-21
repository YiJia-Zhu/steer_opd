"""Squared logit score norms of sampled answers. The worker never trains a model."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

from v77_train import fingerprint
from v77_worker import admitted


def energies(logits, y):
    """Return sampled coordinate, full score norm squared and categorical Fisher trace."""
    if logits.ndim != 2 or y.shape != (len(logits),):
        raise ValueError("Misaligned score rows")
    p = logits.float().softmax(-1)
    py = p.gather(1, y[:, None]).squeeze(1)
    p.scatter_(1, y[:, None], 0.)
    other = p.square().sum(-1)
    a = (1.-py).square()
    return torch.stack((a, a+other, (1.-py.square()-other).clamp_min(0.)), dim=1)


@torch.inference_mode()
def replay(root, path, fraction):
    from actor_linear_backward import configure_actor_rope
    from transformers import AutoModelForCausalLM
    if os.getenv("SLURM_JOB_ID"):
        from rt_core.ckpt_hash import checkpoint_content_id
    else:
        from steer_opd.checkpoint_identity import checkpoint_content_id

    src = root/"vanilla/step1.pt"
    task = torch.load(src, map_location="cpu", weights_only=True)
    grades = root/"u78_observed/grades1.json"
    assert task["grades"] == fingerprint(grades)
    flags = json.loads(grades.read_bytes())["flags"]
    ident = checkpoint_content_id(path)
    assert task["step"] == 1 and ident in task["originals"] and len(flags) == 128
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
        attn_implementation="flash_attention_2").eval()
    configure_actor_rope(model)
    scale = getattr(model.config, "logits_scaling", 1.)
    start = time.monotonic()
    records = {}
    for i, ((_, good, bad), r) in enumerate(zip(flags, task["rows"], strict=True)):
        if not (good or bad):
            continue
        p, y = r["prompt_token_ids"], r["token_ids"]
        x = torch.tensor([p+y], device="cuda")
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, len(p)-1:-1]
        vals = torch.cat([energies(model.lm_head(z)/scale, labels)
                          for z, labels in zip(h.split(512), x[0, len(p):].split(512), strict=True)]).cpu()
        if vals.shape != (len(y), 3) or not torch.isfinite(vals).all():
            raise ValueError("Invalid energy profile")
        records[i] = vals
    return dict(binding=fingerprint(src), grades=task["grades"], model=ident,
                source=fingerprint(Path(__file__)), scores=records, seconds=time.monotonic()-start,
                gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--fraction", type=float, default=.50)
    args = ap.parse_args()
    dest = args.root/"u78_observed/energy1.pt"
    if dest.exists():
        raise FileExistsError(dest)
    with admitted(args.fraction) as job:
        result = replay(args.root, args.model, args.fraction)
        tmp = dest.with_suffix(".part")
        torch.save(dict(result, job=job), tmp)
        tmp.replace(dest)
        print(dest, len(result["scores"]), result["seconds"], result["peak_gib"], flush=True)
