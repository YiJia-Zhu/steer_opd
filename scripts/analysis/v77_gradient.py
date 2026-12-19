"""Independent positive-gradient backward against the actual clipped first-step update."""
import argparse
import json
from pathlib import Path

import torch

from v77_train import advance, fingerprint
from v77_worker import admitted


def decompose(pp, pt, tt):
    if pp <= 0 or tt < 0:
        raise ValueError("Missing gradients")
    ww = tt + pp - 2 * pt
    if ww < -1e-8 * (pp + tt):
        raise ValueError("Inconsistent Gram matrix")
    ww = max(ww, 0.)
    return dict(positive_norm=pp**.5, total_norm=tt**.5, wrong_norm=ww**.5, ratio=(ww/pp)**.5,
                cosine=(pt-pp)/(ww*pp)**.5 if ww else None, K=pt/pp)


def inspect(directory, path, fraction):
    from transformers import AutoModelForCausalLM
    from actor_linear_backward import configure_actor_rope
    from v7_gradient import backward
    import os
    if os.getenv("SLURM_JOB_ID"):
        from rt_core.ckpt_hash import checkpoint_content_id
    else:
        from steer_opd.checkpoint_identity import checkpoint_content_id

    src = directory / "step1.pt"
    task = torch.load(src, weights_only=True, map_location="cpu")
    receipt = json.loads((directory / "update1.json").read_text())
    assert receipt["binding"] == fingerprint(src) and receipt["step"] == 1
    assert receipt["model"] == checkpoint_content_id(path)
    assert receipt["gradient_sha256"] == fingerprint(directory / "gradient1.pt")
    total = torch.load(directory / "gradient1.pt", weights_only=True, mmap=True, map_location="cpu")
    scale = min(1., 1./(receipt["norm"] + 1.e-6))
    # The positive branch is constant over each correctly graded response.
    positive = torch.load(directory / "positive.pt", map_location="cpu", weights_only=True)
    assert positive["binding"] == receipt["binding"]
    wp = positive["weights"]
    for w, p in zip(task["weights"], wp, strict=True):
        assert w.shape == p.shape and (not p.any() or torch.equal(p, w))
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, device_map="cuda:0", local_files_only=True,
        attn_implementation="flash_attention_2")
    configure_actor_rope(model)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backward(model, task["rows"], wp, task["denominator"])
    sums = torch.zeros(6, device="cuda", dtype=torch.float64)
    for name, p in model.named_parameters():
        for x, gp, gt in zip(p.detach().view(-1).split(2000000), p.grad.view(-1).split(2000000),
                             total[name].view(-1).split(2000000), strict=True):
            g = gt.to(x.device)
            y = x.clone()
            advance(y, g, task["lr"])
            r, t = gp.double(), g.double()/scale
            delta = y.to(torch.bfloat16).double() - x.to(torch.bfloat16).double()
            sums += torch.stack([r@r, r@t, t@t, r@delta, t@delta, delta@delta])
        p.grad = None
    pp, pt, tt, p_step, t_step, change = sums.tolist()
    assert abs(tt**.5 - receipt["norm"]) < 1e-4 * receipt["norm"]
    return dict(**decompose(pp, pt, tt), positive_linear_change=p_step, total_linear_change=t_step,
                bf16_displacement=change**.5, binding=receipt["binding"], gpu=torch.cuda.get_device_name())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm_dir", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--fraction", type=float, required=True)
    args = parser.parse_args()
    with admitted(args.fraction) as job:
        dest = args.arm_dir / "geometry.json"
        assert not dest.exists()
        stats = inspect(args.arm_dir, args.model, args.fraction)
        stats["job"] = job
        print(stats)
        dest.write_text(json.dumps(stats, allow_nan=False))
