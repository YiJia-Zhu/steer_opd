"""Compare fixed reward attenuation and per-token JS on one frozen batch."""
import argparse
import inspect
import json
import math
import os
from pathlib import Path
import time

import torch

from v77_train import advance, fingerprint
from v77_worker import admitted
from v78_shared_loss import backward


def summarize(gram):
    """Rows are CE, 0.7 CE, JS. Project the change from CE onto the scalar control."""
    g = torch.as_tensor(gram, dtype=torch.double, device="cpu")
    if g.shape != (3, 3) or not torch.isfinite(g).all() or not torch.allclose(g, g.T):
        raise ValueError("Invalid Gram matrix")
    norms = g.diagonal().sqrt()
    if not (norms > 0).all() or torch.linalg.eigvalsh(g).min() < -1e-9*g.diagonal().max():
        raise ValueError("Invalid norms")
    a, b = torch.tensor([[-1., 1., 0.], [-1., 0., 1.]], dtype=torch.double)
    da, db, cross = (float(u @ g @ v) for u, v in ((a, a), (b, b), (a, b)))
    if min(da, db) <= 0:
        raise ValueError("Identical controls")
    return dict(norms=norms.tolist(), cosine=(g/norms[:, None]/norms).tolist(),
                control_to_js=math.sqrt(max(0., (da+db-2*cross)/db)),
                fitted_scalar=cross/da, aligned_fraction=cross**2/(da*db))


@torch.no_grad()
def moments(model, gradients, lr):
    device = next(model.parameters()).device
    grams = {name: torch.zeros(3, 3, device=device, dtype=torch.double)
             for name in ("gradient", "fp32_update", "bf16_update")}
    for name, p in model.named_parameters():
        gs = [d[name] for d in gradients]
        if any(x.shape != p.shape or x.dtype != torch.float32 for x in gs):
            raise ValueError(name)
        for parts in zip(*(t.flatten().split(1 << 20) for t in [p, *gs]), strict=True):
            base = parts[0]
            grads = torch.stack(parts[1:]).to(device)
            updated = base.repeat(3, 1)
            advance(updated, grads, lr)
            for key, x in (("gradient", grads), ("fp32_update", updated-base),
                           ("bf16_update", updated.bfloat16().float()-base.bfloat16().float())):
                y = x.double()
                grams[key].add_(y @ y.T)
    return {k: summarize(v) for k, v in grams.items()}


def replay(packet, path, fraction):
    from actor_linear_backward import configure_actor_rope
    from transformers import AutoModelForCausalLM
    if os.getenv("SLURM_JOB_ID"):
        from rt_core.ckpt_hash import checkpoint_content_id
    else:
        from steer_opd.checkpoint_identity import checkpoint_content_id

    t = torch.load(packet, map_location="cpu", weights_only=True)
    ident = checkpoint_content_id(path)
    assert ident in t["originals"] and t["arm"] == "u78_both" and t["step"] == 1
    assert len(t["rows"]) == len(t["weights"]) == 128 and t["lr"] == 1e-5
    assert torch.cuda.device_count() == 1
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, device_map="cuda:0", local_files_only=True,
        attn_implementation="flash_attention_2")
    configure_actor_rope(model)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    grads, times = [], []
    for criterion, alpha in (("js_cold", 1.), ("js_cold", .7), ("js_both", 1.)):
        start = time.monotonic()
        backward(model, t["rows"], [a * alpha for a in t["weights"]],
                 t["denominator"], t["support"], criterion=criterion)
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
        if norm >= 1.:
            raise ValueError("Expected no global clipping")
        grads.append({k: p.grad.detach().cpu() for k, p in model.named_parameters()})
        model.zero_grad(set_to_none=True)
        times.append(time.monotonic()-start)
        print(criterion, alpha, norm, times[-1], flush=True)
    return dict(packet=fingerprint(packet), model=ident, source=fingerprint(Path(__file__)),
                loss=fingerprint(Path(backward.__code__.co_filename)),
                optimizer=fingerprint(Path(inspect.unwrap(advance).__code__.co_filename)), seconds=times,
                stats=moments(model, grads, t["lr"]), peak=torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("packet", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--fraction", type=float, default=.75)
    args = parser.parse_args()
    dest = args.packet.with_name("result_scale_train.json")
    if dest.exists():
        raise FileExistsError(dest)
    with admitted(args.fraction) as job:
        out = replay(args.packet, args.model, args.fraction)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(out, job=job), allow_nan=False))
        tmp.replace(dest)
        print(dest, out["peak"], flush=True)
