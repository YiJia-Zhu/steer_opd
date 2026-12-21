"""FP32 master weights and AdamW state for exactly one or two full-batch updates."""
from hashlib import sha256
import math
import os
from pathlib import Path
import time

import torch


def fingerprint(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def gradient_path(dest, task):
    """Allow a two-step job to own an anonymous, non-persistent CPU buffer."""
    handle = os.getenv("V78_GRADIENT_FD")
    if not handle:
        return dest / "gradient1.pt"
    path = Path("/proc/self/fd") / str(int(handle))
    if (task["arm"] not in ("u78_prior", "u78_half", "u78_token", "u78_valid", "u78_fisher", "u78_pure",
                            "u78_full", "u78_skew", "u78_cold", "u78_both", "u78_loo")
            or not os.readlink(path).startswith("/memfd:v78-gradient ")
            or (task["step"] == 1 and path.stat().st_size)):
        raise ValueError("Invalid temporary gradient buffer")
    return path


@torch.no_grad()
def advance(param, grad, lr, first=None):
    """Replay PyTorch non-fused AdamW. Reconstruct moments from clipped g1 at t=2."""
    if param.dtype != torch.float32 or grad.dtype != param.dtype or param.shape != grad.shape:
        raise ValueError("FP32 parameter and gradient required")
    if first is not None and (first.shape != param.shape or first.dtype != param.dtype):
        raise ValueError("Bad first moment input")
    b1, b2 = .9, .999
    t = 1 if first is None else 2
    for j in range(0, grad.numel(), 1 << 23):
        sl = slice(j, j + (1 << 23))
        p = param.view(-1)[sl]
        g = grad.view(-1)[sl].to(p.device)
        m, v = torch.zeros_like(g), torch.zeros_like(g)
        if first is not None:
            prev = first.view(-1)[sl].to(p.device)
            m.lerp_(prev, 1 - b1)
            v.addcmul_(prev, prev, value=1 - b2)
        m.lerp_(g, 1 - b1)
        v.mul_(b2).addcmul_(g, g, value=1 - b2)
        p.mul_(1 - lr * .01)
        p.addcdiv_(m, v.sqrt().div_((1 - b2 ** t) ** .5).add_(1e-8), value=-lr / (1 - b1 ** t))


def gradient_products(model, positive):
    """One Gram matrix across all parameter tensors, before global clipping."""
    sums = torch.zeros(3, device=next(model.parameters()).device, dtype=torch.float64)
    for name, p in model.named_parameters():
        if p.grad is None or p.grad.dtype != torch.float32 or p.grad.shape != positive[name].shape:
            raise ValueError(f"Missing or inconsistent branch at {name}")
        for a, b in zip(positive[name].flatten().split(1 << 21), p.grad.flatten().split(1 << 21), strict=True):
            x, y = a.to(device=b.device, dtype=torch.float64), b.double()
            sums += torch.stack((x @ x, x @ y, y @ y))
    pp, pw, ww = sums.tolist()
    if not all(map(math.isfinite, (pp, pw, ww))):
        raise ValueError("Nonfinite gradient geometry")
    return pp, pw, ww


def fusion_geometry(pp, pw, ww, merge):
    """Return the global mixing coefficients from the Gram matrix before clipping."""
    if merge not in ("sum", "project", "balance", "both"):
        raise ValueError(merge)
    if not all(map(math.isfinite, (pp, pw, ww))) or min(pp, ww) < 0 or pw*pw > pp*ww*(1+1e-8):
        raise ValueError("Invalid branch Gram matrix")
    shift = max(0., -pw/pp) if pp and merge in ("project", "both") else 0.
    # Projection precedes capping. When P is absent, keep W intact.
    residual = max(0., ww + shift*pw)
    scale = (pp/residual)**.5 if pp and residual > pp and merge in ("balance", "both") else 1.
    return dict(merge=merge, positive_norm=pp**.5, wrong_norm=ww**.5, inner=pw,
                ratio=(ww/pp)**.5 if pp else None, cosine=pw/(pp*ww)**.5 if pp and ww else None,
                correction=shift, scale=scale, after_ratio=scale*(residual/pp)**.5 if pp else None,
                before_K=1.+pw/pp if pp else None, after_K=1.+scale*(pw/pp+shift) if pp else None)


def project_wrong(model, positive, merge="project"):
    """Combine P and W globally, with optional unilateral projection and norm cap."""
    stats = fusion_geometry(*gradient_products(model, positive), merge)
    scale, shift = stats["scale"], stats["correction"]
    for name, p in model.named_parameters():
        for a, b in zip(positive[name].flatten().split(1 << 21), p.grad.view(-1).split(1 << 21), strict=True):
            if scale != 1.:
                b.mul_(scale)
            b.add_(a.to(b.device), alpha=1. + scale*shift)
    return stats


def projected_backward(model, task, backward):
    """Disjoint trajectories give two independent gradients with one shared denominator."""
    pos, neg = [], []
    for row, weight, good in zip(task["rows"], task["weights"], task["positive"], strict=True):
        if weight.any():
            (pos if good else neg).append((row, weight))
    if not pos or not neg:
        backward(model, task["rows"], task["weights"], task["denominator"])
        return dict(only_branch="positive" if pos else "wrong")
    backward(model, *zip(*pos), task["denominator"])
    gradient = {n: p.grad.detach().to("cpu", copy=True) for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    backward(model, *zip(*neg), task["denominator"])
    return project_wrong(model, gradient, task.get("merge", "project"))


def gated_backward(model, task, backward):
    """Measure transfer to native positives. Never apply the probe gradients."""
    rows, main = task["rows"], task["weights"]
    anchor, wrong = task["anchor"], task["wrong"]
    denom = task["dense_denominator"]
    for p, w, m in zip(anchor, wrong, main, strict=True):
        if (p.any() and w.any()) or (p > 0).any() != (m > 0).any():
            raise ValueError("Invalid reward routing")
    if any(w.any() for w in wrong) and any(p.any() for p in anchor):
        backward(model, rows, anchor, denom)
        gradient = {n: p.grad.detach().to("cpu", copy=True) for n, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        backward(model, rows, wrong, denom)
        pp, pw, ww = gradient_products(model, gradient)
        del gradient
        model.zero_grad(set_to_none=True)
    else:
        pp = pw = ww = 0.
    accepted = bool(pp > 0 and ww > 0 and pw > 0)
    weights = [m.clamp_min(0.) + w for m, w in zip(main, wrong, strict=True)] if accepted else main
    effective = denom if accepted else task["denominator"]
    backward(model, rows, weights, effective)
    return dict(accepted=accepted, inner=pw, positive_norm=pp**.5, wrong_norm=ww**.5,
                cosine=pw/(pp*ww)**.5 if pp and ww else None, effective_denominator=effective)


def update(task, path, dest, fraction, checkpoint_content_id):
    from transformers import AutoModelForCausalLM
    from actor_linear_backward import configure_actor_rope
    from v7_gradient import backward

    step, lr, rows, weights = task["step"], task["lr"], task["rows"], task["weights"]
    assert step in (1, 2) and len(rows) == len(weights) == 128 and task["denominator"] > 0
    assert all(w.shape == (len(r["token_ids"]),) and torch.isfinite(w).all() for r, w in zip(rows, weights))
    if task["arm"] == "u78_pure" and any(w.any() for w in weights):
        raise ValueError("Pure JS cannot include outcome rewards")
    assert checkpoint_content_id(path) in task["originals"] and torch.cuda.device_count() == 1
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, device_map="cuda:0", local_files_only=True,
        attn_implementation="flash_attention_2")
    configure_actor_rope(model)
    previous = gradient_path(dest, task)
    resident = previous.parent != dest
    cached = None
    if step == 2:
        assert fingerprint(previous) == task["first_grad"]
        assert checkpoint_content_id(dest / "model1") == task["parent"]
        cached = torch.load(previous, map_location="cpu", weights_only=True, mmap=True)
        assert set(cached) == set(dict(model.named_parameters()))
        from safetensors import safe_open
        import json
        directory = dest / "model1"
        index = directory / "model.safetensors.index.json"
        shards = json.loads(index.read_text())["weight_map"] if index.exists() else {}
        for name, p in model.named_parameters():
            advance(p, cached[name], lr)
            # Verify the entire reconstructed master against the actor that sampled
            # batch 2. Only the original FP32 weights and clipped gradient are stored.
            with safe_open(directory / shards.get(name, "model.safetensors"), framework="pt") as f:
                actual = p.detach().to(dtype=torch.bfloat16, device="cpu")
                if not torch.equal(actual, f.get_tensor(name)):
                    raise ValueError(f"Reconstructed actor differs at {name}")
    divergence = {"u78_shared": "reverse", "u78_js": "js", "u78_prior": "prior",
                  "u78_half": "js_half", "u78_token": "js", "u78_valid": "js_half",
                  "u78_fisher": "js_half", "u78_pure": "js_half", "u78_full": "js_half",
                  "u78_skew": "js_skew", "u78_cold": "js_cold", "u78_both": "js_both",
                  "u78_loo": "js_cold"}.get(task["arm"])
    if (task["arm"] == "u78_fisher") != bool(task.get("fisher_source")):
        raise ValueError("Missing or unexpected outcome trace")
    shared = divergence is not None
    if shared != ("support" in task) or shared != ("support_sources" in task):
        raise ValueError("Incorrect shared teacher binding")
    print("backward", step, task["arm"],
          sum(len(w) for i, w in enumerate(weights) if i in task.get("support", {}) or w.any()), flush=True)
    start = time.monotonic()
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    extra = {}
    if resident:
        extra["gradient_storage"] = "job_memory"
    if shared:
        from v78_shared_loss import backward as shared_backward
        opts = {}
        if task["arm"] in ("u78_cold", "u78_both", "u78_loo"):
            extra.update(candidate_temperature=.7)
        if task["arm"] == "u78_loo":
            extra.update(reward_baseline="other_three")
        if task["arm"] == "u78_both":
            extra.update(outcome_loss="normalized_js")
        if task["arm"] == "u78_full":
            opts["horizon"] = 16384
            extra.update(opts)
        shared_backward(model, rows, weights, task["denominator"], task["support"], criterion=divergence, **opts)
        backward = shared_backward
        extra.update(criterion=divergence, shared_source=fingerprint(Path(shared_backward.__code__.co_filename)),
                     support_sources=task["support_sources"],
                     shared_rows=sum(len(x["positions"]) for x in task["support"].values()))
        print("shared", extra, flush=True)
    elif task["arm"] == "gate":
        extra["gate"] = gated_backward(model, task, backward)
        print("gate", extra["gate"], flush=True)
    elif "merge" in task or task["arm"] == "pcgrad":
        if "merge" in task and task["arm"] != task["style"] + "_" + task["merge"]:
            raise ValueError("Wrong grid rule")
        extra["projection"] = projected_backward(model, task, backward)
        print("projection", extra["projection"], flush=True)
    else:
        backward(model, rows, weights, task["denominator"])
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
    if not norm > 0:
        raise ValueError("Empty update")
    print("norm", norm, "elapsed", time.monotonic() - start, flush=True)
    if step == 1:
        tmp = previous if resident else previous.with_suffix(".part")
        torch.save({n: p.grad.detach().cpu() for n, p in model.named_parameters()}, tmp)
        if not resident:
            tmp.replace(previous)
    for name, p in model.named_parameters():
        advance(p, p.grad, lr, cached[name] if cached is not None else None)
        p.grad = None
    model.gradient_checkpointing_disable()
    updated = dest / f"model{step}"
    model.eval().bfloat16().save_pretrained(updated)
    return dict(step=step, arm=task["arm"], lr=lr, denominator=task["denominator"], norm=norm,
                peak_gib=torch.cuda.max_memory_allocated() / (1 << 30),
                gpu=torch.cuda.get_device_name(), updated_model=checkpoint_content_id(updated),
                gradient_sha256=fingerprint(previous) if step == 1 else task["first_grad"],
                optimizer_source=fingerprint(Path(__file__)), backward_source=fingerprint(Path(backward.__code__.co_filename)),
                **extra)


@torch.inference_mode()
def score(task, path, fraction):
    from transformers import AutoModelForCausalLM
    from actor_linear_backward import configure_actor_rope

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(fraction)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
        attn_implementation="flash_attention_2").eval()
    configure_actor_rope(model)
    scale = getattr(model.config, "logits_scaling", 1.)
    scores = {}
    for i, row in task["inputs"].items():
        scores[i] = {}
        for key in ("p", "ref"):
            p, y = row[key], row["y"]
            if not p:
                continue
            if len(p) + len(y) > model.config.max_position_embeddings:
                raise ValueError("Context overflow")
            x = torch.tensor([p + y], device="cuda")
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, len(p) - 1:-1]
            logp = torch.cat([-torch.nn.functional.cross_entropy(
                (model.lm_head(v) / scale).float(), t, reduction="none")
                for v, t in zip(h.split(512), x[0, len(p):].split(512), strict=True)])
            assert len(logp) == len(y) and torch.isfinite(logp).all()
            scores[i][key] = logp.tolist()
        if len(scores) % 8 == 0:
            print("scored", len(scores), flush=True)
    return dict(scores=scores, peak_gib=torch.cuda.max_memory_allocated() / (1 << 30))
