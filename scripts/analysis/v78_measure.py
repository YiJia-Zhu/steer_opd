"""First-batch paired gradient measurement without saving or updating any weights."""
import argparse
import json
from pathlib import Path
import time

import torch

from v77_worker import admitted
from v77_train import fingerprint, gradient_products


def measure(path, model_path, fraction):
    from rt_core.ckpt_hash import checkpoint_content_id
    from transformers import AutoModelForCausalLM
    from actor_linear_backward import configure_actor_rope
    from v7_gradient import backward as reward
    from v78_shared_loss import backward as candidate

    task = torch.load(path, map_location="cpu", weights_only=True)
    assert task["arm"] == "u78_shared" and task["step"] == 1 and torch.cuda.device_count() == 1
    identity = checkpoint_content_id(model_path)
    assert identity in task["originals"]
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32, device_map="cuda:0", local_files_only=True,
        attn_implementation="flash_attention_2")
    configure_actor_rope(model)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    args = (model, task["rows"], task["weights"], task["denominator"])
    begin = time.monotonic()
    reward(*args)
    base = {name: p.grad.detach().cpu() for name, p in model.named_parameters()}
    print("G seconds", time.monotonic()-begin, flush=True)
    comparisons = {}
    for key in ("js4", "reverse"):
        begin = time.monotonic()
        candidate(*args, task["support"], criterion=key)
        seconds = time.monotonic()-begin
        gg, gh, hh = gradient_products(model, base)
        dd = gg-2*gh+hh
        if min(gg, hh, dd) <= 0:
            raise ValueError("Degenerate gradient")
        comparisons[key] = dict(g=gg**.5, joint=hh**.5, joint_cos=gh/(gg*hh)**.5, effect_ratio=(dd/gg)**.5,
                                effect_cos=(gh-gg)/(gg*dd)**.5, seconds=seconds)
        print(key, comparisons[key], flush=True)
    return dict(model=identity, binding=fingerprint(path), measurements=comparisons,
                loss_source=fingerprint(Path(candidate.__code__.co_filename)),
                reward_source=fingerprint(Path(reward.__code__.co_filename)),
                worker=fingerprint(Path(__file__)), gpu=torch.cuda.get_device_name(),
                peak_gib=torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("packet", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--fraction", type=float, default=.9)
    opts = parser.parse_args()
    out = opts.packet.with_name("divergence_geometry1.json")
    if out.exists():
        raise FileExistsError(out)
    with admitted(opts.fraction) as job:
        result = measure(opts.packet, opts.model, opts.fraction)
        tmp = out.with_suffix(".part")
        tmp.write_text(json.dumps(dict(result, job=job), allow_nan=False))
        tmp.replace(out)
