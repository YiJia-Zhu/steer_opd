"""Paired policy changes at fixed, held-out prefixes. Never updates a model."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

from v77_train import fingerprint
from v77_worker import admitted


def sampled_top(z):
    # Approximate the sampler with deterministic top-k membership; ties are implementation dependent.
    vals, idx = z.topk(20, dim=-1)
    lp = vals / .7
    p = lp.softmax(-1)
    return idx, lp.masked_fill(p.cumsum(-1)-p >= .8, -torch.inf).softmax(-1)


def measures(before, after):
    if before.shape != after.shape or before.ndim != 2 or before.shape[1] < 20:
        raise ValueError("Incompatible actor scores")
    lp, lq = before.log_softmax(-1), after.log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    kl = (p*(lp-lq)).sum(-1)
    tv = (p-q).abs().sum(-1)*.5
    dh = (p*lp-q*lq).sum(-1)
    first = (before == before.amax(-1, keepdim=True)) & (after == after.amax(-1, keepdim=True))
    a, r = sampled_top(before)
    b, s = sampled_top(after)
    overlap = ((a[:, :, None] == b[:, None, :])*torch.minimum(r[:, :, None], s[:, None, :])).sum((1, 2))
    return torch.stack((kl, tv, dh, (~first.any(-1)).float(), 1.-overlap), dim=-1)


@torch.inference_mode()
def audit(folder, original, fraction, job, arm="u78_half"):
    from actor_linear_backward import configure_actor_rope
    from transformers import AutoModelForCausalLM
    if os.getenv("SLURM_JOB_ID"):
        from rt_core.ckpt_hash import checkpoint_content_id
    else:
        from steer_opd.checkpoint_identity import checkpoint_content_id
    prompts = folder/"pilot.json"
    pilot = folder/("initial_local" if folder.name == "qwen" else "initial")/"pilot.json"
    original_data = json.loads(pilot.read_bytes())
    trials = json.loads(prompts.read_bytes())["inputs"]
    assert original_data["binding"] == fingerprint(prompts)
    assert len(trials) == len(original_data["rows"]) == 128
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    if arm not in ("u78_half", "u78_cold", "u78_both"):
        raise ValueError("Unsupported comparison")
    root = folder/arm
    paths = [original, root/"model1", root/"model2"]
    hashes = [checkpoint_content_id(p) for p in paths]
    assert hashes[0] == original_data["model"]
    for i in (1, 2):
        meta = json.loads((root/f"update{i}.json").read_bytes())
        assert meta["arm"] == arm and meta["step"] == i
        assert meta["model"] == hashes[0] and meta["updated_model"] == hashes[i]
    models = []
    for path in paths:
        actor = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0",
                                                     local_files_only=True, attn_implementation="flash_attention_2")
        configure_actor_rope(actor)
        models.append(actor.eval())
    start = time.monotonic()
    records = []
    for i, (p, seed) in enumerate(trials):
        if seed != 42:
            continue
        y = original_data["rows"][i]["y"]
        x = torch.tensor([p+y[:-1]], device="cuda")
        hidden = [m.model(input_ids=x, use_cache=False).last_hidden_state[0, len(p)-1:] for m in models]
        assert all(len(h) == len(y) for h in hidden)
        parts = []
        for j in range(0, len(y), 256):
            scores = [(m.lm_head(h[j:j+256])/getattr(m.config, "logits_scaling", 1.)).float()
                      for m, h in zip(models, hidden, strict=True)]
            parts.append(torch.stack([measures(scores[0], z) for z in scores[1:]], dim=1))
        a = torch.cat(parts).double()
        if not torch.isfinite(a).all():
            raise ValueError("Nonfinite policy drift")
        records.append(dict(i=i, n=len(a), total=a.sum(0).tolist(), first=a[:20].sum(0).tolist(),
                            suffix=a[8192:].sum(0).tolist()))
        if len(records) % 8 == 0:
            print(len(records), flush=True)
    assert [r["i"] for r in records] == list(range(0, 128, 4))
    return dict(arm=arm, inputs=fingerprint(pilot), checkpoints=hashes, source=fingerprint(Path(__file__)),
                job=job, seconds=time.monotonic()-start, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                columns=["kl", "tv", "entropy_change", "top_disjoint", "sample_tv"], records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("--fraction", type=float, default=.32)
    p.add_argument("--arm", choices=("u78_half", "u78_cold", "u78_both"), default="u78_half")
    args = p.parse_args()
    dest = args.folder/args.arm/"drift.json"
    if dest.exists():
        raise FileExistsError(dest)
    with admitted(args.fraction) as job:
        result = audit(args.folder, args.original, args.fraction, job, args.arm)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(dest)
    print(dest, result["seconds"], result["peak_gib"])
