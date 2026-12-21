"""Full-vocabulary score moments on the actual second-batch student, without training."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

from v77_worker import admitted
from v77_train import fingerprint
from v78_score_energy import energies


@torch.inference_mode()
def replay(folder, fraction):
    from actor_linear_backward import configure_actor_rope
    from transformers import AutoModelForCausalLM
    if os.getenv("SLURM_JOB_ID"):
        from rt_core.ckpt_hash import checkpoint_content_id
    else:
        from steer_opd.checkpoint_identity import checkpoint_content_id

    packet = folder/"step2.pt"
    base = folder/"model1"
    info = json.loads((folder/"update1.json").read_text())
    task = torch.load(packet, map_location="cpu", weights_only=True)
    flags = json.loads((folder/"grades2.json").read_text())["flags"]
    assert task["arm"] == info["arm"] == "u78_both" and task["step"] == 2
    assert checkpoint_content_id(base) == task["parent"] == info["updated_model"]
    assert task["grades"] == fingerprint(folder/"grades2.json")
    assert task["first_grad"] == info["gradient_sha256"]
    assert info["binding"] == fingerprint(folder/"step1.pt")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
        attn_implementation="flash_attention_2").eval()
    configure_actor_rope(model)
    scale = getattr(model.config, "logits_scaling", 1.)
    start = time.monotonic()
    records = {}
    for i, ((_, good, bad), row) in enumerate(zip(flags, task["rows"], strict=True)):
        if not (good or bad):
            continue
        prompt, y = row["prompt_token_ids"], row["token_ids"]
        x = torch.tensor([prompt+y], device="cuda")
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, len(prompt)-1:-1]
        values = torch.cat([energies(model.lm_head(u)/scale, v)
                            for u, v in zip(h.split(512), x[0, len(prompt):].split(512), strict=True)]).cpu()
        assert values.shape == (len(y), 3) and torch.isfinite(values).all()
        records[i] = values
    assert max(40000, sum(len(v) for v in records.values())) == task["denominator"]
    return dict(packet=fingerprint(packet), model=task["parent"], source=fingerprint(Path(__file__)),
                scores=records, seconds=time.monotonic()-start, peak=torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fraction", type=float, default=.5)
    args = parser.parse_args()
    dest = args.folder/"energy2.pt"
    assert not dest.exists()
    with admitted(args.fraction) as job:
        result = replay(args.folder, args.fraction)
        tmp = dest.with_suffix(".part")
        torch.save(dict(result, job=job), tmp)
        tmp.replace(dest)
        print(dest, len(result["scores"]), result["seconds"], result["peak"], flush=True)
