"""Compare first AdamW data updates on the same trajectories, before BF16 rounding."""

import torch
from v7_pilot import advantages
from v7_gradient import DEST, ROOT, backward
from steer_opd.resumable_core import require_gpu, atomic_json
from transformers import AutoModelForCausalLM


def main():
    require_gpu()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.42)
    (DEST / "step_compare").mkdir(exist_ok=True)
    data = torch.load(DEST / "controls/inputs.pt", map_location="cpu", weights_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ROOT / "assets/models/Qwen3-4B",
        dtype=torch.float32,
        device_map="cuda:0",
        local_files_only=True,
        attn_implementation="flash_attention_2",
    )
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def update(arm):
        w, count = advantages(data, arm)
        backward(model, data["rows"], w, count)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        print(arm, "norm", float(norm), flush=True)
        return float(norm)

    a = update("reverse")
    first = []
    for p in model.parameters():
        first.append(p.grad.detach().cpu())
        p.grad = None
    b = update("placebo")
    scores = torch.zeros(9, dtype=torch.float64, device="cuda")
    for p, g in zip(model.parameters(), first, strict=True):
        for u, v in zip(g.flatten().split(2000000), p.grad.flatten().split(2000000), strict=True):
            u = u.cuda()
            x, y = [t / (t.abs() + 1e-8) for t in (u, v)]
            scores += torch.stack(
                [
                    (t.double()).sum()
                    for t in (
                        u * u,
                        v * v,
                        u * v,
                        x * x,
                        y * y,
                        x * y,
                        (x - y).square(),
                        x * y < 0,
                        x * y == 0,
                    )
                ]
            )
        p.grad = None
    x, y, z, i, j, k, d, f, e = scores.tolist()
    n = sum(p.numel() for p in model.parameters())
    result = dict(
        n=n,
        norms=[a, b],
        grad_cos=z / (x * y) ** 0.5,
        adam_cos=k / (i * j) ** 0.5,
        adam_rel=(d / j) ** 0.5,
        sign_flip=f / n,
        one_or_both_zero=e / n,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    print(result, flush=True)
    atomic_json(DEST / "step_compare/summary.json", result)


if __name__ == "__main__":
    main()
