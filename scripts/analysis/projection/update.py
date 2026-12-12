"""Single-GPU controlled OPD updates from the same archived FP32 checkpoint."""

import gc
import sys
import time

import torch
import torch.nn.functional as F
from fork_student import checkpoint, load
from study import ARMS, OUT, digest, lock_json, read_json

from steer_opd.resumable_core import atomic_json, atomic_torch, require_gpu

LR = 1e-5
CONTINUE = ("project", "orig")


@torch.inference_mode()
def margins(model, data):
    # Right padding cannot affect earlier positions of a causal decoder.
    # Both first tokens are compared on the SAME distribution.
    tasks = []
    for j, c in enumerate(data["cases"]):
        p, pre, a, b = c["s"]
        common = p + pre
        tasks.append((common + a[:-1], a, j, 0))
        if len(b) > 1:
            tasks.append((common + b[:-1], b, j, 1))
    tasks.sort(key=lambda x: len(x[0]))
    buckets = []
    for task in tasks:
        if not buckets or (len(buckets[-1]) + 1) * len(task[0]) > 8192:
            buckets.append([])
        buckets[-1].append(task)
    pairs = [[[0.0], [0.0]] for _ in data["cases"]]
    model.eval()
    torch.set_float32_matmul_precision("high")
    for group in buckets:
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(t[0]) for t in group], batch_first=True
        ).cuda()
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        chosen = torch.cat(
            [
                z[len(seq) - len(tail) : len(seq)]
                for z, (seq, tail, j, k) in zip(h, group, strict=True)
            ]
        )
        lp = model.lm_head(chosen).float().log_softmax(-1)
        indexes = []
        keys = []
        start = 0
        for seq, tail, j, k in group:
            if not k:
                keys.append((j, 1, 0))
                indexes.append((start, data["cases"][j]["s"][3][0]))
            for t, token in enumerate(tail):
                if t == 0 and k == 1:
                    continue
                keys.append((j, k, t))
                indexes.append((start + t, token))
            start += len(tail)
        ids = torch.tensor(indexes, device="cuda")
        values = lp[ids[:, 0], ids[:, 1]].tolist()
        for (j, k, t), v in zip(keys, values, strict=True):
            if t == 0:
                pairs[j][k][0] = v
            else:
                assert len(pairs[j][k]) == t
                pairs[j][k].append(v)
    for r, (a, b) in zip(data["cases"], pairs, strict=True):
        assert len(a) == len(r["s"][2]) and len(b) == len(r["s"][3])
    torch.set_float32_matmul_precision("highest")
    return [dict(first=a[0] - b[0], full=sum(a) - sum(b)) for a, b in pairs]


def backward(model, row, arm, denom):
    device = model.lm_head.weight.device
    tokens = row["tokens"].to(device)
    long_seq = len(tokens) > 4096
    if long_seq and not model.is_gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    elif not long_seq and model.is_gradient_checkpointing:
        model.gradient_checkpointing_disable()
    n = len(row["old"])
    adv = row["adv"][arm].to(device)
    mask = row["mask"].to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        h = model.model(input_ids=tokens[None, :-1], use_cache=False).last_hidden_state[
            0, -n:
        ]
    # Separate the vocab projection from the decoder to bound activations.
    # Accumulate dW in FP32. The embedding table is tied to the output head.
    w = model.lm_head.weight
    wb = w.detach().bfloat16()
    gradients = torch.empty_like(h)
    stats = torch.zeros(2, device=device)
    for i in range(0, n, 1024):
        sl = slice(i, i + 1024)
        x = h[sl].detach().bfloat16()
        logits = F.linear(x, wb).float().requires_grad_(True)
        lp = -F.cross_entropy(logits, tokens[-n:][sl], reduction="none")
        loss = -(lp * adv[sl]).sum() / denom
        diff = (
            (lp.detach() - row["old"][sl].to(device)).abs() * mask[sl]
        ).sum() / denom
        stats += torch.stack([loss.detach(), diff])
        (dl,) = torch.autograd.grad(loss, logits)
        dl = dl.bfloat16()
        gradients[sl] = dl @ wb
        dw = dl.T @ x
        if w.grad is None:
            w.grad = dw.float()
        else:
            w.grad.add_(dw)
        del dw, dl, logits
    h.backward(gradients)
    return stats


def export(model, opt, arm, step, info):
    dest = OUT / ("quick" + str(step) + "_" + arm)
    dest.mkdir(exist_ok=True)
    if step == 1:
        atomic_torch(
            dest / "state.pt",
            dict(model=model.state_dict(), optimizer=opt.state_dict(), info=info),
        )
    model.eval()
    model.config.use_cache = True
    model.to(dtype=torch.bfloat16)
    model.save_pretrained(
        dest / "model", safe_serialization=True, max_shard_size="12GB"
    )
    atomic_json(dest / "ready.json", info)


def one_step(arm, step, inputs, data):
    name = arm if step == 1 else "quick2_" + arm
    dest = OUT / ("student_" + name + ".json")
    if dest.exists():
        prior = read_json(dest)
        assert (
            prior["source"] == inputs["source"]
            and prior["lr"] == LR
            and prior["binding"] == digest(data)
        )
        if (
            arm not in CONTINUE
            or (OUT / ("quick" + str(step) + "_" + arm) / "ready.json").exists()
        ):
            return
    torch.manual_seed(42)
    print(time.ctime(), "load", name, flush=True)
    model = load(checkpoint("s", 16))
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        assert torch.equal(model.lm_head.weight, model.model.embed_tokens.weight)
        model.tie_weights()
    assert model.lm_head.weight is model.model.embed_tokens.weight
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, foreach=False)
    if step == 2:
        prev = OUT / ("quick1_" + arm)
        st = torch.load(
            prev / "state.pt", map_location="cpu", weights_only=True, mmap=True
        )
        assert st["info"] == read_json(prev / "ready.json")
        model.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["optimizer"])
        del st
        assert all(float(v["step"]) == 1 for v in opt.state.values())
    elif not (OUT / "student_before.json").exists():
        print(time.ctime(), "pre-update margins", flush=True)
        atomic_json(
            OUT / "student_before.json",
            dict(binding=digest(data), pairs=margins(model, data)),
        )
    if step == 1:
        from results import all_scores, groups

        before = all_scores(data, "student_before")
        teacher = {"raw": all_scores(data, "all_teacher_raw")}
        subgroups = {
            kind + "/" + group: [
                c["id"] for c, b in zip(data["cases"], mask, strict=True) if b
            ]
            for kind, group, mask in groups(data, teacher, before)
        }
        lock_json("subgroups.json", subgroups)
        print(
            "T+ S- counts",
            {k: len(v) for k, v in subgroups.items() if k.endswith("Tpos_Sneg")},
            flush=True,
        )
    print(time.ctime(), "backward", name, flush=True)
    model.train()
    stats = torch.zeros(2, device="cuda")
    for i, r in enumerate(inputs["rows"]):
        stats += backward(model, r, arm, inputs["valid"])
        if i % 16 == 15:
            print(
                time.ctime(),
                arm,
                i + 1,
                stats.tolist(),
                round(torch.cuda.max_memory_allocated() / 2**30, 1),
                flush=True,
            )
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    assert float(norm) > 0
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss, delta = stats.tolist()
    info = dict(
        arm=arm,
        step=step,
        lr=LR,
        source=inputs["source"],
        binding=digest(data),
        optimizer_reset_step=16,
        loss=loss,
        train_rollout_mae=delta,
        norm=float(norm),
        valid=inputs["valid"],
    )
    print(time.ctime(), "updated", info, flush=True)
    if arm not in CONTINUE or step == 2:
        opt = None
    if step == 1:
        pairs = margins(model, data)
        atomic_json(dest, dict(**info, pairs=pairs))
    if arm in CONTINUE:
        export(model, opt, arm, step, info)
    if step == 2:
        atomic_json(dest, info)
    print(time.ctime(), "saved", name, flush=True)


def main(name, arms):
    require_gpu()
    torch.set_num_threads(8)
    data = read_json(OUT / "all_cases.json")
    inputs = torch.load(
        OUT / (name + "_inputs.pt"), weights_only=True, map_location="cpu"
    )
    step = 1 if name == "train17" else 2
    if step == 1:
        assert all(
            read_json(OUT / ("all_teacher_" + arm + ".json"))["binding"] == digest(data)
            for arm in ARMS
        )
    else:
        assert arms == [name.split("_")[1]]
    for arm in arms or ["orig", "project", "raw", "weak", "random"]:
        one_step(arm, step, inputs, data)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
