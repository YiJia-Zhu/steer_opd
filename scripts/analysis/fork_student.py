"""Score annotated decisions without sampling, using four archived 4B models."""

import json
from hashlib import sha256
import gc
import torch
import torch.distributed.tensor
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from fork_cases import ROOT, OUT, inputs
from steer_opd.math_data import prompt_ids
from steer_opd.resumable_core import atomic_json, require_gpu


def checkpoint(method, step):
    key = {"s": "spherical_vmf_axis_a020", "v": "vanilla"}[method]
    suite = (
        ROOT / "outputs/step_5_eval/math500_suite" / f"dapo_formal_{key}_lr1e6_step24"
    )
    return (
        ROOT
        / json.loads((suite / "summary.json").read_text())["run_dir"]
        / f"checkpoints/global_step_{step}/actor"
    )


def load(actor):
    sd = torch.load(
        actor / "model_world_size_1_rank_0.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )

    def move(t):
        u = t.to_local() if hasattr(t, "to_local") else t
        assert u.shape == t.shape
        return u.to(device="cuda", dtype=torch.float32)

    cfg = AutoConfig.from_pretrained(actor / "huggingface", local_files_only=True)
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(
            cfg, attn_implementation="sdpa", dtype=torch.float32
        )
    model.load_state_dict({k: move(v) for k, v in sd.items()}, strict=True, assign=True)
    return model.eval()


def score(model, seq, pairs):
    # Both first tokens are gathered from one distribution on the exact same prefix.
    def logp(seq, n):
        x = torch.tensor([seq], device="cuda")
        hidden = model.model(input_ids=x, use_cache=False).last_hidden_state[0, -n:]
        return model.lm_head(hidden).float().log_softmax(-1)

    g, b = pairs
    lp = logp(seq, 1)
    first = lp[0, [g[0], b[0]]].tolist()
    all_lp = []
    for v, tail in zip(first, pairs, strict=True):
        values = [v]
        if len(tail) > 1:
            rest = logp(seq + tail[:-1], len(tail) - 1)
            values.extend(rest[range(len(tail) - 1), tail[1:]].tolist())
        all_lp.append(values)
    return first, all_lp


def make_work(tok, rows):
    work = []
    for j, r in enumerate(rows):
        p = prompt_ids(tok, r["question"], enable_thinking=False)
        for name, pre, g, b in inputs(
            r, lambda s: tok.encode(s, add_special_tokens=False)
        ):
            work.append(
                (
                    dict(
                        j=j,
                        kind=name,
                        pos=len(pre),
                        tokens=[len(g), len(b)],
                        first=[tok.decode([t[0]]) for t in (g, b)],
                    ),
                    p + pre,
                    (g, b),
                )
            )
    return work


@torch.inference_mode()
def main():
    require_gpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    source = OUT / "cases.json"
    binding = sha256(source.read_bytes()).hexdigest()
    tok = AutoTokenizer.from_pretrained(
        ROOT / "assets/models/Qwen3-4B", local_files_only=True
    )
    work = make_work(tok, json.loads(source.read_text()))
    for name in ("s24", "v24", "s16", "v16"):
        dest = OUT / f"{name}.json"
        if dest.exists():
            assert json.loads(dest.read_text())["binding"] == binding
            continue
        actor = checkpoint(name[0], int(name[1:]))
        print("Loading", actor, flush=True)
        model = load(actor)
        print("Loaded", name, flush=True)
        records = []
        for e, seq, pair in work:
            first, span = score(model, seq, pair)
            row = dict(e, **{name: first})
            if e["kind"] == "branch":
                row[name + "_span"] = span
            records.append(row)
        assert records[0][name] == score(model, *work[0][1:])[0]
        atomic_json(dest, dict(binding=binding, actor=str(actor), records=records))
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print("Saved", name, flush=True)


if __name__ == "__main__":
    main()
