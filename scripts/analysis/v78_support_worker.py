"""Run the same student top-k selection on the training host or a Slurm GPU."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

import torch
from v77_worker import admitted


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def publish(path, data):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".part")
    torch.save(data, tmp)
    tmp.replace(path)


def top_shared(logits, vocab, k):
    if k > len(vocab) or k < 2:
        raise ValueError("Invalid support size")
    vals, ix = logits.index_select(1, vocab[:, 0]).topk(k, dim=-1)
    lp = vals.float() - torch.logsumexp(logits.float(), dim=-1, keepdim=True)
    if not torch.isfinite(lp).all() or (lp > 1e-5).any():
        raise ValueError("Invalid shared student scores")
    return vocab[ix], lp


def project_rows(head, h, y, pos, vocab, scale, fisher):
    # Project each causal position at most once, retaining the original top-k batches.
    ids, logp = [], []
    if fisher:
        from v78_score_energy import energies
        if len(h) != len(y):
            raise ValueError("Missing suffix for outcome trace")
        trace = torch.full((len(y),), float("nan"))
        labels = torch.tensor(y)
    for idx in pos[:, 0].split(256):
        z = head(h.index_select(0, idx.to(h.device))) / scale
        pair, lp = top_shared(z, vocab, 16)
        ids.append(pair.cpu().int())
        logp.append(lp.cpu())
        if fisher:
            trace[idx] = energies(z, labels[idx].to(h.device))[:, 2].cpu()
    ids = torch.cat(ids)
    item = dict(pos=pos, ids=ids[:, :, 0].contiguous(), lp=torch.cat(logp))
    if fisher:
        missing = torch.ones(len(y), dtype=torch.bool)
        missing[pos[:, 0]] = False
        for idx in missing.nonzero().flatten().split(256):
            if len(idx):
                z = head(h.index_select(0, idx.to(h.device))) / scale
                trace[idx] = energies(z, labels[idx].to(h.device))[:, 2].cpu()
        if not torch.isfinite(trace).all():
            raise ValueError("Invalid or incomplete Fisher trace")
        item["trace"] = trace
    return item, ids


@torch.inference_mode()
def collect(prepared, path, folder, fraction):
    from actor_linear_backward import configure_actor_rope
    from transformers import AutoModelForCausalLM
    if os.getenv("SLURM_JOB_ID"):
        from rt_core.ckpt_hash import checkpoint_content_id
    else:
        from steer_opd.checkpoint_identity import checkpoint_content_id

    k, step, source = prepared["key"], prepared["step"], prepared["source"]
    out, query = folder/f"support{step}.pt", folder/f"query{step}.pt"
    assert not out.exists() and not query.exists()
    vocab = prepared["vocab"]
    identity = checkpoint_content_id(path)
    if identity != prepared["model"]:
        raise ValueError("Candidate scoring model changed")
    assert len(vocab) >= 16
    tasks, support = {}, {}
    with admitted(fraction) as job:
        torch.cuda.set_per_process_memory_fraction(fraction)
        torch.backends.cuda.matmul.allow_tf32 = False
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                                    device_map="cuda:0", attn_implementation="flash_attention_2")
        model.eval()
        configure_actor_rope(model)
        vocab = vocab.cuda()
        scale = getattr(model.config, "logits_scaling", 1.)
        for i, r in prepared["inputs"].items():
            pos, p, y = r["pos"], r["p"], r["y"]
            # Causal row j-1 predicts y[j]. Neither model sees the answer before scoring.
            fisher = prepared.get("fisher", False)
            x = torch.tensor([p+(y[:-1] if fisher else y[:int(pos[-1, 0])])], device="cuda")
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, len(p)-1:]
            support[i], ids = project_rows(model.lm_head, h, y, pos, vocab, scale, fisher)
            tp, ty = r["tp"], r["ty"]
            # A full rectangular request lets the scorer gather just 16+1 columns.
            # The last column is the actual teacher action used by the reference check.
            table = torch.tensor(ty, dtype=torch.int32)[:, None].repeat(1, 17)
            table[pos[:, 1], :16] = ids[:, :, 1]
            assert len(tp)+len(ty) < 49152
            tasks[i] = dict(p=tp, y=ty, table=table)
            if len(tasks) % 16 == 0:
                print(k, len(tasks), flush=True)
        print("peak", torch.cuda.max_memory_allocated()/2**30, flush=True)
    publish(query, dict(inputs=tasks, source=source, model=identity))
    publish(out, dict(inputs=support, model=identity, source=source, query=sha(query),
                           job=job, shared=len(vocab), worker=sha(Path(__file__))))
    print(k, len(vocab), len(tasks), sum(len(v["lp"]) for v in support.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fraction", type=float, default=.75)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.folder
    packet = torch.load(root/"choose2.pt", map_location="cpu", weights_only=True)
    assert packet["step"] == 2 and packet["source"] == sha(root/"second.json")
    collect(packet, root/"model1", root, args.fraction)
