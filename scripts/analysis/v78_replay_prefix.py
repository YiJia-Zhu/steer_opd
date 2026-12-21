"""Re-evaluate a recorded token at a fixed prefix. No new score enters training."""
from pathlib import Path

import torch
from v77_stage import BASE, MODELS, read, save, sha
from v77_worker import admitted
from v78_replay_support import excluded


def examples(folder):
    path = folder/"u78_shared/support1.pt"
    task = torch.load(folder/"u78_half/step1.pt", weights_only=True, map_location="cpu")
    assert sha(path) == task["support_sources"]["student"]
    miss = read(folder/"u78_shared/miss1.json")
    assert miss["binding"] == sha(path)
    records = {(r["row"], r["action"]): r["native"] for r in miss["missing"]}
    scores = torch.load(path, map_location="cpu", weights_only=True)
    requests = []
    for i, x in scores["inputs"].items():
        r = task["rows"][i]
        y = r["token_ids"]
        pos = x["pos"][:, 0]
        j, col = torch.where(x["ids"] == torch.tensor(y)[pos, None])
        drop = excluded(x["lp"][j], x["lp"][j, col])
        for loc, k in zip(j[drop], col[drop], strict=True):
            records[i, int(pos[loc])] = float(x["lp"][loc, k])
        for (row, t), lp in records.items():
            if row != i:
                continue
            loc = torch.where(pos == t)[0].item()
            prefix = r["prompt_token_ids"]+y[:t]
            requests.append((prefix, dict(row=i, action=t, target=y[t], position=len(prefix),
                                          top=int(x["ids"][loc, 0]), lp=lp, top_lp=float(x["lp"][loc, 0]))))
    if len(requests) != len(records) or not 0 < len(requests) <= 8:
        raise ValueError("Unresolved replay rows")
    return scores["model"], requests


def run():
    from steer_opd.checkpoint_identity import checkpoint_content_id
    from vllm import LLM, SamplingParams
    folder = BASE/"deepseek"
    model = Path("assets/models")/MODELS["deepseek"]
    identity, pairs = examples(folder)
    assert identity == checkpoint_content_id(model)
    out = folder/"u78_half/prefix_replay1.json"
    assert not out.exists()
    engine = LLM(model=str(model), dtype="bfloat16", generation_config="vllm", seed=42, enforce_eager=True,
                 max_model_len=17408, max_num_seqs=128, gpu_memory_utilization=.19,
                 enable_prefix_caching=False, enable_chunked_prefill=True, max_num_batched_tokens=16384,
                 logprobs_mode="raw_logprobs", max_logprobs=20)
    prompts = [dict(prompt_token_ids=p+[row["target"]]) for p, row in pairs]
    params = [SamplingParams(temperature=0., max_tokens=1, detokenize=False, prompt_logprobs=20,
                             prompt_logprob_token_ids=[[r["target"]]], prompt_logprob_start=len(p)-1)
              for p, r in pairs]
    results = engine.generate(prompts, params, use_tqdm=False)
    report = []
    for (p, r), result in zip(pairs, results, strict=True):
        assert result.prompt_token_ids == p+[r["target"]]
        z = result.prompt_logprobs[-1]
        top = max(z, key=lambda j: z[j].logprob)
        measured = z[r["target"]]
        assert abs(float(result.prompt_token_id_logprobs[-1][0])-measured.logprob) < .001
        values = sorted([v.logprob for v in z.values()], reverse=True)[:20]
        above = sum(a for a in torch.softmax(torch.tensor(values)/.7, 0).tolist()[:measured.rank-1])
        info = dict(r, engine_top=top, engine_lp=measured.logprob, engine_top_lp=z[top].logprob,
                    engine_rank=measured.rank, approximate_mass_above=above)
        report.append(info)
        print(info, flush=True)
    return out, dict(model=identity, report=report)


if __name__ == "__main__":
    with admitted(.19) as job:
        target, record = run()
        save(target, dict(record, job=job))
