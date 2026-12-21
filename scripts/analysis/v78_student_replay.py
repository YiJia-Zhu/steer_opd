"""Keep teacher columns fixed, change only the student replay engine."""
from pathlib import Path
import sys
import time

import torch

from v77_stage import BASE, MODELS, sha, save
from v77_worker import admitted
from v78_support_teacher import score
from v78_confidence import agreement
from v78_js_mass import directions
from v78_support_worker import publish


def requests(task):
    result = {}
    for i, support in task["support"].items():
        row = task["rows"][i]
        ix = support["positions"].long()
        y = row["token_ids"][:int(ix[-1])+1]
        table = torch.tensor(y, dtype=torch.int32)[:, None].repeat(1, 17)
        table[ix, :16] = support["ids"]
        result[i] = dict(p=row["prompt_token_ids"], y=y, table=table)
    return result


def execute(task, path, model, fraction):
    from steer_opd.checkpoint_identity import checkpoint_content_id
    from vllm import LLM
    identity = checkpoint_content_id(model)
    assert identity == task["model"]
    engine = LLM(model=str(model), dtype="bfloat16", generation_config="vllm", seed=42,
                 enforce_eager=True, max_model_len=17408, max_num_seqs=128,
                 gpu_memory_utilization=fraction, enable_prefix_caching=False,
                 enable_chunked_prefill=True, max_num_batched_tokens=16384,
                 logprobs_mode="raw_logprobs", max_logprobs=17)
    start = time.monotonic()
    scores, errors = score(engine, task["inputs"])
    publish(path, dict(model=identity, binding=task["binding"], scores=scores, errors=errors,
                       seconds=time.monotonic()-start))


def summarize(items):
    pos, gap, agree, d1, d2, inner, actor, engine, g = items.T
    groups = dict(all=pos>=0, early=pos<4096, late=pos>=4096, before=(pos>=3584) & (pos<4096),
                  after=(pos>=4096) & (pos<4608), active=g!=0, zero=g==0)
    summary = {}
    for key, mask in groups.items():
        if not mask.any():
            continue
        x, y, z = (float(a[mask].sum()) for a in (d1, d2, inner))
        obs = gap[mask & (gap>=0)]
        summary[key] = dict(n=int(mask.sum()), disjoint=int((agree[mask]==0).sum()),
                            observed=len(obs), over1=int((obs>1).sum()), over4=int((obs>4).sum()),
                            mean=float(obs.mean()) if len(obs) else None, original=x, replay=y,
                            cosine=z/(x*y)**.5 if min(x, y)>0 else None,
                            relative=(max(0., x+y-2*z)/x)**.5 if x>0 else None,
                            original_mass=float(actor[mask].mean()), engine_mass=float(engine[mask].mean()))
    return summary


def audit(k):
    root = BASE/k
    folder = root/"u78_half"
    path = folder/"engine1.pt"
    packet = folder/"step1.pt"
    source = root/"u78_shared/support1.pt"
    orig = torch.load(source, weights_only=True, map_location="cpu")
    t = torch.load(packet, weights_only=True, map_location="cpu")
    assert t["arm"] == "u78_half" and t["support_sources"]["student"] == sha(source)
    assert orig["model"] in t["originals"] and orig["inputs"].keys() == t["support"].keys()
    if not path.exists():
        run = dict(model=orig["model"], binding=sha(packet), inputs=requests(t))
        with admitted(.24):
            execute(run, path, Path("assets/models")/MODELS[k], .24)
    alt = torch.load(path, weights_only=True, map_location="cpu")
    assert alt["binding"] == sha(packet) and alt["model"] == orig["model"]
    assert len(alt["errors"]) == 4 and max(alt["errors"]) <= .001
    parts = []
    for i, col in t["support"].items():
        inp = orig["inputs"][i]
        pos = col["positions"].long()
        row = t["rows"][i]
        assert torch.equal(inp["pos"][:, 0], pos) and torch.equal(inp["ids"], col["ids"])
        recorded = torch.tensor(row["token_ids"])[pos]
        hit = inp["ids"] == recorded[:, None]
        cols = alt["scores"][i][pos].double()
        s, v = inp["lp"].double(), cols[:, :16]
        assert torch.allclose(cols[:, -1][hit.any(1)], v[hit], atol=1.e-5)
        gap = (cols[:, -1]-(s*hit).sum(1)).abs().masked_fill(~hit.any(1), -1.)
        agree, _ = agreement(s, v)
        u, w = (.5*directions(x, col["teacher"])[0] for x in (s, v))
        parts.append(torch.column_stack((pos+len(row["prompt_token_ids"]), gap, agree,
                                         u.square().sum(1), w.square().sum(1), (u*w).sum(1),
                                         s.exp().sum(1), v.exp().sum(1), t["weights"][i][pos])))
    summary = summarize(torch.cat(parts))
    save(folder/"engine_summary1.json", dict(binding=sha(packet), source=sha(path),
                                            seconds=alt["seconds"], errors=alt["errors"], report=summary))
    print(summary, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    audit(sys.argv[1])
