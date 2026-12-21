"""First update: compare exact archived gradients and published BF16 actor displacements."""
import json
from pathlib import Path
import sys

from safetensors import safe_open
import torch

from v77_stage import BASE, MODELS, bound, save
from v77_train import fingerprint
from v78_influence import describe, gram
from v78_report import verify_support
from steer_opd.checkpoint_identity import checkpoint_content_id


def shard(folder, tensor):
    index = folder/"model.safetensors.index.json"
    if index.exists():
        return folder/json.loads(index.read_text())["weight_map"][tensor]
    return folder/"model.safetensors"


def motion(k):
    root = BASE/k
    a, b = root/"u78_js", root/"u78_prior"
    initial = Path("assets/models")/MODELS[k]
    original = checkpoint_content_id(initial)
    paths = [initial, a/"model1", b/"model1"]
    meta, grads = [], []
    for folder in (a, b):
        record = bound(folder/"step1.pt", folder/"update1.json", original)
        verify_support(record, folder, 1)
        assert record["updated_model"] == checkpoint_content_id(folder/"model1")
        grad = folder/"gradient1.pt"
        assert fingerprint(grad) == record["gradient_sha256"]
        meta.append(record)
        grads.append(torch.load(grad, map_location="cpu", weights_only=True, mmap=True))
    for name in ("model", "lr", "gpu", "denominator", "support_sources", "shared_rows"):
        assert meta[0][name] == meta[1][name]
    assert grads[0].keys() == grads[1].keys()
    sums = torch.zeros((3, 3), dtype=torch.float64)
    counts = torch.zeros(5, dtype=torch.int64)
    n = 0
    for name in grads[0]:
        blocks = [g[name] for g in grads]
        for path in paths:
            with safe_open(shard(path, name), framework="pt", device="cpu") as stream:
                blocks.append(stream.get_tensor(name))
        assert all(v.shape == blocks[0].shape for v in blocks)
        n += blocks[0].numel()
        for x, y, source, one, two in zip(*(t.flatten().split(1 << 19) for t in blocks), strict=True):
            x, y = x.double(), y.double()
            u, v = x/(x.abs()+1e-8), y/(y.abs()+1e-8)
            first, second = one.float()-source.float(), two.float()-source.float()
            counts += torch.stack(((x*y < 0).sum(), ((x != 0) & (y != 0)).sum(),
                                   (first != 0).sum(), (second != 0).sum(), (first != second).sum()))
            sums[0] += gram(x, y)
            sums[1] += gram(u, v)
            sums[2] += gram(first, second)
    values = {}
    for name, triple in zip(("grad", "adaptive", "actor"), sums.tolist(), strict=True):
        row = describe(*triple)
        values[name] = dict(js=row["full"], prior=row["without"], cosine=row["cosine"], relative=row["relative"])
    for info, label in zip(meta, ("js", "prior"), strict=True):
        nrm = info["norm"]
        assert abs(nrm*min(1., 1/(nrm+1e-6))-values["grad"][label]) < 1.e-4
    result = dict(original=original, gradients=[r["gradient_sha256"] for r in meta],
                  actors=[r["updated_model"] for r in meta], parameters=n, metrics=values,
                  sign_changes=int(counts[0]), both_active=int(counts[1]), actor_changes=counts[2:].tolist())
    print(result, flush=True)
    save(b/"motion1.json", result)


if __name__ == "__main__":
    torch.set_num_threads(3)
    motion(sys.argv[1])
