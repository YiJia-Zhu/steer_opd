"""Compare two BF16 actors descended from the identical first update and batch."""
from contextlib import ExitStack
import sys

from safetensors import safe_open
import torch

from v77_stage import BASE, bound, save, sha
from v78_full import reuse
from v78_report import verify_support


def summarize(totals):
    aa, bb, cross, change, count, changed, left, right = totals
    if abs(change - (aa+bb-2*cross)) > 1.e-9 or min(aa, bb) <= 0:
        raise ValueError("Invalid displacement Gram matrix")
    return dict(reference=aa**.5, full=bb**.5, cosine=cross/(aa*bb)**.5,
                difference=change**.5, relative=(change/aa)**.5, parameters=int(count),
                different=int(changed), left=int(left), right=int(right))


def audit(k):
    from steer_opd.checkpoint_identity import checkpoint_content_id
    old, new = (BASE/k/x for x in ("u78_half", "u78_full"))
    first = reuse(k)
    roots = [old/"model1"]
    ids = [first["updated_model"]]
    for folder in (old, new):
        meta = bound(folder/"step2.pt", folder/"update2.json")
        verify_support(meta, folder, 2)
        if meta["gradient_sha256"] != first["gradient_sha256"]:
            raise ValueError("Changed first moment")
        roots.append(folder/"model2")
        ids.append(meta["updated_model"])
    if [checkpoint_content_id(path) for path in roots] != ids:
        raise ValueError("Wrong actor")
    total = torch.zeros(8, dtype=torch.double)
    with ExitStack() as ctx:
        files = [ctx.enter_context(safe_open(path/"model.safetensors", framework="pt")) for path in roots]
        if not files[0].keys() == files[1].keys() == files[2].keys():
            raise ValueError("Actor parameter set changed")
        for name in files[0].keys():
            params = [f.get_tensor(name) for f in files]
            if any(p.dtype != torch.bfloat16 or p.shape != params[0].shape for p in params):
                raise ValueError(name)
            for a, b, c in zip(*(p.flatten().split(1 << 20) for p in params), strict=True):
                x, y = b.double()-a.double(), c.double()-a.double()
                delta = x-y
                total += torch.tensor([x@x, y@y, x@y, delta@delta, x.numel(), (b != c).sum(),
                                       (a != b).sum(), (a != c).sum()], dtype=torch.double)
    stats = summarize(total.tolist())
    print(k, stats, flush=True)
    save(new/"displacement.json", dict(models=ids, second=sha(new/"second.json"), stats=stats))


if __name__ == "__main__":
    torch.set_num_threads(4)
    for student in sys.argv[1:]:
        audit(student)
