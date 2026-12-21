"""Offline unilateral projection of the two complete first-batch objectives."""
import math
import sys

import torch

from v77_stage import BASE, bound, read, save
from v77_train import fingerprint, fusion_geometry
from v78_report import verify_support


def decompose(gram, pair):
    # Columns are the measured gradients. Rows select G and the effective teacher term.
    matrix = {"u78_half": [[1, 0], [-1, 1]], "u77_med8": [[1, 0], [-1, 1]], "u78_pure": [[1, -1], [0, 1]]}
    transform = gram.new_tensor(matrix[pair])
    terms = transform @ gram @ transform.T
    stats = fusion_geometry(float(terms[0, 0]), float(terms[0, 1]), float(terms[1, 1]), "project")
    return transform, stats


def audit(key, pair):
    root = BASE/key
    ref = {"u78_half": "u78_g", "u77_med8": "u78_g", "u78_pure": "u78_half"}[pair]
    measured = read(root/pair/"geometry.json")
    receipts, gradients = [], []
    for arm in (ref, pair):
        path = root/arm
        meta = bound(path/"step1.pt", path/"update1.json")
        if meta["arm"] != arm or meta["step"] != 1 or not 0 < meta["norm"] < .999:
            raise ValueError("Expected an unclipped first batch")
        if arm == "u77_med8":
            from v78_med_check import verify
            verify(path, 1, meta)
        elif arm != "u78_g":
            verify_support(meta, path, 1)
        if receipts and any(receipts[0][s] != meta[s] for s in ("gpu", "denominator", "model", "lr")):
            raise ValueError("Unmatched first batches")
        source = path/"gradient1.pt"
        if fingerprint(source) != meta["gradient_sha256"]:
            raise ValueError("Wrong first gradient")
        receipts.append(meta)
        gradients.append(torch.load(source, weights_only=True, mmap=True, map_location="cpu"))
    if ([r["gradient_sha256"] for r in receipts] != measured["inputs"]
            or [r["norm"] for r in receipts] != measured["norms"]
            or measured.get("reference", "u78_g") != ref):
        raise ValueError("Mismatched gradient geometry")
    a, b = measured["norms"]
    cross = measured["combined_cosine"]*a*b
    gram = torch.tensor([[a*a, cross], [cross, b*b]], dtype=torch.double)
    transform, stats = decompose(gram, pair)
    coeff = gram.new_tensor([[1., 1.], [1.+stats["correction"], 1.]]) @ transform
    clip = (torch.diag(coeff @ gram @ coeff.T).sqrt()+1.e-6).clamp_min(1.)
    x, y = gradients
    assert x.keys() == y.keys()
    total = gram.new_zeros((4, 4))
    for name in x:
        for left, right in zip(x[name].flatten().split(1 << 20), y[name].flatten().split(1 << 20), strict=True):
            raw = torch.stack((left.double(), right.double()))
            h = coeff @ raw
            # Adaptive component of AdamW at t=1 without the shared weight decay.
            terms = torch.cat((raw, h/(h.abs()+1.e-8*clip[:, None])))
            total += terms @ terms.T
    torch.testing.assert_close(total[:2, :2], gram, atol=1.e-7, rtol=1.e-5)
    u, v, z = float(total[2, 2]), float(total[3, 3]), float(total[2, 3])
    slopes = transform @ total[:2, 2:]
    report = dict(pair=[ref, pair], sources=measured["inputs"], cosine=stats["cosine"],
                  correction=stats["correction"], original_K=stats["before_K"],
                  adam_cosine=z/math.sqrt(u*v), relative_change=math.sqrt(max(0., (u+v-2*z)/u)),
                  descent=slopes.tolist(), descent_ratio=(slopes[:, 1]/slopes[:, 0]).tolist())
    print(key, report, flush=True)
    save(root/pair/"projection1.json", report)


if __name__ == "__main__":
    torch.set_num_threads(3)
    for entry in sys.argv[1:]:
        audit(*entry.split("/"))
