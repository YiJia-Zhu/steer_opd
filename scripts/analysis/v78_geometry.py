"""Effective change in the actual first-step gradient when adding the progress term."""
import argparse

import torch

from v77_stage import BASE, MODELS, SHARED_ARMS, bound, save
from v77_train import fingerprint


def geometry(k):
    folder = BASE/k
    gradients = []
    baseline = None
    for arm in ("u78_g", "u78_d"):
        root = folder/arm
        info = bound(root/"step1.pt", root/"update1.json")
        first = root/"gradient1.pt"
        if info["norm"] > 1 or fingerprint(first) != info["gradient_sha256"]:
            raise ValueError("Need an unclipped verified first gradient")
        if baseline is not None:
            for field in ("model", "optimizer_source", "backward_source", "denominator", "lr", "gpu"):
                if info[field] != baseline[field]:
                    raise ValueError("Mismatched "+field)
        else:
            baseline = info
        gradients.append(torch.load(first, weights_only=True, mmap=True, map_location="cpu"))
    a, b = gradients
    if a.keys() != b.keys():
        raise ValueError("Different parameter names")
    gram = torch.zeros(3, dtype=torch.float64)
    for name in a:
        for x, z in zip(a[name].flatten().split(1<<20), b[name].flatten().split(1<<20), strict=True):
            x = x.double()
            y = z.double()-x
            gram += torch.stack((x@x, x@y, y@y))
    gg, gd, dd = gram.tolist()
    if abs(gg**.5-baseline["norm"]) > 1e-4 or abs((gg+2*gd+dd)**.5-info["norm"]) > 1e-4:
        raise ValueError("Norm mismatch")
    result = dict(G=gg**.5, effective_delta=dd**.5, cosine=gd/(gg*dd)**.5,
                  ratio=(dd/gg)**.5, combined=(gg+2*gd+dd)**.5,
                  inputs=[baseline["gradient_sha256"], info["gradient_sha256"]])
    print(k, result)
    save(folder/"u78_d/geometry.json", result)


def check_med_pair(folder, packets, metadata):
    """Check the G-only run against the reward part of Med on identical prefixes."""
    import ast
    from pathlib import Path
    from v77_stage import read, sha
    from v78_med_check import verify
    from v78_stage import outcome
    packets_g, packets_med = packets
    receipt_g, receipt_med = metadata
    verify(folder/"u77_med8", 1, receipt_med)
    path = folder/"grades1.json"
    if packets_g["grades"] != sha(path) or packets_g["arm"] != "u78_g":
        raise ValueError("Mismatched reward batch")
    expected, denom = outcome(read(path)["flags"], packets_med["rows"])
    if denom != packets_g["denominator"] or not all(
            torch.equal(x, y) for x, y in zip(expected, packets_g["weights"], strict=True)):
        raise ValueError("Different outcome rewards")

    def backward_ast(path, info):
        if sha(path) != info["backward_source"]:
            raise ValueError("Unverified backward source")
        fn, = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "backward"]
        return ast.dump(fn)

    if (backward_ast(Path(__file__).with_name("v7_gradient.py"), receipt_g)
            != backward_ast(BASE/"u77_med8/src/v7_gradient.py", receipt_med)):
        raise ValueError("Mismatched backward function")


def shared_geometry(k, candidate="u78_shared"):
    """Compare the two measured gradients, undoing each radial clip for the Gram matrix."""
    from v78_report import verify_support
    if candidate not in (*SHARED_ARMS, "u77_med8"):
        raise ValueError("Expected a shared-candidate experiment")
    folder = BASE/k
    gradients, packets, metadata = [], [], []
    reference = "u78_half" if candidate in ("u78_valid", "u78_fisher", "u78_pure", "u78_skew", "u78_cold") else "u78_g"
    if candidate in ("u78_both", "u78_loo"):
        reference = "u78_cold"
    for arm in (reference, candidate):
        root = folder/arm
        info = bound(root/"step1.pt", root/"update1.json")
        if info["arm"] != arm or info["step"] != 1:
            raise ValueError("Mismatched gradient")
        if arm in SHARED_ARMS:
            verify_support(info, root, 1)
        packets.append(torch.load(root/"step1.pt", map_location="cpu", weights_only=True))
        first = root/"gradient1.pt"
        if fingerprint(first) != info["gradient_sha256"]:
            raise ValueError("Wrong first gradient")
        metadata.append(info)
        gradients.append(torch.load(first, map_location="cpu", mmap=True, weights_only=True))
    for key in ("rows", "denominator", "grades", "lr"):
        assert packets[0][key] == packets[1][key]
    for key in ("gpu", "model", "lr", "denominator"):
        assert metadata[0][key] == metadata[1][key]
    if candidate == "u77_med8":
        check_med_pair(folder, packets, metadata)
    elif reference in ("u78_half", "u78_cold"):
        if candidate == "u78_loo":
            expected = [w*(4./3.) for w in packets[0]["weights"]]
        elif candidate in ("u78_skew", "u78_cold", "u78_both"):
            expected = packets[0]["weights"]
        elif candidate in ("u78_valid", "u78_pure"):
            from v77_stage import read
            from v78_centering import alternatives
            mode = "valid" if candidate == "u78_valid" else "teacher"
            expected = alternatives(read(folder/"grades1.json")["flags"], packets[0])[mode]
        else:
            from v78_fisher import derive
            expected, _, _ = derive(k, 1, packets[0]["rows"])
        assert packets[0]["support_sources"] == packets[1]["support_sources"]
        left, right = (p["support"] for p in packets)
        assert left.keys() == right.keys()
        for i in left:
            assert left[i].keys() == right[i].keys()
            assert all(torch.equal(x, right[i][name]) for name, x in left[i].items())
    else:
        expected = packets[0]["weights"]
    if candidate != "u77_med8":
        assert all(torch.equal(x, y) for x, y in zip(expected, packets[1]["weights"], strict=True))
    a, b = gradients
    assert a.keys() == b.keys()
    gram = torch.zeros(6, dtype=torch.double)
    changed = active = 0
    for name in a:
        for g, h in zip(a[name].flatten().split(1<<20), b[name].flatten().split(1<<20), strict=True):
            x, y = g.double(), h.double()
            # The adaptive term of AdamW at t=1, excluding the common decoupled weight decay.
            u, v = x/(x.abs()+1.e-8), y/(y.abs()+1.e-8)
            active += int(((x != 0) & (y != 0)).sum())
            changed += int((x*y < 0).sum())
            gram += torch.stack((x@x, x@y, y@y, u@u, u@v, v@v))
    gg, gh, hh, uu, uv, vv = gram.tolist()
    norms = [m["norm"] for m in metadata]
    for n, squared in zip(norms, (gg, hh)):
        if abs(n*min(1., 1./(n+1.e-6))-squared**.5) > 1.e-4:
            raise ValueError("Stored gradient norm mismatch")
    c = gh/(gg*hh)**.5
    ratio = norms[1]/norms[0]
    effect = (1+ratio**2-2*c*ratio)**.5
    result = dict(norms=norms, combined_cosine=c, effective_ratio=effect,
                  effective_cosine=(ratio*c-1)/effect, active=active, opposite=changed,
                  opposite_fraction=changed/active, adam_cosine=uv/(uu*vv)**.5,
                  inputs=[m["gradient_sha256"] for m in metadata])
    if reference in ("u78_half", "u78_cold"):
        result["reference"] = reference
    print(k, result)
    save(folder/candidate/"geometry.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("student", choices=MODELS)
    p.add_argument("--shared", nargs="?", const="u78_shared", choices=(*SHARED_ARMS, "u77_med8"))
    torch.set_num_threads(4)
    args = p.parse_args()
    if args.shared:
        shared_geometry(args.student, args.shared)
    else:
        geometry(args.student)
