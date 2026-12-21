"""All shared text positions. Reuse the shorter experiment only for identical inputs."""
import argparse

import torch

from v77_stage import BASE, MODELS, bound, identity, read, save, sha


def check_first(job, flags):
    from v78_stage import outcome
    weights, denom = outcome(flags, job["rows"])
    if (job["arm"] != "u78_half" or job["step"] != 1 or job["lr"] != 1.e-5
            or denom != job["denominator"]):
        raise ValueError("Wrong reference experiment")
    for i, ((_, good, bad), w) in enumerate(zip(flags, weights, strict=True)):
        if not torch.equal(w, job["weights"][i]):
            raise ValueError("Different outcome term")
        if (good or bad) and len(w)-1 > 8192:
            raise ValueError("Long first batch requires fresh scores and update")
        if not (good or bad) and i in job["support"]:
            raise ValueError("Invalid scored answer")


def reuse(key, *, create=False):
    from v78_report import verify_support
    root = BASE/key
    dst, src = root/"u78_full", root/"u78_half"
    grades = root/"grades1.json"
    job = torch.load(src/"step1.pt", weights_only=True, map_location="cpu")
    check_first(job, read(grades)["flags"])
    meta = bound(src/"step1.pt", src/"update1.json", identity(key))
    if (job["grades"] != sha(grades) or meta["arm"] != job["arm"] or meta["step"] != 1
            or meta["lr"] != job["lr"] or meta["denominator"] != job["denominator"]):
        raise ValueError("Stale first update")
    verify_support(meta, src, 1)
    for kind in ("pilot", "second"):
        bound(root/(kind+".json"), src/(kind+".json"), meta["updated_model"])
    if read(src/"pilot_grades.json")["source"] != sha(src/"pilot.json"):
        raise ValueError("Wrong pilot")
    files = ("step1.pt", "update1.json", "pilot.json", "pilot_grades.json", "second.json", "grades2.json")
    record = dict(source=src.name, files={f: sha(src/f) for f in files},
                  checkpoint=meta["updated_model"], gradient=meta["gradient_sha256"])
    if create:
        from steer_opd.checkpoint_identity import checkpoint_content_id
        from v77_train import fingerprint
        if (checkpoint_content_id(src/"model1") != record["checkpoint"]
                or fingerprint(src/"gradient1.pt") != record["gradient"]):
            raise ValueError("Cannot share the first checkpoint")
        dst.mkdir(exist_ok=True)
        for name in (*files, "model1", "gradient1.pt"):
            path = dst/name
            if not path.exists():
                path.symlink_to("../u78_half/"+name)
        save(dst/"reuse.json", record)
    if record != read(dst/"reuse.json") or any(sha(dst/f) != record["files"][f] for f in files):
        raise ValueError("First batch reuse changed")
    return meta


def verify_full(folder, step, meta):
    from v78_stage import outcome
    job = torch.load(folder/f"step{step}.pt", map_location="cpu", weights_only=True)
    grades = (folder.parent if step == 1 else folder)/f"grades{step}.json"
    g, denom = outcome(read(grades)["flags"], job["rows"])
    if (meta.get("horizon") != 16384 or job["grades"] != sha(grades) or job["arm"] != "u78_full"
            or meta["denominator"] != denom or job["denominator"] != denom or job["step"] != step
            or any(not torch.equal(x, y) for x, y in zip(g, job["weights"], strict=True))):
        raise ValueError("Changed outcome or horizon")
    if not (folder/"reuse.json").exists():
        return
    src = folder.parent/"u78_half"
    old = torch.load(src/"step2.pt", map_location="cpu", weights_only=True)
    if (step != 2 or any(job[k] != old[k] for k in ("rows", "parent", "first_grad", "lr", "grades"))
            or job["support_sources"]["prefix"] != old["support_sources"]):
        raise ValueError("Wrong second batch or scores")
    for i, item in old["support"].items():
        new = job["support"][i]
        n = int((new["positions"] < 8192).sum())
        if any(not torch.equal(new[k][:n], v) for k, v in item.items()):
            raise ValueError("Prefix was changed")


def extend_student(old, more):
    merged = dict(old)
    for i, row in more.items():
        if not len(row["pos"]) or (row["pos"][:, 0] < 8192).any():
            raise ValueError("Duplicate prefix in suffix scoring")
        if i in old:
            prev = old[i]
            if prev["pos"][-1, 0] >= 8192 or prev["pos"][-1, 1] >= row["pos"][0, 1]:
                raise ValueError("Non-monotone byte boundary")
            row = {name: torch.cat((prev[name], row[name])) for name in ("pos", "ids", "lp")}
        merged[i] = row
    return merged


def extend_scores(folder, source, model, fresh):
    """Join two authenticated score files in memory, leaving both raw receipts intact."""
    from v78_support_report import read_scores
    reuse(folder.parent.name)
    src = folder.parent/"u78_half"
    a, b, c, hashes = read_scores(src, source, model, 2)
    s, q, t, new = fresh
    if hashes != read(src/"coverage2.json")["hashes"] or s["model"] != a["model"]:
        raise ValueError("Prefix scorer changed")
    merged = extend_student(a["inputs"], s["inputs"])
    queries, scores = b["inputs"], c["scores"]
    for i, item in q["inputs"].items():
        z = t["scores"][i]
        if i in queries:
            prev = queries[i]
            n = len(prev["y"])
            if prev["p"] != item["p"] or prev["y"] != item["y"][:n]:
                raise ValueError("Different teacher prefix")
            item["table"][:n] = prev["table"]
            z[:n] = scores[i]
        queries[i], scores[i] = item, z
    return (dict(s, inputs=merged), dict(q, inputs=queries), dict(t, scores=scores),
            dict(new, prefix=hashes))


def load_student(folder, step, sources):
    """Reconstruct the same rows for diagnostics without overwriting either score file."""
    def inputs(d, hashes):
        path = d/f"support{step}.pt"
        if sha(path) != hashes["student"]:
            raise ValueError("Student score file changed")
        return torch.load(path, weights_only=True, map_location="cpu")
    data = inputs(folder, sources)
    if "prefix" in sources:
        prev = inputs(folder.parent/"u78_half", sources["prefix"])
        if (step != 2 or folder.name != "u78_full" or data["model"] != prev["model"]
                or data["source"] != prev["source"]):
            raise ValueError("Bad reuse in diagnostics")
        data["inputs"] = extend_student(prev["inputs"], data["inputs"])
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("student", choices=MODELS)
    args = parser.parse_args()
    print(reuse(args.student, create=True)["updated_model"])
