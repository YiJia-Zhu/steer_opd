"""Check support coverage, common causal rows and the isolated teacher logit update."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import torch
from v77_annotations import calculations, layout, manual_marks
from v77_stage import DEST, TEACHER, MODELS, SHARED_ARMS, ByteLevelCodec, bound, tokenizer, read, save, sha
from v78_spans import span_masks
from v78_stage import teacher_id
from v78_support import batch, shared_ids, slots


def direction(student, teacher):
    """Negative derivative of KL(student || teacher) w.r.t. the restricted student logits."""
    if student.shape != teacher.shape or student.ndim != 2 or not (
            torch.isfinite(student).all() and torch.isfinite(teacher).all()):
        raise ValueError("Candidate shape or probability error")
    p = student.double().softmax(-1)
    shift = teacher.double()-student.double()
    return p*(shift-(shift*p).sum(-1, keepdim=True))


def read_scores(folder, source, model, step):
    from steer_opd.checkpoint_identity import checkpoint_content_id
    sp, qp = [folder/f"{k}{step}.pt" for k in ("support", "query")]
    tp = qp.with_suffix(".result.pt")
    s, q, t = (torch.load(p, map_location="cpu", weights_only=True) for p in (sp, qp, tp))
    identity = (checkpoint_content_id(model) if step == 1 else
                bound(folder/"step1.pt", folder/"update1.json")["updated_model"])
    assert s["model"] == q["model"] == identity
    assert s["query"] == t["binding"] == sha(qp) and s["source"] == q["source"] == source
    assert t["model"] == teacher_id() and s["inputs"].keys() == q["inputs"].keys() == t["scores"].keys()
    assert t["errors"] and max(t["errors"]) <= .001
    return s, q, t, dict(student=sha(sp), teacher=sha(tp))


def joined(k, step, arm="u78_shared"):
    from steer_opd.compass_alignment import align_response
    from v77_stage import TRAIN, prompt_ids
    folder, rows, flags, g, denom, model, source = batch(k, step, arm)
    s, q, t, hashes = read_scores(folder, source, model, step)
    if arm == "u78_full" and step == 2 and (folder/"reuse.json").exists():
        from v78_full import extend_scores
        s, q, t, hashes = extend_scores(folder, source, model, (s, q, t, hashes))
    student = ByteLevelCodec(tokenizer(MODELS[k]))
    teacher = ByteLevelCodec(tokenizer(TEACHER))
    vocab = shared_ids(student, teacher)
    mapping = torch.full((student.support_size,), -1, dtype=torch.long)
    mapping[vocab[:, 0]] = vocab[:, 1]
    train = {r["id"]: r for r in read(TRAIN)[32*(step-1):32*step]}
    support = {}
    groups = defaultdict(list)
    marks = defaultdict(list)
    scaled = defaultdict(list)
    weighted = defaultdict(list)
    texts = read(DEST/f"{k}_text.json") if step == 1 else None
    for i, ((name, good, bad), r) in enumerate(zip(flags, rows, strict=True)):
        if not (good or bad):
            assert i not in s["inputs"]
            continue
        y = r["token_ids"]
        plan = align_response(y, student, {"teacher": teacher}, invalid_utf8="mask")
        horizon = len(y)-1 if arm == "u78_full" else 8192
        pos = slots(plan, horizon)
        if not len(pos):
            assert i not in s["inputs"]
            continue
        a, b, z = s["inputs"][i], q["inputs"][i], t["scores"][i]
        assert torch.equal(pos, a["pos"])
        assert b["p"] == list(prompt_ids(teacher.tokenizer, train[name]["question"], False))
        assert b["y"] == plan["native_response_ids"]["teacher"][:int(pos[-1, 1])+1]
        ix, iy = pos.unbind(-1)
        ids = a["ids"].long()
        assert (ids >= 0).all() and (mapping[ids] >= 0).all()
        assert torch.equal(mapping[ids], b["table"][iy, :16].long())
        assert (ids.sort(-1).values.diff(dim=-1) > 0).all()
        sp, tp = a["lp"], z[iy, :16]
        update = direction(sp, tp)
        hit = ids == torch.tensor(y)[ix, None]
        actual = (hit*update).sum(-1)
        mass = torch.stack((sp.double().exp().sum(-1), tp.double().exp().sum(-1)), dim=1)
        if (mass > 1.001).any():
            raise ValueError("Duplicated logits or invalid log probabilities")
        strict = span_masks(plan, len(y))[ix] == 0
        stats = torch.column_stack((mass, hit.any(-1), actual, update.square().sum(-1)))
        for tag, mask in (("strict", strict), ("other", ~strict)):
            groups[tag].append(stats[mask])
        for tag, mask in (("all", torch.ones_like(strict)), ("mismatch", ~strict),
                          ("s_below_10pct", mass[:, 0] < .1), ("t_below_1pct", mass[:, 1] < .01)):
            e = stats[mask, -1]
            weighted[tag].append(torch.stack((e.sum(), (e * mass[mask, 0].square()).sum())))
        support[i] = dict(positions=ix.contiguous().int(), ids=a["ids"], teacher=tp.float())
        if texts is None:
            continue
        rr = texts[i]
        assert rr["y"] == y
        offsets = [0]
        for token in y[:-1]:
            offsets.append(offsets[-1]+len(student.raw[token]))
        text = rr["text"]
        assert student.bytes(y[:-1]) == text.encode()
        index = dict(zip(ix.tolist(), range(len(ix)), strict=True))
        seen = set()
        for char, label, annot, _ in list(manual_marks(k, rr))+list(calculations(text))+list(layout(text)):
            j = bisect_right(offsets, len(text[:char].encode()))-1
            if (j, label) in seen or j >= horizon:
                continue
            seen.add((j, label))
            u = index.get(j)
            tag = "style" if label == "style" else annot+"_"+label
            marks[tag].append(float(actual[u]) if u is not None else 0.)
            scaled[tag].append(float(actual[u]*mass[u, 0]) if u is not None else 0.)
    report = {}
    for name, arrays in groups.items():
        scores = torch.cat(arrays)
        if len(scores):
            report[name] = dict(n=len(scores), student_mass=float(scores[:, 0].mean()),
                                teacher_mass=float(scores[:, 1].mean()), hit=float(scores[:, 2].mean()),
                                tiny_teacher=int((scores[:, 1] < .01).sum()), energy=float(scores[:, 4].sum()))
    report["marks"] = {name: dict(n=len(xs), zero=xs.count(0.), negative=sum(x < 0 for x in xs),
                                  mean=sum(xs)/len(xs), magnitude=sum(map(abs, xs))/len(xs))
                       for name, xs in marks.items()}
    report.update(seconds=t["seconds"], errors=t["errors"], shared=len(vocab), hashes=hashes)
    save(folder/f"coverage{step}.json", report)
    save(folder/f"mass{step}.json", {tag: torch.stack(v).sum(0).tolist() for tag, v in weighted.items()})
    if texts is not None:
        save(folder/f"weighted_marks{step}.json", {
            name: dict(n=len(xs), negative=sum(x < 0 for x in xs), mean=sum(xs)/len(xs),
                       magnitude=sum(map(abs, xs))/len(xs)) for name, xs in scaled.items()})
    print(k, report)
    return folder, rows, g, denom, support, hashes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("student", choices=MODELS)
    p.add_argument("--step", type=int, choices=(1, 2), default=1)
    p.add_argument("--arm", choices=SHARED_ARMS, default="u78_shared")
    p.add_argument("--packet", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    folder, rows, g, denom, support, hashes = joined(args.student, args.step, args.arm)
    if args.packet:
        from v77_stage import packet
        source = None
        if args.arm == "u78_fisher":
            from v78_fisher import derive
            g, denom, source = derive(args.student, args.step, rows)
        packet(args.student, rows, args.arm, g, denom, step=args.step, support=support, support_sources=hashes,
               fisher_source=source)
