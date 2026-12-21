"""Prepare immutable V7.7 batches locally. No reference or grade enters generation."""
from collections import Counter
from hashlib import sha256
import argparse
import math
import sys

import torch

from v77_natural import ROOT, TRAIN, CACHE, ARCHIVE, DEST, MODELS, tokenizer, read, save, result
import v77_policy

sys.path.insert(0, str(ROOT / "runtime/training"))
sys.path.insert(0, str(ROOT / "scripts"))
from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.compass_alignment import ByteLevelCodec
from steer_opd.math_data import prompt_ids
from steer_opd.training.verl_entry import activate_verl

BASE = CACHE / "v77"
TEACHER = "Qwen3.5-35B-A3B"
SHARED_ARMS = ("u78_shared", "u78_js", "u78_prior", "u78_half", "u78_token", "u78_valid", "u78_fisher",
               "u78_pure", "u78_full", "u78_skew", "u78_cold", "u78_both", "u78_loo")
TOPD_ARMS = ("topd", "anchored")
ALL_ROWS = (None, "vanilla", "filtered", *TOPD_ARMS)
GRID = {"sensitivity": ("exp", "sum"), **{
    f"{style}_{merge}": (style, merge)
    for style in ("med", "exp") for merge in ("sum", "project", "balance", "both")
    if (style, merge) != ("exp", "sum")
}}
MIX_GRID = {f"{style}_sum": (style, "sum") for style in ("med", "exp", "instant", "consensus")}
CONSENSUS_MERGES = {f"consensus_{merge}": ("consensus", merge) for merge in ("project", "balance", "both")}
BRANCH_RULES = {**GRID, **MIX_GRID, **CONSENSUS_MERGES}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def bound(task, answer, model=None):
    data = read(answer)
    if data["binding"] != sha(task) or (model is not None and data["model"] != model):
        raise ValueError(f"Wrong inputs or model at {answer}")
    return data


def identity(k):
    return checkpoint_content_id(ROOT / "assets/models" / MODELS[k])


def prompts(k):
    from v76_items import reserve_questions
    from eval_quick_suite import load_benchmark_rows, render_prompt

    tok = tokenizer(MODELS[k])
    for kind, qs in [("pilot", reserve_questions()[:32]), ("second", read(TRAIN)[32:64])]:
        samples = [[list(prompt_ids(tok, r["question"], False)), s] for r in qs for s in range(42, 46)]
        save(BASE / k / (kind + ".json"), dict(mode="generate", inputs=samples))
    rows = load_benchmark_rows(["MATH-500", "AIME2025"])
    samples = [[tok.encode(render_prompt(tok, r), add_special_tokens=False), 42 + r["sample_index"]] for r in rows]
    assert len(samples) == 620
    save(BASE / k / "eval.json", dict(mode="generate", inputs=samples))


def first_batch(k):
    from v7_batch import gather

    rr = read(DEST / f"{k}_text.json")
    if k in ARCHIVE:
        orig = gather(ARCHIVE[k])
        assert all(r["y"] == s["token_ids"] for r, s in zip(rr, orig, strict=True))
    else:
        src = result(k + "_rollout")
        if k == "deepseek" and src["job"] == "1956":
            # This first rollout predates fingerprinting. Its log specifies the
            # original directory, verified independently in the next scoring job.
            assert src["binding"] == "4c79bee3dbe8f2f9e050dbc1bad0924cf8938270149bd22530576f86d82243d9"
            assert result("deepseek_student")["model"] == identity(k)
        else:
            assert src["model"] == identity(k)
        assert all(r["y"] == s["y"] and s["seed"] == i % 4 + 42 and r["q"] == i // 4
                   for i, (r, s) in enumerate(zip(rr, src["rows"], strict=True)))
    return rr


def rows_for(k, tok, arm=None):
    from dynamic_sv import grade_inbatch_student_rollouts

    step = 2 if arm else 1
    folder = BASE / k / arm if arm else BASE / k
    qs = read(TRAIN)[32 * (step - 1):32 * step]
    if arm:
        meta = bound(folder / "step1.pt", folder / "update1.json")
        samples = bound(BASE / k / "second.json", folder / "second.json", meta["updated_model"])["rows"]
        rr = [dict(q=i // 4, y=r["y"], normal=r["finish"] == "stop" and r["stop"] != "repetition_detected")
              for i, r in enumerate(samples)]
    else:
        rr = first_batch(k)
    assert len(rr) == 128 and Counter(x["q"] for x in rr) == {i: 4 for i in range(32)}
    rows = []
    for i, r in enumerate(rr):
        q = qs[r["q"]]
        p = list(prompt_ids(tok, q["question"], False))
        row = dict(token_ids=r["y"], prompt_token_ids=p, question_id=q["id"], question=q["question"])
        if r["normal"]:
            row["sampled_stop_id"] = r["y"][-1]
        rows.append(row)
    gold = {q["id"]: str(q["answer"]) for q in qs}
    stats = grade_inbatch_student_rollouts(rows, tok, ByteLevelCodec(tok).eos, gold, classify_wrong=True)
    if not arm:
        assert all(s["ok"] == r["sv_student_positive"] and s["normal"] == r["sv_student_normal_eos"]
                   for s, r in zip(rr, rows, strict=True))
        if k not in ARCHIVE:
            initial = read(DEST / f"{k}_rollout.json")["inputs"]
            assert initial == [r["prompt_token_ids"] for r in rows[::4]]
    else:
        assert [[r["prompt_token_ids"], 42 + i % 4] for i, r in enumerate(rows)] == read(BASE / k / "second.json")["inputs"]
    print(k, step, stats, flush=True)
    save(folder / f"grades{step}.json", dict(stats=stats, flags=[
        [r["question_id"], r["sv_student_positive"], r["sv_student_negative"]] for r in rows]))
    return rows, gold


def rewards(rows, *, positive_only=False):
    sizes = Counter(r["question_id"] for r in rows)
    wins = Counter(r["question_id"] for r in rows if r["sv_student_positive"])
    if set(sizes.values()) != {4}:
        raise ValueError("Expected four samples per training question")
    adv = []
    for r in rows:
        good, bad = r["sv_student_positive"], r["sv_student_negative"]
        if good and bad:
            raise ValueError("Conflicting outcome")
        value = 2 * (int(good) - wins[r["question_id"]] / 4) if good or (bad and not positive_only) else 0.
        adv.append(torch.full((len(r["token_ids"]),), value))
    return adv, max(40000, sum(w.numel() for w in adv if w.any()))


def fuse(method, a, b):
    if method in BRANCH_RULES and BRANCH_RULES[method][0] in ("instant", "consensus"):
        # Mix scores in probability space. For consensus the base is the
        # per-action median, not a normalized distribution over the vocabulary.
        base = torch.zeros_like(a) if method == "instant_sum" else fuse("med_sum", a, b)
        value = torch.logaddexp(base.double() + math.log(.9), a.double() + math.log(.1))
        return torch.where(base == a, a, value.to(a.dtype))
    if method in BRANCH_RULES and BRANCH_RULES[method][0] == "med":
        return torch.minimum(a.clamp_min(0), b.clamp_min(0)) + torch.maximum(a.clamp_max(0), b.clamp_max(0))
    if method in BRANCH_RULES:
        return -torch.expm1(-b.abs()) * a
    if method in ("reverse", "pcgrad", "additive"):
        return a - b
    if method == "opsd":
        return b
    raise ValueError(method)


def prepare_grid(k, panel=GRID):
    """Apply a fixed panel on exactly the same verified first batch."""
    folder = BASE / k
    src = torch.load(folder / "sensitivity/step1.pt", weights_only=True, map_location="cpu")
    sig = torch.load(folder / "signals.pt", weights_only=True, map_location="cpu")
    assert src["arm"] == "sensitivity" and src["grades"] == sha(folder / "grades1.json")
    assert src["denominator"] == max(40000, sig["n"])
    for name in panel:
        if name not in BRANCH_RULES:
            raise ValueError(name)
        w = [p + fuse(name, a, b) for p, a, b in zip(sig["pos"], sig["a"], sig["b"], strict=True)]
        if name in MIX_GRID or name in CONSENSUS_MERGES:
            flags = read(folder / "grades1.json")["flags"]
            for (_, good, bad), p, x, y, z in zip(flags, sig["pos"], sig["a"], sig["b"], w, strict=True):
                assert good or not p.any()
                assert bad or (not x.any() and not y.any() and torch.equal(z, p))
                assert not bad or ((z*x >= 0).all() and (z.abs() <= x.abs()).all())
            if name == "exp_sum":
                assert all(torch.equal(x, y) for x, y in zip(w, src["weights"], strict=True))
        packet(k, src["rows"], name, w, src["denominator"], lr=src["lr"])


def filter_only(flags, vanilla, a, b):
    """Apply reference sensitivity on normal mistakes, otherwise copy vanilla."""
    weights = []
    for (_, good, bad), v, x, y in zip(flags, vanilla, a, b, strict=True):
        if good and bad or v.shape != x.shape or v.shape != y.shape:
            raise ValueError("Invalid reference filter inputs")
        if bad and not torch.equal(v, x):
            raise ValueError("Misaligned vanilla and error signals")
        weights.append(fuse("sensitivity", x, y) if bad else v)
    return weights


def prepare_filter(k):
    """Reuse the scored first batch. Do not resample or rerank references."""
    folder = BASE / k
    flags = read(folder / "grades1.json")["flags"]
    v = torch.load(folder / "vanilla/step1.pt", map_location="cpu", weights_only=True)
    s = torch.load(folder / "signals.pt", map_location="cpu", weights_only=True)
    assert v["arm"] == "vanilla" and v["step"] == 1 and v["grades"] == sha(folder / "grades1.json")
    weights = filter_only(flags, v["weights"], s["a"], s["b"])
    full = torch.load(folder / "sensitivity/step1.pt", map_location="cpu", weights_only=True)
    assert full["rows"] == v["rows"] and full["grades"] == v["grades"]
    assert all(torch.equal(w, r) for (_, _, bad), w, r in zip(flags, weights, full["weights"], strict=True) if bad)
    packet(k, v["rows"], "filtered", weights, v["denominator"], lr=v["lr"])


def prepare_projection(k):
    folder = BASE / k
    v = torch.load(folder / "reverse/step1.pt", map_location="cpu", weights_only=True)
    assert v["arm"] == "reverse" and v["step"] == 1 and v["grades"] == sha(folder / "grades1.json")
    packet(k, v["rows"], "pcgrad", v["weights"], v["denominator"], lr=v["lr"])


def add_negative(adv, grpo):
    """Restore the negative part of GRPO, keeping the positive reward exactly once."""
    return [w + g.clamp_max(0.) for w, g in zip(adv, grpo, strict=True)]


def positive_credit(grpo, external):
    """Distilled RL-style geometric weights on positive trajectories only.

    Keep this experiment's outcome scale, valid trajectories and GRPO denominator.
    A missing external action has zero log ratio before geometric centering.
    """
    result = []
    for g, a in zip(grpo, external, strict=True):
        if g.shape != a.shape or not g.numel() or not torch.all(g == g[0]):
            raise ValueError("Expected aligned scores and a constant response reward")
        if g[0] > 0:
            clipped = a.clamp(-math.log(3.), math.log(3.))
            result.append(g * (clipped - clipped.mean()).exp())
        else:
            result.append(g)
    return result


def prepare_credit(k):
    folder = BASE / k
    v, g = [torch.load(folder / a / "step1.pt", map_location="cpu", weights_only=True)
            for a in ["vanilla", "grpo"]]
    assert v["rows"] == g["rows"] and v["grades"] == g["grades"] == sha(folder / "grades1.json")
    packet(k, g["rows"], "credit", positive_credit(g["weights"], v["weights"]), g["denominator"], lr=g["lr"])


def credit_med(flags, reward, external, a, b):
    """Keep the full reward baseline. Add consensus OPD only on verified mistakes."""
    main = positive_credit(reward, external)
    out = []
    for (_, good, bad), m, score, x, y in zip(flags, main, external, a, b, strict=True):
        if good and bad or m.shape != x.shape or x.shape != y.shape:
            raise ValueError("Invalid outcome or action span")
        if not bad and (x.any() or y.any()) or not (good or bad) and m.any():
            raise ValueError("Signal on an ineligible trajectory")
        if bad and (not torch.equal(x, score) or (m > 0).any()):
            raise ValueError("Wrong teacher or outcome")
        if bad:
            correction = fuse("med_sum", x, y)
            correction[-1] = 0.
            out.append(m + correction)
        else:
            out.append(m)
    return out


def prepare_credit_med(k):
    folder = BASE / k
    v, g, s = [torch.load(folder / name, map_location="cpu", weights_only=True)
               for name in ("vanilla/step1.pt", "grpo/step1.pt", "signals.pt")]
    assert v["rows"] == g["rows"] and v["grades"] == g["grades"] == sha(folder / "grades1.json")
    flags = read(folder / "grades1.json")["flags"]
    weights = credit_med(flags, g["weights"], v["weights"], s["a"], s["b"])
    packet(k, v["rows"], "credit_med", weights, max(40000, s["n"]), lr=v["lr"])


def graded_weights(grpo, external, a, b):
    """Retain outcome penalties and add the reverse OPD signal on verified errors."""
    main = positive_credit(grpo, external)
    out = []
    for g, x, y in zip(main, a, b, strict=True):
        if g.shape != x.shape or x.shape != y.shape or ((g > 0).any() and (x.any() or y.any())):
            raise ValueError("Misrouted OPD residual")
        out.append(g + (x - y))
    return out


def gate_packet(k, rows, reward, ext, pos, a, b, n, reward_denom, step=1):
    main = positive_credit(reward, ext)
    wrong = [x-y for x, y in zip(a, b, strict=True)]
    for p, w, g in zip(pos, wrong, main, strict=True):
        assert p.shape == g.shape == w.shape and torch.isfinite(w).all()
        assert not (p.any() and w.any()) and (g > 0).any().item() == p.any().item()
    packet(k, rows, "gate", main, reward_denom, step=step,
           probe=dict(anchor=pos, wrong=wrong, dense_denominator=max(40000, n)))


def prepare_gate(k):
    folder = BASE / k
    v, g, r = [torch.load(folder / a / "step1.pt", map_location="cpu", weights_only=True)
               for a in ["vanilla", "grpo", "reverse"]]
    assert v["rows"] == g["rows"] == r["rows"]
    assert v["grades"] == g["grades"] == r["grades"] == sha(folder / "grades1.json")
    s = torch.load(folder / "signals.pt", map_location="cpu", weights_only=True)
    flags = read(folder / "grades1.json")["flags"]
    for (_, good, bad), p, x, y, w in zip(flags, s["pos"], s["a"], s["b"], r["weights"], strict=True):
        assert (good or not p.any()) and (bad or not x.any() and not y.any())
        assert torch.equal(w, p+(x-y))
    gate_packet(k, v["rows"], g["weights"], v["weights"], s["pos"], s["a"], s["b"], s["n"], g["denominator"])


def prepare_graded(k):
    folder = BASE / k
    v, g, old = [torch.load(folder / a / "step1.pt", map_location="cpu", weights_only=True)
                 for a in ["vanilla", "grpo", "additive"]]
    assert v["rows"] == g["rows"] == old["rows"]
    assert v["grades"] == g["grades"] == old["grades"] == sha(folder / "grades1.json")
    s = torch.load(folder / "signals.pt", map_location="cpu", weights_only=True)
    weights = graded_weights(g["weights"], v["weights"], s["a"], s["b"])
    for w, p, prev in zip(weights, s["pos"], old["weights"], strict=True):
        assert p.any() or torch.equal(w, prev)
    packet(k, v["rows"], "graded", weights, old["denominator"], lr=v["lr"])


def prepare_additive(k):
    folder = BASE / k
    r, g = [torch.load(folder / a / "step1.pt", map_location="cpu", weights_only=True)
            for a in ["reverse", "grpo"]]
    assert r["rows"] == g["rows"] and r["grades"] == g["grades"] == sha(folder / "grades1.json")
    weights = add_negative(r["weights"], g["weights"])
    s = torch.load(folder / "signals.pt", map_location="cpu", weights_only=True)
    for z, u, x, y in zip(weights, g["weights"], s["a"], s["b"], strict=True):
        assert torch.equal(z, u + (x-y))
    packet(k, r["rows"], "additive", weights, r["denominator"], lr=r["lr"])


def prepare_self_only(k):
    """One-step control on exactly the same normal mistakes and common spans."""
    folder = BASE / k
    r = torch.load(folder / "reverse/step1.pt", map_location="cpu", weights_only=True)
    s = torch.load(folder / "signals.pt", map_location="cpu", weights_only=True)
    flags = read(folder / "grades1.json")["flags"]
    assert r["grades"] == sha(folder / "grades1.json")
    for (_, _, bad), b in zip(flags, s["b"], strict=True):
        assert bad or not b.any()
    n_wrong = s["n"] - sum(w.numel() for w in s["pos"] if w.any())
    packet(k, r["rows"], "self_only", s["b"], max(n_wrong, 40000), lr=r["lr"])


def packet(k, rows, arm, adv, denom, step=1, lr=1e-5, probe=None, *, separate_sum=False,
           support=None, support_sources=None, fisher_source=None):
    folder = BASE / k / arm
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"step{step}.pt"
    compact = [{key: r[key] for key in ("prompt_token_ids", "token_ids")} for r in rows]
    assert len(adv) == len(rows) == 128 and denom > 0
    assert all(w.shape == (len(r["token_ids"]),) and torch.isfinite(w).all() for w, r in zip(adv, rows))
    original = [identity(k)]
    if k == "qwen":
        original.append(read(DEST / "qwen_remote.json")["content_id"])
    obj = dict(mode="update", arm=arm, step=step, originals=original, rows=compact, weights=adv,
               denominator=denom, lr=lr, grades=sha((folder if step == 2 else folder.parent) / f"grades{step}.json"))
    if (arm == "u78_fisher") != bool(fisher_source):
        raise ValueError("Wrong outcome trace source")
    if fisher_source:
        obj["fisher_source"] = fisher_source
    if arm in SHARED_ARMS:
        if not support or not support_sources:
            raise ValueError("Missing teacher alternatives")
        obj.update(support=support, support_sources=support_sources)
    elif support is not None or support_sources is not None:
        raise ValueError("Unexpected alternative-action scores")
    if arm == "gate":
        if not probe:
            raise ValueError("Missing teacher-independent reward probe")
        obj.update(probe)
    if separate_sum or arm == "pcgrad" or arm in BRANCH_RULES and arm != "sensitivity":
        flags = read((folder if step == 2 else folder.parent) / f"grades{step}.json")["flags"]
        assert all(good or wrong or not w.any() for (_, good, wrong), w in zip(flags, adv, strict=True))
        obj["positive"] = [good for _, good, _ in flags]
        if separate_sum:
            assert arm.endswith("_sum") and arm not in BRANCH_RULES
            obj["style"], obj["merge"] = arm.removesuffix("_sum"), "sum"
        elif arm in BRANCH_RULES:
            obj["style"], obj["merge"] = BRANCH_RULES[arm]
    if step == 2:
        prev = bound(folder / "step1.pt", folder / "update1.json")
        if arm == "u78_full" and (folder/"reuse.json").exists():
            from v78_full import reuse
            if prev != reuse(k):
                raise ValueError("Unverified reused update")
        else:
            assert prev["arm"] == arm
        assert prev["lr"] == lr
        obj.update(parent=prev["updated_model"], first_grad=prev["gradient_sha256"])
    if path.exists():
        old = torch.load(path, map_location="cpu", weights_only=True)
        verify = obj.copy()
        for key in (["weights", "anchor", "wrong"] if arm == "gate" else ["weights"]):
            assert all(torch.equal(x, y) for x, y in zip(old.pop(key), verify.pop(key), strict=True))
        if arm in SHARED_ARMS:
            previous, current = old.pop("support"), verify.pop("support")
            assert previous.keys() == current.keys()
            for i, item in current.items():
                assert previous[i].keys() == item.keys()
                assert all(torch.equal(previous[i][key], value) for key, value in item.items())
        assert old == verify
    else:
        from steer_opd.resumable_core import atomic_torch
        atomic_torch(path, obj)
    print(k, arm, step, denom, sum(w.numel() for w in adv if w.any()), sha(path)[:12], flush=True)


def prepare_geometry(k, arm="sensitivity"):
    """Keep the independent positive-only backward on the same batch denominator."""
    from steer_opd.resumable_core import atomic_torch
    folder = BASE / k
    source = folder / arm / "step1.pt"
    pos = torch.load(folder / "signals.pt", weights_only=True, map_location="cpu")["pos"]
    atomic_torch(source.with_name("positive.pt"), dict(binding=sha(source), weights=pos))


def archived(k, rows):
    path = CACHE / ("v76_checks/controls/inputs.pt" if k == "qwen" else "transfer/granite/inputs.pt")
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert all(r["token_ids"] == o["token_ids"] and r["prompt_token_ids"] == o["prompt_token_ids"]
               for r, o in zip(rows, data["rows"], strict=True))
    if k == "qwen":
        scores = data["inputs"]
        a = scores["external"]
        b = [2 * avg - x for avg, x in zip(scores["average"], a)]
        vanilla = scores["vanilla"], data["denominators"]["vanilla"]
        pos, n = scores["positive"], data["denominators"]["positive"]
    else:
        scores = data["routed"]
        vanilla = scores["vanilla"]
        pos, n = scores["positive"]
        a = [w - p for w, p in zip(scores["external"][0], pos)]
        b = [w - v for w, v in zip(scores["external"][0], scores["reverse"][0])]
    assert n > 40000 and all(torch.equal(w, p) for w, p in zip(rewards(rows, positive_only=True)[0], pos))
    assert all(r["sv_student_negative"] or not (x.any() or y.any()) for r, x, y in zip(rows, a, b))
    packet(k, rows, "vanilla", *vanilla)
    for arm in ("sensitivity", "reverse"):
        packet(k, rows, arm, [p + fuse(arm, x, y) for p, x, y in zip(pos, a, b)], n)
    torch.save(dict(a=a, b=b, pos=pos, n=n, source=sha(path)), BASE / k / "signals.pt")
    prepare_geometry(k)


def scoring(k, rows, tok, gold, arm=None):
    from steer_opd.training.losses import training_alignment
    from v7 import build_solution_inputs, solution_manifest, load_solutions

    target = BASE / k / arm if arm else BASE / k
    student, teacher = ByteLevelCodec(tok), ByteLevelCodec(tokenizer(TEACHER))
    refs, t, s = {}, {}, {}
    if arm == "peer":
        tasks, info = build_solution_inputs(rows, tok, gold, {}, 4)
        refs = {i: p for i, p, y in tasks}
        wins = {r["question_id"] for r in rows if r["sv_student_positive"]}
        assert set(refs) == {i for i, r in enumerate(rows)
                             if r["sv_student_negative"] and r["question_id"] in wins}
        assert not info["sources"].get("teacher")
        print("peer references", info, flush=True)
    elif arm == "readcap" or arm not in ("vanilla", "credit", "proximal", *TOPD_ARMS, *v77_policy.ARMS):
        meta = solution_manifest("data/opd/dapo_tpass_splits_manifest_v1.json")
        plan = dict(solution_cache=meta, input_data_dir=meta["output_dir"],
                    assets=dict(model_content_ids=dict(teacher=meta["teacher_model_content_id"])),
                    settings=dict(train_batch_size=32, total_steps=1))
        tasks, info = build_solution_inputs(rows, tok, gold, load_solutions(plan, gold), 4, rule="solution_reverse")
        print("references", info, flush=True)
        assert not info["skipped"]
        refs = {i: p for i, p, y in tasks}
    if arm in ("credit", "credit_med", "graded", "gate", *v77_policy.ARMS):
        reward, _ = rewards(rows)
    for i, r in enumerate(rows):
        if arm in v77_policy.ARMS:
            if not v77_policy.selected(arm, reward[i].any(), r["sv_student_negative"]):
                continue
        elif arm in ("credit", "credit_med", "graded", "gate"):
            if not (reward[i][0] > 0 or (arm != "credit" and r["sv_student_negative"])):
                continue
        elif arm not in ALL_ROWS and not r["sv_student_negative"]:
            continue
        y = r["token_ids"]
        plan = training_alignment(y, student, teacher, sampled_stop_id=r.get("sampled_stop_id"))
        p = list(prompt_ids(teacher.tokenizer, r["question"], arm in v77_policy.THINK))
        ids = plan["native_response_ids"]["teacher"]
        assert ids and len(p) + len(ids) + 1 <= 49152
        t[str(i)] = dict(p=p, y=ids)
        s[str(i)] = dict(p=r["prompt_token_ids"], y=y, ref=refs.get(i))
    save(target / "student.json", dict(mode="score", inputs=s))
    save(target / "teacher.json", dict(mode="teacher", inputs=t))
    print("score rows", len(s), "teacher tokens", sum(len(v["y"]) for v in t.values()), flush=True)


def prepare(k, arm=None):
    activate_verl()
    tok = tokenizer(MODELS[k])
    if not arm:
        prompts(k)
    rows, gold = rows_for(k, tok, arm)
    if arm in (None, "grpo"):
        packet(k, rows, "grpo", *rewards(rows), step=2 if arm else 1)
    if arm == "grpo":
        return
    if not arm and k in ARCHIVE:
        archived(k, rows)
    else:
        scoring(k, rows, tok, gold, arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=MODELS)
    parser.add_argument("--arm")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--policy-first", choices=v77_policy.ARMS)
    initial.add_argument("--filter-first", action="store_true")
    initial.add_argument("--grid-first", action="store_true")
    initial.add_argument("--mix-first", action="store_true")
    initial.add_argument("--consensus-merge-first", choices=CONSENSUS_MERGES)
    initial.add_argument("--project-first", action="store_true")
    initial.add_argument("--add-first", action="store_true")
    initial.add_argument("--self-only-first", action="store_true")
    initial.add_argument("--credit-first", action="store_true")
    initial.add_argument("--credit-med-first", action="store_true")
    initial.add_argument("--gate-first", action="store_true")
    initial.add_argument("--graded-first", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for key in args.keys:
        if args.policy_first:
            if args.arm:
                parser.error("First-batch options cannot take --arm")
            v77_policy.first(key, args.policy_first)
        elif args.credit_med_first:
            if args.arm:
                parser.error("First-batch options cannot take --arm")
            prepare_credit_med(key)
        elif args.consensus_merge_first:
            if args.arm:
                parser.error("First-batch options cannot take --arm")
            prepare_grid(key, [args.consensus_merge_first])
        elif args.grid_first or args.mix_first:
            if args.arm:
                parser.error("First-batch options cannot take --arm")
            prepare_grid(key, MIX_GRID if args.mix_first else GRID)
        elif args.gate_first:
            if args.arm:
                parser.error("First-batch options cannot take --arm")
            prepare_gate(key)
        elif args.graded_first:
            if args.arm:
                parser.error("First-batch options cannot take --arm")
            prepare_additive(key)
            prepare_graded(key)
        elif args.filter_first or args.project_first or args.add_first or args.self_only_first or args.credit_first:
            if args.arm:
                parser.error("First-batch options cannot take --arm")
            if args.credit_first:
                prepare_credit(key)
            elif args.self_only_first:
                prepare_self_only(key)
            elif args.add_first:
                prepare_additive(key)
            elif args.filter_first:
                prepare_filter(key)
            else:
                prepare_projection(key)
        else:
            prepare(key, args.arm)
