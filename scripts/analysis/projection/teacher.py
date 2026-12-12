"""Score five frozen teacher conditions. No student gradient here."""

import sys
import time
from collections import defaultdict

import numpy as np
import p1_teacher as api
import torch
from axes import NAME, apply_axis, directions, gate, install, unit
from study import ARMS, OUT, A, digest, lock_json, read_json
from theta_replay import labels

from steer_opd.resumable_core import atomic_json, atomic_torch


def load(name):
    return torch.load(OUT / name, map_location="cpu", weights_only=True)


def history(engine, codec):
    src = [read_json(OUT / (k + "_positive.json")) for k in ("base", "s16")]
    spec = dict(
        model=api.TEACHER,
        layer=35,
        cap=512,
        step=16,
        questions=digest(A),
        answers=digest(src),
        inputs=[digest(read_json(OUT / (k + "_input.json"))) for k in ("base", "s16")],
    )
    path = OUT / "history.pt"
    if path.exists():
        saved = load(path)
        assert saved["spec"] == spec
        return saved["p"]
    hist = []
    qs = {q["id"]: q["question"] for q in A}
    for rows in src:
        work = []
        for r in rows:
            p = api.prompt_text(codec.tokenizer, qs[r["id"]], enable_thinking=False)
            a = api.encode_answer(codec.tokenizer, p, r["text"], api.CONTEXT - 1)
            i = len(a["prompt_ids"])
            tokens = a["input_ids"][: i + 512]
            work.append((tokens, list(range(i, len(tokens)))))
        means = defaultdict(list)
        for i in range(0, len(rows), 32):
            for rec, h in zip(
                rows[i : i + 32], api.collect(engine, work[i : i + 32]), strict=True
            ):
                means[rec["id"]].append(h.mean(0))
        hist.append({k: torch.stack(v).mean(0) for k, v in means.items()})
    ids = sorted(hist[0].keys() & hist[1].keys())
    p = None
    if ids:
        t0, t1 = [unit(torch.stack([d[k] for k in ids]).mean(0)) for d in hist]
        p = t1 - t0
    info = dict(
        spec=spec,
        ids=ids,
        p_norm=float(p.norm()) if ids else 0,
        lengths=[[r["length"] for r in rows if r["id"] in ids] for rows in src],
    )
    atomic_torch(path, dict(**info, p=p, hist=hist))
    atomic_json(OUT / "history.json", info)
    print("history", len(ids), info["p_norm"], flush=True)
    return p


def fit(engine, codec, plan, name, p):
    path = OUT / (name + "_axes.pt")
    binding = digest(
        [
            "fp32_chord_v2",
            plan["source"],
            plan["refs"],
            plan["rows"],
            None if p is None else p.tolist(),
        ]
    )
    if path.exists():
        axes = load(path)
        assert axes["binding"] == binding
        return axes
    v, stats = api.prototypes(
        engine, codec, plan["questions"], plan["rows"], plan["refs"]
    )
    # Reproduce the production worker's BF16 prototype payloads. Compute g
    # exactly as in its CUDA transform, then keep all chords in FP32.
    t, s = [x.bfloat16().float() for x in v[35]]
    v = {35: (t, s)}
    g = (unit(t.cuda()) - unit(s.cuda())).cpu()
    r, z, event = directions(g, p)
    info = dict(
        stats=stats,
        history=event,
        fallback=plan["fallback"],
        g=float(g.norm()),
        r=float(r.norm()),
        random=float(z.norm()),
        cos_pg=float(unit(p) @ unit(g)) if p is not None else None,
        orth_error=float(r @ unit(p)) if p is not None else None,
    )
    axes = dict(
        binding=binding,
        v=v,
        d=dict(raw=g * 0, orig=g, project=r, weak=g, random=z),
        info=info,
    )
    atomic_torch(path, axes)
    atomic_json(OUT / (name + "_geometry.json"), info)
    print("axes", info, flush=True)
    return axes


def config(axes, arm, alpha=0.2):
    if arm in ("project", "random", "check"):
        d = axes["d"]["orig" if arm == "check" else arm]
        return {35: (d, torch.zeros_like(d))}, NAME, alpha
    return axes["v"], api.OP, 0 if arm == "raw" else alpha


def score(engine, group, cfg):
    result = []
    buf = []
    used = 0
    limit = engine.llm_engine.vllm_config.scheduler_config.max_num_batched_tokens
    for item in group:
        n = sum(map(len, item))
        if buf and (used + n > limit or len(buf) >= 96):
            result.extend(labels(engine, buf, *cfg))
            used = 0
            buf = []
        used += n
        buf.append(item)
    if buf:
        result.extend(labels(engine, buf, *cfg))
    return result


def score_rows(engine, items, cfg):
    return [
        torch.tensor(x)
        for x in score(engine, [(r["p"], [], r["tail"]) for r in items], cfg)
    ]


def avg_shift(item, lp, raw):
    def align(v):
        u = torch.segment_reduce(v[: int(item["tl"].sum())], "mean", lengths=item["tl"])
        return torch.repeat_interleave(u, item["sl"])

    return (align(lp) - align(raw)).abs()[item["mask"][: int(item["sl"].sum())]]


def shift(items, lps, raw):
    return float(
        np.mean(
            [
                float(avg_shift(i, current, r).mean())
                for i, current, r in zip(items, lps, raw, strict=True)
            ]
        )
    )


def calibrate(engine, axes):
    items = load("cal.pt")
    cal = OUT / "cal.json"
    if cal.exists():
        data = read_json(cal)
        assert data["binding"] == axes["binding"]
        return data["alpha"]
    raw = score_rows(engine, items, config(axes, "raw"))
    orig = score_rows(engine, items, config(axes, "orig"))
    test = score_rows(engine, items[:1], config(axes, "check"))
    ref = score_rows(engine, items[:1], config(axes, "orig"))
    err = float((test[0] - ref[0]).abs().mean())
    print("same-axis plugin verification", err, flush=True)
    assert err < 1e-6, "the same direction must reproduce the original plugin"
    project = score_rows(engine, items, config(axes, "project"))
    target = shift(items, project, raw)
    trials = [(0.2, shift(items, orig, raw))]
    assert trials[0][1] > 0
    lo, hi = 0.0, 0.2
    for _ in range(10):
        a, m = trials[-1]
        if m > target:
            hi = a
        else:
            lo = a
        a = (hi + lo) / 2
        if abs(a - trials[-1][0]) < 1e-6:
            break
        trials.append(
            (a, shift(items, score_rows(engine, items, config(axes, "weak", a)), raw))
        )
        if abs(trials[-1][1] - target) < 0.01 * target:
            break
    alpha = min(trials, key=lambda x: abs(x[1] - target))[0]
    print("calibration", target, trials, alpha, flush=True)
    atomic_json(
        cal,
        dict(
            binding=axes["binding"],
            alpha=alpha,
            mean_abs=target,
            trials=trials,
            err=err,
        ),
    )
    return alpha


def profiles(engine, axes, items, weak):
    path = OUT / "profiles.pt"
    if path.exists():
        return
    p = load("history.pt")["p"]
    records = []
    for i in items:
        start = len(i["p"]) - 1
        seq = i["p"] + i["tail"][:-1]
        (h,) = api.collect(engine, [(seq, list(range(start, len(seq))))])
        m = i["mask"][: int(i["sl"].sum())].float()
        valid = torch.repeat_interleave(
            torch.segment_reduce(m, "max", lengths=i["sl"]), i["tl"]
        ).bool()
        h = h[: len(valid)].cuda().bfloat16()
        x = unit(h.float())
        row = dict(valid=valid, id=i["id"])
        for arm, d in axes["d"].items():
            w = gate(h, d).flatten()
            y = unit(apply_axis(h, d, weak if arm == "weak" else 0.2).float())
            delta = y - x
            deg = torch.rad2deg(2 * torch.asin((delta.norm(dim=1) / 2).clamp(0, 1)))
            move = delta @ unit(p).cuda() if p is not None else torch.zeros_like(deg)
            row[arm] = dict(w=w.cpu(), deg=deg.cpu(), move=move.cpu())
        records.append(row)
    atomic_torch(path, records)
    print("profiled", sum(int(r["valid"].sum()) for r in records), flush=True)


def diagnostic(engine, axes, weak):
    items = load("test.pt")
    cases = read_json(OUT / "cases.json")
    tasks = [
        (p, pre, end)
        for c in cases["cases"]
        for p, pre, a, b in [c["t"]]
        for end in [a, b]
    ]
    for arm in ARMS:
        cfg = config(axes, arm, weak if arm == "weak" else 0.2)
        path = OUT / ("heldout_" + arm + ".pt")
        if not path.exists():
            atomic_torch(path, score_rows(engine, items, cfg))
        print(time.ctime(), "heldout", arm, flush=True)
        path = OUT / ("teacher_" + arm + ".json")
        if not path.exists():
            lps = score(engine, tasks, cfg)
            pairs = [
                dict(first=a[0] - b[0], full=sum(a) - sum(b))
                for a, b in zip(lps[::2], lps[1::2], strict=True)
            ]
            atomic_json(path, dict(binding=digest(cases), pairs=pairs))
        print(time.ctime(), "forks", arm, flush=True)
    profiles(engine, axes, items, weak)


def extra_diagnostic(engine, axes, weak):
    base = read_json(OUT / "cases.json")
    extra = read_json(OUT / "extra.json")
    merged = dict(base, cases=base["cases"] + extra["cases"])
    lock_json("all_cases.json", merged)
    tasks = [
        (p, pre, end)
        for c in extra["cases"]
        for p, pre, a, b in [c["t"]]
        for end in [a, b]
    ]
    for arm in ARMS:
        old = read_json(OUT / ("teacher_" + arm + ".json"))
        assert old["binding"] == digest(base)
        cfg = config(axes, arm, weak if arm == "weak" else 0.2)
        lps = score(engine, tasks, cfg)
        pairs = [
            dict(first=a[0] - b[0], full=sum(a) - sum(b))
            for a, b in zip(lps[::2], lps[1::2], strict=True)
        ]
        atomic_json(
            OUT / ("all_teacher_" + arm + ".json"),
            dict(binding=digest(merged), pairs=old["pairs"] + pairs),
        )
        print("extended", arm, len(pairs), flush=True)
    # A second read in the same process measures variation without changing vectors.
    pair = config(axes, "raw")
    again = score(engine, tasks, pair)
    vals = [sum(a) - sum(b) for a, b in zip(again[::2], again[1::2], strict=True)]
    before = read_json(OUT / "all_teacher_raw.json")["pairs"][-len(vals) :]
    drift = np.abs(np.array(vals) - [r["full"] for r in before])
    atomic_json(
        OUT / "repeat.json",
        dict(n=len(vals), mean=float(drift.mean()), maximum=float(drift.max())),
    )


def main(name):
    api.configure_seed(42)
    api.require_gpu()
    torch.set_num_threads(3)
    install(OUT)
    codec = api.load_codec(api.TOKENIZER)
    from unittest.mock import patch

    from steer_opd import easysteer_static

    original = easysteer_static.engine_options

    def options(**kwargs):
        opts = original(**kwargs)
        opts["steer_algorithms"].append(NAME)
        opts["steer_vector_dtype"] = "float32"
        return opts

    with patch.object(easysteer_static, "engine_options", options):
        engine = api.create_sleep_engine(
            api.ROOT / api.TEACHER,
            codec.support_size,
            max_model_len=api.CONTEXT,
            tensor_parallel_size=1,
            memory=0.90,
            enforce_eager=True,
            disable_autotune=True,
        )
    cfg = engine.llm_engine.vllm_config
    assert (
        cfg.model_config.logprobs_mode == "raw_logprobs"
        and not cfg.cache_config.enable_prefix_caching
    )
    p = history(engine, codec)
    if name == "extra":
        axes = fit(engine, codec, load("train17_plan.pt"), "train17", p)
        extra_diagnostic(engine, axes, calibrate(engine, axes))
        return
    plan = load(name + "_plan.pt")
    axes = fit(engine, codec, plan, name, p)
    weak = calibrate(engine, axes) if name == "train17" else None
    if name == "train17":
        diagnostic(engine, axes, weak)
    for arm in ARMS if name == "train17" else [name.split("_")[1]]:
        path = OUT / (name + "_" + arm + ".pt")
        if path.exists():
            continue
        cfg = config(axes, arm, weak if arm == "weak" else 0.2)
        values = score_rows(engine, plan["items"], cfg)
        atomic_torch(
            path,
            dict(
                source=plan["source"],
                scores=values,
                alignments=[i["alignment"] for i in plan["items"]],
                alpha=cfg[2],
            ),
        )
        print(
            time.ctime(),
            "training labels",
            name,
            arm,
            sum(map(len, values)),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])
