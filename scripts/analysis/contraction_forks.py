"""Replay frozen teacher scores using Step 16 and 24 student prototypes. No training."""

import os
from collections import defaultdict
from hashlib import sha256
from unittest.mock import patch

import torch
from torch.nn.functional import normalize

import fork_teacher
import p1_teacher as teacher
from dynamic_sv import direction_from_batch
from fork_cases import inputs, split_tokens, OUT as FORKS, P1
from p1_pairs import final_integer, rank
from p1_teacher import (
    LAYER,
    TOKENIZER,
    TEACHER,
    CONTEXT,
    load_codec,
    configure_seed,
    require_gpu,
    ROOT,
    create_sleep_engine,
    prompt_ids,
    read_json,
    atomic_json,
    collect,
    DIAG,
    build_spec,
)
from steer_opd.resumable_core import digest

SRC = FORKS.parent / "sphvmf_centroids"
OUT = ROOT / os.getenv(
    "CONTRACTION_PROBE", "outputs/step_6_summary/dapo_v1/contraction_forks"
)
OP = "spherical_contraction"
NAMES = ("s16", "s24", "v16", "v24")
POOLS = ("prefix", "full")
FIXED = 0.35


def get_positive(name):
    d = torch.load(SRC / f"{name}_means.pt", map_location="cpu", weights_only=True)
    values = defaultdict(list)
    for i, r in enumerate(d["index"]):
        if r["label"] == ("teacher" if name == "teacher" else "right"):
            values[r["id"]].append(i)
    return {
        q: {pool: d[pool][idx].float().mean(0) for pool in POOLS}
        for q, idx in values.items()
    }


def fit(excluded):
    means = {k: get_positive(k) for k in ("teacher", "base", "s8", "v8", *NAMES)}
    ids = sorted(set.intersection(*(set(a) for a in means.values())) - excluded)
    assert len(ids) == 49 and not set(ids) & excluded
    stats, models = {}, {}
    for name in ("base", *NAMES):
        stats[name], models[name] = {}, {}
        for pool in POOLS:
            pairs = [[means[name][i][pool], means["teacher"][i][pool]] for i in ids]
            vec, info = direction_from_batch(pairs, layer=LAYER, operator=OP, alpha=1.0)
            t, s = vec[LAYER]
            gap = (normalize(s, dim=0) - normalize(t, dim=0)).norm().item()
            assert info["injected"] and gap > 0
            d0 = gap if name == "base" else stats["base"][pool]["gap"]
            beta = gap**2 / (gap**2 + d0**2)
            stats[name][pool] = dict(info, gap=gap, beta=beta, d0=d0)
            models[name][pool] = (vec, beta)
    return ids, stats, models


def native(name, qs, excluded, codec):
    src = read_json(P1 / "student.json" if name == "s24" else SRC / f"{name}.json")
    labels = read_json(SRC / f"{name}_labels.json")
    assert labels["binding"] == digest(src)
    choices = defaultdict(list)
    for row, label in zip(src["rows"], labels["labels"], strict=True):
        q = row["id"]
        if label != "wrong" or q in excluded:
            continue
        m = final_integer(row["text"])
        if not m or m[1] == qs[q]["answer"]:
            continue
        choices[q].append((row, m))
    out = {}
    enc = codec.encode_verbatim
    for q, items in choices.items():
        r, m = min(items, key=lambda item: rank(q, item[0]["seed"]))
        prefix = r["text"][: m.start(1)]
        good, bad = qs[q]["answer"], m[1]
        a, b = [enc(prefix + x + "}") for x in (good, bad)]
        if enc(r["text"])[: len(b)] != b:
            continue
        pre, g, w = split_tokens(a, b)
        if pre[: len(enc(prefix))] != enc(prefix):
            continue
        out[q] = (
            pre,
            g,
            w,
            dict(
                id=q,
                index=qs[q]["index"],
                seed=r["seed"],
                kind="boxed",
                good=good,
                wrong=bad,
            ),
        )
    return out


def prepare(codec, qs, cases, fit_ids):
    common = []
    for r in cases:
        kind, pre, g, w = next(inputs(r, codec.encode_verbatim))
        assert kind == "branch" and r["question"] == qs[r["id"]]["question"]
        common.append(
            (
                pre,
                g,
                w,
                dict(
                    kind=kind, **{k: r[k] for k in ("id", "index", "seed", "sensitive")}
                ),
            )
        )
    extra = {k: native(k, qs, set(fit_ids), codec) for k in NAMES}
    groups = {}
    for k in NAMES:
        matched = sorted(set(extra[k[0] + "16"]) & set(extra[k[0] + "24"]))
        rows = common + [extra[k][q] for q in matched]
        data = []
        for pre, g, w, meta in rows:
            assert g and w and g[0] != w[0] and meta["id"] not in fit_ids
            p = prompt_ids(
                codec.tokenizer, qs[meta["id"]]["question"], enable_thinking=False
            )
            seq = p + pre
            info = dict(
                meta, pos=len(pre), first=[g[0], w[0]], seq_hash=digest([seq, g, w])
            )
            data.append(((seq, len(p), (g, w)), info))
        groups[k] = data
        print(
            k, len(common), "fixed forks,", len(matched), "native answers", flush=True
        )
    return groups


def chunks(rows, budget):
    used = 0
    for_start = 0
    for i, ((seq, _, (g, b)), meta) in enumerate(rows):
        cost = 2 * len(seq) + len(g) + len(b) if meta["kind"] == "branch" else len(seq)
        assert cost <= budget
        if used + cost > budget:
            yield rows[for_start:i]
            for_start = i
            used = 0
        used += cost
    if used:
        yield rows[for_start:]


def replay(engine, codec, rows, model):
    # Reuse archived forward paths, changing only the steering specification.
    conditions = {
        "raw": (None, 0.0),
        **model,
        **{p + "_fixed": (model[p][0], FIXED) for p in POOLS},
        "repeat": (None, 0.0),
        "full_repeat": model["full"],
    }
    limit = engine.llm_engine.vllm_config.scheduler_config.max_num_batched_tokens
    for chunk in chunks(rows, limit):
        work = [(seq, [len(seq) - 1]) for (seq, _, _), _ in chunk]
        for (_, info), h in zip(chunk, collect(engine, work), strict=True):
            for pool in POOLS:
                t, s = model[pool][0][LAYER]
                axis = normalize(normalize(s, dim=0) - normalize(t, dim=0), dim=0)
                info["z_" + pool] = float(normalize(h[0], dim=0) @ axis)
        first = [(seq, start, [g[0], w[0]]) for (seq, start, (g, w)), _ in chunk]
        spans = [item for item in chunk if item[1]["kind"] == "branch"]
        for mode, (vec, beta) in conditions.items():

            def spec(seq, start, vectors, name, cap, scale=beta):
                if vectors is None:
                    return False
                assert cap is None
                row = dict(
                    id=name, prompt_token_ids=seq[:start], token_ids=seq[start:] + [0]
                )
                return build_spec(
                    row,
                    [True] * len(row["token_ids"]),
                    vectors,
                    operator=OP,
                    alpha=scale,
                )

            with (
                patch.object(teacher, "make_spec", spec),
                patch.object(fork_teacher, "make_spec", spec),
            ):
                scores = teacher.score(engine, codec, first, vec)
                for (_, record), value in zip(chunk, scores, strict=True):
                    record[mode] = dict(first=value)
                if spans:
                    values = fork_teacher.span_scores(
                        engine, [x[0] for x in spans], vec, None
                    )
                    for (_, record), value in zip(spans, values, strict=True):
                        record[mode]["span"] = value
    return [info for _, info in rows]


def main():
    configure_seed(42)
    require_gpu()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "design.json").exists():
        raise FileExistsError(OUT)
    cases = [r for r in read_json(FORKS / "cases.json") if r["primary"]]
    assert len(cases) == len({r["id"] for r in cases}) == 28
    qs = {q["id"]: dict(q, index=i) for i, q in enumerate(read_json(DIAG)[:128])}
    ids, stats, models = fit({r["id"] for r in cases})
    codec = load_codec(TOKENIZER)
    groups = prepare(codec, qs, cases, ids)
    design = dict(
        fit=ids,
        stats=stats,
        fixed=FIXED,
        layer=LAYER,
        operator=OP,
        cases_sha256=sha256((FORKS / "cases.json").read_bytes()).hexdigest(),
        probes={k: [r[1] for r in v] for k, v in groups.items()},
    )
    atomic_json(OUT / "design.json", design)
    engine = create_sleep_engine(
        ROOT / TEACHER,
        codec.support_size,
        max_model_len=CONTEXT,
        tensor_parallel_size=1,
        memory=0.9,
        enforce_eager=True,
        disable_autotune=True,
    )
    cfg = engine.llm_engine.vllm_config
    assert (
        cfg.model_config.logprobs_mode == "raw_logprobs"
        and not cfg.cache_config.enable_prefix_caching
    )
    for name in NAMES:
        results = replay(engine, codec, groups[name], models[name])
        atomic_json(OUT / f"{name}.json", results)
        print(name, "complete", len(results), flush=True)


if __name__ == "__main__":
    main()
