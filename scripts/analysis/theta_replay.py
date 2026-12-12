"""Measure early/late geometry and compare fixed-prefix scoring with angle budgets."""

import math
import os
from pathlib import Path
import sys
import torch
import numpy as np
from torch.nn.functional import normalize
from theta_probe import OUT, NAME, register
from fork_cases import P1, OUT as FORKS, inputs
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
    prototypes,
    DIAG,
    build_spec,
    OP,
)
from steer_opd.easysteer_static import _CONCEPT_PAIR_ALGOS


def install_probe():
    # Discover this extra algorithm only in the research process and its workers.
    parent = OUT / "plugin"
    meta = parent / "angle_probe-0.1.dist-info"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: angle-probe\nVersion: 0.1\n"
    )
    (meta / "entry_points.txt").write_text(
        "[vllm.general_plugins]\nangle_probe = theta_probe:register\n"
    )
    paths = [str(parent), str(Path(__file__).resolve().parent)]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + [os.getenv("PYTHONPATH", "")])
    register()
    _CONCEPT_PAIR_ALGOS["angle_probe"] = NAME


def conditions(theta):
    return [
        ("raw", OP, 0.0),
        ("axis", OP, 0.2),
        ("scale", OP, 0.2 * theta / (math.pi / 2)),
        ("exact", "angle_probe", 0.2),
        ("weak", OP, 0.02),
        ("repeat", OP, 0.0),
        ("exact2", "angle_probe", 0.2),
    ]


def project(engine, seqs, t, s):
    vals = []
    v = normalize(s - t, dim=0)
    for j in range(0, len(seqs), 12):
        work = []
        for p, answer, seed in seqs[j : j + 12]:
            n = len(answer) if seed == 42 else min(512, len(answer))
            idx = list(range(min(n, 512))) + list(range(512, n, 64))
            work.append((p + answer[: idx[-1]], [len(p) - 1 + x for x in idx]))
        for i, (h, (_, indices)) in enumerate(
            zip(collect(engine, work), work, strict=True)
        ):
            u = normalize(h, dim=-1)
            proj = u @ v
            sim = u @ s
            positions = torch.tensor(indices) - len(seqs[j + i][0]) + 1
            vals.append(
                torch.stack([torch.full_like(proj, j + i), positions, proj, sim], dim=1)
            )
    return torch.cat(vals).numpy()


def labels(engine, group, vectors, op, alpha):
    from vllm import SamplingParams

    prompts, specs = [], []
    for p, pre, tail in group:
        seq = p + pre + tail
        row = dict(id=str(len(prompts)), prompt_token_ids=p, token_ids=pre + tail)
        spec = build_spec(
            row, [True] * len(row["token_ids"]), vectors, operator=op, alpha=alpha
        )
        prompts.append(dict(prompt_token_ids=seq))
        specs.append(spec)
    params = SamplingParams(
        max_tokens=1,
        temperature=0,
        prompt_logprobs=1,
        ignore_eos=True,
        detokenize=False,
        seed=42,
    )
    outs = engine.generate(prompts, params, steering=specs, use_tqdm=False)
    result = []
    for (p, pre, tail), out in zip(group, outs, strict=True):
        assert list(out.prompt_token_ids) == p + pre + tail
        lp = out.prompt_logprobs
        start = len(p) + len(pre)
        values = [float(lp[start + i][token].logprob) for i, token in enumerate(tail)]
        assert all(math.isfinite(x) and x <= 1e-5 for x in values)
        result.append(values)
    return result


def score(engine, group, vectors, theta):
    chunks = []
    limit = engine.llm_engine.vllm_config.scheduler_config.max_num_batched_tokens
    used = 0
    for item in group:
        size = sum(map(len, item))
        assert size <= limit
        if not chunks or size + used > limit:
            chunks.append([])
            used = 0
        chunks[-1].append(item)
        used += size
    return {
        k: [v for chunk in chunks for v in labels(engine, chunk, vectors, op, alpha)]
        for k, op, alpha in conditions(theta)
    }


def main():
    configure_seed(42)
    require_gpu()
    install_probe()
    codec = load_codec(TOKENIZER)
    from unittest.mock import patch
    from steer_opd import easysteer_static

    original = easysteer_static.engine_options

    def research_options(**kwargs):
        options = original(**kwargs)
        options["steer_algorithms"].append(NAME)
        return options

    with patch.object(easysteer_static, "engine_options", research_options):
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
    early = read_json(OUT / "early.json")
    students = read_json(P1 / "student.json")["rows"]
    questions = read_json(DIAG)[:128]
    cases = read_json(FORKS / "cases.json")
    for batch in [-1, 0, 1, 2, 3]:
        dest = OUT / f"batch_{batch}.json"
        if dest.exists():
            raise FileExistsError(dest)
        if batch == -1:
            qs, rows = early["qs"], early["rows"]
            vectors, stats = prototypes(engine, codec, qs, rows, early["refs"])
            torch.save(vectors, OUT / "early_vectors.pt")
        else:
            qs = questions[batch * 32 : batch * 32 + 32]
            rows = students[batch * 128 : batch * 128 + 128]
            vectors = torch.load(
                P1 / f"prototype_{batch}.pt", map_location="cpu", weights_only=True
            )
            stats = read_json(P1 / f"batch_{batch}.json")["stats"]
        t, s = [normalize(v.float(), dim=0) for v in vectors[LAYER]]
        theta = 2 * math.atan2((s - t).norm().item(), (s + t).norm().item())
        print("Batch", batch, len(rows), math.degrees(theta), flush=True)
        prompts = {
            q["id"]: prompt_ids(codec.tokenizer, q["question"], enable_thinking=False)
            for q in qs
        }
        seqs = [
            (prompts[r["id"]], codec.encode_verbatim(r["text"]), r["seed"])
            for r in rows
        ]
        geom = project(engine, seqs, t, s)
        np.save(OUT / f"geometry_{batch}.npy", geom)
        print("Geometry", batch, geom.shape, flush=True)
        selected = [i for i, r in enumerate(rows) if r["seed"] == 42]
        actions = score(
            engine,
            [(seqs[i][0], [], seqs[i][1][:512]) for i in selected],
            vectors,
            theta,
        )
        print("Teacher action scores", batch, len(selected), flush=True)
        forks = {}
        if batch >= 0:
            pairs = []
            keys = []
            for j, r in enumerate(cases):
                if r["batch"] != batch or not r["primary"]:
                    continue
                _, pre, g, b = next(inputs(r, codec.encode_verbatim))
                pairs.extend([(prompts[r["id"]], pre, tail) for tail in (g, b)])
                keys.append(j)
            values = score(engine, pairs, vectors, theta)
            forks = {
                j: {k: v[2 * i : 2 * i + 2] for k, v in values.items()}
                for i, j in enumerate(keys)
            }
        atomic_json(
            dest,
            dict(
                theta=theta,
                stats=stats,
                selected=selected,
                actions=actions,
                forks=forks,
                rows=[dict(id=r["id"], seed=r["seed"]) for r in rows],
            ),
        )
        print("Saved", dest, flush=True)


if __name__ == "__main__":
    main()
