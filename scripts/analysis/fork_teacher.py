"""Paired frozen 35B scoring at pre-annotated reasoning forks."""

from hashlib import sha256
import math
import torch
from torch.nn.functional import normalize
from vllm import SamplingParams
from fork_cases import P1, OUT, inputs
from p1_teacher import (
    make_spec,
    score,
    collect,
    LAYER,
    ALPHA,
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
)


def span_scores(engine, group, sv, cap):
    prompts, specs, indices = [], [], []
    for seq, start, (g, b) in group:
        for tail in (g, b):
            full = seq + tail
            prompts.append(dict(prompt_token_ids=full))
            indices.append((len(seq), tail))
            specs.append(make_spec(full[:-1], start, sv, str(len(prompts)), cap))
    params = SamplingParams(
        max_tokens=1,
        temperature=0,
        prompt_logprobs=1,
        ignore_eos=True,
        detokenize=False,
        seed=42,
    )
    outs = engine.generate(prompts, params, steering=specs, use_tqdm=False)
    results = []
    for prompt, (idx, tail), out in zip(prompts, indices, outs, strict=True):
        assert list(out.prompt_token_ids) == prompt["prompt_token_ids"]
        values = [
            float(out.prompt_logprobs[idx + i][tid].logprob)
            for i, tid in enumerate(tail)
        ]
        assert all(math.isfinite(x) and x <= 1e-5 for x in values)
        results.append(values)
    return list(zip(results[::2], results[1::2], strict=True))


def main():
    configure_seed(42)
    require_gpu()
    source = OUT / "cases.json"
    binding = sha256(source.read_bytes()).hexdigest()
    rows = read_json(source)
    codec = load_codec(TOKENIZER)
    batches = []
    for batch in range(4):
        group = []
        keys = []
        for j, r in enumerate(rows):
            if r["batch"] != batch:
                continue
            p = prompt_ids(codec.tokenizer, r["question"], enable_thinking=False)
            for name, pre, g, b in inputs(r, codec.encode_verbatim):
                group.append((p + pre, len(p), (g, b)))
                keys.append((j, name))
        batches.append((group, keys))
    print("Verified", binding, flush=True)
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
    budget = cfg.scheduler_config.max_num_batched_tokens
    for batch, (group, keys) in enumerate(batches):
        dest = OUT / f"teacher_{batch}.json"
        if dest.exists():
            raise FileExistsError(dest)
        vectors = torch.load(
            P1 / f"prototype_{batch}.pt", weights_only=True, map_location="cpu"
        )
        mt, ms = vectors[LAYER]
        d = normalize(ms.float(), dim=0) - normalize(mt.float(), dim=0)
        records = []
        for (seq, start, (g, b)), (j, name) in zip(group, keys, strict=True):
            records.append(
                dict(
                    j=j,
                    kind=name,
                    pos=len(seq) - start,
                    tokens=[len(g), len(b)],
                    first=[
                        codec.bytes([t]).decode(errors="replace") for t in (g[0], b[0])
                    ],
                )
            )
        # No chunked prefill inside a group, same boundaries for all conditions.
        chunks = []
        total = 0
        for i, (seq, start, (g, b)) in enumerate(group):
            cost = 2 * len(seq) + len(g) + len(b)
            assert cost <= budget
            if not chunks or total + cost > budget:
                chunks.append([])
                total = 0
            chunks[-1].append(i)
            total += cost
        for chunk in chunks:
            work = [(group[i][0], [len(group[i][0]) - 1]) for i in chunk]
            for i, h in zip(chunk, collect(engine, work), strict=True):
                proj = (normalize(h[0], dim=0) @ d).item()
                gate = max(0, math.tanh(-15 * proj))
                records[i].update(
                    weight=gate,
                    degrees=math.degrees(math.acos(proj / d.norm().item()))
                    * gate
                    * ALPHA,
                )
        for mode, sv, cap in [
            ("raw", None, None),
            ("prefix", vectors, 512),
            ("full", vectors, None),
            ("repeat", None, None),
            ("full2", vectors, None),
        ]:
            for chunk in chunks:
                one = [
                    (group[i][0], group[i][1], [t[0] for t in group[i][2]])
                    for i in chunk
                ]
                for i, val in zip(
                    chunk, score(engine, codec, one, sv, cap), strict=True
                ):
                    records[i][mode] = val
            idx = [i for i, k in enumerate(keys) if k[1] == "branch"]
            for i, val in zip(
                idx, span_scores(engine, [group[i] for i in idx], sv, cap), strict=True
            ):
                records[i][mode + "_span"] = val
            print(batch, mode, len(records), flush=True)
        atomic_json(dest, dict(binding=binding, records=records))


if __name__ == "__main__":
    main()
