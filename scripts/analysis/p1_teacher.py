"""Compare frozen and SphVMF teacher on identical DAPO prefixes. No weight updates."""

from collections import defaultdict
from hashlib import sha256
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from dynamic_sv import direction_from_batch
from p1_student import OUT, DIAG
from p1_pairs import band
from steer_opd.easysteer_extraction import capture_budgets
from steer_opd.easysteer_static import build_spec
from steer_opd.experiment_runtime import configure_seed
from steer_opd.extraction import encode_answer
from steer_opd.math_data import prompt_text, prompt_ids
from steer_opd.p0_reference import TOKENIZER, TEACHER, CONTEXT
from steer_opd.p0_screen import load_codec
from steer_opd.resumable_core import (
    ROOT,
    atomic_json,
    atomic_torch,
    digest,
    read_json,
    require_gpu,
)
from steer_opd.training.sleep_engine import create_sleep_engine

LAYER = 35
OP = "spherical_vmf_axis"
ALPHA = 0.2


def collect(engine, work):
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    sched = engine.llm_engine.vllm_config.scheduler_config
    hidden = read_json(ROOT / TEACHER / "config.json")["text_config"]["hidden_size"]
    budget = capture_budgets(
        sum(len(idx) for _, idx in work), hidden, 1, sched.max_num_batched_tokens
    )
    res = capture(
        engine,
        [{"prompt_token_ids": seq} for seq, _ in work],
        per_prompt_selects=[SelectSpec(prompt_positions=idx) for _, idx in work],
        layers=[LAYER],
        steering=False,
        max_tokens=1,
        seed=42,
        **budget,
    )
    for i, (seq, idx) in enumerate(work):
        assert (
            list(res.outputs[i].prompt_token_ids) == seq
            and res.sample_positions(i) == idx
        )
        h = res.sample(i)[LAYER].detach().cpu().float()
        assert h.shape == (len(idx), hidden) and torch.isfinite(h).all()
        yield h


def prototypes(engine, codec, questions, rows, refs):
    work, keys = [], []
    for q in questions:
        qid = q["id"]
        positive = [r["text"] for r in rows if r["id"] == qid and r["positive"]]
        if not positive or not refs[qid]["positive"]:
            continue
        p = prompt_text(codec.tokenizer, q["question"], enable_thinking=False)
        for text in [*positive, refs[qid]["text"]]:
            enc = encode_answer(codec.tokenizer, p, text, CONTEXT - 1)
            start = len(enc["prompt_ids"])
            seq = enc["input_ids"][: start + 512]
            work.append((seq, list(range(start, len(seq)))))
            keys.append(qid)
    means = defaultdict(list)
    for key, h in zip(keys, collect(engine, work), strict=True):
        means[key].append(h.mean(0))
    vectors, stats = direction_from_batch(
        list(means.values()), layer=LAYER, operator=OP, alpha=ALPHA
    )
    assert stats["injected"]
    print("Prototype", stats, flush=True)
    return vectors, dict(stats, fit_ids=list(means))


def gate_profile(engine, vectors, prompts, responses, questions, events):
    """Measure pre-steering L35 geometry, with every 64th position on seed 42."""
    mt, ms = vectors[LAYER]
    diff = F.normalize(ms, dim=0) - F.normalize(mt, dim=0)
    selected = defaultdict(set)
    for e in events:
        selected[e["id"], e["seed"]].add(e["pos"])
    grids = {}
    for q in questions:
        key = (q["id"], 42)
        grids[key] = set(range(0, len(responses[key]), 64))
        selected[key].update(grids[key])
    work = []
    for (qid, seed), idx in selected.items():
        start = len(prompts[qid]) - 1
        seq = prompts[qid] + responses[qid, seed][: max(idx)]
        work.append((seq, [start + t for t in sorted(idx)]))
    rows = []
    for (key, idx), h in zip(selected.items(), collect(engine, work), strict=True):
        proj = F.normalize(h, dim=1) @ diff
        weight = torch.tanh(-15 * proj).clamp_min(0)
        angle = (
            torch.rad2deg(torch.acos((proj / diff.norm()).clamp(-1, 1)))
            * weight
            * ALPHA
        )
        for pos, w, a in zip(sorted(idx), weight.tolist(), angle.tolist(), strict=True):
            rows.append(
                dict(
                    id=key[0],
                    seed=key[1],
                    pos=pos,
                    band=band(pos),
                    grid=pos in grids.get(key, ()),
                    weight=w,
                    degrees=a,
                )
            )
    return rows


def make_spec(seq, start, vectors, name, cap=None):
    if not vectors:
        return False
    # Number of predictions is the response prefix length plus the next decision.
    row = dict(id=name, prompt_token_ids=seq[:start], token_ids=seq[start:] + [0])
    return build_spec(
        row,
        [cap is None or t < cap for t in range(len(row["token_ids"]))],
        vectors,
        operator=OP,
        alpha=ALPHA,
    )


def score(engine, codec, inputs, vectors, cap=None):
    """Gather raw next-token probabilities in one shared forward per decision."""
    from vllm import SamplingParams

    params, specs, prompts = [], [], []
    for i, (seq, start, targets) in enumerate(inputs):
        assert 0 < start <= len(seq) < CONTEXT and len(set(targets)) == len(targets)
        assert max(targets) < codec.support_size
        params.append(
            SamplingParams(
                max_tokens=1,
                temperature=0,
                logprob_token_ids=targets,
                logprobs=len(targets),
                ignore_eos=True,
                detokenize=False,
                seed=42,
            )
        )
        specs.append(make_spec(seq, start, vectors, str(i), cap))
        prompts.append(dict(prompt_token_ids=seq))
    outputs = engine.generate(prompts, params, steering=specs, use_tqdm=False)
    result = []
    for out, (seq, start, targets) in zip(outputs, inputs, strict=True):
        assert list(out.prompt_token_ids) == seq
        (pred,) = out.outputs
        (lp,) = pred.logprobs
        values = [float(lp[t].logprob) for t in targets]
        assert all(math.isfinite(x) and x <= 1e-5 for x in values)
        result.append(values)
    return result


def numeric_answers(engine, codec, examples, vectors, cap=None, *, split=False):
    """Sum all token log probabilities of a proposed integer and closing brace."""
    from vllm import SamplingParams

    if not examples:
        return []
    prompts, specs, target_ranges = [], [], []
    for seq, start, e in examples:
        for x in [e["correct"], e["wrong"]]:
            suffix = codec.encode_verbatim(x + "}")
            full = seq + suffix
            prompts.append(dict(prompt_token_ids=full))
            specs.append(make_spec(full[:-1], start, vectors, str(len(prompts)), cap))
            target_ranges.append((len(seq), suffix))
    result = []
    params = SamplingParams(
        max_tokens=1,
        temperature=0,
        prompt_logprobs=1,
        ignore_eos=True,
        detokenize=False,
        seed=42,
    )
    if split:
        outputs = [
            engine.generate([p], params, steering=[spec], use_tqdm=False)[0]
            for p, spec in zip(prompts, specs, strict=True)
        ]
    else:
        outputs = engine.generate(prompts, params, steering=specs, use_tqdm=False)
    for prompt, out, (p, ids) in zip(prompts, outputs, target_ranges, strict=True):
        assert list(out.prompt_token_ids) == prompt["prompt_token_ids"]
        lp = out.prompt_logprobs
        assert len(lp) == p + len(ids)
        values = [float(lp[p + i][tid].logprob) for i, tid in enumerate(ids)]
        assert all(math.isfinite(x) and x <= 1e-5 for x in values)
        result.append(values)
    return [[a, b] for a, b in zip(result[::2], result[1::2], strict=True)]


def run():
    configure_seed(42)
    require_gpu()
    student = read_json(OUT / "student.json")
    refs = read_json(OUT / "refs.json")
    flags = read_json(OUT / "positive.json")
    pairs = read_json(OUT / "pairs.json")
    assert flags["binding"] == pairs["binding"] == digest(student)
    questions = read_json(DIAG)[:128]
    for r, f in zip(student["rows"], flags["flags"], strict=True):
        r["positive"] = f
    codec = load_codec(TOKENIZER)
    digits = [codec.encode(str(d))[0] for d in range(10)]
    eos = codec.vocab["<|im_end|>"]
    assert eos in codec.eos
    binding = digest(
        [
            pairs,
            flags,
            refs,
            questions,
            OP,
            LAYER,
            ALPHA,
            sha256(Path(__file__).read_bytes()).hexdigest(),
        ]
    )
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
    for batch in range(4):
        dest = OUT / f"batch_{batch}.json"
        if dest.exists():
            assert read_json(dest)["binding"] == binding
            continue
        qs = questions[batch * 32 : (batch + 1) * 32]
        prompts = {
            q["id"]: prompt_ids(codec.tokenizer, q["question"], enable_thinking=False)
            for q in qs
        }
        rows = [r for r in student["rows"] if r["id"] in prompts]
        answers = {(r["id"], r["seed"]): codec.encode_verbatim(r["text"]) for r in rows}
        assert len(answers) == 128
        vectors, stats = prototypes(engine, codec, qs, rows, refs)
        atomic_torch(OUT / f"prototype_{batch}.pt", vectors)
        probes = [e for e in pairs["probes"] if e["batch"] == batch]
        natural = [e for e in pairs["natural"] if e["batch"] == batch]

        def context(e):
            pre = answers[e["id"], e["seed"]][: e["pos"]]
            assert sha256(codec.bytes(pre)).hexdigest() == e["prefix_hash"]
            p = prompts[e["id"]]
            return p + pre, len(p)

        inputs = []
        for e in probes:
            targets = (
                digits
                if "digit" in e
                else [eos, e.get("next_id", codec.encode("\n\n")[0])]
            )
            inputs.append((*context(e), targets))
        examples = [(*context(e), e) for e in natural]
        print(
            "Scoring",
            batch,
            len(inputs),
            len(examples),
            sum(len(x[0]) for x in inputs),
            flush=True,
        )
        check = inputs[:8]
        a = score(engine, codec, check, None)
        b = score(engine, codec, check, None)
        noise = max(
            abs(x - y) for first, second in zip(a, b) for x, y in zip(first, second)
        )
        print("Repeat vanilla max error", noise, flush=True)
        for name, sv in [("vanilla", None), ("sph", vectors)]:
            values = score(engine, codec, inputs, sv)
            for e, v in zip(probes, values, strict=True):
                e[name] = v
            values = numeric_answers(engine, codec, examples, sv)
            for e, v in zip(natural, values, strict=True):
                e[name] = v
            print("Done", batch, name, flush=True)
        gates = gate_profile(engine, vectors, prompts, answers, qs, probes + natural)
        atomic_json(
            dest,
            dict(
                binding=binding,
                stats=stats,
                repeat_max=noise,
                probes=probes,
                natural=natural,
                gates=gates,
            ),
        )
        print("Saved", dest, flush=True)


if __name__ == "__main__":
    run()
