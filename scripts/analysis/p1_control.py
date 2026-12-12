"""Repeat the paired measurements and compare restricting rotations to the first 512 positions."""

from hashlib import sha256
import torch
from p1_student import OUT, DIAG
from p1_teacher import score, numeric_answers
from steer_opd.experiment_runtime import configure_seed
from steer_opd.math_data import prompt_ids
from steer_opd.p0_reference import TOKENIZER, TEACHER, CONTEXT
from steer_opd.p0_screen import load_codec
from steer_opd.resumable_core import ROOT, atomic_json, read_json, require_gpu
from steer_opd.training.sleep_engine import create_sleep_engine


def bounded(call, engine, codec, examples, vectors, cap):
    """Same ordered minibatches for every treatment, within one prefill budget."""
    limit = engine.llm_engine.vllm_config.scheduler_config.max_num_batched_tokens
    groups = []
    oversized = set()
    tokens = 0
    for seq, start, target in examples:
        cost = (
            len(seq)
            if call is score
            else 2 * len(seq)
            + sum(
                len(codec.encode_verbatim(target[k] + "}"))
                for k in ("correct", "wrong")
            )
        )
        if cost > limit:
            if (
                call is score
                or len(seq)
                + max(
                    len(codec.encode_verbatim(target[k] + "}"))
                    for k in ("correct", "wrong")
                )
                > limit
            ):
                raise ValueError((cost, limit))
            oversized.add(len(groups))
        if not groups or tokens + cost > limit:
            tokens = 0
            groups.append([])
        groups[-1].append((seq, start, target))
        tokens += cost
    results = []
    for i, chunk in enumerate(groups):
        extra = {"split": True} if i in oversized else {}
        results.extend(call(engine, codec, chunk, vectors, cap, **extra))
    return results


def run(bounded_batches=False):
    stage = "bounded" if bounded_batches else "control"

    def evaluate(call, *args):
        return bounded(call, *args) if bounded_batches else call(*args)

    configure_seed(42)
    require_gpu()
    codec = load_codec(TOKENIZER)
    digits = [codec.encode(str(d))[0] for d in range(10)]
    eos = codec.vocab["<|im_end|>"]
    questions = read_json(DIAG)[:128]
    student = read_json(OUT / "student.json")
    engine = create_sleep_engine(
        ROOT / TEACHER,
        codec.support_size,
        max_model_len=CONTEXT,
        tensor_parallel_size=1,
        memory=0.9,
        enforce_eager=True,
        disable_autotune=True,
    )
    for batch in range(4):
        dest = OUT / f"{stage}_{batch}.json"
        if dest.exists():
            raise FileExistsError(dest)
        record = read_json(OUT / f"batch_{batch}.json")
        vectors = torch.load(
            OUT / f"prototype_{batch}.pt", map_location="cpu", weights_only=True
        )
        qs = questions[batch * 32 : (batch + 1) * 32]
        prompts = {
            q["id"]: prompt_ids(codec.tokenizer, q["question"], enable_thinking=False)
            for q in qs
        }
        responses = {
            (r["id"], r["seed"]): codec.encode_verbatim(r["text"])
            for r in student["rows"]
            if r["id"] in prompts
        }

        def context(e):
            pre = responses[e["id"], e["seed"]][: e["pos"]]
            assert sha256(codec.bytes(pre)).hexdigest() == e["prefix_hash"]
            p = prompts[e["id"]]
            return p + pre, len(p)

        probes, real = record["probes"], record["natural"]
        xs = [
            (
                *context(e),
                digits
                if "digit" in e
                else [eos, e.get("next_id", codec.encode("\n\n")[0])],
            )
            for e in probes
        ]
        actual = [(*context(e), e) for e in real]
        # Stress test the same answer options before the original final box.
        # Cut at the last paragraph boundary in a short window, otherwise skip.
        forced = []
        for seq, start, e in actual:
            for t in (256, 1024, 2304):
                if e["pos"] <= t:
                    continue
                partial = codec.bytes(seq[start : start + t]).decode(errors="ignore")
                body, sep, _ = partial.rpartition("\n\n")
                if (
                    not sep
                    or len(codec.encode_verbatim(body)) < t - 192
                    or r"\boxed" in body
                ):
                    continue
                pre = body + "\n\n### Final Answer\n\n$$\n" + r"\boxed{"
                tokens = codec.encode_verbatim(pre)
                if any(
                    tokens + codec.encode_verbatim(x + "}")
                    != codec.encode_verbatim(pre + x + "}")
                    for x in (e["correct"], e["wrong"])
                ):
                    continue
                item = dict(
                    id=e["id"],
                    seed=e["seed"],
                    batch=batch,
                    correct=e["correct"],
                    wrong=e["wrong"],
                    observed=e["observed"],
                    kind=e["kind"],
                    pos=len(tokens),
                    cut=t,
                    prefix_hash=sha256(pre.encode()).hexdigest(),
                    context=pre[-100:],
                )
                forced.append((seq[:start] + tokens, start, item))
        results = {}
        print("Batch", batch, len(xs), len(actual), len(forced), flush=True)
        for name, sv, cap in [
            ("vanilla", None, None),
            ("prefix", vectors, 512),
            ("sph", vectors, None),
            *([("repeat", None, None)] if bounded_batches else []),
        ]:
            results[name] = dict(
                probes=evaluate(score, engine, codec, xs, sv, cap),
                natural=evaluate(numeric_answers, engine, codec, actual, sv, cap),
                forced=evaluate(numeric_answers, engine, codec, forced, sv, cap),
            )
            print("Done", batch, name, flush=True)
        atomic_json(
            dest,
            dict(
                binding=record["binding"],
                forced=[x[2] for x in forced],
                results=results,
            ),
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bounded", action="store_true")
    run(parser.parse_args().bounded)
