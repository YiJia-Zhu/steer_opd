"""Grade matched DAPO samples and capture unsteered L35 means for each answer."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import argparse

from centroid_sample import OUT, export
from p1_student import DIAG, OUT as P1
from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.generation_policy import student_sampling
from steer_opd.resumable_core import (
    ROOT,
    atomic_json,
    atomic_torch,
    digest,
    read_json,
    require_gpu,
)

NAMES = ("base", "v8", "s8", "v16", "s16", "v24", "s24")


def samples(name):
    path = OUT / f"{name}.json"
    if name == "s24" and not path.exists():
        path = P1 / "student.json"
    return read_json(path)


def classify(row, gold):
    from steer_opd.sft_baseline import final_boxed_answer
    from steer_opd.training.p0_protocol import graded_correct

    if row["finish"] != "stop" or row.get("stop_reason") == "repetition_detected":
        return "unfinished"
    if final_boxed_answer(row["text"]) is None:
        return "no_box"
    # The pinned verifier prints worker failures and returns the same score as a wrong answer.
    with redirect_stdout(StringIO()) as messages:
        correct = graded_correct(row["text"], gold)
    if "Error in math_verify" in messages.getvalue():
        raise RuntimeError(messages.getvalue())
    return "right" if correct else "wrong"


def grade(names):
    from steer_opd.training.verl_entry import activate_verl

    activate_verl()
    gold = {q["id"]: q["answer"] for q in read_json(DIAG)[:128]}
    assert len(gold) == 128 and gold.keys() == read_json(P1 / "refs.json").keys()
    for pool in ("dapo_n14336_all_train_v1", "dapo_probe_n1024_v1"):
        assert set(gold).isdisjoint(
            q["id"]
            for q in read_json(ROOT / "data/opd" / pool / "questions_source.json")
        )
    for name in names:
        data = samples(name)
        if name == "base":
            assert data["model"]["model_content_id"] == checkpoint_content_id(
                ROOT / "assets/models/Qwen3-4B"
            )
        else:
            assert data["model"] == read_json(export(name) / "complete.json")
        assert data["sampling"] == student_sampling() and data["max_tokens"] == 8192
        rows = data["rows"]
        assert [(r["id"], r["seed"]) for r in rows] == [
            (qid, s) for qid in gold for s in range(42, 46)
        ]
        labels = [classify(r, gold[r["id"]]) for r in rows]
        if name == "s24" and not (OUT / "s24.json").exists():
            flags = read_json(P1 / "positive.json")
            assert flags["binding"] == digest(data)
            assert [x == "right" for x in labels] == flags["flags"]
        print(name, Counter(labels), Counter(r["finish"] for r in rows), flush=True)
        atomic_json(
            OUT / f"{name}_labels.json", dict(binding=digest(data), labels=labels)
        )


def records(name):
    if name == "teacher":
        refs = read_json(P1 / "refs.json")
        return [
            dict(id=qid, seed=None, label="teacher", text=r["text"])
            for qid, r in refs.items()
            if r["positive"]
        ]
    data = samples(name)
    labels = read_json(OUT / f"{name}_labels.json")
    assert labels["binding"] == digest(data)
    return [
        dict(id=r["id"], seed=r["seed"], label=label, text=r["text"])
        for r, label in zip(data["rows"], labels["labels"], strict=True)
        if label in ("right", "wrong")
    ]


def batches(tokenizer, questions, rows, context):
    from steer_opd.extraction import encode_answer
    from steer_opd.math_data import prompt_text

    work, tokens = [], 0
    for row in rows:
        p = prompt_text(tokenizer, questions[row["id"]], enable_thinking=False)
        enc = encode_answer(tokenizer, p, row["text"], context - 1)
        assert 0 < len(enc["response_ids"]) == enc["original_response_tokens"]
        seq = enc["input_ids"]
        if work and tokens + len(seq) > 65536:
            yield work
            work, tokens = [], 0
        work.append((seq, list(range(len(enc["prompt_ids"]), len(seq)))))
        tokens += len(seq)
    if work:
        yield work


def capture(names):
    import torch
    from p1_teacher import LAYER, collect
    from steer_opd.experiment_runtime import configure_seed
    from steer_opd.p0_reference import TOKENIZER, TEACHER, CONTEXT
    from steer_opd.p0_screen import load_codec
    from steer_opd.training.sleep_engine import create_sleep_engine

    configure_seed(42)
    require_gpu()
    questions = {q["id"]: q["question"] for q in read_json(DIAG)[:128]}
    codec = load_codec(TOKENIZER)
    engine = create_sleep_engine(
        ROOT / TEACHER,
        codec.support_size,
        max_model_len=CONTEXT,
        tensor_parallel_size=1,
        memory=0.9,
        enforce_eager=True,
        disable_autotune=True,
    )
    assert not engine.llm_engine.vllm_config.cache_config.enable_prefix_caching
    for name in ("teacher", *names):
        path = OUT / f"{name}_means.pt"
        rows = records(name)
        binding = digest([rows, questions, TEACHER, LAYER, 512, "full", "unsteered"])
        if path.exists():
            assert torch.load(path, weights_only=True)["binding"] == binding
            continue
        means, lengths = [], []
        for batch in batches(codec.tokenizer, questions, rows, CONTEXT):
            for h in collect(engine, batch):
                means.append(torch.stack([h[:512].mean(0), h.mean(0)]))
                lengths.append(len(h))
            print(name, len(means), "/", len(rows), "tokens", sum(lengths), flush=True)
        assert len(means) == len(rows)
        index = [{k: r[k] for k in ("id", "seed", "label")} for r in rows]
        atomic_torch(
            path,
            dict(
                binding=binding,
                index=index,
                lengths=lengths,
                prefix=torch.stack(means)[:, 0].contiguous(),
                full=torch.stack(means)[:, 1].contiguous(),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["grade", "capture"])
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    if not set(args.names).issubset(NAMES):
        parser.error(f"Unknown student. Choose from {NAMES}")
    (grade if args.stage == "grade" else capture)(args.names or NAMES)
