"""Frozen teacher continuations from real, previously marked DAPO errors."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

from v77_natural import DEST, ROOT, TRAIN, read, save, tokenizer
from v77_worker import admitted

MODEL = "Qwen3.5-35B-A3B"
OUTPUT = DEST.parent / "v79" / "continuations"
FRACTION = .44
OFFLOAD_GB = 18
LIMIT = 96

# Expected continuations are for auditing only. They are never part of a prompt.
# None means the fixed prefix itself is defective or there are multiple repairs.
CASES = {
    "granite": {15: "2", 39: "+", 36: "8268", 54: "2796", 125: " largest"},
    "qwen": {16: None, 34: "6", 35: "556", 92: "6868", 33: "0"},
    "deepseek": {21: "7", 22: "3", 29: "40", 48: "0", 20: None},
}
EARLY = {("qwen", 16): "- **Faces**:", ("qwen", 34): "但其中只有",
         ("deepseek", 20): "Similarly, the number of vertices:"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def prepare():
    from steer_opd.compass_alignment import ByteLevelCodec
    from steer_opd.math_data import TASK_SUFFIX, prompt_ids

    doc = next((ROOT / "docs").glob("改进V7.9*.md")).read_text()
    template = doc.split("### 3.2 ", 1)[1].split("```text\n", 1)[1].split("\n```", 1)[0]
    assert template.endswith(TASK_SUFFIX.strip())
    template = template.removesuffix(TASK_SUFFIX.strip()).rstrip()
    tok = tokenizer(MODEL)
    codec = ByteLevelCodec(tok)
    questions = read(TRAIN)[:32]
    tasks = []
    for key, items in CASES.items():
        labels = read(DEST / f"{key}_labels.json")
        src = (DEST / f"{key}_text.json").read_bytes()
        assert labels["text_sha"] == sha(src)
        rows = json.loads(src)
        for idx, fix in items.items():
            row = rows[idx]
            c = next(c for c in labels["cases"] if c["i"] == idx and c["label"] == "error")
            assert row["normal"] and row["wrong"] and row["q"] == c["q"] and row["i"] == idx
            q = questions[c["q"]]
            text = row["text"]
            assert "</StudentAttempt>" not in text and "<|im_" not in text
            y = codec.encode_verbatim(text)
            assert codec.bytes(y[:c["start"]]) == text.encode()[:c["lo"]]
            assert codec.bytes(y[c["start"]:c["end"]]) == text.encode()[c["lo"]:c["hi"]]
            prompts = {"plain": q["question"], "draft": template.format(
                question=q["question"], draft_text=text)}
            cuts = {"marked": c["start"]}
            if (key, idx) in EARLY:
                pre = text.encode()[:c["lo"]].decode()
                anchor = EARLY[key, idx]
                stop = pre.rindex(anchor) + len(anchor)
                j = len(codec.encode_verbatim(pre[:stop]))
                assert codec.bytes(y[:j]).decode() == pre[:stop]
                cuts["early"] = j
            for cut, j in cuts.items():
                target = [y[j]]
                if cut == "marked" and fix:
                    other = codec.encode_verbatim(fix)[0]
                    if other != y[j]:
                        target.append(other)
                for arm, prompt in prompts.items():
                    p = list(prompt_ids(tok, prompt, False))
                    ids = p + y[:j]
                    assert len(ids) + LIMIT <= 16384
                    if arm == "draft":
                        content = codec.bytes(p).decode()
                        assert content.count(text) == 1 and content.count(TASK_SUFFIX) == 1
                    tasks.append(dict(student=key, row=idx, question=q["id"], cut=cut, arm=arm,
                                      draft_sha=sha(text.encode()), prefix=codec.bytes(y[:j]).decode(),
                                      original=codec.bytes(y[j:j+LIMIT]).decode(errors="replace"),
                                      n_prompt=len(p), n_prefix=j, ids=ids, target=target,
                                      pieces=[codec.raw[t].decode() for t in target]))
    print("requests", len(tasks), "max input", max(len(r["ids"]) for r in tasks),
          "input tokens", sum(len(r["ids"]) for r in tasks))
    return tasks


def run(tasks, job):
    from steer_opd.checkpoint_identity import checkpoint_content_id
    from vllm import LLM, SamplingParams

    path = ROOT / "assets" / "models" / MODEL
    identity = checkpoint_content_id(path)
    assert identity == read(DEST / "branch_teacher.result.json")["model"]
    start = time.monotonic()
    engine = LLM(model=str(path), dtype="bfloat16", limit_mm_per_prompt={"image": 0, "video": 0},
                 hf_overrides={"head_dtype": "float32"}, enforce_eager=True, max_model_len=16384,
                 enable_prefix_caching=False, enable_chunked_prefill=True, moe_backend="triton",
                 generation_config="vllm", max_num_seqs=len(tasks), max_num_batched_tokens=8192,
                 enable_flashinfer_autotune=False, logprobs_mode="raw_logprobs", max_logprobs=4,
                 gpu_memory_utilization=FRACTION, seed=42, cpu_offload_gb=OFFLOAD_GB)
    t = time.monotonic()
    params = [SamplingParams(temperature=0., max_tokens=LIMIT, logprob_token_ids=r["target"],
                             logprobs=len(r["target"])) for r in tasks]
    answers = engine.generate([dict(prompt_token_ids=r["ids"]) for r in tasks], params, use_tqdm=False)
    elapsed = time.monotonic() - t
    rows = []
    for r, res in zip(tasks, answers, strict=True):
        assert res.prompt_token_ids == r["ids"]
        out, = res.outputs
        lp = out.logprobs[0]
        first = out.token_ids[0]
        assert all(math.isfinite(x.logprob) and x.logprob <= lp[first].logprob + 1e-5 for x in lp.values())
        rows.append(dict(student=r["student"], row=r["row"], cut=r["cut"], arm=r["arm"],
                         text=out.text, ids=list(out.token_ids), finish=out.finish_reason,
                         first_lp=lp[first].logprob, pieces=r["pieces"],
                         target_lp=[lp[t].logprob for t in r["target"]]))
        print(r["student"], r["row"], r["cut"], r["arm"], repr(out.text[:65]))
    save(OUTPUT / "result.json", dict(rows=rows, model=identity, job=job, generation_s=elapsed,
         setup_s=t-start, fraction=FRACTION, offload=OFFLOAD_GB, limit=LIMIT, temperature=0.,
         binding=sha((OUTPUT / "inputs.json").read_bytes()), worker=sha(Path(__file__).read_bytes())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", action="store_true")
    args = cli.parse_args()
    tasks = prepare()
    save(OUTPUT / "inputs.json", tasks)
    if args.run:
        assert not (OUTPUT / "result.json").exists()
        os.environ.update(TRITON_F32_DEFAULT="ieee", VLLM_USE_V2_MODEL_RUNNER="1",
                          VLLM_WORKER_MULTIPROC_METHOD="spawn")
        with admitted(FRACTION) as job:
            run(tasks, job)
