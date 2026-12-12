import sys

from centroid_sample import export
from study import BASE, OUT, A, batch, lock_json
from transformers import AutoTokenizer

from steer_opd.experiment_runtime import engine_startup_guard
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_ids
from steer_opd.resumable_core import atomic_json, digest, read_json


def main(name):
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tasks = []
    if name in ("base", "s16"):
        path = BASE if name == "base" else export("s16") / "model"
        tasks.append((name, [(q, i) for q in A for i in range(42, 46)], 8192))
        if name == "s16":
            tasks.append(("train17", batch(17), 16384))
    else:
        path = OUT / ("quick1_" + name) / "model"
        tasks.append(("train18_" + name, batch(18), 16384))
    sizes = []
    for label, work, limit in tasks:
        binding = dict(
            path=str(path),
            sampling=student_sampling(),
            limit=limit,
            items=[(q["id"], s) for q, s in work],
        )
        if label.startswith("train18_"):
            receipt = read_json(path.parent / "ready.json")
            assert receipt["step"] == 1 and receipt["arm"] == name
            assert (
                receipt["source"]
                == read_json(OUT / "validation.json")["updates"][name]["source"]
            )
            binding["parent"] = digest(receipt)
        lock_json(label + "_input.json", binding)
        if not (OUT / (label + ".json")).exists():
            sizes.append((label, work, limit, digest(binding)))
    if not sizes:
        return
    context = max(
        max(len(prompt_ids(tok, q["question"], enable_thinking=False)) for q, s in work)
        + limit
        for label, work, limit, _ in sizes
    )
    with engine_startup_guard(1200):
        engine = LLM(
            model=str(path),
            tokenizer=str(BASE),
            dtype="bfloat16",
            seed=42,
            generation_config="vllm",
            max_model_len=context,
            gpu_memory_utilization=0.83,
            enable_prefix_caching=True,
            logprobs_mode="raw_logprobs",
        )
    for label, work, limit, binding in sizes:
        keep = label.startswith("train")
        prompts = [
            dict(prompt_token_ids=prompt_ids(tok, q["question"], enable_thinking=False))
            for q, s in work
        ]
        params = [
            SamplingParams(
                **student_sampling(),
                seed=s,
                max_tokens=limit,
                logprobs=0 if keep else None,
                repetition_detection=vllm_repetition_detection(),
            )
            for q, s in work
        ]
        results = engine.generate(prompts, params, use_tqdm=False)
        rows = []
        for (q, s), p, out in zip(work, prompts, results, strict=True):
            (a,) = out.outputs
            tokens = list(a.token_ids)
            assert list(out.prompt_token_ids) == p["prompt_token_ids"] and tokens
            row = dict(
                id=q["id"],
                seed=s,
                text=a.text,
                finish=a.finish_reason,
                stop_reason=a.stop_reason,
                length=len(tokens),
                last=tokens[-1],
            )
            if keep:
                row.update(
                    prompt=p["prompt_token_ids"],
                    tokens=tokens,
                    logps=[
                        float(lp[t].logprob)
                        for t, lp in zip(tokens, a.logprobs, strict=True)
                    ],
                )
            rows.append(row)
        atomic_json(OUT / (label + ".json"), dict(binding=binding, rows=rows))
        print("SAVED", label, len(rows), sum(r["length"] for r in rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
