"""Read only candidate logits and reuse vLLM's hybrid attention/recurrent prefix cache."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time


def waves(inputs, size):
    # Place siblings in successive scheduling waves so that the engine can
    # commit cache blocks before their reuse. Keep consecutive ends nearby.
    by_row = {}
    for key in inputs:
        by_row.setdefault(key.rsplit(".", 1)[0], []).append(key)
    groups = list(by_row.values())
    for offset in range(0, len(groups), size):
        batch = groups[offset:offset+size]
        for j in range(max(map(len, batch))):
            keys = [row[j] for row in batch if j < len(row)]
            for c in range(max(len(inputs[k]["ys"]) for k in keys)):
                yield [(k, c) for k in keys if c < len(inputs[k]["ys"])]


def query(engine, inputs, pairs, cached, reference=False, joint_errors=None):
    from vllm import SamplingParams

    tasks, params = [], []
    for key, c in pairs:
        p, y = inputs[key]["p"], inputs[key]["ys"][c]
        tasks.append(dict(prompt_token_ids=p+y))
        options = dict(prompt_logprobs=1) if reference else {}
        if not reference or joint_errors is not None:
            options.update(prompt_logprob_token_ids=[[t] for t in y], prompt_logprob_start=len(p)-1)
        params.append(SamplingParams(temperature=0., max_tokens=1, detokenize=False,
                                     ignore_eos=True, skip_reading_prefix_cache=not cached, **options))
    results = engine.generate(tasks, params, use_tqdm=False)
    scores, hits, retried = {}, 0, 0
    for key_pair, req, res in zip(pairs, tasks, results, strict=True):
        k, i = key_pair
        y = inputs[k]["ys"][i]
        if res.prompt_token_ids != req["prompt_token_ids"]:
            raise ValueError("Wrong prompt")
        hit = int(res.num_cached_tokens or 0)
        if not cached and hit:
            raise ValueError("Uncached reference used a cache hit")
        hits += hit
        if reference:
            ll = [logps[t].logprob for t, logps in zip(y, res.prompt_logprobs[-len(y):], strict=True)]
            if joint_errors is not None:
                fixed = res.prompt_token_id_logprobs[:, 0].tolist()
                joint_errors.append(max(abs(a-b) for a, b in zip(ll, fixed, strict=True)))
        elif cached and (res.prompt_token_id_logprobs is None or hit >= len(inputs[k]["p"])):
            # A cached block can cross a scoring boundary, e.g. for 1 and 12.
            sub, _, _ = query(engine, inputs, [key_pair], False)
            scores.update(sub)
            retried += len(req["prompt_token_ids"])
            continue
        else:
            if res.prompt_token_id_logprobs is None or res.prompt_token_id_logprobs.shape != (len(y), 1):
                raise ValueError("Missing causal rows")
            ll = res.prompt_token_id_logprobs[:, 0].tolist()
        if not all(math.isfinite(x) and x <= 1e-5 for x in ll):
            raise ValueError("Invalid teacher log probability")
        scores[key_pair] = math.fsum(ll)
    return scores, hits, retried


def evaluate(engine, task, size):
    from v78_probe import support
    inputs = task["inputs"]
    total = sum(len(x["p"])*len(x["ys"]) + sum(map(len, x["ys"])) for x in inputs.values())
    # Independent, uncached full prompt-logprob path on different prefix lengths.
    ordered = sorted(inputs, key=lambda k: len(inputs[k]["p"]))
    keys = list(dict.fromkeys(ordered[(len(ordered)-1)*i//5] for i in range(6)))
    ref, joint = {}, []
    start = time.monotonic()
    for k in keys:
        items = [(k, i) for i in range(len(inputs[k]["ys"]))]
        results, _, _ = query(engine, inputs, items, False, reference=True, joint_errors=joint)
        ref[k] = [results[p] for p in items]
    elapsed = time.monotonic()-start
    print("uncached full logprob reference", keys, elapsed, "same-forward max abs logp", max(joint), flush=True)
    engine.reset_prefix_cache()
    start = time.monotonic()
    raw, hits, retries = {}, 0, 0
    for j, pairs in enumerate(waves(inputs, size)):
        values, h, extra = query(engine, inputs, pairs, True)
        raw.update(values)
        hits += h
        retries += extra
        if j % 20 == 0:
            print("scored", len(raw), "cached", hits, "recomputed", retries, flush=True)
    seconds = time.monotonic()-start
    scores = {k: [raw[k, i] for i in range(len(x["ys"]))] for k, x in inputs.items()}
    drift = {k: dict(uncached=ref[k], cached=scores[k], dV=support(scores[k])-support(ref[k]),
                     max_logp=max(abs(x-y) for x, y in zip(scores[k], ref[k], strict=True))) for k in keys}
    stats = dict(total=total, cached=hits, retry_tokens=retries, prefill=total-hits+retries,
                 requests=len(raw), seconds=seconds, reference_seconds=elapsed, reference=drift,
                 same_forward_max_error=max(joint))
    print("finished", stats, flush=True)
    return dict(scores=scores, stats=stats)


def matched_check(engine, task):
    """Hold the candidate batch fixed to separate sparse-row and cache effects."""
    from vllm import SamplingParams
    from v78_probe import support
    inputs = task["inputs"]
    ordered = sorted(inputs, key=lambda k: len(inputs[k]["p"]))
    keys = list(dict.fromkeys(ordered[(len(ordered)-1)*i//5] for i in range(6)))
    # Ensure multiple long prefixes in the check, even for Granite.
    keys += [k for k in ordered[-6:] if k not in keys]
    checks = {}
    for key in keys:
        item = inputs[key]
        pairs = [(key, i) for i in range(len(item["ys"]))]
        full, _, _ = query(engine, inputs, pairs, False, reference=True)
        sparse, _, _ = query(engine, inputs, pairs, False)
        engine.reset_prefix_cache()
        engine.generate([dict(prompt_token_ids=item["p"])],
                        SamplingParams(temperature=0., max_tokens=1, detokenize=False),
                        use_tqdm=False)
        reused, hits, retry = query(engine, inputs, pairs, True)
        f, s, r = [[out[p] for p in pairs] for out in (full, sparse, reused)]
        checks[key] = dict(length=len(item["p"]), full=f, sparse=s, reused=r, hits=hits, retry=retry,
                           sparse_error=max(abs(full[p]-sparse[p]) for p in pairs),
                           cache_error=max(abs(reused[p]-sparse[p]) for p in pairs),
                           sparse_dV=support(s)-support(f), cache_dV=support(r)-support(s))
        print(key, checks[key], flush=True)
    return dict(checks=checks)


def verdicts(engine, task, size):
    """Score all one-token verdicts on one logit row per prefix, including a boundary check."""
    from vllm import SamplingParams
    from v78_probe import support
    if task["mode"] != "review":
        raise ValueError("Not a binary review")
    inputs = task["inputs"]
    labels = {}
    for k, item in inputs.items():
        if len(item["ys"]) != 2 or any(len(y) != 1 for y in item["ys"]):
            raise ValueError("Need two single-token verdicts")
        labels[k] = [y[0] for y in item["ys"]]
        if labels[k][0] == labels[k][1]:
            raise ValueError("Duplicate verdict")

    def run(keys, verify=False, cached=True):
        requests, params = [], []
        for k in keys:
            p = inputs[k]["p"]
            requests.append(dict(prompt_token_ids=p+labels[k][:1]))
            params.append(SamplingParams(temperature=0., max_tokens=1, detokenize=False, ignore_eos=True,
                                         skip_reading_prefix_cache=not cached,
                                         prompt_logprob_token_ids=[labels[k]], prompt_logprob_start=len(p)-1,
                                         prompt_logprobs=2 if verify else None))
        got = engine.generate(requests, params, use_tqdm=False)
        for key, req, res in zip(keys, requests, got, strict=True):
            hit = int(res.num_cached_tokens or 0)
            if res.prompt_token_ids != req["prompt_token_ids"] or (not cached and hit):
                raise ValueError("Wrong judge prefix")
            if cached and (hit >= len(inputs[key]["p"]) or res.prompt_token_id_logprobs is None):
                retries.append(len(req["prompt_token_ids"]))
                yield from run([key], cached=False)
                continue
            z = res.prompt_token_id_logprobs
            if z is None or tuple(z.shape) != (1, 2):
                raise ValueError("Wrong verdict row")
            row = z[0].tolist()
            if not all(math.isfinite(x) and x <= 1e-5 for x in row) or sum(map(math.exp, row)) > 1.001:
                raise ValueError("Invalid verdict mass")
            if verify:
                ref = res.prompt_logprobs[-1]
                errors.extend(abs(x-ref[j].logprob) for x, j in zip(row, labels[key]) if j in ref)
            yield key, row, hit

    errors, retries = [], []
    ordered = sorted(inputs, key=lambda k: len(inputs[k]["p"]))
    check = list(dict.fromkeys(ordered[(len(ordered)-1)*j//5] for j in range(6)))
    reference = {k: row for k, row, _ in run(check, verify=True, cached=False)}
    if len(errors) < len(check) or max(errors) > .001:
        raise ValueError("Verdict comparison failed")
    engine.reset_prefix_cache()
    # The two labels are already gathered together, so each prefix has only one scheduling slot.
    slots = {k: dict(ys=[None]) for k in inputs}
    started = time.monotonic()
    hits, scores = 0, {}
    for pairs in waves(slots, size):
        for k, row, hit in run([k for k, _ in pairs]):
            hits += hit
            scores[k] = row
    if scores.keys() != inputs.keys():
        raise ValueError("Missing reference scores")
    stats = dict(total=sum(len(v["p"])+1 for v in inputs.values()), cached=hits, requests=len(scores),
                 seconds=time.monotonic()-started, retry_tokens=sum(retries), comparisons=len(errors),
                 same_forward_max_error=max(errors),
                 max_reference_delta=max(abs(support(reference[k])-support(scores[k])) for k in check))
    print("verdicts", stats, flush=True)
    return dict(scores=scores, stats=stats)


def action_batches(inputs, size):
    """Schedule responses to the same prompt in consecutive waves for prefix reuse."""
    if size < 1:
        raise ValueError("Invalid batch size")
    grouped = {}
    for key, item in inputs.items():
        if not (item["p"] and item["y"]):
            raise ValueError("Missing teacher prompt or actions")
        grouped.setdefault(tuple(item["p"]), []).append(key)
    groups = sorted(grouped.values(), key=lambda group: len(inputs[group[0]]["p"]))
    for start in range(0, len(groups), size):
        block = groups[start:start+size]
        for j in range(max(map(len, block))):
            yield [group[j] for group in block if j < len(group)]


def actions(engine, task, size, *, reuse=True):
    """Return every causal teacher log probability for the sampled suffix only."""
    from vllm import SamplingParams
    if task["mode"] != "teacher" or not task["inputs"]:
        raise ValueError("Empty action-scoring task")
    inputs = task["inputs"]
    order = sorted(inputs, key=lambda k: len(inputs[k]["y"]))
    check = {order[j*len(order)//4] for j in range(4)}
    errors, scores = [], {}
    total = sum(len(it["p"])+len(it["y"]) for it in inputs.values())
    hits = retries = 0

    def run(keys, cached=True):
        nonlocal hits, retries
        requests, params = [], []
        for k in keys:
            p, y = inputs[k]["p"], inputs[k]["y"]
            requests.append(dict(prompt_token_ids=p+y))
            params.append(SamplingParams(temperature=0., max_tokens=1, detokenize=False, ignore_eos=True,
                                         skip_reading_prefix_cache=not cached or k in check,
                                         prompt_logprob_start=len(p)-1, prompt_logprob_token_ids=[[j] for j in y],
                                         prompt_logprobs=1 if k in check else None))
        results = engine.generate(requests, params, use_tqdm=False)
        for k, req, res in zip(keys, requests, results, strict=True):
            p, y = inputs[k]["p"], inputs[k]["y"]
            hit = int(res.num_cached_tokens or 0)
            if (res.prompt_token_ids != req["prompt_token_ids"] or k in scores or
                    (hit and (not cached or k in check))):
                raise ValueError("Teacher prefix or cache mismatch")
            hits += hit
            z = res.prompt_token_id_logprobs
            if cached and k not in check and (hit >= len(p) or z is None or tuple(z.shape) != (len(y), 1)):
                retries += len(p)+len(y)
                run([k], cached=False)
                continue
            if z is None or tuple(z.shape) != (len(y), 1):
                raise ValueError("Incomplete teacher trajectory")
            values = z[:, 0].tolist()
            if not all(math.isfinite(x) and x <= 1.e-5 for x in values):
                raise ValueError("Nonfinite teacher scores")
            if k in check:
                ref = res.prompt_logprobs[-len(y):]
                errors.append(max(abs(x-logps[t].logprob) for x, logps, t in zip(values, ref, y, strict=True)))
            scores[k] = values

    start = time.monotonic()
    for batch in action_batches(inputs, size):
        run(batch, cached=reuse)
        print("actions", len(scores), "cached", hits, "retry", retries, flush=True)
    if scores.keys() != inputs.keys() or len(errors) != len(check) or max(errors) > .001:
        raise ValueError("Action verification failed")
    stats = dict(total=total, cached=hits, retry_tokens=retries, prefill=total-hits+retries,
                 seconds=time.monotonic()-start, errors=errors)
    print("teacher scores", stats, flush=True)
    return dict(scores=scores, stats=stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tasks", type=Path, nargs="+")
    p.add_argument("--model", type=Path, default=Path("assets/models/Qwen3.5-35B-A3B"))
    p.add_argument("--fraction", type=float, default=.96)
    p.add_argument("--offload", type=int, help="GiB of model weights to offload to CPU")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--check", action="store_true")
    p.add_argument("--joint", action="store_true")
    p.add_argument("--actions", action="store_true")
    p.add_argument("--no-reuse", action="store_true")
    args = p.parse_args()
    if args.no_reuse and not args.actions:
        p.error("Cache control is for teacher action scoring")
    if sum((args.check, args.joint, args.actions)) > 1:
        p.error("Choose one scoring mode")
    if args.offload is not None and args.offload < 0:
        p.error("CPU offload must be nonnegative")
    job = os.getenv("SLURM_JOB_ID")
    if job:
        from rt_core.ckpt_hash import checkpoint_content_id
        run(args, job, checkpoint_content_id)
    else:
        from v77_worker import admitted
        from steer_opd.checkpoint_identity import checkpoint_content_id
        with admitted(args.fraction) as job:
            run(args, job, checkpoint_content_id)


def run(args, job, checkpoint_content_id):
    from vllm import LLM
    import torch

    assert torch.cuda.device_count() == 1
    offload = args.offload
    if offload is None:
        offload = 0 if torch.cuda.get_device_properties(0).total_memory >= 78*2**30 else 8
    identity = checkpoint_content_id(args.model)
    print("Teacher", identity, flush=True)
    start = time.monotonic()
    engine = LLM(model=str(args.model), dtype="bfloat16", limit_mm_per_prompt={"image": 0, "video": 0},
                 enable_prefix_caching=True, enable_chunked_prefill=True, mamba_cache_mode="align",
                 hf_overrides={"head_dtype": "float32"}, enforce_eager=True,
                 max_model_len=49152 if args.actions else 32768,
                 enable_flashinfer_autotune=False, moe_backend="triton", generation_config="vllm",
                 max_num_seqs=args.batch, max_num_batched_tokens=8192, logprobs_mode="raw_logprobs",
                 max_logprobs=2 if args.joint else 1, gpu_memory_utilization=args.fraction, seed=42,
                 cpu_offload_gb=offload)
    setup = time.monotonic()-start
    for path in args.tasks:
        suffix = ".joint.json" if args.joint else ".check.json" if args.check else ".result.json"
        dest = path.with_suffix(".uncached.json" if args.no_reuse else suffix)
        blob = path.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        if dest.exists():
            old = json.loads(dest.read_bytes())
            assert old["binding"] == digest and old["model"] == identity
            continue
        task = json.loads(blob)
        if args.actions:
            result = actions(engine, task, args.batch, reuse=not args.no_reuse)
        elif args.joint:
            result = verdicts(engine, task, args.batch)
        else:
            result = matched_check(engine, task) if args.check else evaluate(engine, task, args.batch)
        result.update(model=identity, binding=digest, setup=setup, job=job, fraction=args.fraction, offload=offload,
                      source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        tmp = dest.with_suffix(".part")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(dest)


if __name__ == "__main__":
    main()
