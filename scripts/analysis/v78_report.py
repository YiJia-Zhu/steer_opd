"""Audit matched outcomes and prefix values. Never select different objectives by student."""
import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
from v77_eval import grade, compare
from v77_stage import BASE, MODELS, SHARED_ARMS, bound, save, read, sha, activate_verl
from v78_probe import support
from v78_stage import teacher_id

BASELINES = dict(granite=(2321, 2234), qwen=(3075, 3503), deepseek=(3122, 3178), olmo=(4066, 3879))


def acceptance(candidate, initial, vanilla):
    return dict(numerator=candidate, goal=max(initial+120, vanilla+1),
                passed=candidate >= max(initial+120, vanilla+1),
                strict_goal=max(initial, vanilla)+120, strict_passed=candidate >= max(initial, vanilla)+120)


def verify_support(meta, folder, step):
    """Fail closed if the worker ignored the conditional KL or used other inputs."""
    arm = meta.get("arm", "u78_shared")
    expected = sha(Path(__file__).with_name("v78_shared_loss.py"))
    if arm == "u78_shared" and "criterion" not in meta and meta.get("shared_source") != expected:
        # Retain the original reverse-only worker for the archived two-step comparison.
        frozen = BASE/"u78_shared/src"
        expected = sha(frozen/"v78_shared_loss.py")
        if (expected != "d812bbef1e101e823a67b83d1685990511360c82933641376605dd3c15adba1c"
                or meta.get("optimizer_source") != sha(frozen/"v77_train.py")):
            raise ValueError("Unverified historical loss")
    elif arm in ("u78_shared", "u78_js") and meta.get("shared_source") == (
            "a2a4f9643072f2a38557f9141db740816c1987328e14d101bd0d66ec7daf0071"):
        frozen = BASE/"u78_js/src"
        expected = sha(frozen/"v78_shared_loss.py")
        if meta.get("optimizer_source") != sha(frozen/"v77_train.py"):
            raise ValueError("Unverified historical JS implementation")
    elif arm == "u78_prior" and meta.get("shared_source") == (
            "044e6dac3d6479277cc0acaaed3678972584a0129d3c227f9a7988e6ead3b90d"):
        frozen = BASE/"u78_prior/src"
        expected = sha(frozen/"v78_shared_loss.py")
        if meta.get("optimizer_source") != sha(frozen/"v77_train.py"):
            raise ValueError("Unverified historical prior implementation")
    elif arm == "u78_full" and meta.get("shared_source") == (
            "8d6f032315a483be0836202a7be88deb00f2d9888e9d8f40250ebbfcca1bbc98"):
        frozen = BASE/"u78_full/src"
        expected = sha(frozen/"v78_shared_loss.py")
        if meta.get("optimizer_source") != sha(frozen/"v77_train.py"):
            raise ValueError("Unverified full-horizon worker")
    elif arm == "u78_skew" and meta.get("shared_source") == sha(BASE/"u78_skew/src/v78_shared_loss.py"):
        expected = meta["shared_source"]
        if meta.get("optimizer_source") != sha(BASE/"u78_skew/src/v77_train.py"):
            raise ValueError("Unverified skew JS optimizer")
    elif arm in ("u78_cold", "u78_both", "u78_loo"):
        frozen = BASE/arm/"src"
        expected = sha(frozen/"v78_shared_loss.py")
        if meta.get("optimizer_source") != sha(frozen/"v77_train.py"):
            raise ValueError("Unverified temperature experiment optimizer")
    elif arm not in ("u78_full", "u78_skew") and meta.get("shared_source") == (
            "9bafd88c55d1bea65546693944665fed28f85b7bf597629ff5286f0c170ccb3c"):
        expected = sha(BASE/"u78_pure/src/v78_shared_loss.py")
    criteria = {"u78_js": "js", "u78_shared": "reverse", "u78_prior": "prior",
                "u78_half": "js_half", "u78_token": "js", "u78_valid": "js_half", "u78_fisher": "js_half",
                "u78_pure": "js_half", "u78_full": "js_half", "u78_skew": "js_skew", "u78_cold": "js_cold",
                "u78_both": "js_both", "u78_loo": "js_cold"}
    if arm not in SHARED_ARMS or meta.get("criterion", "reverse") != criteria[arm]:
        raise ValueError("Wrong candidate divergence")
    scores = folder.parent/"u78_shared" if arm not in ("u78_shared", "u78_full") and step == 1 else folder
    coverage = read(scores/f"coverage{step}.json")
    if (meta.get("shared_source") != expected or meta["backward_source"] != expected
            or meta.get("support_sources") != coverage["hashes"]
            or meta.get("shared_rows") != sum(coverage.get(key, {}).get("n", 0) for key in ("strict", "other"))
            or not meta["shared_rows"]):
        raise ValueError("Shared objective or candidate scores differ from audit")
    if arm in ("u78_token", "u78_valid"):
        from v78_baseline import verify_centered
        verify_centered(folder, step, arm)
    if arm == "u78_fisher":
        from v78_fisher import verify
        verify(folder, step)
    if arm == "u78_pure":
        import torch
        from v78_stage import outcome
        packet = torch.load(folder/f"step{step}.pt", map_location="cpu", weights_only=True)
        grades = (folder.parent if step == 1 else folder)/f"grades{step}.json"
        flags = read(grades)["flags"]
        _, denom = outcome(flags, packet["rows"])
        if (packet["arm"] != arm or packet["step"] != step or sha(grades) != packet["grades"]
                or denom != packet["denominator"] or denom != meta["denominator"]
                or any(w.any() for w in packet["weights"])
                or any(not any(flags[i][1:]) for i in packet["support"])):
            raise ValueError("Pure JS requires the original denominator, valid rows and zero rewards")
    if arm == "u78_full":
        from v78_full import verify_full
        verify_full(folder, step, meta)
    if arm == "u78_skew":
        from v78_forward import verify_skew
        verify_skew(folder, step, meta)
    if arm in ("u78_cold", "u78_both", "u78_loo"):
        from v78_temperature import verify_cold
        verify_cold(folder, step, meta)


def summarize(k, arm, kind):
    refs = ["initial", "vanilla", "grpo"]
    if kind == "pilot" and (BASE/k/"initial186/pilot.json").exists():
        refs.append("initial186")
    if arm != "u78_g" and (BASE/k/"u78_g"/(kind+".json")).exists():
        refs.append("u78_g")
    stats = {r: grade(k, r, kind) for r in refs+[arm]}
    test = stats[arm]
    delta = {r: {key: compare(test["rows"], stats[r]["rows"], kind, key)
                 for key in ("correct", "strict")} for r in refs}
    result = dict(source=test["source"], stats=test["stats"], comparisons=delta)
    if kind == "eval":
        initial, vanilla, candidate = (stats[a]["stats"]["correct_suite"]["numerator"]
                                       for a in ("initial", "vanilla", arm))
        if (initial, vanilla) != BASELINES[k]:
            raise ValueError("Wrong reference scores")
        result["acceptance"] = acceptance(candidate, initial, vanilla)
    root = BASE/k/arm
    for j in range(1, 2 if kind == "pilot" else 3):
        meta = bound(root/f"step{j}.pt", root/f"update{j}.json")
        if j == 1 and arm == "u78_full" and (root/"reuse.json").exists():
            from v78_full import reuse
            if meta != reuse(k):
                raise ValueError("Wrong shared first update")
            continue
        if not (np.isfinite(meta["norm"]) and meta["norm"] > 0 and meta["step"] == j and meta["arm"] == arm):
            raise ValueError("Bad update")
        if arm in SHARED_ARMS:
            verify_support(meta, root, j)
        if arm == "u77_med8":
            from v78_med_check import verify
            verify(root, j, meta)
    print(k, arm, kind, result["stats"], result.get("acceptance"))
    for name in refs:
        v = delta[name]["correct"]
        print(name, "delta", round(v["delta_pp"], 3), "CI", np.round(v["ci"], 3))
    # Each paired comparison is immutable. Matched G may finish after the candidate.
    for name, v in delta.items():
        save(root/f"{kind}_vs_{name}.json", v)
    if kind == "eval":
        save(root/"acceptance.json", result["acceptance"])


def probe(k, step):
    arm = "u78_d"
    folder = BASE/k/arm
    path = folder/f"probe{step}.json"
    task = read(path)
    teacher = bound(path, path.with_suffix(".result.json"), teacher_id())
    scores, stats = teacher["scores"], teacher["stats"]
    flags = read((folder if step == 2 else folder.parent)/f"grades{step}.json")["flags"]
    wins = Counter(q for q, good, _ in flags if good)
    v0, delta, last, new_number, unique, loo, homogeneous, by_result = [], [], [], [], [], [], [], [[], []]
    for base, meta in task["layout"].items():
        q = meta["question"]
        v0.append(support(scores[base]))
        counts = Counter(x for xs in meta["negatives"].values() for x in xs)
        for idx, segments in meta["rows"].items():
            row_q, good, bad = flags[int(idx)]
            assert q == row_q and (good or bad)
            own = meta["negatives"][idx]
            keep = [j for j, v in enumerate(meta["values"]) if v not in own or counts[v] > 1]
            def reduced(name):
                return support([scores[name][j] for j in keep])
            prev = base
            for end, name in segments:
                d = support(scores[name])-support(scores[prev])
                delta.append(d)
                last.append(name == segments[-1][1])
                unique.append(len(keep) == 1)
                if len(keep) > 1:
                    loo.append([d, reduced(name)-reduced(prev)])
                homogeneous.append(wins[q] == 0)
                by_result[int(good)].append(d)
                prev = name
    # Count standalone numbers in student text only, excluding the question and the probe.
    from v77_stage import TEACHER, tokenizer
    tok = tokenizer(TEACHER)
    for meta in task["layout"].values():
        for segments in meta["rows"].values():
            seen = set()
            for _, name in segments:
                text = tok.decode(task["inputs"][name]["p"], skip_special_tokens=False)
                work = text.split("Student work so far, which may contain mistakes\n", 1)[1].rsplit(
                    "\n\nGiven the problem and the work so far", 1)[0]
                nums = set(re.findall(r"(?<!\d)[+-]?\d+(?!\d)", work)) & set(meta["values"])
                new_number.append(bool(nums - seen))
                seen |= nums
    mag = np.abs(delta)
    keep = np.array(loo).reshape(-1, 2)
    if not len(mag) or not np.isfinite(mag).all():
        raise ValueError("Empty or nonfinite process feedback")
    def frac(mask):
        return float(mag[mask].sum()/mag.sum()) if mag.sum() else None
    summary = dict(teacher=sha(path.with_suffix(".result.json")), segments=len(mag),
                   cache_fraction=stats["cached"]/stats["total"], prefill=stats["prefill"],
                   max_error=max(row["max_logp"] for row in stats["reference"].values()),
                   max_dV=max(abs(row["dV"]) for row in stats["reference"].values()),
                   seconds=stats["seconds"], v0_quantiles=np.quantile(v0,[.1,.5,.9]).tolist(),
                   mean_abs=float(mag.mean()), nonzero=int((mag>1.e-5).sum()),
                   last_abs_share=frac(last), first_number_abs_share=frac(new_number),
                   all_wrong_abs_share=frac(homogeneous), no_other_negative=sum(unique),
                   loo_valid=len(keep), sign_flips=int((keep[:, 0]*keep[:, 1]<0).sum()),
                   avg_wrong_correct=[float(np.mean(v)) if v else None for v in by_result])
    print(k, summary)
    save(folder/f"audit{step}.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["pilot", "eval", "probe"])
    p.add_argument("arm")
    p.add_argument("students", nargs="+", choices=MODELS)
    p.add_argument("--step", type=int, choices=[1, 2], default=1)
    args = p.parse_args()
    if args.kind != "probe":
        activate_verl()
    for k in args.students:
        if args.kind == "probe":
            if args.arm != "u78_d":
                p.error("Expected u78_d")
            probe(k, args.step)
        else:
            summarize(k, args.arm, args.kind)
