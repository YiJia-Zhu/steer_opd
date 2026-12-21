"""Cross-family self-reading ablations without external model action scores."""
import argparse
import ast
from collections import Counter
import inspect
from pathlib import Path

import torch

from v77_stage import (BASE, CACHE, DEST, MODELS, TEACHER, ByteLevelCodec, activate_verl, bound, packet,
                       read, rewards, rows_for, save, sha, tokenizer)
from v77_wait import SPLITS, partition

ARMS = {"repel_sum": (True, -1), "bare_sum": (False, -1),
        "positive_sum": (True, 0), "attract_sum": (True, 1),
        **{name: (False, -1) for name in SPLITS}}
ROOT = BASE / "qwen"


def weights(arm, flags, pos, b, *, rows=None, k=None, step=None):
    use_pos, sign = ARMS[arm]
    wins = Counter(q for q, ok, _ in flags if ok)
    assert set(Counter(q for q, _, _ in flags).values()) == {4}
    result = []
    for (q, good, bad), p, x in zip(flags, pos, b, strict=True):
        assert not (good and bad) and p.shape == x.shape and torch.isfinite(x).all()
        assert torch.all(p == (2*(1-wins[q]/4) if good else 0))
        assert bad or not x.any()
        result.append(p if good and use_pos else sign*x)
    if arm in SPLITS:
        if k != "qwen" or step not in (1, 2) or rows is None:
            raise ValueError("Wait ablations require the original Qwen token ids")
        result, stats = partition(arm, rows, flags, result, tokenizer(MODELS[k]))
        save(ROOT/arm/f"wait{step}.json", stats)
        print(arm, step, stats, flush=True)
    return result


def first(arms, k="qwen"):
    root = BASE / k
    sig = torch.load(root/"signals.pt", weights_only=True, map_location="cpu")
    src = torch.load(root/"med_sum/step1.pt", weights_only=True, map_location="cpu")
    archived = {"qwen": "v76_checks/controls/inputs.pt", "granite": "transfer/granite/inputs.pt"}
    source = (sha(CACHE/archived[k]) if k in archived else
              [sha(root/f"{name}.result.json") for name in ("student", "teacher")])
    assert sig["source"] == source
    assert src["grades"] == sha(root/"grades1.json")
    assert src["denominator"] == max(40000, sig["n"]) and src["lr"] == 1e-5
    flags = read(root/"grades1.json")["flags"]
    for arm in arms:
        w = weights(arm, flags, sig["pos"], sig["b"], rows=src["rows"], k=k, step=1)
        packet(k, src["rows"], arm, w, src["denominator"], lr=src["lr"], separate_sum=True)


def second(arm, collect, k="qwen"):
    from dynamic_sv import repetitive_suffix_keep_length
    from steer_opd.training.losses import _span_means, training_alignment
    from v7 import solution_manifest, load_solutions, build_solution_inputs

    folder = BASE/k/arm
    tok = tokenizer(MODELS[k])
    student, teacher = ByteLevelCodec(tok), ByteLevelCodec(tokenizer(TEACHER))
    rows, gold = rows_for(k, tok, arm)
    flags = read(folder/"grades2.json")["flags"]
    pos, _ = rewards(rows, positive_only=True)
    n = sum(p.numel() for p in pos if p.any())
    if ARMS[arm][1]:
        meta = solution_manifest("data/opd/dapo_tpass_splits_manifest_v1.json")
        plan = dict(solution_cache=meta, input_data_dir=meta["output_dir"],
                    assets=dict(model_content_ids=dict(teacher=meta["teacher_model_content_id"])),
                    settings=dict(train_batch_size=32, total_steps=1))
        tasks, info = build_solution_inputs(rows, tok, gold, load_solutions(plan, gold), 4)
        assert not info["skipped"]
        print(arm, info, flush=True)
        inputs = {str(i): dict(p=rows[i]["prompt_token_ids"], y=y, ref=ref) for i, ref, y in tasks}
        assert set(inputs) == {str(i) for i, (_, _, bad) in enumerate(flags) if bad}
        save(folder/"student.json", dict(mode="score", inputs=inputs))
        if not collect:
            return
        model = bound(folder/"step1.pt", folder/"update1.json")["updated_model"]
        scores = bound(folder/"student.json", folder/"student.result.json", model)["scores"]
        assert set(scores) == set(inputs)
    b = [torch.zeros_like(p) for p in pos]
    for i, (r, (_, _, bad)) in enumerate(zip(rows, flags, strict=True)):
        if not bad:
            continue
        y = r["token_ids"]
        stop = r["sampled_stop_id"]
        align = training_alignment(y, student, teacher, sampled_stop_id=stop)
        keep = repetitive_suffix_keep_length(y, student.eos, sampled_stop_id=stop)
        mask = torch.tensor(align["alignment_mask"]) & (torch.arange(len(y)) < keep)
        n += int(mask.sum())
        if ARMS[arm][1]:
            result = scores[str(i)]
            assert len(result["ref"]) == len(result["p"]) == len(y)
            ref, plain = [_span_means(align, torch.tensor(result[key]), "student", b[i].clone())
                          for key in ("ref", "p")]
            b[i] = (ref-plain).masked_fill(~mask, 0.)
    w = weights(arm, flags, pos, b, rows=rows, k=k, step=2)
    packet(k, rows, arm, w, max(n, 40000), step=2, separate_sum=True)


def audit(arms, remote_source):
    """Check the separate local and HK model receipts without conflating the two devices."""
    from v7_gradient import batch, backward
    from v77_eval import grade
    from v77_report import provenance
    from v77_grid_report import verify_geometry
    from steer_opd.checkpoint_identity import checkpoint_content_id
    from steer_opd.resumable_core import ROOT as repo, digest

    receipts = BASE / "think_check"
    local = checkpoint_content_id(repo / "assets/models" / MODELS["qwen"], receipt_dir=receipts)
    remote = read(DEST / "qwen_remote.json")
    files = {name: v["sha256"] for name, v in remote["files"].items()}
    assert digest(files) == remote["content_id"]
    for name in ["merges.txt", "vocab.json"]:
        files.pop(name)
    assert digest(files) == local
    # The HK module is the extracted backward function without the offline analysis.
    fn = next(x for x in ast.parse(remote_source.read_text()).body if getattr(x, "name", "") == "backward")
    assert ast.dump(fn) == ast.dump(ast.parse(inspect.getsource(backward)).body[0])
    versions = {local: sha(Path(inspect.getfile(backward))), remote["content_id"]: sha(remote_source)}
    raw = batch()
    sig = torch.load(ROOT/"signals.pt", map_location="cpu", weights_only=True)
    error = float((torch.cat(raw["inputs"]["self"]) - torch.cat(sig["b"])).abs().max())
    assert error < 2e-6
    first(arms)
    control = provenance("qwen", "pcgrad")
    assert all(not step["projection"]["correction"] for step in control["updates"])
    for arm in arms:
        folder = ROOT / arm
        meta = provenance("qwen", arm)
        assert meta["first_rows"] == control["first_rows"]
        for key in ("sampling", "repetition"):
            assert meta[key] == meta["training_"+key] == control[key]
        second(arm, True)
        markers = []
        for j, update in enumerate(meta["updates"], 1):
            assert update["backward_source"] == versions[update["model"]]
            assert update["lr"] == 1e-5
            task = torch.load(folder/f"step{j}.pt", map_location="cpu", weights_only=True)
            if j == 1:
                assert task["rows"] == raw["rows"]
            if arm in ("repel_sum", "attract_sum"):
                verify_geometry(update, "sum")
            else:
                assert update["projection"]["only_branch"] == ("positive" if arm == "positive_sum" else "wrong")
            markers.append({str(t): sum(t in r["token_ids"] for r in task["rows"]) for t in (151667, 151668)})
        grades = {kind: grade("qwen", arm, kind)["stats"] for kind in ("pilot", "eval")}
        save(folder/"think_audit.json", dict(provenance=meta, max_self_error=error, train_markers=markers, **grades))
        print(arm, grades, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("first", "stage", "collect", "audit"))
    parser.add_argument("arms", nargs="+", choices=ARMS)
    parser.add_argument("--key", choices=MODELS, default="qwen")
    parser.add_argument("--remote-source", type=Path, default=BASE/"think_check/v7_gradient_hk.txt")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "first":
        first(args.arms, args.key)
    elif args.phase == "audit":
        if args.key != "qwen":
            parser.error("The remote checkpoint and think-marker audit is Qwen-specific")
        activate_verl()
        audit(args.arms, args.remote_source)
    else:
        activate_verl()
        for name in args.arms:
            second(name, args.phase == "collect", args.key)
