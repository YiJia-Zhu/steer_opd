"""Build and lock a text-only annotation set, then join frozen action scores."""

import argparse
from hashlib import sha256
from collections import Counter
from bisect import bisect_right
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
CACHE = ROOT / "outputs/step_6_summary"
DEST = CACHE / "v77_natural"
MODELS = dict(
    granite="granite-4.1-3b",
    qwen="Qwen3-4B",
    deepseek="DeepSeek-R1-Distill-Qwen-1.5B",
    olmo="Olmo-3-7B-Instruct",
)
TRAIN = ROOT / "data/opd/dapo_tpass_n10336_opd_train_v1/questions_source.json"
ARCHIVE = dict(granite=CACHE / "granite41_3b/steps24/v76g/01", qwen=CACHE / "v7/corrected_vanilla_1")


def result(name):
    path = DEST / f"{name}.json"
    out = read(DEST / f"{name}.result.json")
    assert out["binding"] == sha256(path.read_bytes()).hexdigest()
    return out


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    buf = json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    if path.exists():
        assert path.read_bytes() == buf, f"Input or annotation changed at {path}"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf)


def tokenizer(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(ROOT / "assets/models" / model, local_files_only=True)


def prompts(key):
    from steer_opd.math_data import prompt_ids

    tok = tokenizer(MODELS[key])
    inputs = [list(prompt_ids(tok, r["question"], False)) for r in read(TRAIN)[:32]]
    assert len(inputs) == 32 and max(map(len, inputs)) <= 1024
    save(DEST / f"{key}_rollout.json", dict(mode="rollout", inputs=inputs))


def texts(key):
    """No likelihoods are read during extraction or annotation."""
    from steer_opd.compass_alignment import ByteLevelCodec
    from steer_opd.math_data import prompt_ids
    from steer_opd.sft_baseline import final_boxed_answer
    from steer_opd.training.p0_protocol import graded_correct
    from v7_batch import gather

    tok = tokenizer(MODELS[key])
    codec = ByteLevelCodec(tok)
    qs = read(TRAIN)[:32]
    idmap = {q["id"]: j for j, q in enumerate(qs)}
    if key in ARCHIVE:
        import numpy as np

        batch = ARCHIVE[key]
        outcomes = read(batch / "outcomes.json")["rows"]
        rows = []
        with np.load(next(batch.glob("*.npz"))) as z:
            ps = np.split(z["source_prompt_token_ids"], z["source_prompt_token_ids_offsets"][1:-1])
        for i, (r, o, p) in enumerate(zip(gather(batch), outcomes, ps, strict=True)):
            assert r["student_sha256"] == o["sha256"] and r["question_id"] == o["q"]
            assert list(prompt_ids(tok, r["question"], False)) == p.tolist()
            rows.append(dict(i=i, q=idmap[o["q"]], y=r["token_ids"], normal=o["eos"], ok=o["correct"]))
    else:
        from steer_opd.training.verl_entry import activate_verl

        activate_verl()
        prompts(key)
        rows = []
        for i, r in enumerate(result(f"{key}_rollout")["rows"]):
            assert r["i"] == i and r["seed"] == 42 + i % 4
            y = r["y"]
            normal = r["finish"] == "stop" and r["stop"] != "repetition_detected" and y[-1] in codec.eos
            text = tok.decode(y, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            ok = normal and graded_correct(text, str(qs[i // 4]["answer"]))
            rows.append(dict(i=i, q=i // 4, y=y, normal=normal, ok=ok))
    assert sorted(r["q"] for r in rows) == [j // 4 for j in range(128)]
    for r in rows:
        y = r["y"]
        stop = len(y)
        while stop and y[stop - 1] in codec.eos:
            stop -= 1
        r["text"] = codec.bytes(y[:stop]).decode("utf-8", errors="strict" if r["normal"] else "replace")
        r["box"] = final_boxed_answer(r["text"])
        r["wrong"] = r["normal"] and not r["ok"]
    save(DEST / f"{key}_text.json", rows)
    print(key, "correct, wrong, normal", [sum(r[k] for r in rows) for k in ("ok", "wrong", "normal")])


def archive_units(key):
    import numpy as np

    (path,) = ARCHIVE[key].glob("*.npz")
    with np.load(path) as z:
        assert json.loads(z["metadata_utf8"].tobytes())["alignment_roles"] == ["student", "teacher"]
        return {
            k: np.split(z[k], z[k + "_offsets"][1:-1])
            for k in ("response_utf8", "unit_bytes", "unit_ranges", "unit_valid", "aligned_teacher_ids")
        }


def annotate(key):
    """Seal marks against the exact byte ranges before joining or generating logits."""
    from steer_opd.compass_alignment import ByteLevelCodec, align_response
    from steer_opd.math_data import prompt_ids
    from v77_annotations import MANUAL, calculations, digit_offset, layout, manual_marks, sibling

    rows = read(DEST / f"{key}_text.json")
    qs = read(TRAIN)[:32]
    if key in ARCHIVE:
        z = archive_units(key)
    else:
        s = ByteLevelCodec(tokenizer(MODELS[key]))
        t = ByteLevelCodec(tokenizer("Qwen3.5-35B-A3B"))
    cases, teacher = [], {}
    for r in rows:
        if not r["wrong"]:
            continue
        i, text = r["i"], r["text"]
        raw = text.encode()
        if key in ARCHIVE:
            assert raw == z["response_utf8"][i].tobytes()
            units = [
                (int(lo), int(hi), *spans[0].tolist(), *spans[1].tolist(), bool(valid))
                for (lo, hi), spans, valid in zip(
                    z["unit_bytes"][i], z["unit_ranges"][i], z["unit_valid"][i], strict=True
                )
            ]
        else:
            aln = align_response(r["y"], s, {"teacher": t}, invalid_utf8="mask")
            assert aln["response_text"] == text
            units = [
                (
                    m["byte_start"],
                    m["byte_end"],
                    *m["ranges"]["student"],
                    *m["ranges"]["teacher"],
                    m["valid"],
                )
                for m in aln["units"]
            ]
            teacher[i] = dict(
                p=list(prompt_ids(t.tokenizer, qs[r["q"]]["question"], False)),
                y=aln["native_response_ids"]["teacher"],
            )
        offsets = [u[0] for u in units]
        cand = list(manual_marks(key, r)) + list(calculations(text))
        if r["box"] and re.fullmatch(r"\\boxed\{-?\d+\}", r["box"]):
            delta = digit_offset(r["box"], qs[r["q"]]["answer"])
            if delta is not None:
                cand.append((text.rindex(r["box"]) + delta, "final", "box", ""))
        cand.extend(sibling(r, rows))
        cand.extend(layout(text))
        seen = set()
        for char, label, origin, detail in cand:
            byte = len(text[:char].encode())
            m = bisect_right(offsets, byte) - 1
            lo, hi, left, right, start, end, valid = units[m]
            assert lo <= byte < hi
            if m in seen or not valid:
                continue
            piece = raw[lo:hi].decode()
            if origin in ("formula", "paragraph", "heading", "emphasis") and re.search(r"\w", piece):
                continue
            if origin == "transition" and piece.strip() not in ("Now", "Next", "Finally", "First"):
                continue
            seen.add(m)
            cases.append(
                dict(
                    i=i,
                    q=r["q"],
                    lo=lo,
                    hi=hi,
                    left=left,
                    right=right,
                    start=start,
                    end=end,
                    label=label,
                    kind=origin,
                    detail=detail,
                    piece=piece,
                    relative=left / len(r["y"]),
                )
            )
    assert sum(c["kind"] == "review" for c in cases) == len(MANUAL.get(key, []))
    locked = dict(text_sha=sha256((DEST / f"{key}_text.json").read_bytes()).hexdigest(), cases=cases)
    save(DEST / f"{key}_labels.json", locked)
    print(key, Counter(c["label"] for c in cases), Counter(c["kind"] for c in cases))
    if teacher:
        save(DEST / f"{key}_teacher.json", dict(mode="teacher", inputs=teacher))


def tasks(key, *, include_archived=False):
    from steer_opd.math_data import prompt_ids
    from steer_opd.training.verl_entry import activate_verl

    sys.path.insert(0, str(ROOT / "runtime/training"))
    from v7 import build_solution_inputs, load_solutions, solution_manifest, rotate_blocks

    activate_verl()
    qs = read(TRAIN)[:32]
    gold = {q["id"]: str(q["answer"]) for q in qs}
    tok = tokenizer(MODELS[key])
    meta = solution_manifest("data/opd/dapo_tpass_splits_manifest_v1.json")
    plan = dict(
        solution_cache=meta,
        input_data_dir=meta["output_dir"],
        assets=dict(model_content_ids=dict(teacher=meta["teacher_model_content_id"])),
        settings=dict(train_batch_size=32, total_steps=1),
    )
    fallback = load_solutions(plan, gold)
    rr = read(DEST / f"{key}_text.json")
    locked = read(DEST / f"{key}_labels.json")
    assert locked["text_sha"] == sha256((DEST / f"{key}_text.json").read_bytes()).hexdigest()
    rows, inputs = [], {}
    refs = {}
    for r in rr:
        q = qs[r["q"]]
        rows.append(
            dict(
                token_ids=r["y"],
                question=q["question"],
                question_id=q["id"],
                sv_student_positive=r["ok"],
                sv_student_negative=r["wrong"],
            )
        )
        if not r["wrong"]:
            continue
        ids = sorted({j for c in locked["cases"] if c["i"] == r["i"] for j in range(c["left"], c["right"])})
        correct = next((s for s in rr if s["q"] == r["q"] and s["ok"]), None)
        refs[q["id"]] = (
            (
                "student",
                tok.decode(correct["y"], skip_special_tokens=True, clean_up_tokenization_spaces=False),
            )
            if correct
            else ("teacher", fallback[q["id"]]["text"])
        )
        if ids:
            inputs[r["i"]] = dict(
                y=r["y"], positions=ids, prompts=dict(plain=list(prompt_ids(tok, q["question"], False)))
            )
    pairing = rotate_blocks(refs, tok)
    ix = {q["id"]: i for i, q in enumerate(qs)}
    save(DEST / f"{key}_refs.json", {ix[q]: [v[0], ix.get(pairing.get(q))] for q, v in refs.items()})
    if key in ARCHIVE and not include_archived:
        return
    for name, rule in [("same", "solution_reverse"), ("shuffled", "solution_control")]:
        prepared, stats = build_solution_inputs(rows, tok, gold, fallback, 4, rule=rule)
        print(key, name, stats)
        assert not (set(stats["skipped"]) - {"singleton"})
        for i, p, y in prepared:
            if i in inputs:
                assert inputs[i]["y"] == y
                inputs[i]["prompts"][name] = p
    assert all("same" in inp["prompts"] for inp in inputs.values())
    save(DEST / f"{key}_student.json", dict(mode="student", inputs=inputs))


def joint_teacher():
    inputs = {}
    for key in ("deepseek", "olmo"):
        job = read(DEST / f"{key}_teacher.json")
        for idx, row in job["inputs"].items():
            assert len(row["p"]) + len(row["y"]) + 1 <= 49152
            inputs[f"{key}_{idx}"] = row
    save(DEST / "joint_teacher.json", dict(mode="teacher", inputs=inputs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("keys", nargs="*")
    args = p.parse_args()
    if args.stage == "joint_teacher":
        return joint_teacher()
    if not args.keys or set(args.keys) - set(MODELS):
        p.error("Specify at least one valid model key")
    for key in args.keys:
        {"prompts": prompts, "texts": texts, "annotate": annotate, "tasks": tasks}[args.stage](key)


if __name__ == "__main__":
    main()
