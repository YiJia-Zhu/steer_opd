"""Student-only resampling from frozen natural prefixes, before evaluating alternatives."""

import argparse
from hashlib import sha256

from v77_natural import DEST, MODELS, ROOT, TRAIN, read, result, save, tokenizer
from v77_positions import ORDER, OUT, STEM, controls


def candidates(key):
    doc = read(OUT / (STEM + ".json"))
    model = doc["models"][key]
    path = DEST / f"{key}_labels.json"
    assert sha256(path.read_bytes()).hexdigest() == model["sha256"]
    locked = read(path)
    assert sha256((DEST / f"{key}_text.json").read_bytes()).hexdigest() == locked["text_sha"]
    points = [dict(zip(doc["fields"], v, strict=True)) for v in model["points"]]
    style = {(r["row"], r["pos"]) for _, r in controls(points, "error")}
    cases = []
    for c, r in zip(locked["cases"], points, strict=True):
        assert (c["i"], c["left"], c["label"]) == (r["row"], r["pos"], r["label"])
        if c["label"] == "error" or (c["i"], c["left"]) in style:
            cases.append(c)
    return cases


def prepare(key):
    from steer_opd.math_data import prompt_ids

    qs = read(TRAIN)[:32]
    rows = read(DEST / f"{key}_text.json")
    tok = tokenizer(MODELS[key])
    prefixes = []
    for c in candidates(key):
        r = rows[c["i"]]
        assert r["wrong"] and r["q"] == c["q"]
        p = list(prompt_ids(tok, qs[c["q"]]["question"], False))
        prefixes.append(p + r["y"][: c["left"]])
    print(key, len(prefixes), max(map(len, prefixes)))
    save(DEST / f"{key}_fork.json", dict(mode="fork", inputs=prefixes))


def samples(key):
    from steer_opd.checkpoint_identity import checkpoint_content_id
    from steer_opd.compass_alignment import ByteLevelCodec

    prepare(key)
    full = result(key + "_fork")
    assert full["model"] == checkpoint_content_id(ROOT / "assets/models" / MODELS[key])
    codec = ByteLevelCodec(tokenizer(MODELS[key]))
    rows = read(DEST / f"{key}_text.json")
    for n, (c, outputs) in enumerate(zip(candidates(key), full["rows"], strict=True)):
        assert len(outputs) == 16
        r = rows[c["i"]]
        original = r["y"][c["left"] :]
        yield n, c, original, outputs, codec


def inspect(key):
    for n, c, original, outputs, codec in samples(key):

        def tail(ids):
            return codec.bytes([i for i in ids[:24] if i not in codec.eos]).decode(errors="replace")

        changed = {tail(y) for y in outputs if y and original[0] != y[0]}
        if changed:
            print(n, c["label"], c["i"], repr(tail(original)), "=>", sorted(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "inspect"])
    parser.add_argument("keys", nargs="*", default=ORDER)
    args = parser.parse_args()
    for key in args.keys:
        {"prepare": prepare, "inspect": inspect}[args.stage](key)
