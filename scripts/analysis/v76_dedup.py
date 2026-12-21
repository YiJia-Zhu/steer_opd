"""Isolate repeated SFT conclusions while keeping question order and final answers."""

from hashlib import sha256
import json
import re

from v76_paths import BASE, GRANITE_DEDUP, ROOT, student
from v76_r1_format import SOURCE
from steer_opd.resumable_core import atomic_json, read_json
from steer_opd.sft_baseline import final_boxed_answer

TARGET = BASE / GRANITE_DEDUP / 'dedup_targets.jsonl'


def deduplicate(text):
    answer = final_boxed_answer(text)
    if not answer:
        raise ValueError('Empty final answer in a verified example')
    first = re.search(r'(?m)^[ \t]*' + re.escape(answer) + r'[ \t]*$', text)
    if not first:
        return text
    tail = text[first.start():]
    # Never cut a reasoning section, discard a different boxed value, or
    # train an end token at a box embedded in an equation.
    if ('</think>' in tail or '<think>' in tail or tail.count(answer) < 2
            or tail.count(r'\boxed') != tail.count(answer)):
        return text
    return text[:first.end()].rstrip()


def transformed():
    source = SOURCE.read_bytes()
    meta = read_json(SOURCE.with_name('sft_teacher_le8k_manifest.json'))
    assert sha256(source).hexdigest() == meta['sft_teacher_le8k_sha256']
    rows = [json.loads(line) for line in source.splitlines()]
    assert len(rows) == len({r['id'] for r in rows}) == 1726
    for r in rows:
        old = r['response']
        new = deduplicate(old)
        assert old.startswith(new) and final_boxed_answer(new) == final_boxed_answer(old)
        assert new.count('</think>') == old.count('</think>')
        r['response'] = new
    return b''.join((json.dumps(r, ensure_ascii=False) + '\n').encode() for r in rows)


def main():
    from transformers import AutoTokenizer
    from steer_opd.math_data import prompt_ids

    tok = AutoTokenizer.from_pretrained(ROOT / student('granite'), local_files_only=True)
    payload = transformed()
    lengths, changes = [], []
    original = SOURCE.read_bytes()
    total = 0
    for a, b in zip(original.splitlines(), payload.splitlines(), strict=True):
        source, trial = json.loads(a), json.loads(b)
        target = trial.pop('response')
        old = source.pop('response')
        assert source == trial
        n = len(tok.encode(target, add_special_tokens=False)) + 1
        total += n
        lengths.append(len(prompt_ids(tok, source['question'], False)) + n)
        if target != old:
            changes.append(source['id'])
    assert max(lengths) <= 16384
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        assert TARGET.read_bytes() == payload
    else:
        with TARGET.open('xb') as f:
            f.write(payload)
    info = dict(changed=len(changes), samples=len(lengths), response_tokens=total,
                maximum_length=max(lengths), source_sha256=sha256(original).hexdigest(),
                target_sha256=sha256(payload).hexdigest())
    atomic_json(TARGET.with_suffix('.json'), dict(info, changed_ids=changes))
    print(info)


if __name__ == '__main__':
    main()
