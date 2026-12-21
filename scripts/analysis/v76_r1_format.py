"""Reproduce the teacher examples with a closed reasoning section for R1 prompts."""

from hashlib import sha256
import json

from steer_opd.resumable_core import atomic_json, read_json
from steer_opd.sft_baseline import final_boxed_answer
from v76_paths import ROOT, BASE, R1_CLOSED, student


SOURCE = ROOT / 'data/opd/dapo_tpass_n2048_sft_train_v1/sft_teacher_le8k.jsonl'
TARGET = BASE / R1_CLOSED / 'closed_targets.jsonl'


def close(text):
    if '<think>' in text or text.count('</think>') > 1:
        raise ValueError('Unexpected nested reasoning sections')
    answer = final_boxed_answer(text.split('</think>')[-1])
    if not answer:
        raise ValueError('Missing complete final answer')
    if '</think>' in text:
        return text
    return text.rstrip() + '\n</think>\n\n' + answer


def transformed():
    source = SOURCE.read_bytes()
    manifest = read_json(SOURCE.with_name('sft_teacher_le8k_manifest.json'))
    assert sha256(source).hexdigest() == manifest['sft_teacher_le8k_sha256']
    rows = [json.loads(s) for s in source.splitlines()]
    assert len(rows) == len({r['id'] for r in rows}) == 1726
    assert sum('</think>' not in r['response'] for r in rows) == 1469
    return b''.join(
        (json.dumps(dict(r, response=close(r['response'])), ensure_ascii=False) + '\n').encode()
        for r in rows
    )


def main():
    from transformers import AutoTokenizer
    from steer_opd.math_data import prompt_ids

    payload = transformed()
    tok = AutoTokenizer.from_pretrained(ROOT / student('deepseek'), local_files_only=True)
    lengths = []
    for line in payload.splitlines():
        row = json.loads(line)
        prompt = prompt_ids(tok, row['question'], enable_thinking=False)
        assert prompt[-2:] == [151648, 198]
        answer = tok.encode(row['response'], add_special_tokens=False) + [tok.eos_token_id]
        assert answer.count(151649) == 1 and 151648 not in answer
        lengths.append(len(prompt) + len(answer))
    assert max(lengths) <= 16384
    TARGET.parent.mkdir(exist_ok=True, parents=True)
    if TARGET.exists():
        assert TARGET.read_bytes() == payload
    else:
        with TARGET.open('xb') as f:
            f.write(payload)
    info = dict(
        source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
        target_sha256=sha256(payload).hexdigest(),
        changed=1469, unchanged=257, maximum_length=max(lengths),
    )
    atomic_json(TARGET.with_suffix('.json'), info)
    print(info)


if __name__ == '__main__':
    main()
