"""Check how many archived trajectories solved the problem before a failed stop."""

import argparse
from collections import Counter, defaultdict

import numpy as np

from dapo_compare import paired
from v7_batch import gather
from v76_paths import ROOT, student
from v76_stage import stage_dir, read
from v76_stop_audit import check, activate_verl
from steer_opd.sft_baseline import final_boxed_answer
from steer_opd.resumable_core import atomic_json


def first_box(text):
    # Use the same nested-brace parser as for the final answer. Ignore earlier
    # unterminated boxes, and never look at the gold value to select a box.
    chunks = text.split(r'\boxed')
    for chunk in chunks[1:]:
        answer = final_boxed_answer(r'\boxed' + chunk)
        if answer:
            return answer
    return None


def signals(text, row):
    first = first_box(text)
    last = final_boxed_answer(text)
    assert last == row['answer']
    a = bool(first and check(first, row['gold']))
    b = bool(last and check(last, row['gold']))
    assert (b and row['eos']) == row['correct']
    return Counter(
        total=1, stopped=row['eos'], correct=row['correct'], any_box=bool(first),
        first_correct=a, last_correct=b, first_correct_unfinished=a and not row['eos'],
        first_right_lost=a and not b, first_wrong_fixed=b and not a,
        repeated_correct=a and text.count(first) >= 3,
        raw_tokens=row['length'], invalid_tokens=row['length'] if not row['eos'] else 0,
    )


def window(base, arms, start, tokenizer):
    results, keyed = {}, {}
    for arm in arms:
        counts = defaultdict(Counter)
        for step in range(start, start + 8):
            folder = base / arm / f'{step:02d}'
            logged = read(folder / 'outcomes.json')['rows']
            for raw, row in zip(gather(folder), logged, strict=True):
                assert raw['student_sha256'] == row['sha256'] and raw['question_id'] == row['q']
                text = tokenizer.decode(raw['token_ids'], skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)
                counts[row['q']].update(signals(text, row))
        assert len(counts) == 256 and all(x['total'] == 4 for x in counts.values())
        keyed[arm] = counts
        total = Counter()
        for item in counts.values():
            total.update(item)
        assert total['last_correct'] == total['first_correct'] - total['first_right_lost'] + total['first_wrong_fixed']
        results[arm] = total
    left, right = [keyed[arm] for arm in arms]
    assert left.keys() == right.keys()
    differences = {}
    for signal in ('stopped', 'correct', 'any_box', 'first_correct', 'last_correct'):
        values = np.array([right[q][signal] - left[q][signal] for q in sorted(left)]) / 4
        differences[signal] = dict(
            **paired([values], np.random.default_rng(42)),
            variance_pp2=float((100 * values).var(ddof=1) / len(values)),
        )
    return dict(counts=results, differences=differences)


def main(key, candidate):
    from transformers import AutoTokenizer

    activate_verl()
    tok = AutoTokenizer.from_pretrained(ROOT / student(key), local_files_only=True)
    base = stage_dir(key, 24)
    report = {}
    for start in (1, 9, 17):
        result = window(base, ('vanilla', candidate), start, tok)
        report[str(start)] = result
        print(start, result['counts'], flush=True)
    atomic_json(base / f'prefix_{candidate}.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key')
    p.add_argument('candidate')
    args = p.parse_args()
    main(args.key, args.candidate)
