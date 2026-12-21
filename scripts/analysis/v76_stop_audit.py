"""Separate last-box grading from the requirement of normal termination."""

import argparse
from collections import Counter
from functools import lru_cache
import json
import re

from steer_opd.resumable_core import atomic_json, read_json
from steer_opd.sft_baseline import final_boxed_answer
from steer_opd.training.p0_protocol import graded_correct
from steer_opd.training.verl_entry import activate_verl
from v76_paths import ROOT, TAGS
from v76_stage import stage_dir


def repeated_box(text, answer):
    if not answer:
        return False
    box = re.escape(answer)
    return bool(re.search(box + r'(?:\s*' + box + r')+\s*$', text))


def sft_summary():
    path = ROOT / 'data/opd/dapo_tpass_n2048_sft_train_v1/sft_teacher_le8k.jsonl'
    counts = Counter()
    for line in path.read_text().splitlines():
        text = json.loads(line)['response']
        box = final_boxed_answer(text)
        counts['total'] += 1
        counts['adjacent_end'] += repeated_box(text, box)
        counts['same_box_anywhere'] += bool(box and text.count(box) > 1)
    return counts


check = lru_cache(None)(graded_correct)


def audit(rows):
    out = Counter()
    for r in rows:
        stop = 'normal' if r['eos'] else ('limit' if r['length'] == 16384 else 'repeat')
        boxed = r['answer']
        hit = bool(boxed and check(boxed, r['gold']))
        adjacent = repeated_box(r['tail'], boxed)
        assert (r['eos'] and hit) == r['correct']
        out.update(n=1, official=r['correct'], last_box_correct=hit)
        out[stop] += 1
        out[stop + '_hit'] += hit
        out[stop + '_adjacent'] += adjacent
        out[stop + '_adjacent_hit'] += adjacent and hit
    return out


def main(key, steps):
    activate_verl()
    folder = stage_dir(key, steps, steps == 2)
    result = dict(sft=sft_summary(), arms={})
    print('SFT', result['sft'])
    for arm in sorted(folder.glob('*/train.log')):
        paths = sorted(arm.parent.glob('??/outcomes.json'))
        batches = []
        for i, path in enumerate(paths, 1):
            assert int(path.parent.name) == i
            batch = read_json(path)
            row = audit(batch['rows'])
            c = batch['counts']
            assert row['n'] == 128 and row['official'] == c['correct']
            assert row['normal'] == c['normal_eos'] and row['limit'] == c['length_limit']
            batches.append(row)
        result['arms'][arm.parent.name] = batches
        for start in range(0, len(batches), 8):
            print(arm.parent.name, start+1, min(len(batches), start+8), dict(sum(batches[start:start+8], Counter())))
    atomic_json(folder / 'stop_audit.json', result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key', choices=TAGS)
    p.add_argument('steps', type=int, choices=[2, 24])
    args = p.parse_args()
    main(args.key, args.steps)
