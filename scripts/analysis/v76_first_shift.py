"""Compare frozen and online first batches as multisets within each question."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from steer_opd.resumable_core import atomic_json, read_json
from v7_batch import gather
from v76_paths import BASE, FIRST, LOW_KEYS, student
from v76_stage import locations, stage_dir


def summary(folder):
    rows = gather(folder)
    labels = read_json(folder / 'outcomes.json')['rows']
    with np.load(next(folder.glob('*.npz'))) as z:
        masks = np.split(z['alignment_mask'].astype(bool), z['alignment_mask_offsets'][1:-1])
    wins = Counter(x['q'] for x in labels if x['correct'])
    eligible = Counter()
    eligible_rows = 0
    for r, x, mask in zip(rows, labels, masks, strict=True):
        assert (r['question_id'], r['student_sha256'], len(mask)) == (x['q'], x['sha256'], x['length'])
        if x['correct'] and wins[x['q']] < 4:
            assert x['eos']
            eligible[x['q']] += int(mask.sum())
            eligible_rows += 1
    return rows, dict(correct=sum(wins.values()), unfinished=sum(not x['eos'] for x in labels),
                      mixed_questions=len(eligible), eligible_rows=eligible_rows,
                      aligned_bonus_tokens=sum(eligible.values()), by_question=eligible)


def prefix_counts(left, right):
    """Count matching prefixes without inventing per-trajectory seeds after packing."""
    counts = {}
    for n in (16, 128, 512, 2048, None):
        a, b = [Counter((r['question_id'], tuple(r['token_ids'][:n])) for r in rows)
                for rows in (left, right)]
        counts[str(n) if n else 'full'] = sum((a & b).values())
    return counts


def audit(key):
    from v76_online import second_batch

    frozen = FIRST[key]
    stage = stage_dir(key, 2, True)
    online = stage / 'vanilla' / '01'
    evaluation = locations(key, 'vanilla', 2, True)[2]
    metadata = Path(read_json(evaluation / 'summary.json')['run_dir']) / 'metadata'
    rollout = read_json(frozen / 'rollout.json')
    seeds = read_json(metadata / 'rollout_seeds' / 'train_step_000001.json')
    assert seeds['status'] == 'completed' and seeds['step'] == 1
    assert seeds['question_ids'] == [r['question_id'] for r in rollout['rows']]
    assert seeds['seeds'] == rollout['seeds'] == [42, 43, 44, 45]*32
    for field in ('temperature', 'top_p', 'top_k', 'presence_penalty'):
        assert seeds[field] == rollout['sampling'][field]
    assert seeds['max_new_tokens'] == rollout['sampling']['max_tokens']
    model = read_json(BASE / key / 'score_meta.json')['model']
    for root, plan, binding in [(frozen, read_json(frozen / 'plan.json'), rollout['binding']),
                                (online, read_json(metadata / 'plan.json'), seeds['plan_binding'])]:
        manifest, = root.glob('?' * 64 + '.json')
        assert read_json(manifest)['plan_binding'] == plan['binding'] == binding
        assert plan['student'] == student(key) and plan['assets']['model_content_ids']['student'] == model
    left, a = summary(frozen)
    right, b = summary(online)
    assert all(x['token_ids'] == r['token_ids'] and x['question_id'] == r['question_id']
               for x, r in zip(left, rollout['rows'], strict=True))
    prompts = [Counter((r['question_id'], tuple(r['prompt_token_ids'])) for r in rows) for rows in (left, right)]
    assert prompts[0] == prompts[1]
    shift = second_batch(frozen, online)
    report = dict(frozen=a, online=b, model=model, matched=prefix_counts(left, right),
                  same_k=sum(d == 0 for d in shift['by_question'].values()),
                  both_mixed=len(set(a['by_question']) & set(b['by_question'])),
                  online_minus_frozen=shift)
    atomic_json(BASE / key / 'first_shift.json', report)
    print(key, report['matched'], report['same_k'], report['both_mixed'],
          [v['aligned_bonus_tokens'] for v in (a, b)], shift['delta_pp'], shift['ci95_pp'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('students', nargs='+', choices=LOW_KEYS.values())
    for key in parser.parse_args().students:
        audit(key)
