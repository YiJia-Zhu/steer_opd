"""Count literal answer restatements in pinned, outcome-verified full solutions."""

import json
from hashlib import sha256

import numpy as np

from v76_report import D, ROOT, read


def markers(text, answer):
    answer_box = '\\boxed{' + str(answer) + '}'
    parts = text.split(answer_box)
    return dict(
        boxes=text.count('\\boxed{'),
        gold_boxes=len(parts) - 1,
        adjacent=any(not gap.strip() for gap in parts[1:-1]),
        first_fraction=len(parts[0]) / max(1, len(text)) if len(parts) > 1 else None,
    )


def summarize(rows):
    def summary(group):
        length = [v['length'] for v in group]
        return dict(
            n=len(group),
            median_tokens=float(np.median(length)) if length else None,
            mean_tokens=float(np.mean(length)) if length else None,
            any_box=sum(v['boxes'] > 0 for v in group),
            gold_box=sum(v['gold_boxes'] > 0 for v in group),
            repeated_gold=sum(v['gold_boxes'] >= 2 for v in group),
            four_plus=sum(v['gold_boxes'] >= 4 for v in group),
            adjacent=sum(v['adjacent'] for v in group),
            first_before_half=sum(
                v['first_fraction'] is not None and v['first_fraction'] < 0.5 for v in group
            ),
        )

    return dict(
        all=summary(rows),
        short=summary([r for r in rows if r['length'] <= 8192]),
        long=summary([r for r in rows if r['length'] > 8192]),
    )


def main():
    manifest = read(ROOT / 'data/opd/dapo_tpass_splits_manifest_v1.json')
    pool = ROOT / manifest['output_dir'] / 'questions_source.json'
    assert sha256(pool.read_bytes()).hexdigest() == manifest['questions_sha256']
    qs = read(pool)
    ids = {q['id']: q for q in qs}
    assert len(ids) == len(qs) == 10336
    stats = {}
    binding = read(D / 'source_audit.json')
    h = sha256()
    with (ROOT / manifest['teacher_reference_rollouts']).open('rb') as file:
        for line in file:
            h.update(line)
            if len(line) < 12 or line.split(b'"', 4)[3].decode() not in ids:
                continue
            r = json.loads(line.strip().rstrip(b','))
            q = r['id']
            assert q not in stats and r['model_content_id'] == manifest['teacher_model_content_id']
            assert ids[q]['question'] == r['question'] and str(r['answer']) == str(ids[q]['answer'])
            assert r['finish_reason'] == 'stop' and r['stop_reason'] != 'repetition_detected'
            stats[q] = dict(length=len(r['token_ids']), **markers(r['text'], r['answer']))
    assert h.hexdigest() == manifest['teacher_reference_sha256'] and set(stats) == set(ids)
    data = {
        'pool': summarize(list(stats.values())),
        'scheduled24': summarize([stats[q['id']] for q in qs[:768]]),
    }
    for key, panel in binding.items():
        selected = [stats[q] for q, rec in panel['by_question'].items() if rec['src'] == 'teacher']
        data[key] = summarize(selected)
    data['by_question'] = stats
    (D / 'reference_quality.json').write_text(json.dumps(data, indent=1, allow_nan=False) + '\n')
    for k, v in data.items():
        if k == 'by_question':
            continue
        print(k, v['all'])
        if k == 'pool':
            print('long', v['long'], 'short', v['short'])


if __name__ == '__main__':
    main()
