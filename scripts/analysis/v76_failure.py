"""Historical student comparison, isolating the accepted checkpoint history and paired flips."""

from pathlib import Path
import json
import re

import numpy as np
from v7_compare import compare_pair
from v76_report import ROOT, read
from steer_opd.resumable_core import atomic_json


def events(run, step):
    plan = read(run / 'metadata/plan.json')
    prior = plan.get('resume_source')
    start = prior['step'] if prior else 0
    values = events(Path(prior['source_plan']).parents[1], start) if prior else []
    for s in (run / 'logs/training_events.jsonl').read_text().splitlines():
        x = json.loads(s)
        if x['event'] in ('optimizer_update_committed', 'solution_stats') and start < x['step'] <= step:
            values.append(x)
    return values


def history(run, method, name):
    ev = events(run, 24)
    updates = [v for v in ev if v['event'] == 'optimizer_update_committed']
    assert [v['step'] for v in updates] == list(range(1, 25))
    stats = [v for v in ev if v['event'] == 'solution_stats']
    if method == 'v76g':
        assert [v['step'] for v in stats] == list(range(1, 25))
    folder = ROOT / 'outputs/step_6_summary' / name / 'steps24' / method
    out = []
    for i, x in enumerate(updates):
        f = folder / f'{i + 1:02d}' / 'outcomes.json'
        rec = read(f)['counts'] if f.exists() else None
        keys = ('pg_loss', 'grad_norm', 'train_rollout_logprob_abs_diff_mean')
        row = {k: x['metrics']['actor/' + k][0] for k in keys}
        if stats:
            s = stats[i]
            row.update(
                correct=s['pos_grpo_trajectories'] + s['pos_allright_skipped'],
                invalid=s['invalid_trajectories'],
                student=s['sources'].get('student', 0),
                teacher=s['sources'].get('teacher', 0),
                pos=s['pos_grpo_tokens'],
                neg=s['neg_opd_tokens'],
            )
            if rec:
                assert row['correct'] == rec['correct'] and row['invalid'] == rec['invalid']
        else:
            row.update(correct=rec['correct'], invalid=rec['invalid'])
        out.append(row)

    def pool(rows):
        ans = dict(
            correct=sum(x['correct'] for x in rows),
            invalid=sum(x['invalid'] for x in rows),
            **{k: float(np.mean([x[k] for x in rows])) for k in keys},
        )
        ans.update(accuracy=ans['correct'] / (128 * len(rows)))
        if stats:
            for k in ('student', 'teacher', 'pos', 'neg'):
                ans[k] = sum(x[k] for x in rows)
            ans.update(
                positive_share=ans['pos'] / (ans['pos'] + ans['neg']),
                teacher_share=ans['teacher'] / (ans['teacher'] + ans['student']),
            )
        return ans

    return dict(rows=out, blocks=[pool(out[i : i + 8]) for i in range(0, 24, 8)], all=pool(out))


def pairs(left, right):
    def answer(path):
        return {(r['question_id'], r['sample_index']): r for r in read(path / 'responses.json')}

    a, b = answer(left), answer(right)
    assert a.keys() == b.keys() and len(a) == 620

    def normal(x):
        return x['finish_reason'] == 'stop' and x['stop_reason'] != 'repetition_detected'

    def describe(sub):
        if not sub:
            return dict(n=0)
        length = np.array([[x['token_count'], y['token_count']] for x, y in sub])
        d = length[:, 1] - length[:, 0]
        return dict(
            n=len(sub),
            shorter=int((d < 0).sum()),
            median=np.median(length, axis=0).tolist(),
            mean=length.mean(0).tolist(),
            median_delta=float(np.median(d)),
            reflection=[
                sum(bool(re.search(r'\b(wait|alternatively)\b', r[j]['text'], re.I)) for r in sub)
                for j in (0, 1)
            ],
        )

    result = {}
    for bench in ('MATH-500', 'AIME2025'):
        sub = [(x, b[k]) for k, x in a.items() if x['benchmark'] == bench]
        complete = [(x, y) for x, y in sub if normal(x) and normal(y)]
        result[bench] = dict(
            all=describe(sub),
            both_normal=describe(complete),
            win=describe([(x, y) for x, y in complete if not x['correct'] and y['correct']]),
            loss=describe([(x, y) for x, y in complete if x['correct'] and not y['correct']]),
            right=describe([(x, y) for x, y in complete if x['correct'] and y['correct']]),
            wrong=describe([(x, y) for x, y in complete if not x['correct'] and not y['correct']]),
        )
    return result


if __name__ == '__main__':
    report = {}
    for name, sub in [('granite41_3b', 'granite41_3b'), ('v76_checks', 'v7')]:
        folders = []
        for arm in ('vanilla', 'v76g'):
            (path,) = (ROOT / 'outputs/step_5_eval' / sub).glob(
                'formal_*_tpass_' + arm + '*step24_*rope32_shared60'
            )
            folders.append(path)
        report[name] = z = compare_pair(24, *folders, 'v76g', allow_context_change=(sub == 'granite41_3b'))
        z['paired_lengths'] = pairs(*folders)
        for key in ('vanilla', 'v76g'):
            z[key] = history(Path(z['methods'][key]['run_dir']), key, name)
            print(
                name,
                key,
                [
                    [
                        round(x[k], 4)
                        for k in ('accuracy', 'grad_norm', 'pg_loss')
                        + (('positive_share', 'teacher_share') if key == 'v76g' else ())
                    ]
                    for x in z[key]['blocks']
                ],
            )
        for k, p in z['paired_lengths'].items():
            print(
                k,
                'mean',
                p['all']['mean'],
                'markers',
                p['all']['reflection'],
                'shorter',
                [(g, p[g]['n'], p[g].get('shorter')) for g in ('win', 'loss', 'right', 'wrong')],
            )
    atomic_json(ROOT / 'outputs/step_6_summary/transfer/historical.json', report)
