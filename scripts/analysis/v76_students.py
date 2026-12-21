"""Replay the paired student audits from the committed evaluations and archived scorer inputs."""

import argparse
from collections import Counter
import json

import numpy as np

from v76_formal_audit import ROOT, totals, read, activate_verl, load_solutions, audit
from v76_stage import TAGS, contrast, locations, stage_dir
from v76_online import first_batch, second_batch, routing
from v76_benchmarks import analyze
from v76_answer_audit import main as answer_audit
from v76_lengths import summarize
from v76_failure import pairs
from v76_acceptance import audit as acceptance
from steer_opd.resumable_core import atomic_json


def alignment(path):
    """Count by span width, including scored terminals and excluding unmatched ones."""
    with np.load(next(path.glob('*.npz'))) as data:
        roles = json.loads(data['metadata_utf8'].tobytes())['alignment_roles']
        valid = data['unit_valid']
        ranges = data['unit_ranges'][valid]
        lengths = ranges[:, :, 1] - ranges[:, :, 0]
        s, t = (lengths[:, roles.index(k)] for k in ('student', 'teacher'))
        body = len(data['source_token_ids']) - len(data['terminal_unscored_positions'])
        result = Counter(
            body=body,
            valid=int(s.sum()),
            one_to_one=int(((s == 1) & (t == 1)).sum()),
            one_to_many=int(((s == 1) & (t > 1)).sum()),
            many_to_one=int(s[(s > 1) & (t == 1)].sum()),
            many_to_many=int(s[(s > 1) & (t > 1)].sum()),
        )
        assert result['valid'] == int(data['alignment_mask'].sum()) <= body
        assert sum(result.values()) == body + 2 * result['valid']
        return result


def training(key, name, steps, low_lr=False):
    from transformers import AutoTokenizer

    _, cfg, folder = locations(key, name, steps, low_lr)
    run = ROOT / read(folder / 'summary.json')['run_dir']
    plan = read(run / 'metadata/plan.json')
    events = [json.loads(s) for s in (run / 'logs/training_events.jsonl').read_text().splitlines()]
    updates = [e for e in events if e['event'] == 'optimizer_update_committed']
    assert [e['step'] for e in updates] == list(range(1, steps + 1))
    assert all(e['metrics']['actor/lr'] == [cfg['training']['learning_rate']] for e in updates)
    root = stage_dir(key, steps, low_lr) / name
    paths = [root / f'{i:02d}' for i in range(1, steps + 1)]
    batches = [read(p / 'outcomes.json') for p in paths]
    assert len({r['q'] for b in batches for r in b['rows']}) == steps * 32
    retired = {e['step']: e['request_id'] for e in events if e['event'] == 'batch_artifacts_retired'}
    for i, path in enumerate(paths, 1):
        proof = read(path / 'complete.json')
        assert proof['plan_binding'] == plan['binding'] and proof['request_id'] == retired[i]
        assert (path / (proof['request_id'] + '.json')).is_file()
        if plan.get('v7_pool') == 'solution_reverse':
            invalid = [
                j for j, row in enumerate(batches[i - 1]['rows']) if not row['correct'] and not row['wrong']
            ]
            assert proof['skipped_invalid'] == invalid
    out = dict(
        all=totals(batches),
        per_batch=[totals([b]) for b in batches],
        lengths=summarize(root),
        alignment=sum((alignment(p) for p in paths), Counter()),
        metrics=[{k: v for k, v in e['metrics'].items() if k.startswith('actor/')} for e in updates],
    )
    if plan['settings'].get('v61_srpo_lambda_grpo') is not None:
        logs = [e for e in events if e['event'] == 'v61_srpo_routing_stats']
        out['routing'] = [routing(b, e) for b, e in zip(batches, logs, strict=True)]
    if plan.get('v7_pool') == 'scaled_bonus':
        assert 'solution_cache' not in plan
        logs = [e for e in events if e['event'] == 'v7_pool']
        out['routing'] = []
        for i, (batch, event) in enumerate(zip(batches, logs, strict=True), 1):
            assert event['step'] == i and event['rule'] == 'scaled_bonus'
            assert event['successful_rollouts'] == sum(r['correct'] for r in batch['rows'])
            assert 0 <= event['bonus_scale'] <= 1
            assert event['pooled_failed_penalty'] == event['raw_failed_penalty']
            out['routing'].append({k: event[k] for k in (
                'bonus_scale', 'eligible_positive_tokens', 'positive_tokens', 'valid_tokens',
                'mixed_questions', 'successful_rollouts', 'pooled_positive_penalty', 'raw_positive_penalty'
            )})
    if 'solution_cache' in plan:
        gold = {
            q['id']: str(q['answer']) for q in read(ROOT / plan['input_data_dir'] / 'questions_source.json')
        }
        tok = AutoTokenizer.from_pretrained(ROOT / cfg['student'], local_files_only=True)
        cache = load_solutions(plan, gold)
        scores = [e for e in events if e['event'] == 'solution_stats']
        out.update(references=[], routing=[], reference_uses=Counter())
        for i, (path, event) in enumerate(zip(paths, scores, strict=True), 1):
            assert event['step'] == i
            if plan['v7_pool'] in ('solution_bounded', 'solution_retained', 'solution_opd_plus',
                                   'solution_reference_discount'):
                assert event['rescored_trajectories'] == sum(r['wrong'] for r in batches[i - 1]['rows'])
                assert 0 <= event['modified_tokens'] <= event['rescored_tokens'] <= event['total_valid_tokens']
                out['routing'].append({k: event[k] for k in (
                    'total_valid_tokens', 'rescored_tokens', 'modified_tokens', 'rescored_trajectories'
                )})
                if plan['v7_pool'] == 'solution_opd_plus':
                    records = batches[i - 1]['rows']
                    wins = Counter(r['q'] for r in records if r['correct'])
                    with np.load(next(path.glob('*.npz'))) as archive:
                        masks = np.split(archive['alignment_mask'], archive['alignment_mask_offsets'][1:-1])
                    bonus = sum(int(m.sum()) for m, r in zip(masks, records, strict=True)
                                if r['correct'] and wins[r['q']] < 4)
                    assert event['positive_bonus_tokens'] == bonus
                    out['routing'][-1]['positive_bonus_tokens'] = bonus
            else:
                out['routing'].append(routing(batches[i - 1], event))
            ref = audit(path, tok, cache, gold, rule=plan['v7_pool'])
            for k in ('sources', 'skipped', 'input_tokens', 'max_length'):
                assert ref[k] == event[k], (i, k)
            out['references'].append(ref)
            out['reference_uses'].update(ref['sources'])
    print(name, out['all'], out.get('reference_uses'))
    atomic_json(root / 'training.json', out)
    return paths


def main(key, steps, methods, low_lr=False):
    activate_verl()
    assert methods[0] == 'vanilla' and len(set(methods)) == len(methods) >= 2
    base = stage_dir(key, steps, low_lr)
    suffix = '' if steps == 2 else str(steps)
    folders = {m: locations(key, m, steps, low_lr)[2] for m in methods}
    benchmarks = analyze(methods, step=steps, eval_dirs=folders)
    atomic_json(base / f'benchmarks{suffix}.json', benchmarks)
    answer_audit(steps == 24, steps, base=base)
    control = training(key, 'vanilla', steps, low_lr)
    for arm in methods[1:]:
        data = contrast(steps, folders['vanilla'], folders[arm], arm)
        assert data == read(base / f'pair_{arm}.json')
        trial = training(key, arm, steps, low_lr)
        changes = [second_batch(a, b) for a, b in zip(control, trial, strict=True)]
        left, right = [
            [(r['q'], r['sha256']) for r in read(p / 'outcomes.json')['rows']] for p in (control[0], trial[0])
        ]
        equal = sum((Counter(left) & Counter(right)).values())
        initial = first_batch(control[0], trial[0]) if left == right else None
        report = dict(
            training=changes,
            matched_first_trajectories=equal,
            initial=initial,
            eval_lengths=pairs(folders['vanilla'], folders[arm]),
        )
        atomic_json(base / f'details_{arm}.json', report)
        if key.endswith('_sft54'):
            acceptance(key, steps, arm, low_lr)
        print(
            arm,
            'first identical',
            equal,
            'delta',
            data['comparisons'][arm]['delta_pp'],
            'CI',
            data['comparisons'][arm]['ci95_pp'],
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('student', choices=TAGS)
    parser.add_argument('steps', type=int, choices=[2, 24])
    parser.add_argument('methods', nargs='+')
    parser.add_argument('--low-lr', action='store_true')
    args = parser.parse_args()
    main(args.student, args.steps, args.methods, args.low_lr)
