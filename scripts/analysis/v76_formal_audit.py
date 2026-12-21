"""Reconstruct full reference choices and paired training outcomes from formal scorer batches."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from v76_sources import ROOT, activate_verl, audit, load_solutions
from v76_online import D, first_batch, routing, second_batch
from v7_compare import training_receipts
from v76_report import read
from v76_compare import paired
from steer_opd.resumable_core import atomic_json


def totals(rows):
    samples = [r for b in rows for r in b['rows']]
    n = len(samples)
    return dict(
        trajectories=n,
        correct=sum(s['correct'] for s in samples),
        wrong=sum(s['wrong'] for s in samples),
        invalid=sum(not s['wrong'] and not s['correct'] for s in samples),
        normal=sum(s['eos'] for s in samples),
        tokens=sum(s['length'] for s in samples),
        over8k=sum(s['length'] > 8192 for s in samples),
        limit=sum(s['length'] == 16384 for s in samples),
    )


def history(run, name, steps, *, base=D):
    """Walk completed prior runs without moving any events into the extension."""
    plan = read(run / 'metadata/plan.json')
    target = plan['settings']['total_steps']
    start = plan.get('resume_source', {}).get('step', 0)
    assert 0 <= start < steps <= target <= 64
    events, paths = [], []
    if start:
        previous = (ROOT / Path(plan['resume_source']['source_plan'])).parents[1]
        assert previous.name == run.name.replace(f'_step{target}_', f'_step{start}_')
        events, paths = history(previous, name, start, base=base)
    for line in (run / 'logs/training_events.jsonl').read_text().splitlines():
        event = json.loads(line)
        if event['event'] in ('optimizer_update_committed', 'solution_stats') and event['step'] <= steps:
            assert event['step'] > start
            events.append(event)
    paths.extend(base / f'steps{target}' / name / f'{i:02d}' for i in range(start + 1, steps + 1))
    return events, paths


def main(steps, *, base=D, config_pattern='dapo_tpass_{name}_step{target}_rope32.json'):
    activate_verl()
    from transformers import AutoTokenizer

    methods = ('vanilla', 'v76g')
    panels = {}
    receipts = []
    out = {'steps': steps, 'methods': {}, 'references': {}}
    for name in methods:
        target = 24 if steps <= 24 else steps
        cfg = read(ROOT / 'configs/opd' / config_pattern.format(name=name, target=target))
        (run,) = ROOT.glob('outputs/step_4_train/ablation/*/*/shared/' + cfg['run_name'])
        plan = read(run / 'metadata/plan.json')
        assert (plan['student'], plan['teacher']) == (cfg['student'], cfg['teacher'])
        receipts.append(training_receipts(run, steps))
        assert receipts[-1] == receipts[0] and receipts[-1]['actor_rope_fp32']
        events, paths = history(run, name, steps, base=base)
        updates = [e for e in events if e['event'] == 'optimizer_update_committed']
        assert [e['step'] for e in updates] == list(range(1, steps + 1))
        assert all(e['metrics']['actor/lr'] == [1e-6] for e in updates)
        panels[name] = paths
        batches = [read(p / 'outcomes.json') for p in paths]
        qs = [set(r['q'] for r in batch['rows']) for batch in batches]
        assert len(set.union(*qs)) == 32 * steps
        out['methods'][name] = dict(
            all=totals(batches), per_batch=[totals([batch]) for batch in batches],
            grad_norm=[e['metrics']['actor/grad_norm'][0] for e in updates],
        )
        if name == 'vanilla':
            assert not plan.get('solution_cache')
            continue
        assert plan['v7_pool'] == 'solution_reverse'
        gold = {q['id']: str(q['answer']) for q in read(ROOT / plan['input_data_dir'] / 'questions_source.json')}
        tok = AutoTokenizer.from_pretrained(ROOT / cfg['student'], local_files_only=True)
        cache = load_solutions(plan, gold)
        scores = [e for e in events if e['event'] == 'solution_stats']
        question_count, uses = Counter(), Counter()
        out['routing'] = []
        for i, (path, event) in enumerate(zip(paths, scores, strict=True), 1):
            assert event['step'] == i
            out['routing'].append(routing(batches[i - 1], event))
            ref = audit(path, tok, cache, gold, rule=plan['v7_pool'])
            for k in ('sources', 'skipped', 'input_tokens', 'max_length'):
                if ref[k] != event[k]:
                    raise ValueError(f'Inconsistent reference summary at step {i}, field {k}')
            uses.update(ref['sources'])
            question_count.update(ref['questions'])
            out['references'][i] = ref
        out.update(reference_uses=uses, questions_with_reference=question_count)
    a, b = [panels[m] for m in methods]
    out['conditions'] = receipts[0]
    out['initial'] = first_batch(a[0], b[0])
    out['training_comparisons'] = [second_batch(x, y) for x, y in zip(a, b, strict=True)]
    d = np.array([v for batch in out['training_comparisons'] for v in batch['by_question'].values()]) / 4
    out['pooled_training'] = dict(
        **paired([d], np.random.default_rng(42)), mean_var_pp2=float((100 * d).var(ddof=1) / len(d))
    )
    atomic_json(base / f'formal_training_{steps}.json', out)
    print(out['reference_uses'], out['questions_with_reference'], out['pooled_training'])
    for name, data in out['methods'].items():
        print(name, data['all'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, choices=range(1, 65), default=24)
    main(parser.parse_args().steps)
