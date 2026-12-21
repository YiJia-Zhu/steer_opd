"""Compare presence_penalty 0 and 2 on the same saved students and question slots."""
import argparse
from collections import Counter
import fcntl
import json

import numpy as np

from dapo_compare import DRAWS, PILOT, SEED, SUMMARY, folder, load_panel, paired
from dapo_diagnose import LONG_CYCLE, reason
from dapo_main import evaluate


METHODS = ('vanilla', 'v6')
STEPS = (24, 64)


def describe(path, scores):
    rows = json.loads((path/'responses.json').read_text())
    summary = json.loads((path/'summary.json').read_text())['benchmarks']
    for name, stats in summary.items():
        subset = [r for r in rows if r['benchmark'] == name]
        counts = Counter(reason(r) for r in subset)
        if (counts['stop'], counts['length'], counts['repetition']) != (
                stats['normal_stops'], stats['length_stops'], stats['repetition_stops']):
            raise ValueError(f'Stopping statistics changed for {path}, {name}')
        stats['correct_and_normal'] = sum(r['correct'] and reason(r) == 'stop' for r in subset)
        stats['clipped_long_cycle'] = sum(
            LONG_CYCLE.search(''.join(map(chr, r['token_ids']))) is not None
            for r in subset if reason(r) == 'length'
        )
    return dict(macro_pct=float(np.mean([s.mean() for s in scores.values()])*100),
                correct_and_normal_macro_pct=float(np.mean([
                    b['correct_and_normal']/b['trajectories'] for b in summary.values()])*100),
                total_tokens=sum(r['token_count'] for r in rows),
                normal_stops=sum(reason(r) == 'stop' for r in rows), benchmarks=summary)


def comparison(new, old):
    rng = np.random.default_rng(SEED)
    diff = {b: new[b] - old[b] for b in PILOT}
    return {**paired(list(diff.values()), rng),
            'benchmarks': {b: paired([x], rng) for b, x in diff.items()}}


def analyze():
    scores = {}
    reference = None
    report = dict(seed=SEED, draws=DRAWS, unit='question', runs={}, penalty_effect={},
                  v6_minus_vanilla={}, step64_minus_24={})
    for step in STEPS:
        for method in METHODS:
            key = f'{method}_{step}'
            report['runs'][key] = {}
            for penalty, panel in [(0, 'pilot'), (2, 'pilot_pp2')]:
                data, prompts = load_panel(method, step, panel)
                if reference is not None and reference != prompts:
                    raise ValueError('Mismatched question or tokenized prompt')
                reference = prompts
                scores[method, step, penalty] = data
                summary = describe(folder(method, step, panel), data)
                report['runs'][key][penalty] = summary
                print(key, penalty, round(summary['macro_pct'], 3), summary['normal_stops'], flush=True)
            report['penalty_effect'][key] = comparison(scores[method, step, 2], scores[method, step, 0])
        report['v6_minus_vanilla'][step] = {
            p: comparison(scores['v6', step, p], scores['vanilla', step, p]) for p in (0, 2)}
    for method in METHODS:
        report['step64_minus_24'][method] = {
            p: comparison(scores[method, 64, p], scores[method, 24, p]) for p in (0, 2)}
    target = SUMMARY/'presence2.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(target)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Generate missing penalty-2 panels before analysis')
    args = parser.parse_args()
    if args.run:
        SUMMARY.mkdir(parents=True, exist_ok=True)
        with (SUMMARY/'queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for step in STEPS:
                for method in METHODS:
                    evaluate(method, step, 'pilot_pp2')
    analyze()
