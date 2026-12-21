"""After the step-64 queue, select a single matched pair and evaluate seven more benchmarks."""
import argparse
import fcntl
import json

from dapo_compare import METHODS, SUMMARY, folder, report, run_dir
from dapo_main import evaluate, log, read, training_audit


STEPS = (16, 24, 32, 48, 64)


def rank_candidates(results):
    """Rank the same-step macro differences before inspecting the seven other benchmarks."""
    if tuple(r['step'] for r in results) != STEPS:
        raise ValueError('Missing or out-of-order checkpoint')
    candidates = []
    for result in results:
        if (result['panels'] != ['pilot'] or set(result['methods']) != set(METHODS)
                or set(result['comparisons']) != set(METHODS[1:])):
            raise ValueError('Expected a complete three-method pilot comparison')
        for method, comp in result['comparisons'].items():
            candidates.append(dict(method=method, step=result['step'], delta_pp=comp['delta_pp'],
                                   macro_pct=result['methods'][method]['macro_pct'],
                                   vanilla_pct=result['methods']['vanilla']['macro_pct'],
                                   ci95_pp=comp['ci95_pp'], meets_5pp=comp['meets_5pp'],
                                   p=comp['paired_randomization_p']))
    bound = 0.
    for index, row in enumerate(sorted(candidates, key=lambda c: c['p'])):
        bound = min(1., max(bound, (len(candidates)-index)*row['p']))
        row['holm_p_all_candidates'] = bound
    candidates.sort(key=lambda c: (-round(c['delta_pp'], 10), -round(c['macro_pct'], 10),
                                   c['step'], c['method']))
    return candidates


def select_and_evaluate():
    # Only consume committed checkpoints. This process never starts a training job.
    for method in METHODS:
        for end in (24, 64):
            training_audit(method, end)
    for step in (64, 32, 48, 16, 24):
        for method in METHODS:
            if not (folder(method, step, 'pilot')/'complete.json').exists():
                evaluate(method, step, 'pilot')
    screens = [report(step) for step in STEPS]
    candidates = rank_candidates(screens)
    winner = candidates[0]
    decision = {'selected': winner, 'ranking': candidates,
                'rule': 'max matched two-benchmark gain, then higher macro, earlier step, method name'}
    target = SUMMARY/'selection.json'
    if target.exists() and read(target) != decision:
        raise ValueError('Selection changed since the first comparison')
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(decision, indent=2)+'\n')
    temp.replace(target)
    log('Selected', winner)
    pair = ('vanilla', winner['method'])
    step = winner['step']
    for method in pair:
        evaluate(method, step, 'extra')
    report(step, methods=pair, extra_only=True)
    report(step, methods=pair, full=True)
    log('Completed matched seven-benchmark and nine-benchmark comparisons', pair, step)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', required=True)
    parser.parse_args()
    SUMMARY.mkdir(parents=True, exist_ok=True)
    with (SUMMARY/'queue.lock').open('a') as lock:
        log('Waiting for the training and screening queue to release the GPU', STEPS)
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in METHODS:
            log('Checking matched archives', name, run_dir(name, 64))
        select_and_evaluate()
