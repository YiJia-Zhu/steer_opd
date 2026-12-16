"""Paired comparison of DAPO checkpoints, with questions as independent units."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dapo_benchmarks import EXTRAS

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / 'outputs/step_6_summary/dapo_main'
EVAL = ROOT / 'outputs/step_5_eval/dapo_main'
METHODS = ('vanilla', 'v51', 'v6')
PILOT = {'MATH-500': (500, 1), 'AIME2025': (30, 4)}
OLD = {'vanilla': 'vanilla', 'v51': 'v51_sphvmf_lda_proj_axis_l35_a035_fullpool', 'v6': 'v6_61C_cs_neg_a140'}
DRAWS = 100000
SEED = 42
PANEL_SETTINGS = {'pilot': (PILOT, 0.0), 'extra': (EXTRAS, 0.0), 'pilot_pp2': (PILOT, 2.0)}


def folder(method, step, panel):
    if step == 24 and panel == 'pilot':
        return EVAL.parent / 'math500_suite' / f'dapo_tpass_formal_{OLD[method]}_lr1e6_step24'
    return EVAL / f'{method}_step{step}' / panel


def run_dir(method, step):
    cfg = ROOT / 'configs/opd' / f'dapo_main_{method}_step{64 if step <= 64 else 128}.json'
    config = json.loads(cfg.read_text())
    source = ROOT / config['training']['extend_from']
    if step <= 24:
        return source.parents[1]
    return source.parents[2] / config['run_name']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_panel(method, step, panel):
    return read_panel(folder(method, step, panel), run_dir(method, step), step, panel)


def read_panel(path, root, step, panel):
    specs, penalty = PANEL_SETTINGS[panel]
    receipt = json.loads((path / 'complete.json').read_text())
    identity = json.loads((path / 'stage_input.json').read_text())
    if receipt['binding'] != identity['binding']:
        raise ValueError(f'Broken evaluation binding: {path}')
    for name in ('summary.json', 'responses.json'):
        if sha(path / name) != receipt['files'][name]['sha256']:
            raise ValueError(f'Corrupt evaluation: {path / name}')
    summary = json.loads((path / 'summary.json').read_text())
    if (Path(summary['run_dir']).resolve() != root.resolve() or summary['step'] != step
            or summary['presence_penalty'] != penalty or set(summary['benchmarks']) != set(specs)):
        raise ValueError(f'Unexpected run, step or benchmarks: {path}')
    return score_rows(path, summary, specs)


def score_rows(path, summary, specs, *, check_prompts=True):
    rows = json.loads((path / 'responses.json').read_text())
    samples = {b: defaultdict(dict) for b in specs}
    prompts = {}
    for row in rows:
        b, q, i = row['benchmark'], row['question_id'], row['sample_index']
        if (i in samples[b][q] or i not in range(specs[b][1]) or row['seed'] != 42 + i
                or type(row['correct']) is not bool or row['token_count'] != len(row['token_ids'])):
            raise ValueError(f'Invalid or duplicate slot: {b} {q} {i}')
        prompt = tuple(row['prompt_token_ids']) if check_prompts else None
        if (check_prompts and not prompt) or prompts.setdefault((b, q), prompt) != prompt:
            raise ValueError(f'Different prompts within question: {b} {q}')
        samples[b][q][i] = int(row['correct'])
    for b, (count, n) in specs.items():
        stats = summary['benchmarks'][b]
        total = sum(sum(x.values()) for x in samples[b].values())
        if (len(samples[b]) != count or any(len(x) != n for x in samples[b].values())
                or stats['questions'] != count or stats['trajectories'] != count * n
                or stats['samples_per_question'] != n or stats['correct_trajectories'] != total
                or stats['accuracy' if n == 1 else f'avg@{n}'] != total / (count * n)):
            raise ValueError(f'Incomplete or inconsistent panel: {path} {b}')
    return {b: np.array([sum(d[q].values()) / specs[b][1] for q in sorted(d)])
            for b, d in samples.items()}, prompts


def paired(deltas, rng):
    # Each question carries all its matched slots. Stratify by benchmark for the macro average.
    boot = np.zeros(DRAWS)
    null = np.zeros(DRAWS)
    scale = 100 / len(deltas)
    estimate = sum(d.mean() for d in deltas) * scale
    for d in deltas:
        values, counts = np.unique(d, return_counts=True)
        boot += (rng.multinomial(len(d), counts / len(d), size=DRAWS) @ values) * (scale / len(d))
        for value, count in zip(values, counts):
            if value:
                null += (2 * rng.binomial(count, 0.5, size=DRAWS) - count) * (value * scale / len(d))
    p = (1 + np.count_nonzero(abs(null) >= abs(estimate) - 1e-10)) / (DRAWS + 1)
    return {'delta_pp': float(estimate), 'ci95_pp': np.quantile(boot, [0.025, 0.975]).tolist(),
            'paired_randomization_p': float(p)}


def compare(step, full=False, methods=METHODS, *, extra_only=False):
    if len(methods) < 2 or methods[0] != 'vanilla' or len(set(methods)) != len(methods):
        raise ValueError('Compare distinct methods against vanilla')
    if full and extra_only:
        raise ValueError('Pick either the seven new benchmarks or the full comparison')
    values = {m: {} for m in methods}
    panels = ('pilot', 'extra') if full else (('extra',) if extra_only else ('pilot',))
    for panel in panels:
        reference = None
        for m in methods:
            data, prompts = load_panel(m, step, panel)
            if reference is not None and reference != prompts:
                raise ValueError(f'Unmatched questions or tokenized prompts: {m} {panel}')
            reference = prompts
            values[m].update(data)
    return compare_scores(step, values, panels, full)


def compare_scores(step, values, panels=('pilot',), full=False):
    rng = np.random.default_rng(SEED)
    methods = tuple(values)
    result = {'step': step, 'seed': SEED, 'draws': DRAWS, 'full': full, 'panels': list(panels),
              'unit': 'question', 'methods': {}, 'comparisons': {}}
    for method, scores in values.items():
        acc = {b: float(x.mean() * 100) for b, x in scores.items()}
        result['methods'][method] = {'macro_pct': float(np.mean(list(acc.values()))), 'accuracy_pct': acc}
        if method != 'vanilla':
            diff = {b: x - values['vanilla'][b] for b, x in scores.items()}
            comp = paired(list(diff.values()), rng)
            comp['benchmarks'] = {b: {**paired([d], rng), 'better_questions': int((d > 0).sum()),
                                      'worse_questions': int((d < 0).sum())} for b, d in diff.items()}
            result['comparisons'][method] = comp
    # Holm adjustment across the contrasts at this step, not across exploratory checkpoints.
    bound = 0.
    for n, comp in zip(range(len(methods)-1, 0, -1),
                       sorted(result['comparisons'].values(), key=lambda c: c['paired_randomization_p'])):
        bound = min(1., max(bound, n * comp['paired_randomization_p']))
        comp['holm_p'] = bound
        comp['meets_5pp'] = comp['delta_pp'] >= 5 - 1e-10
        comp['clear_gain'] = bool(comp['meets_5pp'] and comp['ci95_pp'][0] > 0 and bound < 0.05)
    return result


def report(step, full=False, methods=METHODS, *, extra_only=False):
    result = compare(step, full, methods, extra_only=extra_only)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    label = 'full' if full else result['panels'][0]
    target = SUMMARY / f'step{step}_{label}.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2) + '\n')
    temp.replace(target)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', type=int)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--extra-only', action='store_true')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    args = parser.parse_args()
    report(args.step, args.full, args.methods, extra_only=args.extra_only)
