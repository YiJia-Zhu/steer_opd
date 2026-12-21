"""Offline stopping diagnostics and paired score changes, without generating new responses."""
import argparse
from collections import Counter
import json
import re

import numpy as np

from dapo_compare import PILOT, SUMMARY, SEED, folder, load_panel, paired

# Encode one token as one code point. Look for exact periodic runs outside the online detector.
LONG_CYCLE = re.compile(r'(.{65,512}?)\1{7}', re.DOTALL)


def reason(row):
    return 'repetition' if row.get('stop_reason') == 'repetition_detected' else row['finish_reason']


def rows_at(method, step):
    rows = json.loads((folder(method, step, 'pilot')/'responses.json').read_text())
    return {r['sample_id']: r for r in rows}


def tail_stats(tokens):
    encoded = ''.join(chr(t) for t in tokens)
    tail = encoded[-4096:]
    unique = len({tail[i:i+16] for i in range(len(tail)-15)}) / (len(tail)-15)
    match = LONG_CYCLE.search(encoded)
    return unique, (len(match[1]), len(tokens)-match.end()) if match else None


def diagnose(method, step, reference, previous):
    base, base_prompts = load_panel(reference, previous, 'pilot')
    scores, prompts = load_panel(method, step, 'pilot')
    if prompts != base_prompts:
        raise ValueError('Cannot compare different prompts')
    old, current = rows_at(reference, previous), rows_at(method, step)
    if old.keys() != current.keys():
        raise ValueError('Different sample IDs')
    rng = np.random.default_rng(SEED)
    delta = {b: scores[b] - base[b] for b in PILOT}
    info = {'method': method, 'step': step, 'reference': reference, 'previous': previous,
            'paired_macro': paired(list(delta.values()), rng), 'benchmarks': {}}
    for b in PILOT:
        batch = [r for r in current.values() if r['benchmark'] == b]
        clipped = [r for r in batch if reason(r) == 'length']
        lost = [r for r in batch if old[r['sample_id']]['correct'] and not r['correct']]
        gained = [r for r in batch if not old[r['sample_id']]['correct'] and r['correct']]
        tails = [tail_stats(r['token_ids']) for r in clipped]
        periods = [x for _, x in tails if x is not None]
        long_ids = {r['sample_id'] for r, (_, p) in zip(clipped, tails, strict=True) if p is not None}
        # Mutually exclusive outcomes for paired regressions. Keep unclassified
        # length stops separate, since some students may still be making progress.
        lost_outcomes = Counter(
            'length_with_exact_cycle' if r['sample_id'] in long_ids
            else 'length_unclassified' if reason(r) == 'length'
            else reason(r) for r in lost
        )
        info['benchmarks'][b] = {
            'paired': paired([delta[b]], rng),
            'correct': sum(r['correct'] for r in batch),
            'reasons': Counter(reason(r) for r in batch),
            'lost_by_reason': Counter(reason(r) for r in lost),
            'lost_by_outcome': lost_outcomes,
            'gained_by_reason': Counter(reason(r) for r in gained),
            'clipped_unique_16gram_fraction_median': float(np.median([u for u, _ in tails])) if tails else None,
            'clipped_long_exact_cycle_count': len(periods),
            'clipped_long_exact_cycle_period_median': float(np.median([p for p, _ in periods])) if periods else None,
            'tokens_after_first_long_cycle_match': sum(t for _, t in periods),
        }
    target = SUMMARY / f'{method}_{step}_vs_{reference}_{previous}_diagnosis.json'
    target.write_text(json.dumps(info, indent=2) + '\n')
    print(target, info['paired_macro'])
    for b, stats in info['benchmarks'].items():
        print(b, stats['reasons'], stats['lost_by_reason'], stats['clipped_long_exact_cycle_count'],
              stats['clipped_long_exact_cycle_period_median'], stats['tokens_after_first_long_cycle_match'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method')
    parser.add_argument('step', type=int)
    parser.add_argument('--reference')
    parser.add_argument('--previous', type=int, default=24)
    args = parser.parse_args()
    diagnose(args.method, args.step, args.reference or args.method, args.previous)
