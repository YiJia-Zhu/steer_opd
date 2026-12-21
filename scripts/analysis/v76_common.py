"""Audit each method across students without selecting a different winner per student."""

import argparse
from hashlib import sha256
import json

from steer_opd.resumable_core import atomic_json
from v76_acceptance import offline_screen, screen
from v76_paths import BASE, COMMON_LOW, QWEN_LOW, ROOT, student
from v76_stage import locations, read, stage_dir


def protocol(key, arm):
    sft = read((ROOT / student(key)).parent / 'train_summary.json')
    assert sft['hf_model_dir'] == student(key)
    recipe = {'sft': {field: sft[field] for field in (
        'data_sha256', 'ordered_no_shuffle', 'n_samples', 'batch_size', 'epochs',
        'total_steps', 'warmup_steps', 'lr', 'weight_decay', 'max_grad_norm', 'seed',
        'enable_thinking', 'scheduler', 'max_length')}}
    for name in ('vanilla', arm):
        _, cfg, _ = locations(key, name, 2, True)
        assert cfg.pop('student') == cfg['tokenizer_paths'].pop('student') == student(key)
        cfg.pop('run_name')
        recipe[name] = cfg
    return recipe


def compare(arm, include_qwen=False):
    keys = COMMON_LOW if include_qwen else tuple(k for k in COMMON_LOW if k != QWEN_LOW)
    common = protocol(keys[0], arm)
    results = {}
    for key in keys:
        if protocol(key, arm) != common:
            raise ValueError(f'{key}/{arm} has a different SFT or OPD recipe')
        initial = read(BASE / key / 'initial_comparison.json')['methods']
        row = results[key] = dict(raw=initial['vanilla']['macro_pct'], step0=initial['sft54']['macro_pct'])
        if not (BASE / key / 'inputs.pt').exists():
            row['status'] = 'missing_offline'
            continue
        offline = row['offline'] = offline_screen(key, arm)
        row['status'] = ('missing_offline' if not offline['questions'] else
                         'missing_quick' if offline['passed'] else 'failed_offline')
        folder = stage_dir(key, 2, True)
        if (folder / f'pair_{arm}.json').exists():
            checks = row['screen'] = screen(key, arm)
            row['quick'] = read(folder / f'acceptance_{arm}.json')['macro_pct']
            if offline['passed']:
                row['status'] = 'review' if checks['eligible_for_review'] else 'failed_quick'
    return dict(
        method=arm, includes_qwen=include_qwen,
        common_recipe=common,
        recipe_sha256=sha256(json.dumps(common, sort_keys=True).encode()).hexdigest(),
        students=results,
        ready_for_review=all(r['status'] == 'review' for r in results.values()),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms', nargs='+', choices=['v76g', 'projected', 'retained', 'bounded',
                                                    'weighted_positive', 'soft_vote', 'weighted_vote', 'mixed_opd',
                                                    'opd_plus', 'scaled_bonus', 'reference_discount'])
    parser.add_argument('--include-qwen', action='store_true')
    args = parser.parse_args()
    for arm in args.arms:
        result = compare(arm, args.include_qwen)
        path = BASE / ('common_low_qwen' if args.include_qwen else 'common_low')
        atomic_json(path / f'{arm}.json', result)
        print(arm, {key: row['status'] for key, row in result['students'].items()}, flush=True)
