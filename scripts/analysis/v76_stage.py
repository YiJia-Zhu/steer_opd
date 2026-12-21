"""Run one local transfer stage, preserving scorer inputs before minimal retention."""

import argparse
import datetime
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from v7_compare import compare_pair, panel, training_receipts
from steer_opd.resumable_core import atomic_json

from v76_paths import ROOT, BASE, TAGS, REQUIRED, R1_CLOSED, GRANITE_DEDUP, LOW_KEYS, COMMON_LOW, original_key, student

PY = sys.executable


def read(file):
    return json.loads(file.read_text())


def log(*args):
    print(datetime.datetime.now().isoformat(timespec='seconds'), *args, flush=True)


def stage_dir(key, steps, low_lr=False):
    assert not low_lr or steps == 2
    suffix = '_ieee' if original_key(key) == 'olmo' and (low_lr or steps == 24) else ''
    return BASE / key / (f'steps{steps}' + ('_lr1e6' if low_lr else '') + suffix)


def locations(key, arm, steps, low_lr=False):
    tag = TAGS[key]
    assert not low_lr or steps == 2
    variant = arm in ('bounded', 'retained', 'weighted_positive', 'soft_vote', 'weighted_vote', 'mixed_opd',
                      'opd_plus', 'scaled_bonus', 'reference_discount')
    template = 'projected' if variant else arm
    alternative = key in (R1_CLOSED, GRANITE_DEDUP) or key in LOW_KEYS.values()
    if original_key(key) == 'qwen':
        # Use the transfer template so that context and LR match the other
        # students. Historical Qwen runs have a different name and protocol.
        alternative = True
        source_tag = TAGS['granite_sft54' if key.endswith('_sft54') else 'granite']
    else:
        source_tag = TAGS[original_key(key) + '_sft54'] if alternative else tag
    recipe = ROOT / 'configs/opd' / f'{source_tag}_{template}_step2.json'
    cfg = read(recipe)
    if alternative:
        cfg['student'] = cfg['tokenizer_paths']['student'] = student(key)
        cfg['run_name'] = cfg['run_name'].replace(source_tag, tag)
    if variant:
        assert low_lr or steps == 24
        assert cfg['training']['v7_pool'] == 'solution_median'
        if arm == 'scaled_bonus':
            cfg['training'].pop('solution_manifest')
            cfg['training']['v7_pool'] = arm
        else:
            cfg['training']['v7_pool'] = 'solution_' + arm
        cfg['run_name'] = cfg['run_name'].replace('_projected_', '_' + arm + '_')
    if steps == 24 or low_lr:
        assert cfg['schedule'] == 'quick' and cfg['training']['learning_rate'] == 1e-5
        assert '_step2_lr1e5_' in cfg['run_name']
        cfg['training']['learning_rate'] = 1e-6
        cfg['run_name'] = cfg['run_name'].replace('_step2_lr1e5_', f'_step{steps}_lr1e6_')
        if original_key(key) == 'deepseek':
            cfg['run_name'] += '_r1tokens'
        if original_key(key) == 'olmo':
            cfg['run_name'] += '_ieee'
        if steps == 24:
            cfg['run_name'] = 'formal_' + cfg['run_name'].removeprefix('quick_')
            cfg['schedule'] = 'formal'
            cfg['training'].update(total_steps=24, lr_scheduler='constant')
            cfg['checkpoint']['archive_every'] = 8
            cfg['evaluation'].update(
                before_training=False, every=24, external=True,
                benchmarks={'MATH-500': 500, 'AIME2025': 30},
                samples_per_question={'MATH-500': 1, 'AIME2025': 4},
            )
    if steps == 24 or low_lr or alternative:
        recipe = stage_dir(key, steps, low_lr) / 'recipes' / (cfg['run_name'] + '.json')
        if recipe.exists():
            assert read(recipe) == cfg, f'Existing recipe differs at {recipe}'
        else:
            atomic_json(recipe, cfg)
    t = cfg['training']
    assert cfg['student'] == cfg['tokenizer_paths']['student'] == student(key)
    assert cfg['teacher'] == 'assets/models/Qwen3.5-35B-A3B'
    assert cfg['teacher_scoring']['max_context_tokens'] == 49152
    assert cfg['gpu']['ids'] == [0] and 'extend_from' not in t
    assert cfg['schedule'] == ('quick' if steps == 2 else 'formal')
    assert t['total_steps'] == steps and t['learning_rate'] == (1e-5 if steps == 2 and not low_lr else 1e-6)
    assert t['actor_rope_fp32'] and t['batch_size'] == 32 and t['rollouts_per_question'] == 4
    assert (cfg['method'] == 'vanilla') == (arm == 'vanilla')
    assert t.get('lr_scheduler', 'constant') == 'constant'
    folder = ROOT / 'outputs/step_5_eval/transfer' / tag / cfg['run_name']
    return recipe, cfg, folder


def contrast(steps, control, trial, arm):
    pair = compare_pair(steps, control, trial, arm)
    comp = pair['comparisons'][arm]
    pair['transfer_target'] = dict(
        minimum_pp=1, point_estimate_pass=comp['delta_pp'] >= 1 - 1e-10, formal=steps == 24
    )
    return pair


def check_previous(key, steps, arms=()):
    """Never start a formal job before all three paired full evaluations at step two."""
    original = original_key(key)
    current = [original_key(k) for k in REQUIRED + ('qwen',)].index(original)
    if steps == 24 and not key.endswith('_sft54'):
        raise ValueError('Formal training requires a paired SFT54 starting point')
    candidates = [name for name in arms if name != 'vanilla']
    if key in COMMON_LOW and candidates:
        # The common protocol has its own paired evidence. A legacy V7.6g run
        # or a different student's initialization cannot establish readiness.
        from v76_acceptance import offline_screen

        required = COMMON_LOW[:current]
        if steps == 24:
            required = COMMON_LOW if original == 'qwen' else COMMON_LOW[:len(REQUIRED)]
        for candidate in candidates:
            if not offline_screen(key, candidate)['passed']:
                raise ValueError(f'{key}/{candidate} did not pass the one-update screen')
            for previous in required:
                check_pair(previous, candidate, True)
        return
    required = []
    for default in (REQUIRED if steps == 24 else REQUIRED[:current]):
        raw = original_key(default)
        low = LOW_KEYS[raw]
        if steps == 24 and raw == original:
            assert key.endswith('_sft54'), 'Formal training requires the paired SFT54 starting point'
            required.append(key)
        elif (stage_dir(low, 2, True) / 'pair_v76g.json').is_file():
            required.append(low)
        else:
            required.append(default)
    for previous in dict.fromkeys(required):
        # A fresh starting point may only have a successful alternative to V7.6g.
        # Do not require a two-step run of an arm that failed offline screening.
        candidate = 'v76g'
        if previous == key and steps == 24:
            candidate = next((m for m in arms if m != 'vanilla'), 'v76g')
        pair_file = f'pair_{candidate}.json'
        low_lr = (stage_dir(previous, 2, True) / pair_file).is_file()
        check_pair(previous, candidate, low_lr)
    summary = read(BASE / key / 'panel_0_32/comparison.json')
    assert summary['n'] == 32 and summary['reserve']
    assert any(name.endswith(('_minus_vanilla', '_minus_vanilla_lr1e6')) for name in summary['contrasts'])


def check_pair(key, candidate, low_lr):
    saved = read(stage_dir(key, 2, low_lr) / f'pair_{candidate}.json')
    folders = [locations(key, name, 2, low_lr)[2] for name in ('vanilla', candidate)]
    pair = contrast(2, *folders, candidate)
    assert pair['matched_teacher_context']
    assert pair['training_conditions']['teacher_context_by_step'] == [49152] * 2
    assert saved == pair


def collect(run, target, cfg, step_of, captured):
    """Archive only committed replies whose step, request, bytes and plan match."""
    batch = run / 'scorer/batch'
    for req in (batch / 'requests').glob('?' * 64 + '.json'):
        cache = batch / 'cache/teacher' / req.stem
        if req.stem in captured or not (cache / 'complete.json').is_file():
            continue
        import numpy as np

        manifest, reply = read(req), read(cache / 'complete.json')
        payload = manifest['payload']
        npz = req.parent / payload['path']
        with np.load(npz) as data:
            rows = json.loads(data['metadata_utf8'].tobytes())['rows']
        (step,) = {step_of[r['source']['question_id']] for r in rows}
        assert all(r['source'].get('dynamic_sv_step', step) == step for r in rows)
        assert 1 <= step <= cfg['training']['total_steps']
        path = target / f'{step:02d}'
        if (path / 'outcomes.json').is_file():
            if not (path / req.name).exists():
                raise ValueError(f'New request for a captured batch at {path}')
            captured.add(req.stem)
            continue
        assert req.stem == reply['request_id']
        assert (
            read(run / 'metadata/plan.json')['binding'] == reply['plan_binding'] == manifest['plan_binding']
        )
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=target) as folder:
                tmp = Path(folder) / 'capture'
                tmp.mkdir()
                for src in (req, npz, cache / 'observed_logps.pt', cache / 'complete.json'):
                    shutil.copyfile(src, tmp / src.name)
                assert sha256((tmp / npz.name).read_bytes()).hexdigest() == payload['sha256']
                assert sha256((tmp / 'observed_logps.pt').read_bytes()).hexdigest() == reply['sha256']
                tmp.rename(path)
        assert (path / req.name).exists()
        log('Captured', path)
        subprocess.run(
            [PY, 'scripts/analysis/v7_batch.py', str(path), str(step), '--student', cfg['student']],
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
            check=True,
        )
        captured.add(req.stem)


def execute(key, arm, steps, low_lr=False, *, requested=None):
    recipe, cfg, folder = locations(key, arm, steps, low_lr)
    out = stage_dir(key, steps, low_lr)
    target = out / arm
    target.mkdir(parents=True, exist_ok=True)
    preview = json.loads(subprocess.check_output([PY, 'scripts/run_opd.py', str(recipe), '--check']))['plan']
    run = Path(preview['output'])
    assert run.name == cfg['run_name'] and preview['settings']['score_max_model_len'] == 49152
    assert preview['settings']['gpu_pool'] == [0] and not preview.get('resume_source')
    latest = run / 'checkpoints/latest_checkpointed_iteration.txt'
    if not latest.exists() or int(latest.read_text()) < steps:
        if key.endswith('_sft54'):
            from v76_acceptance import require_screen
            group = requested or [arm]
            if arm not in group:
                raise ValueError('Missing method in requested comparison')
            if steps == 2 and arm != 'vanilla' and not low_lr:
                raise ValueError('Use the same 1e-6 learning rate as the one-update screen')
            require_screen(key, group, steps)
        questions = read(ROOT / cfg['input_data_dir'] / 'questions_source.json')
        step_of = {q['id']: 1 + i // 32 for i, q in enumerate(questions[: steps * 32])}
        captured = set()
        log('Train', key, arm, steps, run)
        with (
            (target / 'train.log').open('ab') as f,
            subprocess.Popen(
                [PY, 'scripts/run_opd.py', str(recipe), '--run'], stdout=f, stderr=subprocess.STDOUT
            ) as training,
        ):
            while training.poll() is None:
                collect(run, target, cfg, step_of, captured)
                time.sleep(2)
            if training.returncode:
                raise RuntimeError(f'See {target / "train.log"} for exit {training.returncode}')
    assert int(latest.read_text()) == steps
    plan = read(run / 'metadata/plan.json')
    assert plan['student'] == cfg['student'] and plan['teacher'] == cfg['teacher']
    assert plan.get('v7_pool') == cfg['training'].get('v7_pool') and not plan.get('resume_source')
    cond = training_receipts(run, steps)
    assert cond['teacher_context_by_step'] == [49152] * steps and cond['actor_rope_fp32']
    assert cond['settings']['learning_rate'] == cfg['training']['learning_rate']
    if original_key(key) == 'olmo':
        assert cond['olmo_rollout_fp32']
    if not (folder / 'complete.json').exists():
        job = BASE / 'jobs' / f'{key}_eval_{steps}_{arm}_{int(time.time())}'
        log('Evaluate', key, arm, steps, job)
        subprocess.run(
            [
                PY,
                'scripts/run_on_idle_gpus.py',
                '--shared-h200-eval',
                '--gpu-ids',
                '0',
                '--count',
                '1',
                '--max-project-gpus',
                '1',
                '--wait-seconds',
                '43200',
                '--run-dir',
                str(job),
                '--',
                PY,
                '-u',
                'scripts/eval_quick_suite.py',
                '--run-dir',
                str(run),
                '--step',
                str(steps),
                '--output',
                str(folder),
                '--benchmarks',
                'MATH-500,AIME2025',
            ],
            check=True,
        )
    scores, _, _, stops, summary = panel(folder, steps)
    assert Path(summary['run_dir']) == run and len(stops) == 620
    log('Evaluated', key, steps, arm, {k: float(v.mean()) for k, v in scores.items()})
    if arm != 'vanilla':
        pair = contrast(steps, locations(key, 'vanilla', steps, low_lr)[2], folder, arm)
        atomic_json(out / f'pair_{arm}.json', pair)
        log('Paired', arm, pair['comparisons'][arm]['delta_pp'])
    missing = [i for i in range(1, steps + 1) if not (target / f'{i:02d}/outcomes.json').exists()]
    if missing:
        raise ValueError(f'Missing archives {target}: {missing}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key', choices=TAGS)
    p.add_argument('steps', type=int, choices=[2, 24])
    p.add_argument('arms', nargs='+')
    p.add_argument('--low-lr', action='store_true', help='Run a separate step-2 comparison at the formal LR')
    args = p.parse_args()
    os.chdir(ROOT)
    assert __debug__ and all(arm.isidentifier() for arm in args.arms)
    gpu = subprocess.check_output(
        ['nvidia-smi', '-i', '0', '--query-gpu=name', '--format=csv,noheader'], text=True
    )
    assert 'H200' in gpu
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / 'stage.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_previous(args.key, args.steps, args.arms)
        for arm in args.arms:
            execute(args.key, arm, args.steps, args.low_lr, requested=args.arms)


if __name__ == '__main__':
    main()
