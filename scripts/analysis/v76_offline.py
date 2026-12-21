"""Run frozen training-batch checks and a single-update screen on one local H200."""

import argparse
import os
import subprocess
import sys
import time

from v76_paths import ROOT, BASE, FIRST, TAGS, original_key, student
from v76_stage import log, read

PY = sys.executable


def run(key, arms, start=0):
    path = BASE / key
    path.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        'PYTHONDONTWRITEBYTECODE': '1',
        'TOKENIZERS_PARALLELISM': 'false',
        'PYTHONPATH': os.pathsep.join(
            str(ROOT / p) for p in ('src', 'scripts', 'scripts/analysis', 'runtime/training')
        ),
    }

    def invoke(name, script, args, gpu=False, **options):
        cmd = [PY, '-u', 'scripts/analysis/' + script + '.py', *map(str, args)]
        if gpu:
            folder = BASE / 'jobs' / f'{key}_{name}_{time.time_ns()}'
            log(key, name, folder)
            cmd = [
                PY,
                'scripts/run_on_idle_gpus.py',
                '--gpu-ids',
                '0',
                '--count',
                '1',
                '--max-project-gpus',
                '1',
                '--wait-seconds',
                '43200',
                '--run-dir',
                str(folder),
                '--',
                *cmd,
            ]
        else:
            options['CUDA_VISIBLE_DEVICES'] = ''
            log(key, name)
        subprocess.run(cmd, cwd=ROOT, env={**env, **options}, check=True)

    if key.endswith('_sft54'):
        invoke('validate', 'v76_initial_eval', [key, '--validate-only'])
    if not (FIRST[key] / 'outcomes.json').exists():
        invoke('first', 'v76_first', [key], gpu=True)
    invoke('lengths', 'v76_lengths', [FIRST[key], '--output', path / 'lengths_first.json'])
    invoke('bytes', 'v76_bytes', [original_key(key), FIRST[key], '--output', path / 'bytes.json'])
    if not (path / 'score_meta.json').exists():
        invoke('freeze', 'v76_freeze', [key], gpu=True)
    invoke('replay', 'v76_transfer', [key, '--start', start])
    invoke('signals', 'v76_signal', [key])
    panel = path / f'panel_{start}_32'
    if any(not (panel / arm / 'results.json').exists() for arm in arms):
        invoke(
            'pilot',
            'v7_pilot',
            [],
            gpu=True,
            PILOT_PANEL=str(panel),
            PILOT_STUDENT=student(key),
            PILOT_INPUTS=str(path / 'inputs.pt'),
            PILOT_ARMS=','.join(arms),
            V7_MEMORY_FRACTION='.81',
        )
    invoke('compare', 'v76_compare', ['--panel', panel, '--transfer', '--start', start])
    summary = read(panel / 'comparison.json')
    for m in arms:
        r = summary['methods'][m]
        log(key, m, r['correct'], r['stops'], round(r['mean_tokens']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key', choices=TAGS)
    p.add_argument('arms', nargs='+')
    p.add_argument('--start', type=int, choices=(0, 32, 64), default=0,
                   help='Use the next disjoint 32-question reserve panel')
    args = p.parse_args()
    assert 'H200' in subprocess.check_output(
        ['nvidia-smi', '-i', '0', '--query-gpu=name', '--format=csv,noheader'], text=True
    )
    run(args.key, args.arms, args.start)
