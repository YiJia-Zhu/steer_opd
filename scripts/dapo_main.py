#!/usr/bin/env python3
"""Single-GPU matched training and evaluation. Run from the repo with runtime_env.sh sourced."""
import argparse
from datetime import datetime
import fcntl
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

from dapo_compare import ROOT, SUMMARY, METHODS, PANEL_SETTINGS, folder, run_dir, sha, load_panel, report


def read(path):
    return json.loads(path.read_text())


def log(*args):
    print(datetime.now().isoformat(timespec='seconds'), *args, flush=True)


def run(label, args, *, summary=None):
    target = (summary or SUMMARY) / f'{label}.log'
    with target.open('a') as stream:
        log('starting', label, target)
        with subprocess.Popen(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT) as proc:
            log(label, 'pid', proc.pid)
            if proc.wait():
                raise RuntimeError(f'{label} failed ({proc.returncode}), see {target}')
    log('finished', label)


def update_metrics(method, step, events):
    # An empty wrong-only batch completes a sampling step without an optimizer step.
    metrics = events[step, 'optimizer_update_committed']['metrics']
    skip_event = events.get((step, 'student_update_skipped_empty_signal'))
    skipped = metrics.get('actor/update_skipped') == [1.0]
    if skipped != (skip_event is not None):
        raise ValueError(f'Inconsistent skipped update at step {step}')
    names = ['overlap/question_value', 'rollout/H16_cond_native']
    if skipped:
        if (method != 'v6' or skip_event['valid_tokens'] != 0
                or metrics['actor/grad_norm'] != [0.] or metrics['actor/pg_loss'] != [0.]):
            raise ValueError(f'Unexpected skipped update at step {step}')
    else:
        names.extend(['actor/lr', 'actor/grad_norm', 'actor/loss', 'actor/train_rollout_logprob_abs_diff_mean'])
    record = dict(step=step, updated=int(not skipped))
    for name in names:
        record[name] = statistics.mean(metrics[name])
    if (not skipped and record['actor/lr'] != 1e-6) or not all(math.isfinite(v) for v in record.values()):
        raise ValueError(f'Invalid optimizer metrics at step {step}')
    return record


def training_audit(method, end, *, root=None, summary=None):
    root = root or run_dir(method, end)
    plan = read(root/'metadata/plan.json')
    binding = plan['binding']
    start = plan.get('resume_source', {}).get('step', 0)
    if start != {24: 0, 32: 0, 64: 24, 128: 64}[end] or plan['settings']['total_steps'] != end:
        raise ValueError(f'Unexpected training range {start} to {end}')
    if start:
        original = run_dir(method, start)
        if (plan['resume_source']['plan_binding'] != read(original/'metadata/plan.json')['binding']
                or Path(plan['output']) != root or plan['settings']['save_freq'] != 16):
            raise ValueError('Wrong source plan or checkpoint cadence')
    ckpts = root/'checkpoints'
    latest = read(ckpts/'latest_complete.json')
    if (latest['step'] != end or latest['plan_binding'] != binding
            or latest['receipt_sha256'] != sha(ckpts/f'global_step_{end}/checkpoint.complete.json')):
        raise ValueError(f'Incomplete checkpoint at step {end}')
    for i in range(start+1, end+1):
        if i % plan['settings']['save_freq'] == 0:
            path = ckpts/f'global_step_{i}'
            receipt = read(path/'model_checkpoint.complete.json')
            if (receipt['step'] != i or receipt['plan_binding'] != binding
                    or not any(k.startswith('actor/model_world_size_') for k in receipt['files'])
                    or any((path/k).stat().st_size != v['bytes'] for k, v in receipt['files'].items())):
                raise ValueError(f'Incomplete model archive at step {i}')
    data_dir = ROOT/plan['input_data_dir']
    if not (data_dir/'train_ids.json').exists() and plan['input_data_dir'] == 'data/opd/dapo_tpass_n12384_all_train_v1':
        data_dir = ROOT/'data/opd/dapo_tpass_n10336_opd_train_v1'
    ids = read(data_dir/'train_ids.json')['train_ids']
    events = {}
    clipping = {}
    with (root/'logs/console.log').open(errors='replace') as stream:
        for line in stream:
            match = re.search(r'step:(\d+) .*?response_length/clip_ratio:([\d.]+)', line)
            if match:
                clipping[int(match[1])] = float(match[2])
    with (root/'logs/training_events.jsonl').open() as stream:
        for line in stream:
            item = json.loads(line)
            if 'step' in item:
                events[(item['step'], item['event'])] = item
    steps = []
    for i in range(start+1, end+1):
        alloc = read(root/f'metadata/rollout_seeds/train_step_{i:06d}.json')
        expected = [q for q in ids[(i-1)*32:i*32] for _ in range(4)]
        if (alloc['status'] != 'completed' or alloc['plan_binding'] != binding or alloc['step'] != i
                or alloc['question_ids'] != expected or alloc['seeds'] != [42, 43, 44, 45]*32):
            raise ValueError(f'Incorrect training question order or sampling at {method} {i}')
        record = update_metrics(method, i, events)
        mask = events[i, 'repetitive_suffix_mask_stats']
        record.update(mean_tokens=mask['total_tokens']/128, masked_fraction=mask['masked_token_fraction'])
        if i in clipping:
            record['clip_ratio'] = clipping[i]
        if method != 'vanilla':
            grade = events[i, 'dynamic_sv_inbatch_grade']
            vec = events[i, 'dynamic_sv_direction']
            record.update(positive_rate=grade['positive']/128, normal_rate=grade['normal_eos']/128,
                          injected=int(vec['injected']))
            if method == 'v6':
                wo = events[i, 'wrong_only_mask_stats']
                if wo['wrong_only_trajectories'] != grade['negative']:
                    raise ValueError(f'Incorrect wrong-only mask at {i}')
                record.update(wrong_count=grade['negative'], mixed=grade['mixed_questions'],
                              rel_perturb=vec.get('rel_perturb', 0))
            elif method == 'v51':
                record.update(projected=int(vec.get('history_mode') == 'projected'),
                              history_common=vec.get('history_common_q', 0))
        steps.append(record)
    result = {'method': method, 'binding': binding, 'start': start, 'end': end, 'steps': steps,
              'optimizer_updates': sum(row['updated'] for row in steps),
              'skipped_steps': [row['step'] for row in steps if not row['updated']]}
    ((summary or SUMMARY)/f'{method}_train{end}.json').write_text(json.dumps(result, indent=2)+'\n')
    log('training checked', method, start+1, end, 'last eight means',
        {k: round(statistics.mean(x[k] for x in steps[-8:] if k in x), 7)
         for k in steps[-1] if k != 'step'})
    return result


def train(method, end):
    root = run_dir(method, end)
    latest = root/'checkpoints/latest_complete.json'
    if not latest.exists() or read(latest)['step'] != end:
        config = f'configs/opd/dapo_main_{method}_step{end}.json'
        run(f'train_{method}_{end}', ['bash', 'scripts/run_opd.sh', config, '--run'])
    training_audit(method, end)


def evaluation_args(root, step, panel, path):
    names, penalty = PANEL_SETTINGS[panel]
    admission = path.parent / f'{panel}_launch_{time.time_ns()}'
    return [
        sys.executable, 'scripts/run_on_idle_gpus.py', '--gpu-ids', '0', '--wait-seconds', '43200',
        '--run-dir', str(admission), '--', sys.executable, 'scripts/eval_quick_suite.py',
        '--run-dir', str(root), '--step', str(step), '--output', str(path),
        '--benchmarks', ','.join(names), '--presence-penalty', str(penalty)]


def evaluate(method, step, panel):
    path = folder(method, step, panel)
    if not (path/'complete.json').exists():
        run(f'eval_{method}_{step}_{panel}', evaluation_args(run_dir(method, step), step, panel, path))
    values, _ = load_panel(method, step, panel)
    log('evaluation checked', method, step, panel, {k: round(100*v.mean(), 3) for k, v in values.items()})


def wait_first(pid):
    # Adopt the already-running vanilla launcher. A timeout never triggers a relaunch.
    import psutil
    process = psutil.Process(pid)
    with open(f'/proc/{pid}/cmdline', 'rb') as stream:
        command = stream.read()
    if b'dapo_main_vanilla_step64.json' not in command or b'--run' not in command:
        raise ValueError('Not the expected live vanilla training process')
    log('monitoring vanilla launcher', pid)
    while process.is_running():
        try:
            process.wait(timeout=300)
            break
        except psutil.TimeoutExpired:
            log('vanilla launcher running', pid)
    training_audit('vanilla', 64)


def confirm(step):
    screened = report(step)
    winners = [m for m, c in screened['comparisons'].items() if c['clear_gain']]
    if not winners:
        log('No clear gain, skipping full-suite generation at step', step)
        return
    selected = ['vanilla', *winners]
    for method in selected:
        evaluate(method, step, 'extra')
    report(step, full=True, methods=selected)


def campaign(first_pid=None, through=128):
    if first_pid:
        wait_first(first_pid)
    for end, screens in [(64, (64, 32, 48)), (128, (128, 96))]:
        for method in METHODS:
            train(method, end)
            for step in screens:
                evaluate(method, step, 'pilot')
        for step in screens:
            report(step)
        if through == end:
            break
    log('Matched training and screening finished. Inspect trajectories for the next decision.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--audit', type=int, choices=[24, 64, 128])
    actions.add_argument('--run', action='store_true')
    actions.add_argument('--confirm', type=int, choices=[32, 48, 64, 96, 128])
    parser.add_argument('--through', type=int, choices=[64, 128], default=128)
    parser.add_argument('--wait-first-pid', type=int)
    args = parser.parse_args()
    SUMMARY.mkdir(parents=True, exist_ok=True)
    if args.audit:
        for name in METHODS:
            training_audit(name, args.audit)
    else:
        with (SUMMARY/'queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.confirm:
                confirm(args.confirm)
            else:
                campaign(args.wait_first_pid, args.through)
