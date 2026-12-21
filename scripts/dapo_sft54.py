"""Run fresh 32-step OPD jobs from the same SFT export, with final MATH/AIME evaluation."""
import argparse
import fcntl
import json
from pathlib import Path

from dapo_compare import (METHODS, PILOT, ROOT, compare_scores, load_panel,
                          read_panel, run_dir, score_rows)
from dapo_main import evaluation_args, log, read, run, training_audit
from dapo_presence import comparison, describe
from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.resumable_core import atomic_json
from steer_opd.training.paths import training_output_dir
from steer_opd.training.verl_plan import PAIR

STEP = 32
SUMMARY = ROOT / 'outputs/step_6_summary/dapo_sft54'
EVAL = ROOT / 'outputs/step_5_eval/dapo_sft54'
SFT = ROOT / 'outputs/step_4_train/sft_coldstart/dapo_tpass_n2048_le8k_sft_lr2e5_bs32_ep1_ordered_seed42'
BASE = EVAL.parent / 'math500_suite' / (SFT.name + '_eval')
SHORT = 'vanilla_le8k'


def config_path(method):
    return ROOT / f'configs/opd/dapo_sft54_{method}_step32.json'


def train_dir(method):
    cfg = read(config_path(method))
    return training_output_dir(cfg, cfg['run_name'], PAIR)


def eval_dir(method):
    return EVAL / f'{method}_step32' / 'pilot'


def verify_plan(method, plan):
    old = read(run_dir('vanilla' if method == SHORT else method, STEP) / 'metadata/plan.json')
    initial = SFT / 'hf_model'
    settings = {**old['settings'], 'total_steps': STEP, 'evaluation_freq': STEP,
                'run_name': train_dir(method).name}
    if method == SHORT:
        settings['max_response_length'] = 8192
        if (plan['input_data_dir'] != 'data/opd/dapo_tpass_le8k_n8832_opd_train_v1'
                or plan['train_questions'] != 8832 or plan['teacher_steering']):
            raise ValueError('Unexpected 8K vanilla training pool or steering')
    if ('resume_source' in plan or Path(plan['output']) != train_dir(method)
            or plan['settings'] != settings or plan['automatic_evaluation']
            or ROOT / plan['student'] != initial or ROOT / plan['tokenizer_paths']['student'] != initial
            or any(plan.get(k) != old.get(k) for k in ('teacher', 'training_loss', 'sampling_policy',
                                                       'sv_protocol', 'sv_history_probe', 'seed'))):
        raise ValueError(f'Unexpected SFT initialization or OPD settings for {method}')
    if 'assets' in plan:
        assets = plan['assets']
        if (assets['model_content_ids']['student'] != checkpoint_content_id(initial)
                or assets['model_content_ids']['teacher'] != old['assets']['model_content_ids']['teacher']
                or assets['codecs'] != old['assets']['codecs']):
            raise ValueError(f'Model or tokenizer mismatch for {method}')


def reference_scores():
    # The standalone SFT script saved question IDs and slots but no prompt token IDs.
    summary = read(BASE / 'summary.json')
    if (Path(summary['run_dir']) != SFT / 'hf_model' or summary['step'] != 'sft_ep1'
            or summary['presence_penalty'] != 0 or set(summary['benchmarks']) != set(PILOT)):
        raise ValueError('Unexpected SFT baseline')
    return score_rows(BASE, summary, PILOT, check_prompts=False)


def campaign(launch, *, vanilla_8k=False):
    base, question_ids = reference_scores()
    values, details = {}, {}
    reference_prompts = None
    for method in (('vanilla', SHORT) if vanilla_8k else METHODS):
        algorithm = 'vanilla' if method == SHORT else method
        root, path = train_dir(method), eval_dir(method)
        audit_dir = SUMMARY / SHORT if method == SHORT else SUMMARY
        audit_dir.mkdir(parents=True, exist_ok=True)
        latest = root / 'checkpoints/latest_complete.json'
        if launch and (not latest.exists() or read(latest)['step'] != STEP):
            run(f'train_{method}_32', ['bash', 'scripts/run_opd.sh', str(config_path(method)), '--run'],
                summary=SUMMARY)
        plan = read(root / 'metadata/plan.json')
        verify_plan(method, plan)
        audit = training_audit(algorithm, STEP, root=root, summary=audit_dir)
        if launch and not (path / 'complete.json').exists():
            run(f'eval_{method}_32_pilot', evaluation_args(root, STEP, 'pilot', path), summary=SUMMARY)
        scores, prompts = read_panel(path, root, STEP, 'pilot')
        previous, original_prompts = load_panel(algorithm, STEP, 'pilot')
        if (prompts.keys() != question_ids.keys() or prompts != original_prompts
                or (reference_prompts is not None and prompts != reference_prompts)):
            raise ValueError(f'Mismatched evaluation questions or prompts for {method}')
        reference_prompts = prompts
        values[method] = scores
        stats = describe(path, scores)
        details[method] = dict(**stats, optimizer_updates=audit['optimizer_updates'],
                               skipped_steps=audit['skipped_steps'],
                               vs_sft=comparison(scores, base), vs_no_sft_step32=comparison(scores, previous))
        atomic_json(SUMMARY / f'{method}_result.json', details[method])
        log('evaluation checked', method, round(stats['macro_pct'], 3), 'normal', stats['normal_stops'])
    result = compare_scores(STEP, values)
    result.update(runs=details, sft_baseline=describe(BASE, base))
    if vanilla_8k:
        result['contrast'] = '8K teacher-filtered pool and 8K student cap vs original pool and 16K cap'
        result['evaluation_max_tokens'] = 16384
    target = 'vanilla_8k_vs_16k.json' if vanilla_8k else 'step32_pilot.json'
    atomic_json(SUMMARY / target, result)
    log('completed', json.dumps(result['methods']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Launch missing training and evaluation stages')
    parser.add_argument('--vanilla-8k', action='store_true', help='Only vanilla 16K followed by vanilla 8K')
    args = parser.parse_args()
    SUMMARY.mkdir(exist_ok=True, parents=True)
    with (SUMMARY / 'queue.lock').open('a') as lock:
        log('waiting for queue lock')
        fcntl.flock(lock, fcntl.LOCK_EX)
        log('selected', ('vanilla', SHORT) if args.vanilla_8k else METHODS)
        campaign(args.run, vanilla_8k=args.vanilla_8k)
