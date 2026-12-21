"""Use the OPD evaluator on the original and SFT54 students before the first update."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from v76_stage import BASE, ROOT, TAGS, PY, locations, read, log, atomic_json
from v76_paths import R1_CLOSED, GRANITE_DEDUP, COMMON_LOW, original_key, student
from v7_compare import compare_scores, panel, variances, transition_counts
from steer_opd.checkpoint_identity import checkpoint_content_id


def validate_sft(key):
    assert key.endswith('_sft54')
    path = ROOT / student(key)
    summary = read(path.parent / 'train_summary.json')
    raw = original_key(key)
    expected = dict(
        base_model=student(raw),
        hf_model_dir=student(key),
        n_samples=1726,
        batch_size=32,
        epochs=1,
        total_steps=54,
        warmup_steps=5,
        lr=2e-6 if key in COMMON_LOW else 2e-5,
        weight_decay=1e-6,
        max_grad_norm=1.0,
        seed=42,
        ordered_no_shuffle=True,
        enable_thinking=False,
        scheduler='cosine',
        max_length=16384,
    )
    assert all(summary[k] == v for k, v in expected.items())
    from v76_r1_format import SOURCE, TARGET, transformed
    import v76_dedup
    data = {R1_CLOSED: TARGET, GRANITE_DEDUP: v76_dedup.TARGET}.get(key, SOURCE)
    assert data == ROOT / summary['data_file']
    assert summary['data_sha256'] == sha256(data.read_bytes()).hexdigest()
    if key == R1_CLOSED:
        assert data.read_bytes() == transformed()
    elif key == GRANITE_DEDUP:
        assert data.read_bytes() == v76_dedup.transformed()
        assert read(data.with_suffix('.json'))['response_tokens'] == summary['total_resp_tokens']
    else:
        assert summary['data_sha256'] == read(data.with_name('sft_teacher_le8k_manifest.json'))['sft_teacher_le8k_sha256']
    metrics = [json.loads(s) for s in (path.parent / 'train_metrics.jsonl').read_text().splitlines()]
    assert [m['step'] for m in metrics] == list(range(1, 55))
    assert [m['batch_size'] for m in metrics] == [32] * 53 + [30]
    assert sum(m['batch_loss_tokens'] for m in metrics) == summary['total_resp_tokens']
    assert np.isfinite([summary[k] for k in ['loss_first', 'loss_last', 'grad_norm_max']]).all()
    assert checkpoint_content_id(path) != checkpoint_content_id(ROOT / student(raw))
    log('Verified SFT54', key, summary['loss_first'], summary['loss_last'], summary['max_observed_seq_len'])


def evaluate(key):
    cfg, config, _ = locations(key, 'vanilla', 2)
    check = [PY, 'scripts/run_opd.py', str(cfg)]
    plan = json.loads(subprocess.check_output([*check, '--check']))['plan']
    run = Path(plan['output'])
    if not (run / 'metadata/plan.json').exists():
        subprocess.run([*check, '--prepare'], check=True, stdout=subprocess.DEVNULL)
    meta = read(run / 'metadata/plan.json')
    assert meta['student'] == config['student'] and meta['settings']['score_max_model_len'] == 49152
    assert meta['assets']['model_content_ids']['student'] == checkpoint_content_id(ROOT / config['student'])
    folder = ROOT / 'outputs/step_5_eval/transfer' / TAGS[key] / 'initial'
    if not (folder / 'complete.json').is_file():
        job = BASE / 'jobs' / f'{key}_eval_initial_{int(time.time())}'
        log('Initial evaluation', key, job)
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
                '0',
                '--output',
                str(folder),
                '--benchmarks',
                'MATH-500,AIME2025',
            ],
            check=True,
        )
    values, prompts, slots, stops, summary = panel(folder, 0)
    assert Path(summary['run_dir']) == run and len(stops) == 620
    log('Step 0', key, {k: float(x.mean()) for k, x in values.items()})
    return values, prompts, slots, stops, summary


def main(key):
    validate_sft(key)
    b = evaluate(key)
    a = evaluate(original_key(key))
    assert a[1] == b[1] and a[3].keys() == b[3].keys()
    result = compare_scores(0, {'vanilla': a[0], 'sft54': b[0]})
    result['control'] = 'original student before OPD'
    comp = result['comparisons']['sft54']
    comp['variance_of_paired_mean_pp2'] = variances({k: b[0][k] - a[0][k] for k in a[0]})
    comp['aime_slot_delta_var_pp2'] = float(np.var(100 * (b[2]['AIME2025'] - a[2]['AIME2025']), ddof=1))
    comp['normal_stop_transitions'] = transition_counts(a[3], b[3])
    for arm, x in [('vanilla', a), ('sft54', b)]:
        result['methods'][arm].update(
            benchmark_details=x[4]['benchmarks'],
            variance_of_mean_pp2=variances(x[0]),
            aime_slot_var_pp2=float(np.var(x[2]['AIME2025'] * 100, ddof=1)),
        )
    from v76_answer_audit import method, gold_answers, activate_verl
    from v76_benchmarks import responses
    from v76_failure import pairs

    activate_verl()
    folders = [ROOT / 'outputs/step_5_eval/transfer' / TAGS[k] / 'initial'
               for k in (original_key(key), key)]
    result['paired_lengths'] = pairs(*folders)
    strict = {}
    for arm, folder in zip(('vanilla', 'sft54'), folders, strict=True):
        counts, _, values = method(responses(folder), gold_answers())
        result['methods'][arm]['answer_counts'] = counts
        strict[arm] = values['normal_last_box']
    result['strict'] = compare_scores(0, strict)
    atomic_json(BASE / key / 'initial_comparison.json', result)
    log(key, comp['delta_pp'], comp['ci95_pp'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key', choices=[k for k in TAGS if k.endswith('_sft54')])
    p.add_argument('--validate-only', action='store_true')
    args = p.parse_args()
    (validate_sft if args.validate_only else main)(args.key)
