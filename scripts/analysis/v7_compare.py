"""Audit two matched pilot evaluations without treating AIME slots as independent problems."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapo_compare import PILOT, compare_scores, read_panel


def panel(folder, step):
    summary = json.loads((folder / 'summary.json').read_text())
    run = Path(summary['run_dir'])
    values, prompts = read_panel(folder, run, step, 'pilot')
    slots = {}
    stops = {}
    for item in json.loads((folder / 'responses.json').read_text()):
        b, q, i = item['benchmark'], item['question_id'], item['sample_index']
        slots.setdefault(b, {}).setdefault(q, {})[i] = int(item['correct'])
        stopped = item['finish_reason'] == 'stop' and item.get('stop_reason') != 'repetition_detected'
        stops[b, q, i] = (stopped, bool(item['correct']))
    per_seed = {}
    for b, by_q in slots.items():
        per_seed[b] = np.array([[row[i] for i in range(PILOT[b][1])] for _, row in sorted(by_q.items())]).mean(0)
    return values, prompts, per_seed, stops, summary


def variances(values):
    # Variance of the estimated mean in pp^2, stratified by dataset.
    result = {b: float((100 * x).var(ddof=1) / len(x)) for b, x in values.items()}
    result['macro'] = sum(result.values()) / len(values)**2
    return result


def completed_only(stops):
    # Sensitivity check. Preserve the official scores even for unfinished outputs.
    scores = {}
    for b, (nq, samples) in PILOT.items():
        qs = sorted({q for name,q,_ in stops if name==b})
        if len(qs)!=nq:
            raise ValueError(f'Incomplete benchmark {b}')
        scores[b] = np.array([sum(all(stops[b,q,i]) for i in range(samples))/samples for q in qs])
    return scores


def transition_counts(before, after):
    result = {}
    for b in PILOT:
        for key, (s0, y0) in before.items():
            if key[0] != b:
                continue
            s1, y1 = after[key]
            name = f'{int(s0)}_to_{int(s1)}'
            counts = result.setdefault(b, {}).setdefault(name, dict(n=0, wins=0, losses=0))
            counts['n'] += 1
            counts['wins'] += int(y1 and not y0)
            counts['losses'] += int(y0 and not y1)
    return result


def training_inputs(run, step):
    # Use actual inputs per step, since the older control had extra unused training data.
    import pyarrow.parquet as pq
    root = Path(run) / 'metadata'
    plan = json.loads((root/'plan.json').read_text())
    config = json.loads((root/'verl_config.json').read_text())
    spec = {k: plan[k] for k in ('seed','training_loss','sampling_policy','verl_revision','request_seed_policy')}
    spec['actor_rope_fp32'] = plan.get('actor_rope_fp32', False)
    precision = config.get('ray_kwargs', {}).get('ray_init', {}).get('runtime_env', {}).get('env_vars', {}).get(
        'TRITON_F32_DEFAULT'
    )
    if plan.get('olmo_rollout_fp32') or precision:
        if not plan.get('olmo_rollout_fp32') or precision != 'ieee':
            raise ValueError(f'Inconsistent Olmo rollout precision at {run}')
        spec['olmo_rollout_fp32'] = True
    spec['models'] = plan['assets']['model_content_ids']
    spec['settings'] = {k: plan['settings'][k] for k in ('learning_rate','train_batch_size','rollout_n',
        'presence_penalty','max_response_length','mask_repetitive_suffix',
        'evaluation_max_response_length','rollout_memory','teacher_memory')}
    if plan['settings']['score_max_model_len'] < 24576:
        raise ValueError(f'Unexpectedly small teacher scoring context: {plan["settings"]["score_max_model_len"]}')
    spec['scheduler'] = config['actor_rollout_ref']['actor']['optim']['lr_scheduler_type']
    if config['data']['shuffle'] or Path(plan['output']).resolve()!=Path(run).resolve():
        raise ValueError(f'Unexpected data order or run path: {run}')
    if not 0 < step <= plan['settings']['total_steps']:
        raise ValueError(f'Invalid comparison step {step}')
    records = []
    start = 0
    if plan.get('resume_source'):
        src = plan['resume_source']
        source_path = Path(src['source_plan'])
        start = src['step']
        if (not 0 < start < step or sha256(source_path.read_bytes()).hexdigest() != src['source_plan_sha256']
                or json.loads(source_path.read_text())['binding'] != src['plan_binding']):
            raise ValueError(f'Unverified training history at {run}')
        prior_spec, records = training_inputs(source_path.parent.parent, start)
        if prior_spec != spec:
            raise ValueError(f'Changed training settings upon resuming at {run}')
    train_path, = config['data']['train_files']
    samples = pq.read_table(train_path, columns=['extra_info','prompt']).slice(0, step*32).to_pylist()
    for i in range(start+1,step+1):
        r = json.loads((root/f'rollout_seeds/train_step_{i:06d}.json').read_text())
        rows = samples[(i-1)*32:i*32]
        if (r['status']!='completed' or r['step']!=i or r['plan_binding']!=plan['binding']
                or r['question_ids'] != [row['extra_info']['question_id'] for row in rows for _ in range(4)]
                or r['seeds']!=[42,43,44,45]*32 or len(set(r['question_ids']))!=32):
            raise ValueError(f'Invalid rollout receipt at {run} step {i}')
        records.append({k:r[k] for k in ('question_ids','seeds','temperature','top_p','top_k',
                        'presence_penalty','repetition_detection','max_new_tokens')})
        records[-1]['prompts'] = [row['prompt'] for row in rows]
        records[-1]['score_max_model_len'] = plan['settings']['score_max_model_len']
    return spec, records


def training_receipts(run, step):
    spec, records = training_inputs(run, step)
    # Record every segment, including the steps before a checkpoint transfer.
    spec['teacher_context_by_step'] = [r.pop('score_max_model_len') for r in records]
    spec['rollout_inputs_sha256'] = sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    return spec


def compare_pair(step, control, trial, label='v7', *, allow_context_change=False):
    ref, new = panel(control, step), panel(trial, step)
    if ref[1] != new[1] or ref[3].keys() != new[3].keys():
        raise ValueError('Question IDs, prompts or sample slots do not match')
    if ref[4]['run_dir'] == new[4]['run_dir'] or label == 'vanilla':
        raise ValueError('Expected distinct training runs and method labels')
    left, right = (training_receipts(x[4]['run_dir'], step) for x in (ref, new))
    differences = {k for k in left if left[k] != right[k]}
    if differences and not (allow_context_change and differences == {'teacher_context_by_step'}):
        raise ValueError(f'Unmatched training conditions: {sorted(differences)}')
    result = compare_scores(step, {'vanilla': ref[0], label: new[0]})
    result['training_conditions'] = {k: v for k, v in left.items() if k not in differences}
    result['matched_teacher_context'] = not differences
    for key, data in [('vanilla', ref), (label, new)]:
        item = result['methods'][key]
        item['run_dir'] = data[4]['run_dir']
        item['teacher_context_by_step'] = (left if key == 'vanilla' else right)['teacher_context_by_step']
        item['score_max_model_len'] = json.loads((Path(data[4]['run_dir']) / 'metadata/plan.json').read_text())['settings']['score_max_model_len']
        item['variance_of_mean_pp2'] = variances(data[0])
        item['aime_slot_pct'] = (100 * data[2]['AIME2025']).tolist()
        item['aime_slot_var_pp2'] = float(np.var(item['aime_slot_pct'], ddof=1))
        item['benchmark_details'] = data[4]['benchmarks']
    comp = result['comparisons'][label]
    diff = {b: new[0][b]-ref[0][b] for b in PILOT}
    comp['variance_of_paired_mean_pp2'] = variances(diff)
    comp['aime_slot_deltas_pp'] = (100 * (new[2]['AIME2025']-ref[2]['AIME2025'])).tolist()
    comp['aime_slot_delta_var_pp2'] = float(np.var(comp['aime_slot_deltas_pp'], ddof=1))
    comp['normal_stop_transitions'] = transition_counts(ref[3], new[3])
    result['normal_only_sensitivity'] = compare_scores(
        step, {'vanilla': completed_only(ref[3]), label: completed_only(new[3])})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', type=int)
    parser.add_argument('control', type=Path)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--label', default='v7')
    parser.add_argument('--allow-context-change', action='store_true',
                        help='Reproduce historical comparisons and explicitly flag mismatched teacher contexts')
    args = parser.parse_args()
    results = compare_pair(args.step, args.control, args.trial, args.label,
                           allow_context_change=args.allow_context_change)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results['comparisons'], indent=2))
