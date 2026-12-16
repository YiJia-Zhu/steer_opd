"""Bind the production router to the frozen first batch, without a GPU or test data."""

from pathlib import Path
import sys
import json
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_training_runtime import prepare

sys.path.insert(0, str(prepare(dynamic_sv=True, quick=True, v7_pool=True)))
from steer_opd.training.verl_entry import activate_verl
from steer_opd.training.v7 import build_solution_inputs, load_solutions, route_solutions, solution_manifest
from steer_opd.resumable_core import atomic_json


def main():
    activate_verl()
    dest = ROOT / 'outputs/step_6_summary/v76_checks'
    sys.path.insert(0, str(dest.parent / 'v76_solution'))
    import analysis as x

    cfg = json.loads((ROOT / 'configs/opd/dapo_tpass_v76b_step2.json').read_text())
    plan = dict(
        settings=dict(train_batch_size=32, total_steps=2),
        input_data_dir=cfg['input_data_dir'],
        solution_cache=solution_manifest(cfg['training']['solution_manifest']),
        assets=dict(model_content_ids=x.J(x.out / 'quick_pair.json')['training_conditions']['models']),
    )
    gold = {q['id']: str(q['answer']) for q in x.J(ROOT / plan['input_data_dir'] / 'questions_source.json')}
    cache = load_solutions(plan, gold)
    rows = [
        dict(r, sv_student_positive=d['correct'], sv_student_negative=d['wrong'])
        for r, d in zip(x.rows, x.data, strict=True)
    ]
    tasks, stats = build_solution_inputs(rows, x.tok, gold, cache, 4)
    assert sorted(tasks) == list(
        zip(x.ids, x.prompts['same'], [rows[i]['token_ids'] for i in x.ids], strict=True)
    )
    assert stats['sources'] == {'student': 32, 'teacher': 19} and stats['input_tokens'] == 332823
    other_tasks, other_stats = build_solution_inputs(rows, x.tok, gold, cache, 4, rule='solution_control')
    assert sorted(other_tasks) == list(
        zip(x.ids, x.prompts['shuffled'], [rows[i]['token_ids'] for i in x.ids], strict=True)
    ) and not other_stats['skipped']
    pad = lambda arr: torch.nn.utils.rnn.pad_sequence(arr, batch_first=True)
    tensor = lambda a: pad(torch.from_numpy(a).float().split(x.n.tolist()))
    mask = tensor(np.ones_like(x.a)).bool()
    scores = torch.from_numpy(np.load(x.DEST / 'same.npy')).float()
    conditional = dict(zip(x.ids, scores.split(x.n[x.ids].tolist()), strict=True))
    other_lp = torch.from_numpy(np.load(x.DEST / 'shuffled.npy')).float()
    unrelated = dict(zip(x.ids, other_lp.split(x.n[x.ids].tolist()), strict=True))
    data = x.L(dest / 'controls/inputs.pt')['inputs']
    old = x.L(dest / 'inputs.pt')['inputs']
    scored = []
    for i, r in enumerate(rows):
        a, b = x.buf['unit_ranges_offsets'][i : i + 2]
        spans = x.buf['unit_ranges'][a:b, 0]
        scored.append(
            dict(
                alignment=dict(
                    source_token_ids=r['token_ids'],
                    units=[dict(valid=True, ranges=dict(student=[int(j), int(k)])) for j, k in spans],
                )
            )
        )
    from v7_gradient import discount_batch
    out = {'inputs': stats, 'control_inputs': other_stats}
    for rule, target in [
        ('solution_half', data['half']),
        ('solution_discount', discount_batch()['inputs']['discount']),
        ('solution_sum', [2*v for v in data['half']]),
        ('solution_mean', data['average']),
        ('solution_reverse', [2*(a-m) for a,m in zip(data['external'], data['average'], strict=True)]),
        ('solution_control', [2*(a-u) for a,u in zip(data['external'], data['average_shuffled'], strict=True)]),
        ('solution_median', old['projected']),
    ]:
        batch = SimpleNamespace(
            batch=dict(
                advantages=tensor(x.a),
                old_log_probs=tensor(x.lp),
                attention_mask=mask.clone(),
                response_mask=mask.clone(),
                responses=mask,
            ),
            meta_info={},
        )
        lp = unrelated if rule == 'solution_control' else conditional
        record = route_solutions(batch, rows, scored, lp, rule)
        ref = pad(target) + pad(data['positive'])
        err = (batch.batch['advantages'] - ref).abs()
        assert float(err.max()) < 1.0e-5 and record['total_valid_tokens'] == 191811
        assert torch.equal(batch.batch['response_mask'], tensor(x.w | (x.pos > 0)).bool())
        out[rule] = dict(record, max_error=float(err.max()), mean_error=float(err[mask].mean()))
        print(rule, out[rule])
    from v7_pilot import advantages
    from steer_opd.training.dynamic_sv import repetitive_suffix_keep_length
    from steer_opd.compass_alignment import ByteLevelCodec

    eos = ByteLevelCodec(x.tok).eos
    keep = mask.clone()
    for i, r in enumerate(rows):
        length = repetitive_suffix_keep_length(r['token_ids'], eos, sampled_stop_id=r.get('sampled_stop_id'))
        keep[i, length:] = False
    batch = SimpleNamespace(
        batch=dict(
            advantages=tensor(x.a) * keep,
            old_log_probs=tensor(x.lp),
            attention_mask=mask.clone(),
            response_mask=keep.clone(),
            responses=mask,
        ),
        meta_info={},
    )
    record = route_solutions(batch, rows, scored, conditional, 'solution_residual')
    ref, n = advantages(x.L(dest / 'controls/inputs.pt'), 'residual')
    err = (batch.batch['advantages'] - pad(ref)).abs()
    assert float(err.max()) < 1.0e-5 and record['total_valid_tokens'] == n == 293881
    assert torch.equal(batch.batch['response_mask'], keep)
    out['solution_residual'] = dict(record, max_error=float(err.max()), mean_error=float(err[mask].mean()))
    print('solution_residual', out['solution_residual'])
    atomic_json(dest / 'replay_check.json', out)


if __name__ == '__main__':
    main()
