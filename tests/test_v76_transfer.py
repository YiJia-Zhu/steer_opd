"""Keep the transfer experiments comparable and protect the V7.6g scorer shortcut."""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ('scripts/analysis', 'scripts', 'runtime/training')]


def test_signal_splits_shared_and_unscored_terminals():
    import numpy as np
    from v76_signal import wrong_positions

    wrong = np.array([True, True, True, True, False])
    aligned = np.array([True, True, False, False, True])
    eos = np.array([False, True, False, True, True])
    masks = wrong_positions(wrong, aligned, eos, 2)
    assert np.flatnonzero(masks['body']).tolist() == [0]
    assert np.flatnonzero(masks['eos']).tolist() == [1]
    assert np.flatnonzero(masks['all']).tolist() == [0, 1]
    with pytest.raises(AssertionError):
        wrong_positions(wrong, aligned, eos, 1)


@pytest.mark.parametrize('control, start, ok', [
    (1., .01, True), (2., 0., False), (1.4, -.58, False), (.85, 2.73, False),
    (1. - 1e-14, .25, True), (1. - 1e-4, .25, False), (float('nan'), .25, False),
])
def test_transfer_double_target(control, start, ok):
    from v76_acceptance import decision
    assert decision(control, start)['passed'] is ok


def test_joint_screen_preserves_pairs_and_detects_single_question():
    import numpy as np
    from v76_acceptance import joint_support

    initial = dict(a=np.zeros(10), b=np.zeros(2))
    trial = dict(a=np.zeros(10), b=np.array([.25, 0.]))
    r = joint_support(trial, initial, initial, draws=10000)
    assert r['min_leave_one_out_pp'] == {'vanilla': 0., 'step0': 0.}
    assert .73 < r['both_positive_fraction'] == r['target_fraction'] < .77
    assert joint_support(trial, initial, trial, draws=1000)['both_positive_fraction'] == 0


def test_transfer_guard_vetoes_new_training_before_vanilla(monkeypatch):
    import v76_acceptance as gate

    monkeypatch.setattr(gate, 'offline_screen', lambda k, m: dict(passed=m == 'projected'))
    monkeypatch.setattr(gate, 'screen', lambda k, m: dict(eligible_for_review=m == 'retained'))
    gate.require_screen('k', ['vanilla', 'projected'], 2)
    gate.require_screen('k', ['vanilla', 'retained'], 24)
    for arms, steps in [(['vanilla'], 24), (['vanilla', 'projected'], 24),
                        (['vanilla', 'retained', 'v76g'], 24), (['retained'], 2)]:
        with pytest.raises(ValueError):
            gate.require_screen('k', arms, steps)


def test_common_recipe_rejects_student_specific_winners(monkeypatch):
    import v76_common
    from v76_acceptance import require_screen
    from v76_paths import COMMON_LOW

    def results(arm, include_qwen):
        keys = COMMON_LOW if include_qwen else COMMON_LOW[:-1]
        rows = {k: dict(status='review' if arm == 'retained' or i == 0 else 'failed_quick')
                for i, k in enumerate(keys)}
        return dict(ready_for_review=arm == 'retained', students=rows)

    monkeypatch.setattr(v76_common, 'compare', results)
    with pytest.raises(ValueError, match='not ready across students'):
        require_screen(COMMON_LOW[0], ['vanilla', 'projected'], 24)
    require_screen(COMMON_LOW[-1], ['vanilla', 'retained'], 24)


def test_common_stages_require_the_requested_pair_in_order(tmp_path, monkeypatch):
    import v76_acceptance as gate
    import v76_stage as stage

    monkeypatch.setattr(stage, 'BASE', tmp_path)
    granite, deepseek, olmo, qwen = stage.COMMON_LOW
    arms = ['vanilla', 'scaled_bonus']
    monkeypatch.setattr(gate, 'offline_screen', lambda k, m: dict(passed=m == arms[1]))
    receipt = dict(matched_teacher_context=True, training_conditions=dict(teacher_context_by_step=[49152] * 2))
    seen = []

    def recheck(steps, control, trial, arm):
        assert steps == 2 and arm == arms[1] and control.parent == trial.parent
        seen.append(trial.parent.name)
        return receipt

    monkeypatch.setattr(stage, 'contrast', recheck)
    for key in stage.COMMON_LOW:
        folder = stage.stage_dir(key, 2, True)
        folder.mkdir(parents=True)
        (folder / 'pair_v76g.json').write_text(json.dumps(receipt))
    stage.check_previous(granite, 2, arms)
    assert seen == []
    with pytest.raises(ValueError, match='one-update'):
        stage.check_previous(granite, 2, ['opd_plus'])
    for key, next_key in zip([granite, deepseek, olmo], [deepseek, olmo, qwen], strict=True):
        with pytest.raises(FileNotFoundError, match='pair_scaled_bonus'):
            stage.check_previous(next_key, 2, arms)
        with pytest.raises(FileNotFoundError, match='pair_scaled_bonus'):
            stage.check_previous(granite, 24, arms)
        (stage.stage_dir(key, 2, True) / 'pair_scaled_bonus.json').write_text(json.dumps(receipt))
        stage.check_previous(next_key, 2, arms)
    seen.clear()
    stage.check_previous(granite, 24, arms)
    assert seen == [stage.TAGS[k] for k in (granite, deepseek, olmo)]
    with pytest.raises(FileNotFoundError, match='pair_scaled_bonus'):
        stage.check_previous(qwen, 24, arms)
    (stage.stage_dir(olmo, 2, True) / 'pair_scaled_bonus.json').write_text('{}')
    with pytest.raises(AssertionError):
        stage.check_previous(granite, 24, arms)


def test_weighted_positive_keeps_wrong_branch_and_never_penalizes_correct():
    from v7_pilot import advantages

    teacher = torch.tensor([-2., 1., 0., -.2, 3., 0.])
    pos = torch.tensor([1., 1., 1., 0., 0., 0.])
    projected = torch.tensor([1., 1., 1., -.1, .7, 0.])
    packet = dict(rows=[row(n=6)], routed=dict(
        vanilla=([teacher], 6), positive=([pos], 5), projected=([projected], 5),
    ))
    (weights,), count = advantages(packet, 'weighted_positive_lr1e6')
    assert count == 5 and 0 < weights[0] < 1
    torch.testing.assert_close(weights[0], torch.exp(teacher[0]))
    torch.testing.assert_close(weights[1:], projected[1:])


def test_prefix_audit_separates_answer_from_termination(monkeypatch):
    import v76_prefix_audit as audit

    assert audit.first_box(r'bad \boxed{ \boxed{\frac{1}{2}} \boxed{0}') == r'\boxed{\frac{1}{2}}'
    monkeypatch.setattr(audit, 'check', lambda answer, gold: answer == gold)
    row = dict(answer=None, gold=r'\boxed{8}', eos=False, correct=False, length=100)
    s = audit.signals(r'\boxed{8}' * 3 + r'\boxed{', row)
    assert s['first_correct'] == s['first_right_lost'] == s['repeated_correct'] == 1
    assert not s['correct'] and not s['last_correct']


def test_dedup_only_removes_repeated_conclusions(monkeypatch, tmp_path):
    from v76_dedup import deduplicate
    import v76_stage as stage

    b = r'\boxed{\frac{2}{3}}'
    good = 'reasoning\n' + b
    assert deduplicate(good + '\ncheck again\n' + b) == good
    for text in (good, good + '\n</think>\n' + b, 'inline ' + b + '\n' + b,
                 good + '\n' + r'\boxed{1}' + '\n' + b):
        assert deduplicate(text) == text
    monkeypatch.setattr(stage, 'BASE', tmp_path)
    name = stage.GRANITE_DEDUP
    assert stage.original_key(name) == 'granite'
    for arm in ('vanilla', 'v76g', 'projected'):
        _, cfg, _ = stage.locations(name, arm, 2, True)
        assert 'dedup_sft54' in cfg['student'] == stage.student(name)
        assert 'dedup_sft54' in cfg['run_name'] and cfg['training']['learning_rate'] == 1e-6


@pytest.mark.parametrize('tag', ['olmo3_7b', 'granite41_3b'])
def test_only_olmo_needs_ieee_triton_rollout_for_fp32_rope(tag):
    for arm in ('vanilla', 'v76g'):
        file = ROOT / 'configs/opd' / f'{tag}_{arm}_step2.json'
        result = json.loads(subprocess.check_output(
            [sys.executable, 'scripts/run_opd.py', str(file), '--check'], cwd=ROOT
        ))
        expected = tag == 'olmo3_7b'
        assert result['plan']['actor_rope_fp32']
        assert result['plan'].get('olmo_rollout_fp32', False) == expected
        env_key = 'ray_kwargs.ray_init.runtime_env.env_vars.TRITON_F32_DEFAULT'
        assert result['verl_overrides'].get(env_key) == ('ieee' if expected else None)


@pytest.mark.parametrize('tag', ['granite41_3b', 'r1_distill_15b', 'olmo3_7b'])
def test_matched_quick_recipes(tag):
    from run_opd import validate_config

    def recipe(arm):
        cfg = json.loads((ROOT / f'configs/opd/{tag}_{arm}_step2.json').read_text())
        validate_config(json.loads(json.dumps(cfg)))
        assert cfg['schedule'] == 'quick' and cfg['gpu']['ids'] == [0]
        assert cfg['student'] == cfg['tokenizer_paths']['student']
        assert cfg['teacher_scoring']['max_context_tokens'] == 49152
        assert cfg['training']['total_steps'] == 2 and cfg['training']['learning_rate'] == 1e-5
        assert cfg['method'] == ('vanilla' if arm == 'vanilla' else 'dynamic')
        cfg.pop('method')
        cfg['run_name'] = cfg['run_name'].replace(f'_{arm}_', '_trial_')
        return cfg

    trial = recipe('v76g')
    assert trial['training'].pop('v7_pool') == 'solution_reverse'
    assert trial['training'].pop('solution_manifest').endswith('dapo_tpass_splits_manifest_v1.json')
    assert trial == recipe('vanilla')


def row(positive=False, negative=False, n=2):
    return dict(
        prompt_token_ids=[9], token_ids=[1] * n, sv_student_positive=positive, sv_student_negative=negative
    )


def test_only_invalid_reverse_rows_can_exceed_teacher_limit():
    from v7 import scoring_subset

    rows = [row(True), row(n=8), row(negative=True)]
    assert scoring_subset(rows, 'solution_reverse', 4) == ([0, 2], [1])
    assert scoring_subset([rows[1]] * 4, 'solution_reverse', 4) == ([], list(range(4)))
    for rule in (None, 'solution_control', 'solution_residual', 'solution_median',
                 'solution_retained', 'solution_bounded', 'solution_reference_discount'):
        with pytest.raises(ValueError, match='context exceeded'):
            scoring_subset(rows, rule, 4)
    with pytest.raises(ValueError, match='row 0'):
        scoring_subset(rows, 'solution_reverse', 3)
    for bad in ({}, row(True, True), row(positive=1)):
        with pytest.raises(ValueError, match='flags'):
            scoring_subset([bad], 'solution_reverse', 4)


def test_skip_receipts_fail_closed():
    from v7 import bind_teacher_skips

    rows = [row(True), row()]
    replies = [
        dict(
            alignment=dict(source_token_ids=r['token_ids'], native_response_ids={'teacher': [6]}),
            teacher_logps=torch.zeros(n),
        )
        for r, n in zip(rows, [1, 0], strict=True)
    ]
    with pytest.raises(ValueError, match='grades'):
        bind_teacher_skips(rows, replies, [0], 'solution_reverse')
    with pytest.raises(ValueError, match='score length'):
        bind_teacher_skips(rows, replies[::-1], [1], 'solution_reverse')
    bind_teacher_skips(rows, replies, [1], 'solution_reverse')
    assert not replies[0].get('teacher_skipped_invalid') and replies[1]['teacher_skipped_invalid']


def test_production_skip_preserves_loss_and_gradient():
    # Use a fresh interpreter to import the prepared version, including the patched adapter.
    source = """
import sys
sys.path[:0] = ['scripts/analysis', 'scripts', 'runtime/training']
from v76_transfer import replay, equivalence
from steer_opd.resumable_core import digest
import torch
rows, full = [], []
for i in range(4):
    ids = [i, i+1]
    rows.append(dict(question_id='q', token_ids=ids, sv_student_positive=i==0, sv_student_negative=i==2))
    alignment = dict(source_token_ids=ids, alignment_mask=[True, True],
                     native_response_ids=dict(teacher=[i], student=ids),
                     units=[dict(valid=True, ranges=dict(student=[0,2],teacher=[0,1]))])
    alignment["alignment_id"] = digest(alignment)
    native = dict(teacher=dict(prompt_token_ids=[7], token_ids=[i]))
    full.append(dict(native=native, alignment=alignment))
args = (rows, full, [torch.tensor([-2.])]*4, [torch.tensor([-.5,-.25])]*4,
        {2: torch.tensor([-.75,-.75])}, torch.ones(4,2,dtype=torch.bool))
old, new = [replay(*args, skip=s) for s in [False, True]]
checks = equivalence(old, new)
assert checks['skipped']==2 and checks['valid']==4
assert int(new[5].count_nonzero())==4 and float(new[5][2,0])>0
from v76_discount_replay import compare
expected = [torch.full((2,), -2. if i == 2 else -1.625) for i in range(4)]
discount = compare(*args, expected, 8)
assert discount['total_valid_tokens'] == 8 and discount['unmodified_valid_tokens'] == 6
assert discount['modified_tokens'] == 2 and discount['max_advantage_error'] == 0
assert discount['max_logprob_gradient_error'] == discount['loss_error'] == 0
missing = compare(*args[:4], {}, args[5], [torch.full((2,), -1.625)]*4, 8)
assert missing['modified_tokens'] == 0 and missing['total_valid_tokens'] == 8
"""
    subprocess.run([sys.executable, '-c', source], cwd=ROOT, check=True)


def test_formal_stage_waits_for_all_three_evaluations(tmp_path, monkeypatch):
    import v76_stage as stage

    monkeypatch.setattr(stage, 'BASE', tmp_path)
    mock = dict(
        matched_teacher_context=True, training_conditions=dict(teacher_context_by_step=[49152, 49152])
    )
    seen = []

    def pair(steps, control, trial, arm):
        seen.append(trial.parent.name)
        return mock

    monkeypatch.setattr(stage, 'contrast', pair)
    pilot = tmp_path / 'granite_sft54/panel_0_32/comparison.json'
    pilot.parent.mkdir(parents=True)
    pilot.write_text(json.dumps(dict(n=32, reserve=True, contrasts=dict(reverse_minus_vanilla={}))))
    for key in stage.REQUIRED:
        with pytest.raises(FileNotFoundError):
            stage.check_previous('granite_sft54', 24)
        path = tmp_path / key / 'steps2/pair_v76g.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(mock))
    seen.clear()
    stage.check_previous('granite_sft54', 24)
    assert seen == ['granite41_3b_sft54', 'r1_distill_15b_sft54', 'olmo3_7b_sft54']


@pytest.mark.parametrize('delta,meets', [(0.99, False), (1, True), (2, True), (3, True)])
def test_transfer_threshold_is_separate_from_significance(monkeypatch, delta, meets):
    import v76_stage as stage

    monkeypatch.setattr(stage, 'compare_pair', lambda *a: dict(comparisons={'v76g': dict(delta_pp=delta)}))
    for step in (2, 24):
        result = stage.contrast(step, None, None, 'v76g')
        assert result['transfer_target'] == dict(minimum_pp=1, point_estimate_pass=meets, formal=step == 24)


def test_all_students_are_paired_with_their_own_sft54_baseline():
    from v76_paths import REQUIRED, student
    from v76_stage import locations
    from run_opd import validate_config

    assert REQUIRED == ('granite_sft54', 'deepseek_sft54', 'olmo_sft54')
    assert len({student(key) for key in REQUIRED}) == 3
    for key in REQUIRED:
        common = None
        for name in ('vanilla', 'v76g', 'projected', 'g2'):
            path, cfg, _ = locations(key,name,2)
            validate_config(json.loads(path.read_text()))
            assert cfg['student'] == cfg['tokenizer_paths']['student'] == student(key)
            assert cfg['teacher'] == 'assets/models/Qwen3.5-35B-A3B'
            assert cfg['training'].get('v7_pool') == {'v76g':'solution_reverse',
                                                       'projected':'solution_median'}.get(name)
            assert cfg['steering']['alpha']==0
            if name=='g2':
                assert cfg['steering']['v61_srpo_lambda_grpo']==2 and cfg['steering']['v61_denom_ref']==40000
            for k in ('v7_pool','solution_manifest'):
                cfg['training'].pop(k,None)
            for k in ('steering','method','run_name'):
                cfg.pop(k)
            if common is None:
                common = cfg
            assert cfg==common


def test_offline_rate_changes_only_step_size():
    from v7_pilot import advantages, pilot_lr

    assert pilot_lr('initial') == 0
    for name in ('reverse', 'vanilla', 'external', 'projected'):
        data = dict(rows=[row()], routed={name: ([torch.tensor([1.0, -0.2])], 2)})
        low = name + '_lr1e6'
        assert pilot_lr(name) == 1e-5 and pilot_lr(low) == 1e-6
        a, m = advantages(data, name)
        b, n = advantages(data, low)
        assert m == n == 2 and a is b


def test_common_protocol_includes_qwen_and_uses_identical_recipes(tmp_path, monkeypatch):
    import v76_stage as stage
    from v76_paths import COMMON_LOW, student
    from run_opd import validate_config

    monkeypatch.setattr(stage, 'BASE', tmp_path)
    assert [stage.original_key(key) for key in COMMON_LOW] == ['granite', 'deepseek', 'olmo', 'qwen']
    for steps in (2, 24):
        for arm in ('vanilla', 'v76g', 'weighted_positive', 'projected', 'retained'):
            configs = []
            for key in COMMON_LOW:
                file, cfg, _ = stage.locations(key, arm, steps, steps == 2)
                validate_config(json.loads(file.read_text()))
                assert cfg.pop('student') == cfg['tokenizer_paths'].pop('student') == student(key)
                assert '_lr2e6_' in student(key) and stage.TAGS[key] in cfg.pop('run_name')
                configs.append(cfg)
            assert all(cfg == configs[0] for cfg in configs)


def test_matched_probe_and_formal_recipes(tmp_path, monkeypatch):
    import v76_stage as stage
    from run_opd import validate_config

    monkeypatch.setattr(stage, 'BASE', tmp_path)
    names = set()
    for key in stage.REQUIRED:
        for arm in ('vanilla', 'v76g', 'g2', 'projected'):
            _, high, high_eval = stage.locations(key, arm, 2)
            probe, low, low_eval = stage.locations(key, arm, 2, True)
            plan, full, full_eval = stage.locations(key, arm, 24)
            for path in (probe, plan):
                validate_config(json.loads(path.read_text()))
            for folder in (high_eval, low_eval, full_eval):
                assert folder not in names
                names.add(folder)
            high['training']['learning_rate'] = 1e-6
            high['run_name'] = high['run_name'].replace('lr1e5', 'lr1e6')
            if key == 'deepseek_sft54':
                high['run_name'] += '_r1tokens'
            if key == 'olmo_sft54':
                high['run_name'] += '_ieee'
                assert stage.stage_dir(key, 2, True).name == 'steps2_lr1e6_ieee'
            assert low == high
            low['training'].update(total_steps=24, lr_scheduler='constant')
            assert low['training'] == full['training']
            assert full['evaluation']['external'] and full['evaluation']['every'] == 24
            assert low['student'] == full['student'] and full['teacher_scoring']['max_context_tokens'] == 49152
        for arm in ('retained', 'bounded', 'weighted_positive'):
            for n in (2, 24):
                file, cfg, _ = stage.locations(key, arm, n, n == 2)
                validate_config(json.loads(file.read_text()))
                assert cfg['training']['v7_pool'] == 'solution_' + arm
                assert cfg['training']['learning_rate'] == 1e-6
    with pytest.raises(AssertionError):
        stage.locations(stage.REQUIRED[0], 'v76g', 24, True)


def test_unfinished_correct_answers_do_not_count_as_offline_success(monkeypatch):
    import v76_compare as compare

    monkeypatch.setattr(compare, 'graded_correct', lambda answer, gold: answer == r'\boxed{2}')
    counts = compare.stop_audit([
        dict(text=r'\boxed{2}' * 6, correct=False, stop='repeat', gold=2),
        dict(text=r'\boxed{2}', correct=True, stop='stop', gold=2),
        dict(text=r'\boxed{2}\boxed{', correct=False, stop='length', gold=2),
    ])
    assert counts['repeat']['same_correct_box_3plus'] == 1
    assert counts['stop']['last_box_correct'] == 1
    assert counts['length']['last_box_correct'] == 0


def test_shared_evaluation_requires_two_quiet_samples_and_no_project_lease():
    from run_on_idle_gpus import select_idle

    row = dict(index=0, uuid='h', name='NVIDIA H200 NVL', memory_mib=1024,
               utilization=0, has_compute_process=True, project_owned=False)
    assert not select_idle([row], [row], set(), 1, [0])
    assert select_idle([row], [row], set(), 1, [0], shared_h200_eval=True) == [row]
    assert not select_idle([row], [row], {'h'}, 1, [0], shared_h200_eval=True)
    for change in (dict(name='A800'), dict(project_owned=True), dict(memory_mib=2049), dict(utilization=2)):
        for a, b in [(row, row | change), (row | change, row)]:
            assert not select_idle([a], [b], set(), 1, [0], shared_h200_eval=True)


def test_frozen_probe_never_relaxes_training_or_evaluation_admission():
    from run_on_idle_gpus import select_idle

    row = dict(index=0, uuid='h', name='NVIDIA H200 NVL', memory_mib=4096,
               utilization=52, has_compute_process=True, project_owned=False)
    assert not select_idle([row], [row], set(), 1, [0])
    assert not select_idle([row], [row], set(), 1, [0], shared_h200_eval=True)
    assert select_idle([row], [row], set(), 1, [0], frozen_probe=True) == [row]
    assert not select_idle([row], [row], {'h'}, 1, [0], frozen_probe=True)
    for change in (dict(project_owned=True), dict(memory_mib=8193), dict(utilization=71), dict(name='A800')):
        for a, b in [(row, row | change), (row | change, row)]:
            assert not select_idle([a], [b], set(), 1, [0], frozen_probe=True)
    bad = subprocess.run([sys.executable, 'scripts/run_on_idle_gpus.py', '--frozen-probe',
                          '--run-dir', 'unused', '--max-project-gpus', '1', '--gpu-ids', '0',
                          '--', sys.executable, '-u', 'scripts/run_opd.py', 'granite_low_sft54'],
                         cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode == 2 and 'Only the fixed offline first batch' in bad.stderr


@pytest.mark.parametrize('n', [20000, 60000])
def test_retained_and_bounded_preserve_vanilla_outside_wrong_positions(n):
    from v7 import solution_advantage
    from v7_pilot import advantages

    # Two non-wrong positions followed by wrong tokens with agreeing and disagreeing scores.
    a = torch.tensor([-2., .3, -2., 1., -1., 0.])
    b = torch.tensor([0., 0., .5, 2., -.1, .1])
    m = solution_advantage(a, b, 'solution_median')
    scale = min(1, n / 40000)
    e, p = a.clone(), m.clone()
    e[:2] = p[:2] = torch.tensor([1., 0.])
    data = dict(rows=[row(n=len(a))], routed=dict(
        vanilla=([a], 100000), external=([e * scale], n), projected=([p * scale], n)
    ))
    for variant in ('bounded', 'retained'):
        (actual,), count = advantages(data, variant + '_lr1e6')
        assert count == 100000 and torch.equal(actual[:2], a[:2])
        expected = solution_advantage(a, b, 'solution_' + variant)
        torch.testing.assert_close(actual[2:], expected[2:])
        assert (actual * a >= 0).all() and (actual.abs() <= a.abs()).all()
        if variant == 'bounded':
            assert (actual.abs() >= a.abs() / 2).all()


def test_r1_targets_close_once_and_keep_original_final_answer(tmp_path, monkeypatch):
    from v76_r1_format import close
    import v76_stage as stage

    text = r'steps \boxed{0} correction \boxed{\frac{1}{2}}'
    expected = text + '\n</think>\n\n' + r'\boxed{\frac{1}{2}}'
    assert close(text) == close(expected) == expected
    for invalid in [r'<think>\boxed{2}', r'\boxed{2}</think>', 'no answer']:
        with pytest.raises(ValueError):
            close(invalid)
    monkeypatch.setattr(stage, 'BASE', tmp_path)
    original = stage.locations('deepseek_sft54', 'vanilla', 2)[1]
    for name in ('vanilla', 'v76g'):
        path, cfg, folder = stage.locations(stage.R1_CLOSED, name, 2)
        assert path.is_relative_to(tmp_path) and 'closed_sft54' in folder.name
        assert cfg['student'] == cfg['tokenizer_paths']['student'] != original['student']
        assert cfg['teacher'] == original['teacher']
        assert stage.original_key(stage.R1_CLOSED) == 'deepseek'


def test_distilled_r1_uses_native_prompt_and_terminal_in_agent():
    import asyncio
    from types import SimpleNamespace as NS
    from transformers import AutoTokenizer
    from steer_opd.training.verl_entry import activate_verl
    from steer_opd.math_data import TASK_SUFFIX, prompt_ids
    from v76_paths import student

    activate_verl()
    from steer_opd.training.verl_agent import TrajectorySeedAgentLoop, token_builder_model_type
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap
    from verl.utils.tokenizer.continuous_token import DeepSeekContinuousTokenBuilder

    tok = AutoTokenizer.from_pretrained(ROOT / student('deepseek'), local_files_only=True)
    assert token_builder_model_type('qwen2', tok) == 'deepseek_v3'
    assert token_builder_model_type('qwen3', tok) == 'qwen3'
    assert token_builder_model_type('qwen2', NS(eos_token='<|im_end|>')) == 'qwen2'
    config = NS(actor_rollout_ref=NS(rollout=NS(prompt_length=1024, response_length=16384)))

    async def check():
        agent = TrajectorySeedAgentLoop(
            DictConfigWrap(config), NS(), tok, None, None,
            DictConfigWrap({'apply_chat_template_kwargs': {'enable_thinking': False}}),
            hf_model_type='qwen2',
        )
        builder = agent.continuous_token_builder
        assert isinstance(builder, DeepSeekContinuousTokenBuilder)
        data = ROOT / 'data/opd/dapo_tpass_n10336_opd_train_v1/questions_source.json'
        for record in json.loads(data.read_text())[:768]:
            question = record['question']
            prompt = builder.build_initial_tokens([dict(role='user', content=question + TASK_SUFFIX)])
            assert prompt == prompt_ids(tok, question, False)
            assert prompt[-2:] == [151648, 198]
            tail = [151649, 271, tok.eos_token_id]
            assert builder.merge_assistant_tokens(prompt, tail).token_ids == prompt + tail

    asyncio.run(check())


def test_low_sft_isolated_and_formal_requires_all_three_pairs(tmp_path, monkeypatch):
    import v76_stage as stage

    monkeypatch.setattr(stage, 'BASE', tmp_path)
    calls = []
    mock = dict(matched_teacher_context=True, training_conditions=dict(teacher_context_by_step=[49152, 49152]))

    def compare(steps, control, trial, name):
        assert steps == 2 and name == 'v76g'
        assert control.parent == trial.parent
        calls.append(control.parent.name)
        return mock

    monkeypatch.setattr(stage, 'contrast', compare)
    target = stage.LOW_KEYS['deepseek']
    pilot = tmp_path / target / 'panel_0_32/comparison.json'
    pilot.parent.mkdir(parents=True)
    pilot.write_text(json.dumps(dict(n=32, reserve=True, contrasts=dict(reverse_lr1e6_minus_vanilla_lr1e6={}))))
    for raw, key in stage.LOW_KEYS.items():
        assert stage.original_key(key) == raw
        for arm in ('vanilla', 'v76g'):
            _, cfg, _ = stage.locations(key, arm, 2, True)
            assert stage.TAGS[key] in cfg['run_name'] and stage.TAGS[key] in cfg['student']
            assert '_lr2e6_' in cfg['student'] and cfg['training']['learning_rate'] == 1e-6
            assert cfg['student'] != stage.student(raw + '_sft54')
        with pytest.raises(FileNotFoundError):
            stage.check_previous(target, 24)
        path = stage.stage_dir(key, 2, True) / 'pair_v76g.json'
        path.write_text(json.dumps(mock))
    calls.clear()
    stage.check_previous(target, 24)
    assert calls == [stage.TAGS[k] for k in stage.LOW_KEYS.values()]
    with pytest.raises(FileNotFoundError):
        stage.check_previous('deepseek_sft54', 24)
