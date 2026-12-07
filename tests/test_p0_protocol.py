import pytest
import torch

from steer_opd.p0_diagnostics import (auc, fit_layer_directions, paired_correctness_direction,
                                        same_question_auc, style_geometry, summarize_advantages)
from steer_opd.p0_reference import GOLD, QUESTIONS
from steer_opd.p0_report import adjusted_candidates
from steer_opd.p0_scoring import conditions, transform
from steer_opd.resumable_core import ROOT, digest, read_json
from steer_opd.training.benchmarks import benchmark_rows
from steer_opd.training.p0_protocol import (evaluation_rows, gold_answers, rollout_health, strict_positions,
                                           teacher_only_alignment)
from steer_opd.training.verl_plan import VerlSettings, build_verl_plan, verl_overrides


def test_p0_reference_gold_and_benchmark_counts():
    questions = gold_answers(ROOT / QUESTIONS, ROOT / GOLD)
    assert len(questions) == 1024
    records, metadata = evaluation_rows(*benchmark_rows(questions))
    assert metadata['sample_counts'] == {'MATH-500': 500, 'AIME2025': 480}
    info = [row['extra_info'] for row in records]
    assert len({row['question_id'] for row in info}) == 980
    first_aime_id = info[500]['eval_original_question_id']
    assert [row['eval_sample_index'] for row in info if row['eval_original_question_id'] == first_aime_id] == list(range(16))


def test_p0_training_plan_binds_matched_evaluation_and_gold():
    plan = build_verl_plan(read_json(ROOT / 'configs/opd/p0_e0.json'),
                           VerlSettings(total_steps=32, monitor_evaluation=True))
    assert plan['p0_training']['mask_repeated_without_eos']
    assert plan['p0_training']['gold_sha256'] == plan['input_sha256'][GOLD]
    assert plan['evaluation']['sample_counts'] == {'MATH-500': 500, 'AIME2025': 480}


def test_p0_deferred_evaluation_preserves_training_and_checkpoint_schedule():
    config = read_json(ROOT / 'configs/opd/p0_e0.json')
    config['p0_training']['defer_evaluation'] = True
    plan = build_verl_plan(config, VerlSettings(total_steps=32, save_freq=16, monitor_evaluation=True))
    overrides = verl_overrides(plan)
    assert plan['settings']['total_steps'] == 32 and plan['settings']['save_freq'] == 16
    assert plan['evaluation']['sample_counts'] == {'MATH-500': 500, 'AIME2025': 480}
    assert overrides['trainer.save_freq'] == 1
    assert overrides['trainer.val_before_train'] is False and overrides['trainer.test_freq'] == -1


def test_p0_repetition_masks_only_an_abnormal_stop():
    assert rollout_health([5, 6] * 8, {1}) == {'normal_eos': False, 'repeated_without_eos': True}
    assert rollout_health([5, 6] * 7, {1}) == {'normal_eos': False, 'repeated_without_eos': False}
    assert rollout_health([5, 6] * 8 + [1], {1}, sampled_stop_id=1) == {
        'normal_eos': True, 'repeated_without_eos': False}


def test_p0_vanilla_inherits_compass_alignment_and_strict_mask():
    unit = {'valid': True, 'ranges': {'student': [0, 1], 'teacher': [0, 1], 'reference': [0, 2]}}
    eos = {'valid': True, 'ranges': {'student': [1, 2], 'teacher': [1, 2], 'reference': [2, 3]}}
    compass = {'source_token_ids': [10, 11], 'alignment_roles': ['student', 'teacher', 'reference'],
               'units': [unit, eos], 'alignment_mask': [True, True],
               'native_response_ids': {'student': [10, 11], 'teacher': [20, 21], 'reference': [30, 31, 32]},
               'tokenizer_mapping_sha256': {'student': 's', 'teacher': 't', 'reference': 'r'}}
    compass['alignment_id'] = digest(compass)
    vanilla = teacher_only_alignment(compass)
    assert set(vanilla['native_response_ids']) == {'student', 'teacher'}
    assert vanilla['alignment_mask'] == compass['alignment_mask']
    assert vanilla['p0_strict_positions'] == strict_positions(compass) == [False, True]
    assert digest({key: value for key, value in vanilla.items() if key != 'alignment_id'}) == vanilla['alignment_id']


def test_p0_diagnostic_metrics_have_directional_signs():
    rows = [{'question_id': str(i), 'correct': correct,
             'candidate': torch.tensor([.2, 3. if correct else -3., 1. if correct else -1.]),
             'vanilla': torch.tensor([2., 2. if correct else -2., 1. if correct else -1.]),
             'compass': torch.tensor([0., 3. if correct else -3., 1. if correct else -1.]),
             'bias': torch.tensor([2., 1., 0.]), 'entropy': torch.tensor([.5, .3, .1]),
             'controlled_entropy': torch.tensor([.55, .34, .13])}
            for i, correct in enumerate((True, False, True, False))]
    metrics = summarize_advantages(rows, {'bias_q75': 1.5, 'ability_q25': .1, 'ability_q75': .9})
    assert metrics['style_tokens'] == 4
    assert metrics['style_abs_advantage_reduction'] == pytest.approx(1.8)
    assert metrics['style_abs_advantage_reduction_question_bootstrap_ci95'] == pytest.approx([1.8, 1.8])
    assert metrics['compass_pearson_increase'] > 0.
    assert metrics['ra_margin_increase'] > 0.
    assert metrics['esc_median'] == pytest.approx(1.)
    assert auc([True, False, True], [2., 1., 1.]) == .75


def test_p0_correctness_gate_compares_rollouts_within_the_same_question():
    scores = [9., 8., 7., 10., 0., 1., 2., 3.]
    correct = [True, True, True, False, True, False, False, False]
    assert auc(correct, scores) == 9 / 16
    assert same_question_auc(correct, scores, [[0, 1, 2, 3], [4, 5, 6, 7]]) == {
        'auc': 0., 'mixed_questions': 2, 'correct_wrong_pairs': 6}
    assert same_question_auc(correct, scores, [[0, 1, 2], [5, 6, 7]]) == {
        'auc': None, 'mixed_questions': 0, 'correct_wrong_pairs': 0}


def test_p0_missing_style_pairs_leave_correctness_diagnostics_runnable():
    direction, geometry = fit_layer_directions([], [], [
        (True, torch.tensor([2., 1.])), (False, torch.tensor([1., 1.]))])
    assert set(direction) == {'correctness'}
    assert geometry['matched_questions'] == 0 and geometry['style_unavailable']
    torch.testing.assert_close(direction['correctness'], torch.tensor([1., 0.]))

    rows = [{'index': index, 'question_id': 'same', 'correct': correct,
             'vanilla': torch.tensor([1., 0.]), 'compass': torch.tensor([0., 1.]),
             'bias': torch.tensor([1., 1.])} for index, correct in enumerate((True, False))]
    vanilla = [{'projections': {'29': {'correctness': score}}} for score in (2., 1.)]
    cuts = {'bias_q75': 1., 'ability_q25': 0., 'ability_q75': 1.}
    result = adjusted_candidates(rows, [], vanilla, '29', geometry, cuts)
    assert result['2A'] == result['2A+2B'] == {}
    assert result['unavailable'].keys() == {'2A', '2A+2B'}
    assert result['2B']['within_question']['auc'] == 1.


def test_p0_matrix_and_norm_add_scaling():
    assert len(list(conditions())) == 18
    hidden = torch.tensor([[3., 4.], [0., 2.]])
    direction = torch.tensor([1., 0.])
    torch.testing.assert_close(transform(hidden, direction, 'norm_add', .05), torch.tensor([[3.25, 4.], [.1, 2.]]))
    teacher = [torch.tensor([0., v]) for v in (.0, .2, .4, .6)]
    student = [item + torch.tensor([2., 0.]) for item in teacher]
    direction, metrics = style_geometry(student, teacher)
    torch.testing.assert_close(direction, torch.tensor([1., 0.]))
    assert metrics['leave_one_out_cosine_mean'] == pytest.approx(1.)


def test_p0_paired_correctness_removes_question_difficulty_offset():
    # Question 1 (easy, high y=10) has 3 correct and 1 wrong; Question 2 (hard, low y=0) has 1 correct and 3 wrong.
    # Global mean difference is dominated by y (difficulty), while paired within-question difference isolates x.
    q1_pos = [torch.tensor([1., 10.]), torch.tensor([1., 10.]), torch.tensor([1., 10.])]
    q1_neg = [torch.tensor([0., 10.])]
    q2_pos = [torch.tensor([1., 0.])]
    q2_neg = [torch.tensor([0., 0.]), torch.tensor([0., 0.]), torch.tensor([0., 0.])]
    q3_pos = [torch.tensor([1., 5.])]
    q3_neg = [torch.tensor([0., 5.])]
    direction, metrics = paired_correctness_direction([(q1_pos, q1_neg), (q2_pos, q2_neg), (q3_pos, q3_neg)])
    torch.testing.assert_close(direction, torch.tensor([1., 0.]))
    assert metrics['mixed_questions'] == 3
    assert metrics['leave_one_out_cosine_mean'] == pytest.approx(1.)
