"""Numerical checks for the V7.6 counterfactuals and single-step replay."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ('scripts/analysis', 'scripts', 'runtime/training')]
from v76_report import rules, segment
from v7_pilot import advantages


def test_direction_and_magnitude():
    a = np.array([-10.0, -0.3, 1.1, -6.0, 0.0, 1.0, -1.0])
    b = np.array([0.2, -2.0, 0.4, -0.001, 2.0, -2.0, 1.0])
    d = rules(a, b, -b)
    np.testing.assert_allclose(d['projected'], [0, -0.3, 0.4, -0.001, 0, 0, 0])
    np.testing.assert_allclose(d['half'], [-4.9, -1.15, 0.75, -3.0005, 0, 0, 0])
    assert (d['half'] * a >= 0).all()
    assert d['half_shuffled'][0] == -5.1


def test_align_before_applying_constraints():
    r = dict(teacher=[-3.0, -2.0, -4.0], ranges=[[0, 2, 0, 1], [2, 3, 1, 3]])
    z = dict(
        original=[[-1.0], [-3.0], [-4.0]], same=[[-5.0], [-1.0], [-6.0]], shuffled=[[-1.0], [-1.0], [-1.0]]
    )
    _, x = segment(r, z)
    np.testing.assert_allclose(x['half'], [-1, -1, 0])
    np.testing.assert_allclose(x['average'], [-1, -1, -0.5])
    np.testing.assert_allclose(x['external'], [-1, -1, 1])


def test_fixed_denominator_and_disjoint_branches():
    data = dict(
        rows=[dict(token_ids=[1, 2, 3])],
        inputs=dict(
            positive=[torch.tensor([1.0, 0, 0])],
            half=[torch.tensor([0.0, 0, -0.1])],
            vanilla=[torch.tensor([2.0, 3.0, 4.0])],
        ),
        denominators=dict(positive=40000, half=40000, vanilla=45000),
    )
    weights, count = advantages(data, 'half')
    torch.testing.assert_close(weights[0], torch.tensor([1.0, 0, -0.1]))
    assert count == 40000 and advantages(data, 'vanilla')[1] == 45000
    data['inputs']['half'][0][0] = -0.2
    with pytest.raises(AssertionError):
        advantages(data, 'half')


def test_inbatch_references_and_missing_solution(monkeypatch):
    from v7 import build_solution_inputs
    from types import SimpleNamespace
    import steer_opd.training.p0_protocol as proto

    monkeypatch.setattr(proto, 'graded_correct', lambda text, gold: text.endswith(gold))
    tok = SimpleNamespace(
        decode=lambda seq, **kw: f'solution {seq[0]}', apply_chat_template=lambda m, **kw: [m[0]['content']]
    )

    def row(q, k, pos=False, neg=False):
        return dict(
            question=q, question_id=q, token_ids=[k], sv_student_positive=pos, sv_student_negative=neg
        )

    rows = [
        row('a', 0, neg=True),
        row('b', 1, neg=True),
        row('c', 2, neg=True),
        row('a', 3, pos=True),
        row('b', 4),
        row('a', 5, pos=True),
        row('b', 6),
        row('c', 7),
        row('c', 8),
    ]
    gold = {'a': '3', 'b': '4', 'c': '5'}
    fallback = {'b': dict(question='b', answer='4', text='teacher 4', finish_reason='stop', stop_reason=None)}
    tasks, report = build_solution_inputs(rows, tok, gold, fallback, 3)
    assert [i for i, _, _ in tasks] == [0, 1] and report['skipped'] == {'missing': 1}
    assert 'solution 3\nEnd of reference solution.' in tasks[0][1][0] and tasks[0][-1] == [0]
    assert 'teacher 4' in tasks[1][1][0] and report['sources'] == {'student': 1, 'teacher': 1}
    fallback['b']['question'] = 'mismatch'
    with pytest.raises(ValueError):
        build_solution_inputs(rows, tok, gold, fallback, 3)


def test_training_and_analysis_agree():
    from v7 import solution_advantage

    a = torch.tensor([0.0, 1.0, -6.0, -0.4, -8.0, 1.0, 1.0])
    b = torch.tensor([-1.0, 0.0, 0.01, -2.0, -1.0, -2.0, -1.0])
    d = rules(a.numpy(), b.numpy(), b.numpy())
    for rule, arm in [
        ('solution_mean', 'average'),
        ('solution_reverse', 'reverse'),
        ('solution_discount', 'discount'),
        ('solution_median', 'projected'),
        ('solution_half', 'half'),
    ]:
        np.testing.assert_allclose(solution_advantage(a, b, rule).numpy(), d[arm])


def test_validate_recipe():
    from run_opd import validate_config
    import json

    cfg = json.loads(
        (Path(__file__).resolve().parents[1] / 'configs/opd/dapo_tpass_v76b_step2.json').read_text()
    )
    validate_config(cfg)
    cfg['training']['actor_rope_fp32'] = False
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_additive_correction_preserves_vanilla_mask_and_correct_actions():
    data = dict(
        rows=[dict(token_ids=[1, 2, 3, 4])],
        inputs=dict(
            vanilla=[torch.tensor([1.0, 0, -3.0, 1.0])],
            external=[torch.tensor([0.0, 0, -3.0, 1.0])],
            half=[torch.tensor([0.0, 0, -1.8, 0.0])],
        ),
        denominators=dict(vanilla=45000),
    )
    w, count = advantages(data, 'residual')
    assert count == 45000
    torch.testing.assert_close(w[0], torch.tensor([1.0, 0, -3.6, 0.0]))
    restored, _ = advantages(data, 'restore')
    torch.testing.assert_close(restored[0], torch.tensor([1.0, 0, -1.8, 0.0]))


def test_sum_keeps_positive_credit_constant():
    data = dict(
        rows=[dict(token_ids=[1, 2, 3])],
        inputs=dict(half=[torch.tensor([0.0, -1.5, 0.0])], positive=[torch.tensor([1.5, 0.0, 0.0])]),
        denominators=dict(positive=40000, half=40000),
    )
    weights, count = advantages(data, 'double')
    assert count == 40000
    torch.testing.assert_close(weights[0], torch.tensor([1.5, -3.0, 0.0]))


def test_null_reference_and_differenced_scores():
    a = torch.tensor([0.0, 2.0, -3.0])
    b = torch.tensor([0.0, 1.0, 0.5])
    u = torch.tensor([0.0, 1.0, -0.2])
    positive = torch.tensor([0.5, 0.0, 0.0])
    data = dict(
        rows=[dict(token_ids=[1, 2, 3])],
        inputs=dict(
            average=[0.5 * (a + b)], average_shuffled=[0.5 * (a + u)], external=[a], positive=[positive]
        ),
        denominators=dict(positive=40000, external=40000),
    )
    for arm, expected in [('placebo', a - u), ('reverse', a - b), ('centered', a + b - u),
                          ('common', a - torch.tensor([0., 1., 0.]))]:
        weights, count = advantages(data, arm)
        assert count == 40000
        torch.testing.assert_close(weights[0], expected + positive)


def test_shuffled_reference_retains_same_group_rule():
    data = dict(
        rows=[dict(token_ids=[1, 2, 3])],
        inputs=dict(
            half=[torch.tensor([0., 0., -0.4])],
            half_shuffled=[torch.tensor([0., 1.25, -0.7])],
            positive=[torch.tensor([1.5, 0., 0.])],
        ),
        denominators=dict(positive=40100, half=40100, half_shuffled=40100),
    )
    weights, count = advantages(data, 'double_shuffled')
    assert count == 40100
    torch.testing.assert_close(weights[0], torch.tensor([1.5, 2.5, -1.4]))


def test_negative_hint_is_bounded_and_keeps_positive_group_unchanged():
    from v7 import solution_advantage

    a = torch.tensor([0., -3., -0.2, 4., 3., 0., -0.3])
    b = torch.tensor([0., 8., -9., -1., -4., -11., -0.2])
    expected = torch.tensor([0., -3., -0.4, 3., 0., 0., -0.5])
    assert torch.allclose(solution_advantage(a, b, 'solution_discount'), expected)
    pos = torch.tensor([1.5, 0., 0., 0., 0., 0., 0.])
    data = dict(
        rows=[dict(token_ids=list(range(len(a))))],
        inputs=dict(external=[a], average=[(a+b)/2], average_shuffled=[a/2], positive=[pos]),
        denominators=dict(positive=40001, external=40001),
    )
    for arm, target in [('discount', expected), ('discount_shuffled', a)]:
        weights, count = advantages(data, arm)
        assert count == 40001
        torch.testing.assert_close(weights[0], target+pos)


def test_panels_are_disjoint_and_stratified():
    from v76_reserve import combine

    def panel(prefix, ids, d):
        key = prefix + 'discount_minus_' + prefix + 'vanilla'
        values = dict(by_question=dict(zip(ids, d, strict=True)), mean_var_pp2=4.,
                      delta_pp=100*np.mean(d), better=1, worse=1, net_both_stopped=0,
                      net_other=0, both_stopped=8, slot_delta_pp=[0., 0., 0., 0.])
        methods = {'one': dict(update=dict(gpu='example'))}
        return dict(reserve=True, methods=methods, contrasts={key: values}), prefix

    local = panel('', ['a', 'b'], [.5, -.25])
    remote = panel('remote_', ['c', 'd'], [.25, -.25])
    result = combine([local, remote])['discount_minus_vanilla']
    assert result['delta_pp'] == 6.25 and result['paired_var_pp2'] == 2.
    with pytest.raises(AssertionError):
        combine([local, local])


def test_full_reference_check_preserves_reasoning_and_other_answers():
    from v76_reference_quality import markers
    from v76_repeat_check import collapse

    text = 'reasoning\n\\boxed{42} \n \\boxed{42}\n\\boxed{42}\ncheck\n\\boxed{4}\n\\boxed{42}'
    values = markers(text, 42)
    assert (values['boxes'], values['gold_boxes'], values['adjacent']) == (5, 4, True)
    expected = 'reasoning\n\\boxed{42}\ncheck\n\\boxed{4}\n\\boxed{42}'
    assert collapse(text, 42) == expected and not markers(expected, 42)['adjacent']
    assert collapse(text, '4') == text


def test_descending_order_statistic_without_replacement():
    from fractions import Fraction
    from v76_reserve import order_statistic

    assert order_statistic(90, 5, 4) == Fraction(91, 3)
    assert order_statistic(90, 5, 2) == Fraction(182, 3)
    assert order_statistic(3, 3, 1) == 3


def test_control_permutation_is_explicit_and_stays_within_source():
    from types import SimpleNamespace
    from v7 import build_solution_inputs, rotate_blocks, solution_advantage

    tok = SimpleNamespace(encode=lambda text, **kw: list(text),
                          decode=lambda ids, **kw: str(ids[0]),
                          apply_chat_template=lambda m, **kw: [m[0]['content']])
    refs = {i: ('s', 'x' * i) for i in [1, 2, 30, 31, 32]}
    refs[3] = ('t', 'x')
    assert rotate_blocks(refs, tok) == {1: 2, 2: 1, 30: 31, 31: 32, 32: 30}
    rows = [dict(question=q, question_id=q, token_ids=[i], sv_student_positive=pos,
                 sv_student_negative=not pos) for q, i in [('left', 1), ('right', 2)] for pos in (True, False)]
    gold = {'left': '1', 'right': '2'}
    same, _ = build_solution_inputs(rows, tok, gold, {}, 2, rule='solution_reverse')
    other, details = build_solution_inputs(rows, tok, gold, {}, 2, rule='solution_control')
    assert not details['skipped']
    for j, (a, b) in enumerate(zip(same, other, strict=True)):
        assert a[0] == b[0] and a[2] == b[2]
        assert f'solution:\n{1+j}\n' in a[1][0] and f'solution:\n{2-j}\n' in b[1][0]
    singleton, details = build_solution_inputs(rows[:2], tok, gold, {}, 2, rule='solution_control')
    assert singleton == [] and details['skipped'] == {'singleton': 1}
    x = torch.tensor([3., -1., -2.])
    y = torch.tensor([1., -2., 3.])
    torch.testing.assert_close(solution_advantage(x, y, 'solution_control'), x-y)


def test_high_confidence_response_can_hide_a_large_change_in_preference():
    from v76_source_pairs import delta

    orig = np.log([1e-6, 1 - 1e-6])
    switched = delta(*orig[::-1], orig)
    assert switched['gap'] > 25
    assert 0 < switched['correction'] < 0.0001


def test_paired_repeats_keep_the_question_as_the_unit():
    from v76_replication import estimate

    differences = np.array([[1, 1, 1, 1], [-1, -1, -1, -1]])
    result = estimate(differences)
    assert result['delta_pp'] == 0.0 and result['mean_var_pp2'] == 10000.0
    assert result['slot_delta_var_pp2'] == 0 and result['better'] == result['worse'] == 1
