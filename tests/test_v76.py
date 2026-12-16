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
    for arm, expected in [('placebo', a - u), ('centered', a + b - u)]:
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
