"""Properties of the verified ratio rule on the actual OPD response mask."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime/training'))
sys.path.insert(0, str(ROOT / 'scripts'))
from v7 import apply_v7, pooled_advantage
from run_opd import validate_config


def test_ratio_limits_and_gradient():
    raw = torch.tensor([[-1000., 0., 1000.]] * 2, requires_grad=True)
    a = pooled_advantage(raw, torch.tensor([[True], [False]]), torch.tensor([[0.5], [0.5]]))
    assert not a.requires_grad and torch.isfinite(a).all()
    expected = torch.tensor([[0., math.log(2.), 1000.], [-1000., 0., 1000.]]) - math.log(1.5)
    torch.testing.assert_close(a, expected)


def test_smoothed_ratio_limits_and_fixed_points():
    raw = torch.tensor([[-1000., 0., 1000.]] * 2, requires_grad=True)
    rewards = torch.tensor([[True], [False]])
    a = pooled_advantage(raw, rewards, torch.full((2, 1), .5), smooth=True)
    expected = torch.tensor([[math.log(2.), math.log(3.), 1000.],
                             [0., math.log(2.), 1000.]]) - math.log(2.5)
    assert not a.requires_grad and torch.isfinite(a).all()
    torch.testing.assert_close(a, expected)
    fixed = pooled_advantage(raw[:, 1:2], rewards, rewards.float(), smooth=True)
    torch.testing.assert_close(fixed, torch.zeros_like(fixed))


def test_grouping_and_mask():
    raw = torch.tensor([[0., 1., -3.], [0., 1., -3.], [-1., 0., 2.], [0., -4., 1.]])
    mask = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 1, 0]])
    batch = SimpleNamespace(batch={'advantages': raw, 'response_mask': mask})
    rows = [dict(question_id=q, sv_student_positive=y) for q, y in zip('abab', [True, False, False, False])]
    stats = apply_v7(batch, rows, group_size=2)
    assert (stats['questions'], stats['mixed_questions'], stats['successful_rollouts']) == (2, 1, 1)
    expected = raw.clone()
    expected[0] = torch.nn.functional.softplus(raw[0])
    expected[[0, 2]] -= math.log(1.5)
    expected *= mask
    for name in ('returns', 'advantages', 'token_level_rewards', 'token_level_scores'):
        torch.testing.assert_close(batch.batch[name], expected)
    torch.testing.assert_close(batch.batch['response_mask'], mask)


@pytest.mark.parametrize('bad', ['rows', 'group', 'labels', 'nonfinite'])
def test_reject_bad_batches(bad):
    x = torch.ones((4, 2))
    batch = SimpleNamespace(batch={'advantages': x, 'response_mask': torch.ones_like(x)})
    rows = [dict(question_id='a', sv_student_positive=False) for _ in range(4)]
    if bad == 'rows':
        rows.pop()
    elif bad == 'group':
        rows[-1]['question_id'] = 'b'
    elif bad == 'labels':
        rows[-1]['sv_student_positive'] = None
    else:
        x[0, 0] = math.nan
    with pytest.raises(ValueError):
        apply_v7(batch, rows, group_size=4)


def test_validate_twice_and_reject_mixed_methods():
    cfg = json.loads((ROOT / 'configs/opd/dapo_tpass_v7_step2.json').read_text())
    validate_config(cfg)
    validate_config(cfg)
    cfg['steering']['wrong_only_update'] = True
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_smoothing_recipe():
    cfg = json.loads((ROOT / 'configs/opd/dapo_tpass_v71_step2.json').read_text())
    assert cfg['training']['v7_pool'] == 'smooth'
    validate_config(cfg)
    for invalid in ('other', 1, None):
        cfg['training']['v7_pool'] = invalid
        with pytest.raises(ValueError):
            validate_config(cfg)


def test_verified_residual_is_bce_gradient():
    from v7 import verified_residual
    raw = torch.tensor([[-20., 0., 7.]] * 4, dtype=torch.float64, requires_grad=True)
    wins = torch.tensor([[0.], [1.], [3.], [4.]], dtype=raw.dtype)
    rewards = torch.tensor([[False], [True], [False], [True]])
    credit = verified_residual(raw, rewards, wins, 4)
    assert not credit.requires_grad
    assert (credit.abs() <= 1).all() and ((credit > 0) == rewards).all()
    logits = torch.log((wins + 1) / (5 - wins)) - raw
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, rewards.to(raw.dtype).expand_as(logits), reduction='sum')
    torch.testing.assert_close(credit, torch.autograd.grad(loss, raw)[0])
    torch.testing.assert_close(credit[:,1], (rewards.double()-(wins+1)/6).flatten())


def test_verified_residual_disordered_groups_mask_and_nonfinite():
    x = torch.tensor([[0., math.nan], [0., 0.], [0., 0.], [0., 0.]])
    mask = torch.ones_like(x)
    mask[0,1] = 0
    batch = SimpleNamespace(batch={'advantages': x, 'response_mask': mask})
    rows = [dict(question_id=q, sv_student_positive=y) for q,y in zip('abab',[True,False,False,False])]
    apply_v7(batch, rows, group_size=2, rule='odds')
    torch.testing.assert_close(batch.batch['advantages'],torch.tensor([[.5,0],[-.25,-.25],[-.5,-.5],[-.25,-.25]]))
    batch.batch['advantages'][1,1] = -math.inf
    with pytest.raises(ValueError):
        apply_v7(batch,rows,group_size=2,rule='odds')


@pytest.mark.parametrize('wins', range(5))
def test_tie_credit_is_the_mean_of_three_comparisons(wins):
    cfg = json.loads((ROOT / 'configs/opd/dapo_tpass_v73_step2.json').read_text())
    assert cfg['training']['v7_pool'] == 'ties'
    validate_config(cfg)
    raw = torch.tensor([[-1000., -2., 0., .7, 1000.]] * 4, requires_grad=True)
    mask = torch.ones_like(raw, dtype=torch.bool)
    mask[2, -1] = False
    batch = SimpleNamespace(batch={'advantages':raw, 'response_mask':mask})
    y = [int(i<wins) for i in range(4)]
    rows = [dict(question_id='q', sv_student_positive=bool(r)) for r in y]
    apply_v7(batch, rows, group_size=4, rule='ties')
    credit = batch.batch['advantages']
    assert not credit.requires_grad and credit.abs().max() <= 1
    for i in range(4):
        local = torch.tanh(raw[i].detach()/2)
        expected = sum((y[i]-y[j]) if y[i]!=y[j] else local for j in range(4) if j!=i)/3
        torch.testing.assert_close(credit[i],expected*mask[i])


def test_default_rope_keeps_positions_distinct_and_preserves_other_models():
    from actor_linear_backward import configure_actor_rope
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    config = Qwen3Config(head_dim=128, rope_parameters={'rope_type':'default','rope_theta':1_000_000.})
    actor, ref = Qwen3RotaryEmbedding(config), Qwen3RotaryEmbedding(config)
    native_forward = type(ref).forward
    configure_actor_rope(actor)
    dummy = torch.empty(1, dtype=torch.bfloat16)
    positions = torch.tensor([[0, 2047, 2048, 2049, 8192, 8193, 16384, 16385]])
    expected = ref(dummy, positions)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        got = actor(dummy, positions)
    for x,y in zip(expected, got, strict=True):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
        assert y.dtype == dummy.dtype and y[0,2,0]!=y[0,3,0] and y[0,4,0]!=y[0,5,0]
    assert ref.forward.__func__ is native_forward
    with pytest.raises(ValueError):
        configure_actor_rope(torch.nn.ModuleList([ref, actor]))
    actor.rope_type = 'dynamic'
    with pytest.raises(ValueError):
        configure_actor_rope(actor)


def test_consensus_median_preserves_shared_changes():
    sys.path.insert(0, str(ROOT / 'scripts/analysis'))
    from v7_consensus import consensus, reference_question
    x = torch.tensor([2., 4., -2., -8., 1., 0., -1.], requires_grad=True)
    y = torch.tensor([4., 2., -8., -2., -1., 2., 0.])
    got = consensus(x,y)
    assert not got.requires_grad
    torch.testing.assert_close(got,torch.tensor([2., 2., -2., -2., 0., 0., 0.]))
    torch.testing.assert_close(got,consensus(y,x))
    with pytest.raises(ValueError):
        consensus(x, y[:-1])
    with pytest.raises(ValueError):
        consensus(x, y*torch.nan)
    assert reference_question('q','0').endswith('0.')
