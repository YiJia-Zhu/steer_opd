"""Shared support should transfer mass only over exact, unambiguous actions."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/analysis'))
from v7_shared import shared_delta


def test_direction_is_weighted_forward_kl_on_intersection():
    student=torch.tensor([[20,21,22],[10,11,12],[20,21,22]])
    teacher=torch.tensor([[2,1,0],[3,4,5]])
    mapping=torch.tensor([11,12,30,20,22,31])
    s=torch.tensor([[.4,.3,.1],[.7,.1,.1],[.2,.4,.3]])
    t=torch.tensor([[.6,.25,.05],[.5,.25,.1]])
    delta,match=shared_delta(student,s.log(),teacher,t.log(),torch.tensor([1,0,-1]),mapping)
    torch.testing.assert_close(delta,torch.tensor([[-.05,0,.05],[0,-.02,.02],[0,0,0]]))
    torch.testing.assert_close(delta.sum(1),torch.zeros(3))
    assert match.tolist()==[[True,False,True],[False,True,True],[False,False,False]]
    z=s.log().requires_grad_()
    loss=-(z*delta).sum()
    actual,=torch.autograd.grad(loss,z)
    oracle=-.5*(torch.tensor([.5,.25])*z[0,[0,2]].log_softmax(0)).sum()
    oracle-=.2*(torch.tensor([.05,.25])*z[1,[1,2]].log_softmax(0)).sum()
    expected,=torch.autograd.grad(oracle,z)
    torch.testing.assert_close(actual,expected)


def test_ambiguous_or_absent_candidates():
    ids=torch.tensor([[0,1]])
    lp=torch.tensor([[-.3,-2.]])
    for mapping in [torch.tensor([-1,-1]),torch.tensor([-1,1])]:
        delta,_=shared_delta(ids,lp,ids,lp,torch.tensor([0]),mapping)
        assert delta.abs().sum()==0
    with pytest.raises(ValueError,match='Ambiguous'):
        shared_delta(ids,lp,ids,lp,torch.tensor([0]),torch.tensor([1,1]))
    with pytest.raises(ValueError,match='bounds'):
        shared_delta(ids,lp,ids,lp,torch.tensor([1]),torch.tensor([1,0]))
