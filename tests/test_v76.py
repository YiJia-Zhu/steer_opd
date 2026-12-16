"""Numerical checks for the V7.6 counterfactuals and single-step replay."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/analysis'))
from v76_report import rules, segment
from v7_pilot import advantages


def test_direction_and_magnitude():
    a=np.array([-10.,-.3,1.1,-6.,0.,1.,-1.])
    b=np.array([.2,-2.,.4,-.001,2.,-2.,1.])
    d=rules(a,b,-b)
    np.testing.assert_allclose(d['projected'],[0,-.3,.4,-.001,0,0,0])
    np.testing.assert_allclose(d['half'],[-4.9,-1.15,.75,-3.0005,0,0,0])
    assert (d['half']*a>=0).all()
    assert d['half_shuffled'][0]==-5.1


def test_align_before_applying_constraints():
    r=dict(teacher=[-3.,-2.,-4.],ranges=[[0,2,0,1],[2,3,1,3]])
    z=dict(original=[[-1.],[-3.],[-4.]],same=[[-5.],[-1.],[-6.]],shuffled=[[-1.],[-1.],[-1.]])
    _,x=segment(r,z)
    np.testing.assert_allclose(x['half'],[-1,-1,0])
    np.testing.assert_allclose(x['average'],[-1,-1,-.5])
    np.testing.assert_allclose(x['external'],[-1,-1,1])


def test_fixed_denominator_and_disjoint_branches():
    data=dict(rows=[dict(token_ids=[1,2,3])],inputs=dict(positive=[torch.tensor([1.,0,0])],
              half=[torch.tensor([0.,0,-.1])],vanilla=[torch.tensor([2.,3.,4.])]),
              denominators=dict(positive=40000,half=40000,vanilla=45000))
    weights,count=advantages(data,'half')
    torch.testing.assert_close(weights[0],torch.tensor([1.,0,-.1]))
    assert count==40000 and advantages(data,'vanilla')[1]==45000
    data['inputs']['half'][0][0]=-.2
    with pytest.raises(AssertionError):
        advantages(data,'half')
