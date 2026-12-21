"""Only compare complete explicit integer expressions on frozen response bytes."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis'))
from v76_arithmetic import action_signal, equalities, mismatch_offset


def test_arithmetic_precedence_and_byte_offsets():
    raw = '解法: \\( 1 + 2 \\times 3 = 7 \\) and $29,792 + 225 = 30,017$.'.encode()
    rows = list(equalities(raw))
    assert [x['expected'] for x in rows] == [7, 30017] and all(x['correct'] for x in rows)
    assert [raw[x['start']:x['end']] for x in rows] == [b'7', b'30,017']


def test_false_chain_and_distance_sensitivity():
    cases = list(equalities(br'8 + 27 + 2 + 2 + 1 = 39, 1-3=2, 1-3=-2.'))
    assert [x['correct'] for x in cases] == [False, False, True]
    assert [x['possible_distance'] for x in cases] == [False, True, False]
    assert cases[0]['expected'] == 40


def test_first_mismatch_tracks_sign_and_grouping():
    raw = br'29,792 + 225 = 30\,217, 1-3=2, 12+1=1, 5+2=7.'
    a, b, c, d = list(equalities(raw))
    assert mismatch_offset(raw, a) == raw.index(b'217')
    assert mismatch_offset(raw, b) == raw.index(b'=2') + 1
    assert mismatch_offset(raw, c) is None and mismatch_offset(raw, d) is None


def test_signed_descent_weights_each_action_before_averaging():
    import numpy as np
    x = action_signal(np.log([1., .25, .5]), {'rule': [-9., -2., 3.]})
    assert x['rule'] == pytest.approx(dict(signed_mean=0., absolute_mean=1., negative_mean=.5))
    with pytest.raises(ValueError):
        action_signal([0.01], {'rule': [1.]})
    with pytest.raises(ValueError):
        action_signal([-.5], {'rule': [1., 2.]})


@pytest.mark.parametrize('raw', [b'1/0=0', b'7/3=2', b'1+2=0.5', b'1+2=3+4', b'5.1+2=4',
                                 b'1+2=3x', b'2^4+2=18', b'5*4-3+7=24/2', b'3+4=1,23'])
def test_skip_incomplete_fractional_or_ambiguous_arithmetic(raw):
    assert not list(equalities(raw))
