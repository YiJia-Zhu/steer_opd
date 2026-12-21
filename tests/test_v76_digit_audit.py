"""Byte selection and question weighting for the offline reference diagnostic."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis'))
from v76_digit_audit import clustered, digit_regions, masks


def test_last_box_byte_positions_and_repeat():
    raw = '旧框\\boxed{7}，结果 103。\\boxed  { 103 }'.encode()
    regions = digit_regions(raw, r'\boxed{ 103 }', '109')
    n = len(raw)
    bounds = np.array([(i, i + 1) for i in range(n)] + [(n, n)])
    selected = masks(raw, bounds, regions)
    prev = raw.index(b'103')
    last = raw.rindex(b'103')
    assert np.flatnonzero(selected['mismatch']).tolist() == [last + 2]
    assert np.flatnonzero(selected['previous_mismatch']).tolist() == [prev + 2]
    assert np.array_equal(selected['mismatch'], selected['repeated_mismatch'])
    assert selected['number'].sum() == 3
    assert selected['terminal'].sum() == 1
    assert not (selected['syntax'] & (selected['number'] | selected['terminal'])).any()


@pytest.mark.parametrize('answer,gold', [('10', '1'), ('1', '10'), ('4', '4'), ('03', '7'),
                                        ('-5', '1'), ('12', '-3'), (r'\frac{1}{4}', '9')])
def test_no_canonical_digit_divergence(answer, gold):
    box = r'\boxed{' + answer + '}'
    assert digit_regions(box.encode(), box, gold) is None


def test_alignment_straddling_box_does_not_count_as_digit_or_format():
    raw = br'103 \boxed{03}'
    assert digit_regions(raw, r'\boxed{03}', '8') is None
    raw = br'103 \boxed{3}'
    regions = digit_regions(raw, r'\boxed{3}', '8')
    assert 'previous_number' not in regions
    selected = masks(raw, np.array([[0, 3], [3, 10], [10, 12], [12, 13]]), regions)
    assert not selected['mismatch'].any() and not selected['syntax'][2]
    with pytest.raises(ValueError):
        digit_regions(raw, r'\boxed{5}', '8')


def test_clustered_gives_each_question_one_vote():
    records = [('one', 100, np.zeros(7)), ('one', 2, np.ones(7)), ('two', 1, np.ones(7))]
    result = clustered(records)
    assert result['questions'] == 2 and result['rows'] == 3 and result['tokens'] == 103
    assert result['metrics']['a']['mean'] == .75
