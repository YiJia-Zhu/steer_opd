"""Checks for Qwen's self-reading ablation and the generated-token audit."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from v77_think import weights
from v77_think_report import OPEN, CLOSE, markers, breakdown, answer_layout


@pytest.mark.parametrize("arm,positive,sign", [
    ("repel_sum", 1.5, -1), ("bare_sum", 0., -1),
    ("positive_sum", 1.5, 0), ("attract_sum", 1.5, 1)])
def test_wrong_direction_and_positive_branch_are_independent(arm, positive, sign):
    flags = [("a", True, False), ("a", False, True), ("a", False, False), ("a", False, True)]
    zero, v = torch.zeros(2), torch.tensor([-2., .25])
    pos = [zero+1.5, zero, zero, zero]
    b = [zero, v, zero, -v]
    out = weights(arm, flags, pos, b)
    torch.testing.assert_close(out, [zero+positive, sign*v, zero, -sign*v])
    with pytest.raises(AssertionError):
        weights(arm, flags, pos, [zero, v, v, -v])
    with pytest.raises(AssertionError):
        weights(arm, flags[:-1], pos[:-1], b[:-1])


@pytest.mark.parametrize("generated,kind", [
    ([98], "absent"), ([OPEN, 42, CLOSE], "paired"), ([OPEN, 42], "open_only"),
    ([CLOSE, 42, CLOSE], "first_close"), ([42, CLOSE, 42], "late_close")])
def test_count_only_generated_tokens(generated, kind):
    assert markers(generated) == kind


def test_heading_and_complete_box_must_precede_the_first_close():
    body = r"**Final Answer** \boxed{\frac{2}{3}}"
    assert answer_layout(body + "</think> Again")[2:] == (True, True, True)
    assert answer_layout("</think>" + body)[2:] == (True, False, False)
    assert answer_layout(body + "**Final Answer**</think>")[2:] == (True, True, False)
    assert answer_layout(body[:-1] + "</think>")[2:] == (True, False, False)


def test_decomposition_uses_suite_weights_and_either_late():
    ref = [dict(q=i if i < 500 else 500+(i-500)//4, seed=42 if i < 500 else 42+i%4,
                correct=False, late=i == 500, strict=False, stop="stop") for i in range(620)]
    rows = [dict(r, late=False, correct=i in (0, 500), strict=i == 0) for i, r in enumerate(ref)]
    numbers = breakdown(rows, ref)
    assert numbers[0] == .517 and numbers[3] == .1
    assert numbers[-2:] == [.1, .417]


def test_wait_action_is_case_insensitive_but_must_be_a_whole_word():
    from v77_wait import WAIT_IDS, wait_indices

    words = {14190: 'Wait', 13824: ' Wait', 11489: 'wait', 3783: ' wait',
             71032: 'WAIT', 54390: ' WAIT', 10: 'ing', 11: 'a', 12: ', ', 13: '\n'}

    def decode(ids):
        return ''.join(words[x] for x in ids)

    assert set(words).issuperset(WAIT_IDS)
    for token in WAIT_IDS:
        assert wait_indices([token, 12, token], decode) == [0, 2]
    assert wait_indices([11, 11489, 13, 14190, 10, 12, 14190], decode) == [6]
    assert wait_indices([11, 13], decode) == []
    words[14] = 'Wa'
    words[15] = 'it'
    with pytest.raises(ValueError):
        wait_indices([14, 15], decode)
