"""The routing decision must be determined by first-batch training grades only."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
from v77_transfer import coverage


def groups(outcomes):
    return [(i, x == "+", x == "-") for i, s in enumerate(outcomes) for x in s]


def test_success_and_termination_must_coincide_on_the_same_question():
    flags = groups(["++--", "++++", "++-?", "----"])
    result = coverage(flags)
    assert result == coverage(flags[::2]+flags[1::2])
    assert result["solved"] == 3 and result["invalid_groups"] == 1
    assert result["healthy"] == 2 and not result["explore"]
    assert result["resample_flip"] == 5/16
    assert coverage(groups(["+---", "++++", "++--", "????"]))["explore"]


def test_no_outcome_or_conflicts_are_rejected():
    for flags in [[], groups(["++-"]), [(0, True, True)]*4, [(1, True, None)]*4]:
        with pytest.raises(ValueError):
            coverage(flags)
