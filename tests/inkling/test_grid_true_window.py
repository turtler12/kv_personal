from copy import deepcopy

import pytest

from scripts.inkling_grid_true_window import validate_cases, validate_gate


def test_state_gate_must_precede_any_speed_case():
    cases = [dict(name="gate", gate=True, optional=False), dict(name="64k", gate=False, optional=False)]
    validate_cases(cases)
    with pytest.raises(AssertionError):
        validate_cases(cases[::-1])
    with pytest.raises(AssertionError):
        validate_cases([cases[0], cases[0]])


def test_both_prompts_and_every_receiver_rank_must_match():
    summary = dict(complete=True, rows=[dict(proof=dict(ranks=[dict(audit=dict(compared=288, equal=288)) for _ in range(8)])) for _ in range(2)])
    validate_gate(summary)
    broken = deepcopy(summary)
    broken["rows"][1]["proof"]["ranks"][7]["audit"]["equal"] = 287
    with pytest.raises(AssertionError):
        validate_gate(broken)
    with pytest.raises(AssertionError):
        validate_gate(dict(complete=True, rows=summary["rows"][:1]))
