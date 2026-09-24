from copy import deepcopy
from argparse import Namespace
import json

import pytest

from subprompt_routing.data import make_cases, validate_ledger_cases


def test_ledger_evidence_case_contract_rejects_wrong_scope_and_gold_format():
    cases = make_cases(3, seed=902, records=8)
    validate_ledger_cases(cases)
    changes = [
        lambda c: c[0].update(category="addition"),
        lambda c: c[0]["tasks"][0].update(choices=["1", "2"]),
        lambda c: c[0]["tasks"][0]["scorer"].update(type="contains"),
        lambda c: c[1]["tasks"][0]["scorer"].update(expected="1 + 2 = 3"),
        lambda c: c[2]["tasks"][0]["scorer"].update(expected="item-00000000"),
    ]
    for change in changes:
        invalid = deepcopy(cases)
        change(invalid)
        with pytest.raises(ValueError, match="ledger evidence"):
            validate_ledger_cases(invalid)


def test_benchmark_rejects_ledger_contract_before_loading(tmp_path, monkeypatch):
    from subprompt_routing import __main__ as cli

    cases = make_cases(1, seed=12, records=8)
    cases[0]["category"] = "comparison"
    source = tmp_path / "cases.jsonl"
    source.write_text(json.dumps(cases[0]) + "\n")
    output = tmp_path / "output"
    args = Namespace(choice_mode=False, suite="functional", cases=str(source),
                     output=str(output), limit=None, arms="native_cached,mapped", repeats=1)

    def forbidden_load(*_args):
        raise AssertionError("model loading must not begin for an invalid case contract")

    monkeypatch.setattr(cli, "load_router", forbidden_load)
    with pytest.raises(ValueError, match="category"):
        cli.benchmark(args, {"checker_mode": "ledger_evidence", "canonical_answers": True})
    assert not (output / "protocol.json").exists()
