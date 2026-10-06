import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "hybrid_cpu_decode_auditor", Path(__file__).with_name("audit_neighbor_kv_hybrids_decode_v1.py"))
assert spec and spec.loader
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Tokenizer:
    def decode(self, ids, skip_special_tokens):
        return "red" if ids == [1] else "blue"

    def encode(self, value, add_special_tokens):
        return [1, 2, 3] if value == "prefix" else [1]


def fixture():
    cases = {"a": {"answer": "red", "wrong_answer": "blue",
                   "prefix": "prefix", "wrong_prefix": "prefix"}}
    row = {"case": "a", "context": "original", "generated_ids": [1], "answer": "red",
           "first_token_id": 1, "terminated": True, "terminal_eos_id": 99, "correct": True,
           "cache_geometry": {"layers": 80, "tokens": 3, "key_shape": [1, 8, 3, 128],
                              "value_shape": [1, 8, 3, 128], "dtype": "torch.bfloat16"}}
    return row, cases


def test_decode_and_active_counterfactual_gold():
    row, cases = fixture()
    assert audit.inspect_row(row, cases, Tokenizer(), {99}) == []
    swapped = {**row, "context": "swapped"}
    assert "correctness differs from active-context answer" in audit.inspect_row(
        swapped, cases, Tokenizer(), {99})
    swapped["correct"] = False
    assert audit.inspect_row(swapped, cases, Tokenizer(), {99}) == []


@pytest.mark.parametrize("key,value,error", [
    ("answer", "blue", "saved answer differs"),
    ("terminal_eos_id", 100, "observed EOS is not allowed"),
    ("terminated", 1, "termination flag is not boolean"),
    ("first_token_id", 2, "first-token ID differs"),
    ("generated_ids", [True], "invalid generated IDs"),
    ("cache_geometry", {}, "cache geometry differs"),
])
def test_mutations_are_rejected(key, value, error):
    row, cases = fixture()
    row = copy.deepcopy(row)
    row[key] = value
    assert any(error in item for item in audit.inspect_row(row, cases, Tokenizer(), {99}))


def test_nonterminated_requires_full_limit_and_no_eos():
    row, cases = fixture()
    row.update(terminated=False, terminal_eos_id=None, correct=False)
    assert "nonterminated generation did not reach fixed limit" in audit.inspect_row(
        row, cases, Tokenizer(), {99})
