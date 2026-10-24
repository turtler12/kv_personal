import importlib.util
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[3] / "campaign/q25-transfer-page/context_quality/core.py"
SPEC = importlib.util.spec_from_file_location("q25_context_quality_core_test", SCRIPT)
assert SPEC and SPEC.loader
core = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = core
SPEC.loader.exec_module(core)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="ignore")


def synthetic_cases(lengths=(2048, 8192), count=2):
    return core.synthetic_needle_cases("alpha beta gamma delta. " * 20, FakeTokenizer(), lengths=lengths,
                                       cases_per_length=count, seed=7)


def test_synthetic_cases_are_deterministic_exact_length_and_explicitly_not_ruler():
    first = synthetic_cases()
    second = synthetic_cases()
    assert first == second
    assert {row["source"]["context_length"] for row in first} == {2048, 8192}
    assert all(row["source"]["benchmark_class"] == "synthetic-extension" for row in first)
    assert all(row["source"]["benchmark_claim_eligible"] is False for row in first)
    for row in first:
        provenance = row["source"]["provenance"]
        assert provenance["actual_prefix_tokens"] == provenance["requested_context_tokens"]
    core.validate_case_matrix(first)


def test_only_frozen_requested_ruler_lengths_can_be_labeled_official():
    assert core.OFFICIAL_RULER_LENGTHS == {8192, 16384}
    case = synthetic_cases(lengths=(32768,), count=1)[0]
    case["source"]["benchmark_class"] = "official-ruler-compatible"
    with pytest.raises(ValueError, match="official label"):
        core.validate_case_matrix([case])


def test_plan_is_order_independent_keeps_all_arms_paired_and_shards_cases_once():
    cases = synthetic_cases(count=4)
    plan = core.make_plan(cases, shards=3)
    reversed_plan = core.make_plan(list(reversed(cases)), shards=3)
    assert plan == reversed_plan
    assert plan["arms"] == list(core.ARMS)
    assert plan["transfer_contract"] == {"source": "q25-3B", "target": "q25-72B", "native_sink": 1,
                                         "native_window": 128}
    selected = [core.shard_cases(cases, plan, index) for index in range(3)]
    assert sorted(row["id"] for shard in selected for row in shard) == sorted(row["id"] for row in cases)


def fake_results(cases):
    rows = []
    for case in cases:
        answer = case["expected"][0]
        for arm in core.ARMS:
            response = answer if arm in {"transfer-3b-72b", "native-72b"} else "99999999"
            rows.append({"case_id": case["id"], "case_sha256": case["case_sha256"], "arm": arm,
                         "output": {"response": response, "generation_truncated": False}})
    return rows


def test_scoring_paired_bootstrap_and_paper_output_are_deterministic():
    cases = synthetic_cases(lengths=(2048,), count=4)
    scored = core.score_results(cases, fake_results(cases))
    transfer = [row for row in scored if row["arm"] == "transfer-3b-72b"]
    small = [row for row in scored if row["arm"] == "native-3b"]
    assert all(row["f1"] == 1.0 for row in transfer)
    assert all(row["f1"] == 0.0 for row in small)
    first = core.paired_bootstrap(scored, "native-3b", samples=200, seed=9)
    assert first == core.paired_bootstrap(scored, "native-3b", samples=200, seed=9)
    assert first["mean_delta"] == -1.0
    analysis = core.analyze(scored, bootstrap_samples=200, seed=9)
    paper = core.render_paper_markdown(analysis)
    assert "synthetic extensions" in paper
    assert "must not be described as official RULER" in paper
    assert "transfer-3b-72b" in paper


def test_duplicate_or_changed_results_fail_closed():
    cases = synthetic_cases(lengths=(2048,), count=1)
    rows = fake_results(cases)
    with pytest.raises(ValueError, match="duplicate"):
        core.score_results(cases, rows + [rows[0]])
    rows[0]["case_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        core.score_results(cases, rows)
