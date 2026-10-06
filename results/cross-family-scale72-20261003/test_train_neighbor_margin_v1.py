from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[2] / "research/router/research"
for path in (HERE, RESEARCH):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
SCRIPT = HERE / "train_neighbor_margin_v1.py"


def module() -> Any:
    spec = importlib.util.spec_from_file_location("train_neighbor_margin_v1_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class LengthTokenizer:
    def encode(self, value: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return list(range(len(value.split())))


def fake_length_builder(cases, tokenizer, *, lengths, count_per_length):
    assert len(cases) == count_per_length == len(lengths) == 1
    base, length = cases[0], lengths[0]
    return [{
        **base, "id": f"{base['id']}-t{length}", "bucket": length,
        "target_prefix_tokens": length, "nominal_length": length,
    }]


def test_schedule_is_byte_shape_compatible_and_balanced() -> None:
    value = module()
    cases = [{
        "id": f"case-{index}", "base_id": f"base-{index}",
        "prefix": f"fact {index}", "wrong_prefix": f"wrong {index}",
        "answer": "a", "wrong_answer": "b",
    } for index in range(128)]
    schedule = value.build_schedule(cases, LengthTokenizer(), 91, fake_length_builder)
    assert len(schedule) == 128
    assert all(set(item) == {"update", "assigned_length", "base_id", "case"}
               for item in schedule)
    assert Counter(item["assigned_length"] for item in schedule) == Counter({
        1024: 32, 2048: 32, 4096: 32, 8192: 32,
    })


def test_negative_context_record_emits_only_counts_and_hashes() -> None:
    value = module()

    class Objective:
        @staticmethod
        def neighbor_pairs(context, questions, tokenizer, eos):
            assert context["prefix"] == "active"
            return {1: (12, 11)}, {
                "eligible_count": 1, "skipped_first_count": 1,
                "skipped_same_color_count": 6,
            }

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            return [len(text)]

    record = value._negative_context_record(
        update=7, base_id="base", context_name="counterfactual",
        context={"prefix": "active"}, tokenizer=Tokenizer(), eos=2,
        objective=Objective(),
        expand_questions=lambda _: [{"suffix": "first"}, {"suffix": "second"}],
    )
    assert record == {
        "update": 7,
        "base_id_sha256": __import__("hashlib").sha256(b"base").hexdigest(),
        "context": "counterfactual",
        "eligible_count": 1, "skipped_first_count": 1,
        "skipped_same_color_count": 6,
        "ordered_pairs_sha256": value.hash_json([
            [7, "base", "counterfactual", 1, 12, 11, value.hash_json([6])],
        ]),
    }
    assert not ({"gold_token", "negative_token", "suffix"} & set(record))


def test_metric_validation_requires_reconstructable_equal_context_loss() -> None:
    value = module()
    metrics = {
        "questions": 16, "supervised_tokens": 32,
        "eligible_pairs": 10, "active_pairs": 4,
        "ce": 2.0, "mse": 4.0, "hinge": 3.0,
        "loss": 2.5, "mean_margin": 0.3, "minimum_margin": -0.5,
        "gradient_norm": 1.2,
    }
    value._finite_metrics(metrics)
    with pytest.raises(ValueError, match="metrics differ"):
        value._finite_metrics({**metrics, "loss": 2.6})
    with pytest.raises(ValueError, match="metrics differ"):
        value._finite_metrics({**metrics, "eligible_pairs": 0})


def test_frozen_policy_file_binds_local_sources_and_protocol() -> None:
    value = module()
    policy_path = HERE / "neighbor-margin-policy-v1.json"
    if not policy_path.exists():
        pytest.skip("policy is generated after trainer source freezes")
    policy = json.loads(policy_path.read_text())
    assert policy["schema_version"] == value.POLICY_SCHEMA
    assert policy["candidate"] == "neighbor-margin-v1"
    assert policy["objective"] == value.OBJECTIVE_POLICY
    assert policy["candidate_script_sha256"] == value.sha(SCRIPT)
    assert policy["objective_script_sha256"] == value.sha(
        HERE / "neighbor_margin_objective_v1.py")
    assert policy["plan_sha256"] == value.sha(HERE / "dev-next-iteration-analysis-v9.md")
    assert policy["rationale_sha256"] == value.sha(
        HERE / "neighbor-margin-development-rationale-v1.json")


def test_cli_refuses_unexpected_output_or_policy(tmp_path: Path) -> None:
    value = module()
    with pytest.raises(ValueError, match="unexpected neighbor-margin"):
        value.main([
            "--root", str(tmp_path), "--output", str(tmp_path / "wrong"),
            "--policy", str(tmp_path / "wrong.json"), "--stage", "prepare",
        ])
