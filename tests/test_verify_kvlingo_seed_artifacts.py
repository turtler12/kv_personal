from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).parents[1]
    / "results/paper-replication-20261008/verify_kvlingo_seed_artifacts.py"
)
SPEC = spec_from_file_location("verify_kvlingo_seed_artifacts", SCRIPT)
assert SPEC and SPEC.loader
VERIFY = module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)


class Parser:
    @staticmethod
    def parse_answer_label(text, labels):
        label = text.strip().upper()
        return {"label": label if label in labels else None,
                "status": "parsed" if label in labels else "unparsed",
                "candidates": [label] if label in labels else []}

    @staticmethod
    def score_predictions(rows, *, bootstrap_samples, bootstrap_seed):
        assert (bootstrap_samples, bootstrap_seed) == (10_000, 42)
        correct = {arm: [int(row["parsed"][arm]["label"] == row["answer_label"])
                         for row in rows] for arm in ("native", "mapped")}
        return {
            "count": len(rows),
            "accuracy": {arm: sum(values) / len(rows) for arm, values in correct.items()},
            "parse_status": {"native": {"parsed": len(rows)},
                             "mapped": {"parsed": len(rows)}},
            "mapped_minus_native": (sum(correct["mapped"]) - sum(correct["native"])) / len(rows),
            "mapped_minus_native_paired_bootstrap_95_ci": [-0.5, 0.5],
            "bootstrap": {"samples": 10_000, "seed": 42},
        }


def row(case, *, mapped_prefill=0):
    parsed = {arm: Parser.parse_answer_label(label, case["choice_labels"])
              for arm, label in {"native": "A", "mapped": "B"}.items()}
    return {
        "id": case["id"], "case_sha256": case["case_sha256"],
        "answer_label": case["answer_label"], "prompt_tokens": 10,
        "outputs": {"native": "A", "mapped": "B"},
        "generated_token_ids": {"native": [1], "mapped": [2]},
        "parsed": parsed,
        "correct": {"native": int(case["answer_label"] == "A"),
                    "mapped": int(case["answer_label"] == "B")},
        "prefill_contract": {"native_target_context_tokens": 10,
                             "mapped_source_context_tokens": 9,
                             "mapped_target_context_prefill_tokens": mapped_prefill,
                             "mapped_target_boundary_tokens": 1},
    }


def test_prediction_verification_rescores_and_rejects_receiver_prefill(monkeypatch) -> None:
    monkeypatch.setattr(VERIFY, "EXPECTED_ROWS", 2)
    cases = [
        {"id": "one", "case_sha256": "h1", "answer_label": "A", "choice_labels": ["A", "B"]},
        {"id": "two", "case_sha256": "h2", "answer_label": "B", "choice_labels": ["A", "B"]},
    ]
    result = VERIFY.verify_predictions([row(case) for case in cases], cases, Parser)
    assert result["accuracy"] == {"native": 0.5, "mapped": 0.5}
    assert result["mapped_receiver_context_prefill_tokens"] == 0

    bad = [row(cases[0], mapped_prefill=1), row(cases[1])]
    with pytest.raises(ValueError, match="receiver context prefill"):
        VERIFY.verify_predictions(bad, cases, Parser)


def test_prediction_verification_reparses_outputs(monkeypatch) -> None:
    monkeypatch.setattr(VERIFY, "EXPECTED_ROWS", 1)
    case = {"id": "one", "case_sha256": "h1", "answer_label": "A",
            "choice_labels": ["A", "B"]}
    prediction = row(case)
    prediction["parsed"]["native"] = {"label": "B", "status": "parsed", "candidates": ["B"]}
    with pytest.raises(ValueError, match="frozen parser"):
        VERIFY.verify_predictions([prediction], [case], Parser)
