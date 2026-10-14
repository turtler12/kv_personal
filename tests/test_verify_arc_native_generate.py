from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / "research/paper_replication/verify_arc_native_generate.py"
)
SPEC = spec_from_file_location("verify_arc_native_generate", SCRIPT)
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


def test_compare_generation_preserves_eos_and_reports_full_mismatch() -> None:
    case = {"id": "case", "case_sha256": "hash", "answer_label": "A",
            "choice_labels": ["A", "B"]}
    expected = {"generated_token_ids": {"native": [10, 99]},
                "outputs": {"native": "A"},
                "parsed": {"native": Parser.parse_answer_label("A", ["A", "B"])}}

    exact = VERIFY.compare_generation(case, expected, [10, 99], "A", Parser)
    assert exact["token_ids_exact"] and exact["decoded_output_exact"]
    assert exact["expected_generated_length"] == 2

    mismatch = VERIFY.compare_generation(case, expected, [11, 99], "B", Parser)
    assert not mismatch["token_ids_exact"]
    assert not mismatch["decoded_output_exact"]
    assert mismatch["expected_token_ids"] == [10, 99]
    assert mismatch["observed_token_ids"] == [11, 99]
    assert mismatch["expected_output"] == "A"
    assert mismatch["observed_output"] == "B"


def test_length_summary_records_complete_distribution() -> None:
    assert VERIFY.length_summary([2, 2, 4]) == {
        "min": 2, "max": 4, "mean": 8 / 3, "median": 2,
        "distribution": {"2": 2, "4": 1},
    }
