from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


PATH = Path(__file__).parents[1] / "summarize_research.py"
SPEC = importlib.util.spec_from_file_location("onetriangle_summarize_research", PATH)
assert SPEC and SPEC.loader
summary_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = summary_module
SPEC.loader.exec_module(summary_module)


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _development(step: int, correct: int, questions: int) -> dict[str, object]:
    return {
        "step": step,
        "correct": correct,
        "questions": questions,
        "documents": questions // 4,
        "accuracy": correct / questions,
        "nll": 0.4 / (step + 1),
        "mapper_precision": "folded_bfloat16_chunk8",
        "rows": [{"eos": index < correct} for index in range(questions)],
    }


def _fixture(root: Path) -> None:
    _write(
        root / "training-v2/dev-evaluations.json",
        [_development(0, 1, 8), _development(32, 3, 8)],
    )
    _write(
        root / "training-v3/dev-evaluations.json",
        [_development(0, 2, 12), _development(64, 11, 12)],
    )
    _write(
        root / "training-v3/native-dev.json",
        {
            "correct": 12,
            "questions": 12,
            "documents": 3,
            "accuracy": 1.0,
            "nll": 0.01,
            "rows": [],
        },
    )
    _write(
        root / "training-v4/dev-evaluations.json",
        [_development(320, 10, 12), _development(512, 12, 12)],
    )
    _write(
        root / "frozen-evaluation-v4.json",
        {
            "selected_step": 512,
            "dev_correct": 12,
            "dev_questions": 12,
            "native_dev_correct": 11,
        },
    )
    _write(
        root / "native-v3-api-smoke.json",
        [
            {"document": "dev-000", "correct": True},
            {"document": "dev-001", "correct": False},
        ],
    )
    _write(
        root / "diagnostic-v2.json",
        {
            "documents": 4,
            "arms": {
                "native": {"correct": 6, "questions": 16, "eos_rate": 1.0},
                "mapped_fp32": {"correct": 2, "questions": 16, "eos_rate": 0.5},
                "mapped_bf16": {"correct": 2, "questions": 16, "eos_rate": 0.5},
            },
            "document_metrics": [
                {"fp32_bf16_content_relative_l2": 0.003},
                {"fp32_bf16_content_relative_l2": 0.005},
            ],
        },
    )
    hybrid_rows = []
    for arm, correct, setup_ms in (
        ("hybrid_native_prefix_0", True, 10.0),
        ("hybrid_native_prefix_4", False, 14.0),
        ("native_64", True, 30.0),
    ):
        hybrid_rows.append(
            {
                "arm": arm,
                "document_id": "dev-000",
                "correct": correct,
                "setup_ms": setup_ms,
                "partial_receiver_prefill_ms": setup_ms - 8,
                "decode": {"first_token_ms": 5.0, "eos": True},
            }
        )
    _write(
        root / "hybrid-v3.json",
        {"dev_documents": 1, "rows": hybrid_rows},
    )


def test_build_summary_preserves_counts_and_experiment_boundaries(tmp_path: Path) -> None:
    _fixture(tmp_path)

    summary = summary_module.build_summary(tmp_path)

    assert summary["sample_type"] == "development"
    assert summary["heldout"] is False
    assert summary["missing_optional_inputs"] == []
    v2, v3, v4 = summary["experiments"]["development"]
    assert v2["best"]["correct"] == 3
    assert v2["best"]["questions"] == 8
    assert v3["best"]["correct"] == 11
    assert v3["native_ceiling"]["correct"] == 12
    assert v3["native_ceiling"]["sample_type"] == "development"
    assert v3["native_smoke"]["questions"] == 2
    assert v2["dataset"] != v3["dataset"]
    assert v4["dataset"] not in {v2["dataset"], v3["dataset"]}
    assert v4["best"]["step"] == 512
    assert v4["best"]["correct"] == 12
    assert v4["native_ceiling"]["correct"] == 11
    assert v4["warm_start"]["from_version"] == "v3"
    assert v4["warm_start"]["checkpoint_step"] == 320
    assert summary["experiments"]["precision"][
        "mean_fp32_bf16_content_relative_l2"
    ] == 0.004
    hybrid = summary["experiments"]["hybrid"]
    assert hybrid["documents"] == 1
    assert hybrid["arms"][0]["median_full_first_token_ms"] == 15.0
    assert "error" not in hybrid["arms"][0]


def test_run_writes_only_figures_supported_by_actual_inputs(tmp_path: Path) -> None:
    _fixture(tmp_path)
    summary_module.run(tmp_path)

    generated = {path.name for path in tmp_path.iterdir() if path.suffix in {".png", ".svg"}}
    assert generated == {
        "development.png",
        "development.svg",
        "precision.png",
        "precision.svg",
        "hybrid.png",
        "hybrid.svg",
    }
    saved = json.loads((tmp_path / "research.json").read_text())
    assert saved["experiments"]["hybrid"]["arms"][2]["correct"] == 1


def test_missing_optional_inputs_are_reported_without_placeholder_plots(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "training-v2/dev-evaluations.json", [_development(0, 1, 4)])

    summary = summary_module.run(tmp_path)

    assert summary["experiments"]["precision"] is None
    assert summary["experiments"]["hybrid"] is None
    assert "training-v3/dev-evaluations.json" in summary["missing_optional_inputs"]
    assert "training-v4/dev-evaluations.json" in summary["missing_optional_inputs"]
    assert "hybrid-v3.json" in summary["missing_optional_inputs"]
    assert (tmp_path / "development.png").is_file()
    assert not (tmp_path / "precision.png").exists()
    assert not (tmp_path / "hybrid.png").exists()
