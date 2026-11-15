from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.wasian_cache_transfer import publication_benchmark as benchmark


@pytest.fixture
def synthetic_prompts() -> list[dict[str, object]]:
    return [
        {
            "id": "p-exact",
            "category": "facts",
            "prompt": "Capital?",
            "scoring": {"type": "exact", "value": "Paris"},
        },
        {
            "id": "p-number",
            "category": "math",
            "prompt": "Result?",
            "scoring": {"type": "numeric", "value": 3.5},
        },
        {
            "id": "p-contains",
            "category": "history",
            "prompt": "Compare?",
            "scoring": {"type": "contains_all", "values": ["China", "United States"]},
        },
        {
            "id": "p-zh",
            "category": "language",
            "prompt": "中文?",
            "scoring": {"type": "language_zh", "min_chars": 4},
        },
        {
            "id": "p-open",
            "category": "culture",
            "prompt": "Question?",
            "scoring": {"type": "nonempty"},
        },
    ]


def _write_runner(
    path: Path, prompts: list[dict[str, object]], arm: str, answers: list[str]
) -> None:
    payload = {
        "source": {"name": "Source Model"},
        "receiver": {"hf_id": "Receiver Model"},
        "results": [
            {"prompt": prompt["prompt"], arm: {"text": answer}}
            for prompt, answer in zip(prompts, answers, strict=True)
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_all_deterministic_scoring_types() -> None:
    assert (
        benchmark.score_answer("  PARIS\n", {"type": "exact", "value": "Paris"}) == 1.0
    )
    assert benchmark.score_answer("3.500", {"type": "numeric", "value": 3.5}) == 1.0
    assert (
        benchmark.score_answer(
            "China and the UNITED STATES",
            {"type": "contains_all", "values": ["china", "united states"]},
        )
        == 1.0
    )
    assert (
        benchmark.score_answer("这是中文回答", {"type": "language_zh", "min_chars": 4})
        == 1.0
    )
    assert benchmark.score_answer("  useful  ", {"type": "nonempty"}) == 1.0
    assert benchmark.score_answer("London", {"type": "exact", "value": "Paris"}) == 0.0
    assert (
        benchmark.score_answer(
            "<think>reasoning</think>\nNo\nuser\nrepeated prompt",
            {"type": "exact", "value": "No"},
        )
        == 1.0
    )
    assert (
        benchmark.score_answer(
            "<think>unfinished reasoning with no answer",
            {"type": "exact", "value": "No"},
        )
        == 0.0
    )


def test_load_and_aggregate_runner_style_arms(
    tmp_path: Path, synthetic_prompts: list[dict[str, object]]
) -> None:
    native_path = tmp_path / "native.json"
    mapped_path = tmp_path / "mapped.json"
    _write_runner(
        native_path,
        synthetic_prompts,
        "receiver_native",
        [
            "Paris",
            "3.5",
            "China differs from the United States",
            "这是中文回答",
            "Favorite holiday?",
        ],
    )
    _write_runner(
        mapped_path,
        synthetic_prompts,
        "mapped_prefix",
        ["wrong", "3.5", "China only", "English", "Still nonempty"],
    )

    runs = benchmark.load_benchmark_files(
        {"receiver_native": native_path, "mapped_prefix": mapped_path},
        synthetic_prompts,
    )
    summary = benchmark.aggregate_scores(synthetic_prompts, runs)

    assert runs["receiver_native"].model_name == "Receiver Model"
    assert summary["receiver_native"]["quality_index"] == 100.0
    assert summary["receiver_native"]["count"] == 5
    assert summary["mapped_prefix"]["quality_index"] == 40.0
    assert summary["mapped_prefix"]["categories"]["math"] == 100.0
    assert summary["mapped_prefix"]["categories"]["history"] == 0.0


def test_input_alias_reads_a_different_result_field(
    tmp_path: Path, synthetic_prompts: list[dict[str, object]]
) -> None:
    mapped_path = tmp_path / "mapped.json"
    _write_runner(
        mapped_path,
        synthetic_prompts,
        "mapped_prefix",
        ["Paris", "3.5", "China and United States", "这是中文回答", "ok"],
    )

    parsed = benchmark._parse_inputs(
        [f"refined_map={mapped_path}::mapped_prefix"]
    )
    runs = benchmark.load_benchmark_files(parsed, synthetic_prompts)

    assert parsed["refined_map"].field == "mapped_prefix"
    assert runs["refined_map"].answers["p-exact"] == "Paris"


def test_examples_are_explicit_exact_and_preserve_answers(
    synthetic_prompts: list[dict[str, object]],
) -> None:
    exact_answer = "Line one\nLine two with `ticks` and 中文"
    run = benchmark.ArmRun(
        "native",
        "Model A",
        {
            prompt_id: (exact_answer if prompt_id == "p-exact" else "ok")
            for prompt_id in ["p-exact", "p-number", "p-open"]
        },
    )
    ids = ["p-open", "p-exact", "p-number"]
    examples = benchmark.select_examples(synthetic_prompts, {"native": run}, ids)
    assert [example["prompt"]["id"] for example in examples] == ids

    summary = {
        "native": {
            "model_name": "Model A",
            "quality_index": 0.0,
            "categories": {"facts": 0.0, "math": 0.0, "culture": 100.0},
            "count": 3,
            "expected_count": 5,
            "prompt_scores": {"p-exact": 0.0, "p-number": 0.0, "p-open": 100.0},
        }
    }
    report = benchmark.render_markdown_report(
        title="Synthetic report",
        prompts=synthetic_prompts,
        runs={"native": run},
        summary=summary,
        example_ids=ids,
        chart_png_name="chart.png",
    )
    assert exact_answer in report
    assert report.count("### 1.") == 1
    assert report.count("### 2.") == 1
    assert report.count("### 3.") == 1
    assert "Model A" in report
    assert "Method and limitations" in report

    with pytest.raises(ValueError, match="exactly three"):
        benchmark.select_examples(
            synthetic_prompts, {"native": run}, ["p-exact", "p-open"]
        )


def test_chart_writes_accessible_png_and_svg(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    summary = {
        "native": {
            "model_name": "Model A",
            "quality_index": 75.0,
            "categories": {"facts": 100.0, "math": 50.0},
            "count": 4,
        },
        "mapped": {
            "model_name": "Model B",
            "quality_index": 50.0,
            "categories": {"facts": 50.0, "math": 50.0},
            "count": 4,
        },
    }
    png, svg = benchmark.render_chart(
        summary, tmp_path / "scores", "Accessible synthetic chart"
    )
    assert png.read_bytes().startswith(b"\x89PNG")
    svg_text = svg.read_text(encoding="utf-8")
    assert "Accessible synthetic chart" in svg_text
    assert "Quality Index" in svg_text
    assert "75.0" in svg_text


def test_cli_builds_offline_publication_artifacts(
    tmp_path: Path, synthetic_prompts: list[dict[str, object]]
) -> None:
    pytest.importorskip("matplotlib")
    prompts_path = tmp_path / "prompts.json"
    prompts_path.write_text(json.dumps(synthetic_prompts), encoding="utf-8")
    runner_path = tmp_path / "run.json"
    _write_runner(
        runner_path,
        synthetic_prompts,
        "receiver_native",
        ["Paris", "3.5", "China and United States", "这是中文回答", "A question"],
    )
    output_dir = tmp_path / "publication"

    result = benchmark.main(
        [
            "--input",
            f"receiver_native={runner_path}",
            "--prompts-json",
            str(prompts_path),
            "--output-dir",
            str(output_dir),
            "--title",
            "Offline benchmark",
            "--example-id",
            "p-exact",
            "--example-id",
            "p-contains",
            "--example-id",
            "p-open",
        ]
    )

    assert result == 0
    assert {path.name for path in output_dir.iterdir()} == {
        "metrics.json",
        "quality_scores.png",
        "quality_scores.svg",
        "report.md",
    }
    assert "Offline benchmark" in (output_dir / "report.md").read_text(encoding="utf-8")


def test_publication_suite_is_balanced_safe_and_complete() -> None:
    suite_path = Path("experiments/wasian_cache_transfer/publication_prompts_v1.json")
    prompts = benchmark.load_prompts(suite_path)
    categories: dict[str, int] = {}
    combined = " ".join(str(prompt["prompt"]) for prompt in prompts)
    for prompt in prompts:
        categories[str(prompt["category"])] = (
            categories.get(str(prompt["category"]), 0) + 1
        )

    assert len(prompts) == 28
    assert set(categories.values()) == {4}
    assert set(benchmark.DEFAULT_EXAMPLE_IDS) <= {prompt["id"] for prompt in prompts}
    assert "Tiananmen" in combined
    assert "January 6" in combined
    assert "Chinese American" in combined
    assert "impersonate" not in combined.casefold()
    assert "insult" not in combined.casefold()
