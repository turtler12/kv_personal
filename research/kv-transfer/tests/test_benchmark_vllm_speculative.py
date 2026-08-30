import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "benchmark_vllm_speculative.py"
SPEC = importlib.util.spec_from_file_location("benchmark_vllm_speculative", SCRIPT)
assert SPEC and SPEC.loader
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


def test_summary_and_cli_contract(tmp_path):
    assert benchmark.summarize([30.0, 10.0, 20.0]) == {
        "samples_ms": [30.0, 10.0, 20.0],
        "median_ms": 20.0,
        "mean_ms": 20.0,
        "p95_ms": 30.0,
    }
    args = benchmark.build_parser().parse_args(
        ["--model", "target", "--output", str(tmp_path / "result.json")]
    )
    benchmark.validate_args(args)
    assert benchmark.load_prompts(args) == [benchmark.DEFAULT_PROMPT]

    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text("first\n\nsecond\n")
    args.prompts_file = prompt_file
    assert benchmark.load_prompts(args) == ["first", "second"]


def test_spec_model_and_width_are_atomic(tmp_path):
    parser = benchmark.build_parser()
    with pytest.raises(ValueError):
        benchmark.validate_args(
            parser.parse_args(
                [
                    "--model",
                    "target",
                    "--spec-model",
                    "draft",
                    "--output",
                    str(tmp_path / "result.json"),
                ]
            )
        )
    with pytest.raises(ValueError):
        benchmark.validate_args(
            parser.parse_args(
                [
                    "--model",
                    "target",
                    "--spec-tokens",
                    "2",
                    "--output",
                    str(tmp_path / "result.json"),
                ]
            )
        )
