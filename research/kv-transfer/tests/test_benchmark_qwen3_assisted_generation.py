import argparse
import importlib.util
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "benchmark_qwen3_assisted_generation.py"
SPEC = importlib.util.spec_from_file_location("qwen_assisted_benchmark", SCRIPT)
assert SPEC and SPEC.loader
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


def test_reuses_frozen_qwen_config_and_assigns_requested_devices():
    assistant, target, runtime = benchmark.load_specs(benchmark.DEFAULT_CONFIG)
    assert (assistant.model_id, assistant.device) == ("Qwen/Qwen3-8B", "cuda:0")
    assert (target.model_id, target.device) == ("Qwen/Qwen3-32B", "cuda:1")
    assert assistant.revision and target.revision
    assert runtime["local_files_only"] is True
    assert runtime["dtype"] == "bfloat16"


def test_fixed_greedy_generation_kwargs():
    assert benchmark.generation_kwargs(17) == {
        "do_sample": False,
        "max_new_tokens": 17,
        "use_cache": True,
    }


def test_detects_only_awq_model_suffix():
    assert benchmark.is_awq_model("Qwen/Qwen3-32B-AWQ") is True
    assert benchmark.is_awq_model("vendor/model-awq") is True
    assert benchmark.is_awq_model("Qwen/Qwen3-32B") is False
    assert benchmark.requires_quantized_device_map("Qwen/Qwen3-32B-AWQ") is True
    assert benchmark.requires_quantized_device_map("Qwen/Qwen3-32B-FP8") is True
    assert benchmark.requires_quantized_device_map("Qwen/Qwen3-32B") is False


def test_proposal_parser_and_summary():
    assert benchmark.parse_proposals("1, 2,8") == (1, 2, 8)
    with pytest.raises(argparse.ArgumentTypeError):
        benchmark.parse_proposals("1,0")
    with pytest.raises(argparse.ArgumentTypeError):
        benchmark.parse_proposals("2,2")
    assert benchmark.summarize_ms([30.0, 10.0, 20.0]) == {
        "samples_ms": [30.0, 10.0, 20.0],
        "mean_ms": 20.0,
        "median_ms": 20.0,
        "p95_ms": 30.0,
    }


def test_cli_requires_output_and_defaults_to_constant_proposal_set(tmp_path):
    args = benchmark.build_parser().parse_args(
        ["--output", str(tmp_path / "result.json")]
    )
    benchmark.validate_args(args)
    assert args.proposals == (1, 2, 4, 8)
    assert args.warmup_runs >= 1
