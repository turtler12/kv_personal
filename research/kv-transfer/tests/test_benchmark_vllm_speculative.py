import importlib.util
import sys
from dataclasses import dataclass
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
    assert args.ignore_eos is False

    fixed_length_args = benchmark.build_parser().parse_args(
        [
            "--model",
            "target",
            "--ignore-eos",
            "--output",
            str(tmp_path / "fixed.json"),
        ]
    )
    assert fixed_length_args.ignore_eos is True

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


def test_dflash_spec_method_is_accepted(tmp_path):
    parser = benchmark.build_parser()
    args = parser.parse_args(
        [
            "--model",
            "target",
            "--spec-method",
            "dflash",
            "--spec-model",
            "draft",
            "--spec-tokens",
            "15",
            "--output",
            str(tmp_path / "result.json"),
        ]
    )
    benchmark.validate_args(args)
    assert args.spec_method == "dflash"
    assert args.spec_tokens == 15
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


def test_ngram_speculation_uses_no_model(tmp_path):
    parser = benchmark.build_parser()
    args = parser.parse_args(
        [
            "--model",
            "target",
            "--spec-method",
            "ngram",
            "--spec-tokens",
            "4",
            "--prompt-lookup-max",
            "6",
            "--output",
            str(tmp_path / "ngram.json"),
        ]
    )
    benchmark.validate_args(args)
    assert args.spec_model is None
    assert args.prompt_lookup_max == 6

    args.spec_model = "draft"
    with pytest.raises(ValueError, match="no spec-model"):
        benchmark.validate_args(args)


def test_lmcache_defaults_preserve_existing_engine_configuration(tmp_path):
    args = benchmark.build_parser().parse_args(
        ["--model", "target", "--output", str(tmp_path / "result.json")]
    )
    benchmark.validate_args(args)

    assert args.enable_lmcache is False
    assert args.lmcache_extra_config is None
    assert benchmark.build_kv_transfer_config(args, object) is None


def test_lmcache_cli_builds_vllm_028_config(tmp_path):
    calls = []

    class FakeKVTransferConfig:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    args = benchmark.build_parser().parse_args(
        [
            "--model",
            "target",
            "--enable-lmcache",
            "--lmcache-extra-config",
            '{"local_cpu": true, "max_local_cpu_size": 5}',
            "--output",
            str(tmp_path / "result.json"),
        ]
    )
    benchmark.validate_args(args)
    config = benchmark.build_kv_transfer_config(args, FakeKVTransferConfig)

    assert isinstance(config, FakeKVTransferConfig)
    assert calls == [
        {
            "kv_connector": "LMCacheConnectorV1",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "local_cpu": True,
                "max_local_cpu_size": 5,
            },
        }
    ]


def test_lmcache_extra_config_requires_connector(tmp_path):
    args = benchmark.build_parser().parse_args(
        [
            "--model",
            "target",
            "--lmcache-extra-config",
            "{}",
            "--output",
            str(tmp_path / "result.json"),
        ]
    )
    with pytest.raises(ValueError, match="requires --enable-lmcache"):
        benchmark.validate_args(args)


def test_cache_metric_extraction_is_json_safe():
    @dataclass
    class Metrics:
        prefix_cache_hit_rate: float = 0.75
        kv_connector_stats: dict[str, object] = None
        unrelated: int = 7

    metrics = Metrics(kv_connector_stats={"hits": 3, "opaque": object()})

    assert benchmark.available_cache_metrics(metrics) == {
        "prefix_cache_hit_rate": 0.75,
        "kv_connector_stats": {"hits": 3},
    }
