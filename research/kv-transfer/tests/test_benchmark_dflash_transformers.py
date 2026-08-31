import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY

import pytest

SCRIPT = Path(__file__).parents[1] / "benchmark_dflash_transformers.py"
SPEC = importlib.util.spec_from_file_location("benchmark_dflash_transformers", SCRIPT)
assert SPEC and SPEC.loader
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


def test_block_size_contract_and_cli(tmp_path):
    args = benchmark.build_parser().parse_args(
        [
            "--model",
            "target",
            "--draft",
            "draft",
            "--block-sizes",
            "1",
            "4",
            "4",
            "8",
            "--output",
            str(tmp_path / "result.json"),
        ]
    )
    benchmark.validate_args(args)
    assert args.block_sizes == [1, 4, 8]

    args.block_sizes = [2, 4]
    with pytest.raises(ValueError, match="include 1"):
        benchmark.validate_args(args)


def test_non_cuda_device_is_rejected(tmp_path):
    args = benchmark.build_parser().parse_args(
        [
            "--model",
            "target",
            "--draft",
            "draft",
            "--device",
            "cpu",
            "--output",
            str(tmp_path / "result.json"),
        ]
    )
    with pytest.raises(ValueError, match="CUDA"):
        benchmark.validate_args(args)


def test_prompt_sources_and_default(tmp_path):
    assert benchmark.load_prompts([], None) == [benchmark.DEFAULT_PROMPT]
    path = tmp_path / "prompts.txt"
    path.write_text("from file one\n\n from file two \n")
    assert benchmark.load_prompts(["direct"], path) == [
        "direct",
        "from file one",
        "from file two",
    ]


def test_summaries_and_exact_token_comparison():
    assert benchmark.summarize([30.0, 10.0, 20.0]) == {
        "samples": [30.0, 10.0, 20.0],
        "median": 20.0,
        "mean": 20.0,
        "p95": 30.0,
    }
    assert benchmark.acceptance_summary([4, 2, 4]) == {
        "lengths": [4, 2, 4],
        "count": 3,
        "mean": pytest.approx(10 / 3),
        "histogram": {"2": 1, "4": 2},
    }
    assert benchmark.compare_token_ids([10, 20, 31], [10, 20, 30]) == {
        "exact_match": False,
        "common_prefix_tokens": 2,
        "candidate_tokens": 3,
        "baseline_tokens": 3,
    }
    assert benchmark.geometric_mean([1.0, 4.0]) == pytest.approx(2.0)
    assert benchmark.geometric_mean([]) is None
    with pytest.raises(ValueError, match="positive"):
        benchmark.geometric_mean([1.0, 0.0])


def test_model_revision_metadata_and_atomic_json(tmp_path):
    class Parameter:
        dtype = "bf16"
        device = "cuda:0"

        @staticmethod
        def numel():
            return 7

    class Model:
        config = SimpleNamespace(_commit_hash="resolved-sha")

        @staticmethod
        def parameters():
            return iter([Parameter()])

    metadata = benchmark.model_metadata(Model(), "model-id", "requested-sha")
    assert metadata == {
        "requested_id": "model-id",
        "requested_revision": "requested-sha",
        "resolved_revision": "resolved-sha",
        "architecture": "Model",
        "parameter_count": 7,
        "dtype": "bf16",
        "device": "cuda:0",
    }

    output = tmp_path / "nested" / "result.json"
    benchmark.atomic_write_json(output, {"ok": True})
    assert json.loads(output.read_text()) == {"ok": True}
    assert not output.with_suffix(".json.tmp").exists()


def test_native_baseline_calls_target_generate(monkeypatch):
    class FakeCuda:
        @staticmethod
        def synchronize():
            return None

    class FakeTorch:
        cuda = FakeCuda()
        seeds = []

        @classmethod
        def manual_seed(cls, seed):
            cls.seeds.append(seed)

    class FakeInput:
        shape = (1, 2)

    class FakeOutput:
        def __getitem__(self, key):
            assert key == (0, slice(2, None))
            return SimpleNamespace(tolist=lambda: [30, 40])

    class FakeTarget:
        calls = []

        def generate(self, input_ids, **kwargs):
            self.calls.append((input_ids, kwargs))
            return FakeOutput()

    times = iter([10.0, 10.125])
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(times))
    target = FakeTarget()
    result = benchmark._run_native_once(
        torch=FakeTorch,
        target=target,
        input_ids=FakeInput(),
        max_new_tokens=64,
        seed=17,
    )

    assert FakeTorch.seeds == [17]
    assert target.calls == [
        (
            ANY,
            {
                "do_sample": False,
                "max_new_tokens": 64,
                "use_cache": True,
            },
        )
    ]
    assert result == {
        "elapsed_ms": 125.0,
        "num_input_tokens": 2,
        "num_output_tokens": 2,
        "token_ids": [30, 40],
    }
