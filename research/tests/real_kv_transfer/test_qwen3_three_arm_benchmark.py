from __future__ import annotations

import argparse
import types
from pathlib import Path

import pytest

from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer.qwen3_three_arm_benchmark import (
    ArmResult,
    PhaseMeasurement,
    _cache_nbytes,
    _enforce_token_id_parity,
    _greedy_from_cache,
    _load_prompts,
    _measure,
    _prefill_step,
    _sha256_text,
    _sha256_tokens,
    parse_args,
)


class _NoCuda:
    def is_available(self) -> bool:
        return False


class _FakeTensor:
    def __init__(self, numel: int, element_size: int) -> None:
        self._numel = numel
        self._element_size = element_size

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._element_size


def test_prefill_step_materializes_only_last_token_logits() -> None:
    calls: list[dict[str, object]] = []

    def model(**kwargs: object) -> str:
        calls.append(kwargs)
        return "prefilled"

    assert _prefill_step(model, "tokens") == "prefilled"
    assert calls == [{"input_ids": "tokens", "use_cache": True, "logits_to_keep": 1}]


def test_parse_args_defaults_to_split_cuda_devices_and_qwen_campaign(tmp_path: Path) -> None:
    out = tmp_path / "out.json"

    args = parse_args(["--mapper", "mapper.pt", "--output", str(out), "--prompt", "hello"])

    assert args.config == Path("configs/kv-transfer/qwen3-32b-to-8b.yaml")
    assert args.source_device == "cuda:0"
    assert args.target_device == "cuda:1"
    assert args.max_new_tokens == 64
    assert args.repetitions == 1
    assert args.warmups == 1
    assert args.stop_at_eos is False


def test_parse_args_accepts_stop_at_eos_and_zero_warmups(tmp_path: Path) -> None:
    out = tmp_path / "out.json"

    args = parse_args([
        "--mapper",
        "mapper.pt",
        "--output",
        str(out),
        "--prompt",
        "hello",
        "--warmups",
        "0",
        "--stop-at-eos",
    ])

    assert args.warmups == 0
    assert args.stop_at_eos is True


def test_load_prompts_combines_prefix_inline_and_file(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("from file\n\nsecond\n")
    args = argparse.Namespace(prompt=["inline"], prompts_file=prompts, prefix="PREFIX: ")

    assert _load_prompts(args) == ["PREFIX: inline", "PREFIX: from file", "PREFIX: second"]


def test_load_prompts_requires_input() -> None:
    args = argparse.Namespace(prompt=None, prompts_file=None, prefix="")

    with pytest.raises(ValueError, match="provide at least one"):
        _load_prompts(args)


def test_cache_nbytes_sums_normalized_layers() -> None:
    cache = (CacheLayer(_FakeTensor(2, 4), _FakeTensor(3, 4)),)

    assert _cache_nbytes(cache) == 20


def test_enforce_token_id_parity_accepts_equal_ids() -> None:
    torch = pytest.importorskip("torch")

    ids = torch.tensor([[1, 2, 3]])

    _enforce_token_id_parity(ids, ids.clone())


def test_enforce_token_id_parity_rejects_mismatched_ids() -> None:
    torch = pytest.importorskip("torch")

    with pytest.raises(ValueError, match="token IDs differ"):
        _enforce_token_id_parity(torch.tensor([[1, 2, 3]]), torch.tensor([[1, 4, 3]]))


def test_measure_records_wall_time_without_cuda() -> None:
    fake_torch = types.SimpleNamespace(cuda=_NoCuda())

    value, phase = _measure(lambda: "ok", torch=fake_torch, devices=["cpu"], name="phase")

    assert value == "ok"
    assert phase.name == "phase"
    assert phase.wall_ms >= 0
    assert phase.source_gpu_ms is None
    assert phase.target_gpu_ms is None


def test_arm_result_serializes_quality_and_cost_fields() -> None:
    result = ArmResult(
        arm="32b_to_8b_mapped",
        prompt_index=0,
        repetition=0,
        prompt_text_sha256=_sha256_text("prompt"),
        prompt_token_sha256=_sha256_tokens([1, 2, 3]),
        prompt_tokens=3,
        generated_tokens=2,
        output_text="answer",
        output_text_sha256=_sha256_text("answer"),
        exact_output_match_8b_native=True,
        exact_output_match_32b_native=False,
        ttft_ms=10.0,
        decode_tokens_per_sec=20.0,
        total_latency_ms=60.0,
        phases={"prefill": PhaseMeasurement("prefill", 5.0, source_gpu_ms=4.0)},
        peak_vram_bytes={"cuda:0": 123},
        transferred_cache_bytes=456,
    )

    payload = result.to_dict()

    assert payload["quality_evidence"] == {
        "exact_output_match_8b_native": True,
        "exact_output_match_32b_native": False,
    }
    assert payload["phases"]["prefill"]["source_gpu_ms"] == 4.0
    assert payload["peak_vram_bytes"] == {"cuda:0": 123}
    assert payload["transferred_cache_bytes"] == 456


def test_greedy_from_cache_uses_fake_model_deterministically() -> None:
    torch = pytest.importorskip("torch")

    class Tok:
        eos_token_id = None

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(str(i) for i in ids)

    class FakeModel:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, *, input_ids, past_key_values=None, use_cache: bool = True):
            self.calls += 1
            logits = torch.zeros((1, 1, 8), dtype=torch.float32)
            logits[0, 0, self.calls] = 1.0
            return types.SimpleNamespace(logits=logits, past_key_values=((input_ids, input_ids),))

    input_ids = torch.tensor([[4, 5, 6]])
    generated, text, past, first_phase, decode_phase = _greedy_from_cache(
        FakeModel(), Tok(), input_ids, max_new_tokens=3, past_key_values=((input_ids, input_ids),), torch=torch
    )

    assert generated == [1, 2, 3]
    assert text == "1 2 3"
    assert past is not None
    assert first_phase.name == "first_decode"
    assert decode_phase.name == "remaining_decode"


def test_greedy_from_cache_defaults_to_fixed_length_despite_eos() -> None:
    torch = pytest.importorskip("torch")

    class Tok:
        eos_token_id = 1

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(str(i) for i in ids)

    class FakeModel:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, *, input_ids, past_key_values=None, use_cache: bool = True):
            self.calls += 1
            logits = torch.zeros((1, 1, 8), dtype=torch.float32)
            logits[0, 0, self.calls] = 1.0
            return types.SimpleNamespace(logits=logits, past_key_values=((input_ids, input_ids),))

    input_ids = torch.tensor([[4, 5, 6]])
    generated, *_ = _greedy_from_cache(
        FakeModel(), Tok(), input_ids, max_new_tokens=3, past_key_values=((input_ids, input_ids),), torch=torch
    )

    assert generated == [1, 2, 3]


def test_greedy_from_cache_can_stop_at_eos() -> None:
    torch = pytest.importorskip("torch")

    class Tok:
        eos_token_id = 2

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(str(i) for i in ids)

    class FakeModel:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, *, input_ids, past_key_values=None, use_cache: bool = True):
            self.calls += 1
            logits = torch.zeros((1, 1, 8), dtype=torch.float32)
            logits[0, 0, self.calls] = 1.0
            return types.SimpleNamespace(logits=logits, past_key_values=((input_ids, input_ids),))

    input_ids = torch.tensor([[4, 5, 6]])
    generated, *_ = _greedy_from_cache(
        FakeModel(),
        Tok(),
        input_ids,
        max_new_tokens=4,
        past_key_values=((input_ids, input_ids),),
        torch=torch,
        stop_at_eos=True,
    )

    assert generated == [1, 2]
