from __future__ import annotations

import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
import torch

HERE = Path(__file__).resolve().parent


def load(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


RUNNER = load("mechanism_runner", "runner.py")
PREPARE = load("mechanism_prepare_for_runner", "prepare.py")


class Cache:
    def __init__(self, pairs: Any) -> None:
        self.pairs = tuple(pairs)


class Implementation:
    @staticmethod
    def pairs(cache: Any) -> Any:
        return cache.pairs if isinstance(cache, Cache) else tuple(cache)

    @staticmethod
    def dynamic(pairs: Any) -> Cache:
        return Cache(tuple((key.clone(), value.clone()) for key, value in pairs))

    @staticmethod
    def cache_from_content(content: torch.Tensor, _target: Any, normalize_keys: bool) -> Cache:
        assert normalize_keys is False
        pairs = []
        for layer in content:
            key = layer[:, :2][None, None].to(torch.float16)
            value = layer[:, 2:4][None, None].to(torch.float16)
            pairs.append((key, value))
        return Cache(pairs)


class FakeTarget(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float16), requires_grad=False)
        self.config = SimpleNamespace(
            model_type="qwen3", _attn_implementation="eager", num_hidden_layers=36,
            num_key_value_heads=8, head_dim=128, vocab_size=151936,
        )
        self.generation_config = SimpleNamespace(eos_token_id=[151645, 151643])
        self.mutate_input_cache = False
        self.eval()

    def forward(self, input_ids: torch.Tensor, past_key_values: Cache | None = None,
                use_cache: bool = True, logits_to_keep: int = 1) -> Any:
        assert use_cache and logits_to_keep == 1
        if past_key_values is None:
            length = input_ids.shape[-1]
            value = float(input_ids.float().mean().item())
            pairs = tuple(
                (torch.full((1, 1, length, 2), value, dtype=torch.float16),
                 torch.full((1, 1, length, 2), value + 1, dtype=torch.float16))
                for _ in range(36)
            )
        else:
            if self.mutate_input_cache:
                past_key_values.pairs[0][0].add_(1)
            pairs = []
            for key, value in past_key_values.pairs:
                extra_k = torch.zeros((1, 1, input_ids.shape[-1], 2), dtype=key.dtype)
                extra_v = torch.zeros((1, 1, input_ids.shape[-1], 2), dtype=value.dtype)
                pairs.append((torch.cat((key, extra_k), dim=-2),
                              torch.cat((value, extra_v), dim=-2)))
            pairs = tuple(pairs)
        cache_sum = sum(float(key.float().sum()) + float(value.float().sum())
                        for key, value in pairs)
        logits = torch.zeros((1, 1, 8), dtype=torch.float32)
        logits[..., 2] = 10.0
        logits[..., 7] = cache_sum / 10_000.0
        return SimpleNamespace(logits=logits, past_key_values=Cache(pairs))


class FakeMapper(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.down = torch.nn.Parameter(torch.zeros((1, 1, 64), dtype=torch.float32),
                                       requires_grad=False)
        self.eval()

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return torch.zeros((36, source.shape[1], 2048), dtype=torch.float32)


class Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        if text.startswith("prefix"):
            return [1, 3, 4]
        if text.startswith("suffix"):
            return [5, 6]
        if text == "red":
            return [7]
        raise AssertionError(text)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens
        return "" if not ids else "decoded"


class Captures:
    def __init__(self, count: int) -> None:
        self.entries = [
            {"case_id": f"case-{index}", "path": f"shard-{index}", "target_tokens": 3}
            for index in range(count)
        ]
        self.active = 0
        self.max_active = 0

    @contextmanager
    def open_verified(self, index: int) -> Iterator[dict[str, torch.Tensor]]:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            yield {"source": torch.zeros((22, 3, 512), dtype=torch.bfloat16)}
        finally:
            self.active -= 1


def runtime(count: int = 24) -> Any:
    return RUNNER.DiagnosticRuntime(
        target=FakeTarget(), target_tokenizer=Tokenizer(), mapper=FakeMapper(),
        captures=Captures(count), implementation=Implementation(),
        transplant_kv=PREPARE.transplant_kv,
        checkpoint_binding={"sha256": RUNNER.CHECKPOINT_SHA256,
                            "bytes": RUNNER.CHECKPOINT_BYTES},
        checkpoint_metadata={"step": 256, "shape": [22, 512, 36, 2048], "rank": 64,
                             "source": RUNNER.SOURCE_PATH, "target": RUNNER.TARGET_PATH,
                             "alignment": "overlap"},
        device="cpu", sync=lambda: None,
    )


def cases_and_metadata() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prefix_ids, suffix_ids = [1, 3, 4], [5, 6]
    cases = [
        {"id": f"case-{index}", "base_id": f"base-{index}", "bucket": (90, 256, 512, 1024)[index % 4],
         "placement": ("before", "after", "between")[index % 3],
         "query_record_index": index % 8, "base_facts_sha256": f"base-sha-{index}",
         "wrong_facts_sha256": f"wrong-sha-{index}", "filler_count": index,
         "prefix": f"prefix-{index}", "suffix": f"suffix-{index}", "answer": "red",
         "gold_first_token_id": 7, "target_prefix_tokens": len(prefix_ids),
         "target_suffix_tokens": len(suffix_ids),
         "target_prefix_ids_sha256": RUNNER.ids_sha256(prefix_ids),
         "target_suffix_ids_sha256": RUNNER.ids_sha256(suffix_ids)}
        for index in range(24)
    ]
    metadata = {"schema": "cross-family-mechanism-diagnostic-preparation/v1", "cases": [
        {"id": case["id"], "capture_index": index, "capture_path": f"shard-{index}",
         "target_prefix_tokens": 3, "queried_rows": [1], "nonfact_control_rows": [2],
         **{field: case[field] for field in (
             "base_id", "bucket", "placement", "query_record_index", "answer",
             "base_facts_sha256", "wrong_facts_sha256", "filler_count",
         )}}
        for index, case in enumerate(cases)
    ]}
    return cases, metadata


def test_arm_rotation_is_deterministic_and_position_balanced() -> None:
    assert RUNNER.rotated_arms(0, 0) == RUNNER.ARMS
    assert RUNNER.rotated_arms(0, 1) == RUNNER.ARMS[1:] + RUNNER.ARMS[:1]
    positions = {arm: [0] * 5 for arm in RUNNER.ARMS}
    for repeat in range(2):
        for case_index in range(24):
            for position, arm in enumerate(RUNNER.rotated_arms(case_index, repeat)):
                positions[arm][position] += 1
    assert all(max(counts) - min(counts) <= 1 for counts in positions.values())


def test_build_arm_pairs_changes_only_declared_rows_both_kv_all_layers() -> None:
    rt = runtime(1)
    mapped = tuple((torch.zeros(1, 2, 4, 3), torch.zeros(1, 2, 4, 3)) for _ in range(3))
    donor = tuple((torch.ones(1, 2, 4, 3), torch.full((1, 2, 4, 3), 2.0)) for _ in range(3))
    arms = RUNNER.build_arm_pairs(
        rt, mapped, donor, {"queried_rows": [1], "nonfact_control_rows": [2]},
    )
    for key, value in arms["fact_hybrid"]:
        assert torch.all(key[..., 1, :] == 1) and torch.all(value[..., 1, :] == 2)
        assert torch.all(key[..., [0, 2, 3], :] == 0)
        assert torch.all(value[..., [0, 2, 3], :] == 0)
    for key, value in arms["native_clone"]:
        assert torch.all(key == 1) and torch.all(value == 2)
    arms["fact_hybrid"][0][0][..., 1, :] = 9
    assert torch.all(mapped[0][0] == 0) and torch.all(donor[0][0] == 1)


def test_runtime_contract_rejects_checkpoint_and_dtype_drift() -> None:
    rt = runtime()
    contract = RUNNER.validate_runtime(rt, expected_device="cpu")
    assert contract["source_model_loaded"] is False and contract["mapper"]["rank"] == 64
    rt.checkpoint_metadata["step"] = 255
    with pytest.raises(ValueError, match="step256"):
        RUNNER.validate_runtime(rt, expected_device="cpu")
    rt = runtime()
    rt.mapper.down.data = rt.mapper.down.double()
    with pytest.raises(ValueError, match="freeze/dtype/device"):
        RUNNER.validate_runtime(rt, expected_device="cpu")


def test_execute_diagnostic_streams_exact_240_rows_and_preserves_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = runtime()
    cases, metadata = cases_and_metadata()
    initial_target, _, target_versions = RUNNER.parameter_digest(rt.target)
    initial_mapper, _, mapper_versions = RUNNER.parameter_digest(rt.mapper)
    contract = {
        "initial_digests": {"target": initial_target, "mapper": initial_mapper},
        "initial_versions": {"target": target_versions, "mapper": mapper_versions},
        "source_model_loaded": False,
    }
    monkeypatch.setattr(RUNNER, "validate_runtime", lambda *_args, **_kwargs: contract)
    monkeypatch.setattr(RUNNER, "_eos_ids", lambda _runtime: {2})
    rt.target.config.vocab_size = 8
    admissions: list[str] = []
    result = RUNNER.execute_diagnostic(
        rt, cases, metadata, tmp_path, expected_device="cpu", admission=admissions.append,
    )
    assert result["rows"] == 240 and result["logits_files"] == 240
    assert result["native_clone_parity_passed"] is True
    assert len(admissions) == 48 and rt.captures.max_active == 1 and rt.captures.active == 0
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 240
    assert set(rows[0]) >= {
        "case_id", "base_id", "bucket", "placement", "arm", "repeat", "execution_id",
        "generated_ids", "generated_text", "terminated", "first_gold_token_id",
        "gold_first_token_nll", "logits", "prefix_tokens", "suffix_tokens",
    }
    for row in rows:
        binding = row["logits"]
        path = Path(binding["path"])
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        assert loaded.dtype == torch.float32 and list(loaded.shape) == [8]
        assert binding["bytes"] == path.stat().st_size
    forwards = [json.loads(line) for line in
                (tmp_path / "target-forwards.jsonl").read_text().splitlines()]
    recipient = [row for row in forwards if row["arm"] != "donor"]
    assert recipient and all(row["has_cache"] for row in recipient)
    assert all(row["input_tokens"] == 2 for row in recipient)
    assert len({row["execution_id"] for row in recipient}) == 240
    donor = [row for row in forwards if row["arm"] == "donor"]
    assert len(donor) == 48 and all(not row["has_cache"] for row in donor)
    audits = [json.loads(line) for line in (tmp_path / "cache-audits.jsonl").read_text().splitlines()]
    assert len(audits) == 48 and all(row["immutable"] for row in audits)
    assert admissions[:3] == ["before-repeat-0-case-00", "before-repeat-1-case-00",
                              "before-repeat-0-case-01"]


def test_aliasing_dynamic_cache_is_detected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rt = runtime()
    cases, metadata = cases_and_metadata()
    initial_target, _, target_versions = RUNNER.parameter_digest(rt.target)
    initial_mapper, _, mapper_versions = RUNNER.parameter_digest(rt.mapper)
    monkeypatch.setattr(RUNNER, "validate_runtime", lambda *_args, **_kwargs: {
        "initial_digests": {"target": initial_target, "mapper": initial_mapper},
        "initial_versions": {"target": target_versions, "mapper": mapper_versions},
    })
    monkeypatch.setattr(RUNNER, "_eos_ids", lambda _runtime: {2})
    rt.target.config.vocab_size = 8
    rt.target.mutate_input_cache = True
    monkeypatch.setattr(rt.implementation, "dynamic", lambda pairs: Cache(tuple(pairs)))
    with pytest.raises((RuntimeError, ValueError), match="deep clone|parity failed|cache mutated"):
        RUNNER.execute_diagnostic(rt, cases, metadata, tmp_path, expected_device="cpu")


def test_execution_event_validator_rejects_prefixless_or_wrong_cache() -> None:
    suffix = [5, 6]
    event = {"execution_id": "x", "input_tokens": 2, "input_ids_sha256": RUNNER.ids_sha256(suffix),
             "has_cache": True, "cache_length": 3, "input_dtype": "torch.int64",
             "model_dtype": "torch.float16", "input_device": "cpu", "model_device": "cpu"}
    RUNNER._validate_execution_events([event], execution_id="x", suffix_ids=suffix,
                                      prefix_length=3, generated_ids=[], terminated=True)
    with pytest.raises(ValueError, match="provenance"):
        RUNNER._validate_execution_events([{**event, "has_cache": False}], execution_id="x",
                                          suffix_ids=suffix, prefix_length=3,
                                          generated_ids=[], terminated=True)


def test_execution_event_validator_checks_each_generated_token_hash() -> None:
    suffix = [5, 6]
    events = [
        {"execution_id": "x", "input_tokens": 2, "input_ids_sha256": RUNNER.ids_sha256(suffix),
         "has_cache": True, "cache_length": 3, "input_dtype": "torch.int64",
         "model_dtype": "torch.float16", "input_device": "cpu", "model_device": "cpu"},
        {"execution_id": "x", "input_tokens": 1, "input_ids_sha256": RUNNER.ids_sha256([9]),
         "has_cache": True, "cache_length": 5, "input_dtype": "torch.int64",
         "model_dtype": "torch.float16", "input_device": "cpu", "model_device": "cpu"},
    ]
    RUNNER._validate_execution_events(events, execution_id="x", suffix_ids=suffix,
                                      prefix_length=3, generated_ids=[9], terminated=True)
    events[1]["input_ids_sha256"] = RUNNER.ids_sha256([8])
    with pytest.raises(ValueError, match="cache growth"):
        RUNNER._validate_execution_events(events, execution_id="x", suffix_ids=suffix,
                                          prefix_length=3, generated_ids=[9], terminated=True)
