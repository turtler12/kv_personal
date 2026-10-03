from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SPEC = importlib.util.spec_from_file_location("transfer_driver", HERE / "transfer_driver.py")
assert SPEC is not None and SPEC.loader is not None
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)

SCORING_SPEC = importlib.util.spec_from_file_location(
    "test_driver_continuation_scoring", HERE / "continuation_scoring.py"
)
assert SCORING_SPEC is not None and SCORING_SPEC.loader is not None
real_scoring = importlib.util.module_from_spec(SCORING_SPEC)
SCORING_SPEC.loader.exec_module(real_scoring)


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def rendered() -> dict[str, Any]:
    prefix = [21, 22]
    continuation = [index % 5 for index in range(65)]
    return {
        "prefix_ids": prefix,
        "continuation_ids": continuation,
        "target_ids": continuation[1:],
        "geometry": {"tokens": len(prefix), "kind": "target"},
    }


def case_for(value: dict[str, Any]) -> dict[str, Any]:
    checks = {
        key: {"count": len(value[key]), "sha256": canonical(value[key])}
        for key in ("prefix_ids", "continuation_ids", "target_ids")
    }
    return {
        "id": "case-a",
        "article_sha256": "a" * 64,
        "prefix_bucket": "approximately-256",
        "render_checks": {"phi3": checks},
    }


class Runtime:
    alias = "phi3"
    tokenizer = object()
    model = object()

    def __init__(self) -> None:
        self.trace: list[dict[str, Any]] = []

    def sync(self) -> None:
        return None


class Source:
    def __init__(self, value: torch.Tensor) -> None:
        self.value = value

    def to(self, _device: str) -> torch.Tensor:
        return self.value.clone()


def trace(
    value: dict[str, Any], purpose: str, *, alias: str = "phi3"
) -> list[dict[str, Any]]:
    prefix = value["prefix_ids"]
    if purpose == "native_full":
        consumed = prefix + value["continuation_ids"][:-1]
        cached = False
    elif purpose == "native_prefix":
        consumed = prefix
        cached = False
    else:
        consumed = value["continuation_ids"][:-1]
        cached = True
    return [
        {
            "model_id": alias,
            "purpose": purpose,
            "input_tokens": len(consumed),
            "input_ids_sha256": canonical([consumed]),
            "cache_present": cached,
            "cache_seq_length": len(prefix) if cached else 0,
            "prefix_tokens_forwarded": 0 if cached else len(prefix),
            "used_native_prefix": not cached,
            "generated_native_prefix": not cached,
        }
    ]


def install_measurement_fakes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    cached_parity: bool = True,
    mapped_alias: str = "phi3",
) -> tuple[Runtime, dict[str, Any], dict[str, Any], list[dict[str, Any]], list[list[int]]]:
    value = rendered()
    case = case_for(value)
    wrong_id = "case-b"
    correct_path = tmp_path / "correct.pt"
    wrong_path = tmp_path / "wrong.pt"
    correct_path.write_bytes(b"correct")
    wrong_path.write_bytes(b"wrong")
    saved = {
        str(correct_path): {
            "case_id": case["id"],
            "article_sha256": case["article_sha256"],
            "source": Source(torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)),
            "source_geometry": {"tokens": 2, "kind": "correct-source"},
        },
        str(wrong_path): {
            "case_id": wrong_id,
            "article_sha256": "b" * 64,
            "source": Source(torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)),
        },
    }
    payload = {
        "wrong_source_ids": {case["id"]: wrong_id},
        "wrong_source_evidence": [
            {
                "case_id": case["id"],
                "wrong_source_case_id": wrong_id,
                "same_case": False,
            }
        ],
    }
    runtime = Runtime()
    native = torch.zeros((1, 64, 5))
    cached = native.clone()
    if not cached_parity:
        cached[..., 1] = 5.0
    mapped_calls: list[dict[str, Any]] = []
    scored_targets: list[list[int]] = []

    rendering_module = SimpleNamespace(
        render_natural=lambda _tokenizer, _case, scored_tokens: value,
        alignment_plan=lambda source_geometry, target_geometry, device: {
            "source_geometry": source_geometry,
            "target_geometry": target_geometry,
            "device": device,
        },
    )

    def continuation_logits(
        active_runtime: Runtime,
        _rendered: dict[str, Any],
        cache: Any = None,
        *,
        purpose: str,
    ) -> torch.Tensor:
        alias = mapped_alias if purpose in driver.ARMS[1:] else active_runtime.alias
        active_runtime.trace = trace(value, purpose, alias=alias)
        if purpose == "native_full":
            return native.clone()
        if purpose == "native_cached":
            return cached.clone()
        assert cache is not None
        return native.clone()

    def prefix_cache(active_runtime: Runtime, _rendered: Any, *, purpose: str) -> object:
        active_runtime.trace = trace(value, purpose)
        return object()

    runtime_module = SimpleNamespace(
        continuation_logits=continuation_logits,
        prefix_cache=prefix_cache,
    )

    def physical_zero(source: torch.Tensor, _torch: Any):
        assert torch.count_nonzero(source).item() > 0
        return torch.zeros_like(source), {"control": "physical_pre_adapter_source_zero"}

    def resample_wrong_source(source: torch.Tensor, target_tokens: int, _torch: Any):
        assert source.shape == (2, 3, 4)
        assert target_tokens == 2
        return torch.full((2, 2, 4), -7.0), {
            "control": "mismatched_shuffled_source",
            "source_tokens": 3,
            "target_source_tokens": 2,
        }

    controls_module = SimpleNamespace(
        physical_zero=physical_zero,
        resample_wrong_source=resample_wrong_source,
    )

    def map_content(adapter: Any, source: torch.Tensor, plan: Any) -> torch.Tensor:
        mapped_calls.append(
            {"adapter": adapter, "source": source.clone(), "plan": plan}
        )
        return source.clone()

    adapter_module = SimpleNamespace(map_content=map_content)
    architectures_module = SimpleNamespace(
        content_to_cache=lambda mapped, _model: {"mapped": mapped.clone()}
    )

    def score_logits(native_logits, arm_logits, target_ids, torch_module):
        scored_targets.append(list(target_ids))
        return real_scoring.score_logits(native_logits, arm_logits, target_ids, torch_module)

    scoring_module = SimpleNamespace(
        validate_target_ids=real_scoring.validate_target_ids,
        validate_execution=real_scoring.validate_execution,
        validate_prefill=real_scoring.validate_prefill,
        score_logits=score_logits,
    )
    roster_module = SimpleNamespace(
        canonical_sha256=canonical,
        _tensor_digest=lambda _torch, tensor: (
            hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
            bool(torch.isfinite(tensor).all()),
        ),
    )

    monkeypatch.setitem(sys.modules, "mesh_rendering", rendering_module)
    monkeypatch.setitem(sys.modules, "mesh_architectures", architectures_module)
    monkeypatch.setitem(sys.modules, "mesh_adapter", adapter_module)
    monkeypatch.setitem(sys.modules, "continuation_scoring", scoring_module)
    monkeypatch.setitem(sys.modules, "transfer_controls", controls_module)
    monkeypatch.setitem(sys.modules, "transfer_runtime", runtime_module)
    monkeypatch.setitem(sys.modules, "roster_runtime", roster_module)
    monkeypatch.setattr(driver.guard, "check", lambda record: Path(record["path"]))
    monkeypatch.setattr(torch, "load", lambda path, **_kwargs: saved[str(path)])
    return runtime, case, payload, mapped_calls, scored_targets


def test_checked_render_binds_all_token_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    value = rendered()
    case = case_for(value)
    runtime = Runtime()
    monkeypatch.setitem(
        sys.modules, "roster_runtime", SimpleNamespace(canonical_sha256=canonical)
    )
    rendering = SimpleNamespace(
        render_natural=lambda _tokenizer, _case, scored_tokens: value
    )
    assert driver.checked_render(runtime, case, rendering) == value

    for key in ("prefix_ids", "continuation_ids", "target_ids"):
        broken = case_for(value)
        broken["render_checks"]["phi3"][key]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match=f"tokenization drift.*{key}"):
            driver.checked_render(runtime, broken, rendering)


def test_measure_case_executes_all_controls_with_correct_geometry_and_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, case, payload, mapped_calls, scored_targets = install_measurement_fakes(
        monkeypatch, tmp_path
    )
    captures = {
        "case-a": {"file": {"path": str(tmp_path / "correct.pt")}},
        "case-b": {"file": {"path": str(tmp_path / "wrong.pt")}},
    }
    parent, untrained = object(), object()
    result = driver.measure_case(
        runtime,
        case,
        {"parity": {"nll_tolerance": 1e-6, "kl_tolerance": 1e-6}},
        payload,
        captures,
        (parent, untrained),
        torch,
    )

    assert list(result["arms"]) == driver.ARMS
    assert len(mapped_calls) == 4
    assert [call["adapter"] for call in mapped_calls] == [
        parent,
        parent,
        parent,
        untrained,
    ]
    assert torch.count_nonzero(mapped_calls[1]["source"]).item() == 0
    assert torch.all(mapped_calls[2]["source"] == -7)
    assert all(
        call["plan"]["source_geometry"]
        == {"tokens": 2, "kind": "correct-source"}
        for call in mapped_calls
    )
    assert all(call["plan"]["target_geometry"] == rendered()["geometry"] for call in mapped_calls)
    assert scored_targets == [rendered()["target_ids"]] * 5
    shuffled = result["arms"]["shuffled_source"]["control"]
    assert shuffled["source_case_id"] == "case-b"
    assert shuffled["binding"] == payload["wrong_source_evidence"][0]
    assert result["target_ids"] == rendered()["target_ids"]
    assert all(
        result["arms"][arm]["alignment_and_adapter_frozen"] is True
        for arm in driver.ARMS[1:]
    )


def test_invalid_native_cached_parity_aborts_before_any_mapped_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, case, payload, mapped_calls, scored_targets = install_measurement_fakes(
        monkeypatch, tmp_path, cached_parity=False
    )
    with pytest.raises(ValueError, match="native cached parity failed"):
        driver.measure_case(
            runtime,
            case,
            {"parity": {"nll_tolerance": 0.0, "kl_tolerance": 0.0}},
            payload,
            {},
            (object(), object()),
            torch,
        )
    assert mapped_calls == []
    assert scored_targets == [rendered()["target_ids"]]


def test_mapped_trace_must_bind_frozen_recipient_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, case, payload, mapped_calls, _targets = install_measurement_fakes(
        monkeypatch, tmp_path, mapped_alias="wrong-recipient"
    )
    captures = {
        "case-a": {"file": {"path": str(tmp_path / "correct.pt")}},
        "case-b": {"file": {"path": str(tmp_path / "wrong.pt")}},
    }
    with pytest.raises(real_scoring.ContinuationScoringError, match="wrong receiver"):
        driver.measure_case(
            runtime,
            case,
            {"parity": {"nll_tolerance": 1e-6, "kl_tolerance": 1e-6}},
            payload,
            captures,
            (object(), object()),
            torch,
        )
    assert len(mapped_calls) == 1
