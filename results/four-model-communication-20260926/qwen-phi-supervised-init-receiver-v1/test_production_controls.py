from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent
SUPPORT = ROOT.parent / "qwen-phi-selected-layer-comparison-v1/candidate-v5/upload-v1"
for path in (ROOT, SUPPORT):
    sys.path.insert(0, str(path))


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


adapter_api = load("multisource_adapter", ROOT / "multisource_adapter.py")
control_api = load("supervised_control", ROOT / "supervised_control.py")
pilot = load("multisource_pilot_driver_test", ROOT / "pilot_driver.py")


def dimensions() -> dict[str, int]:
    return {
        "source_layers": 36,
        "source_width": 2048,
        "target_layers": 32,
        "target_width": 6144,
        "rank": 256,
        "residual_rank": 64,
    }


def test_actual_measure_case_dispatches_all_controls_and_rejects_base_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Restore the production module names at call time. Other boundary tests
    # deliberately load frozen modules under these same import names.
    current_adapter = load("multisource_adapter", ROOT / "multisource_adapter.py")
    current_control = load("supervised_control", ROOT / "supervised_control.py")
    torch = pytest.importorskip("torch")
    base = importlib.import_module("base_driver")
    architectures = importlib.import_module("mesh_architectures")
    rendering = importlib.import_module("mesh_rendering")
    runtime_api = importlib.import_module("transfer_runtime")
    scoring = importlib.import_module("continuation_scoring")
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]
    import resource_guard as guard  # pyright: ignore[reportMissingImports]

    parent = current_adapter.MultisourcePositionAwareAdapter(**dimensions())
    untrained, metadata = current_control.build_supervised_untrained_control(parent)
    pilot.validate_evaluation_controls("supervised_reduced_rank", parent, untrained, metadata)
    base_only = PositionAwareAdapter.__new__(PositionAwareAdapter)
    with pytest.raises(ValueError, match="exact multisource"):
        pilot.validate_evaluation_controls("supervised_reduced_rank", parent, base_only, metadata)

    case_id, wrong_id = "case", "wrong"
    source = torch.randn(36, 2, 2048)
    wrong_source = torch.randn(36, 3, 2048)
    records = {}
    for name, article, value in (
        (case_id, "a" * 64, source),
        (wrong_id, "b" * 64, wrong_source),
    ):
        path = tmp_path / f"{name}.pt"
        torch.save({
            "case_id": name,
            "article_sha256": article,
            "source": value,
            "source_geometry": {"bound": name},
        }, path)
        records[name] = {"file": guard.binding(path)}

    plan = rendering.AlignmentPlan(
        target_index=torch.tensor([0, 1]),
        source_index=torch.tensor([0, 1]),
        weight=torch.ones(2, dtype=torch.float32),
        edge_geometry=torch.zeros(2, 8, dtype=torch.float32),
        target_tokens=2,
        source_tokens=2,
    )
    continuation = list(range(64))
    rendered = {
        "prefix_ids": [7, 8],
        "continuation_ids": continuation,
        "target_ids": [index % 4 for index in continuation],
        "geometry": {"bound": "target"},
    }
    monkeypatch.setattr(base, "checked_render", lambda *_args: rendered)
    monkeypatch.setattr(rendering, "alignment_plan", lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(scoring, "validate_target_ids", lambda *_args: None)
    monkeypatch.setattr(scoring, "validate_prefill", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        scoring,
        "validate_execution",
        lambda *_args, **kwargs: {"purpose": kwargs["purpose"], "valid": True},
    )
    monkeypatch.setattr(
        scoring,
        "score_logits",
        lambda *_args: {"native_nll": 1.0, "arm_nll": 1.0,
                        "nll_delta": 0.0, "kl_native_to_arm": 0.0},
    )
    purposes: list[str] = []

    def continuation_logits(runtime: Any, _rendered: Any, *_args: Any, purpose: str) -> Any:
        purposes.append(purpose)
        runtime.trace = {"purpose": purpose}
        return torch.zeros(64, 4)

    monkeypatch.setattr(runtime_api, "continuation_logits", continuation_logits)
    monkeypatch.setattr(runtime_api, "prefix_cache", lambda runtime, *_args, **_kwargs: object())
    mapped_shapes: list[list[int]] = []
    monkeypatch.setattr(
        architectures,
        "content_to_cache",
        lambda mapped, _model: mapped_shapes.append(list(mapped.shape)) or object(),
    )

    original_to = torch.Tensor.to

    def cpu_to(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        converted = list(args)
        if converted and str(converted[0]).startswith("cuda"):
            converted[0] = "cpu"
        if str(kwargs.get("device", "")).startswith("cuda"):
            kwargs["device"] = "cpu"
        return original_to(tensor, *converted, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", cpu_to)
    runtime = SimpleNamespace(alias="phi3", model=object(), trace={}, sync=lambda: None)
    case = {"id": case_id, "article_sha256": "a" * 64, "prefix_bucket": "approx_256"}
    payload = {
        "wrong_source_ids": {case_id: wrong_id},
        "wrong_source_evidence": [{"case_id": case_id, "wrong_source_id": wrong_id}],
    }
    row = base.measure_case(
        runtime,
        case,
        {"parity": {"nll_tolerance": 1e-4, "kl_tolerance": 1e-5}},
        payload,
        records,
        (parent, untrained),
        torch,
    )
    assert list(row["arms"]) == list(base.ARMS)
    assert purposes == ["native_full", *base.ARMS]
    assert len(mapped_shapes) == 4
    assert all(shape == [32, 2, 6144] for shape in mapped_shapes)
    assert row["arms"]["physical_source_zero"]["control"]["nonzero_values"] == 0
    shuffled = row["arms"]["shuffled_source"]["control"]
    assert shuffled["source_case_id"] == wrong_id
    assert shuffled["target_source_tokens"] == 2
