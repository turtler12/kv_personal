from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import selected_layer_training as subject


def test_frozen_maps_are_exact_and_monotone() -> None:
    assert len(subject.NORMALIZED_DEPTH) == len(subject.PRIMARY_MONOTONE) == 40
    assert subject.NORMALIZED_DEPTH == tuple(round(i * 31 / 39) for i in range(40))
    assert subject.PRIMARY_MONOTONE == tuple(sorted(subject.PRIMARY_MONOTONE))
    assert subject.PRIMARY_MONOTONE != subject.NORMALIZED_DEPTH
    with pytest.raises(subject.SelectedLayerTrainingError):
        subject.mapping_for("outcome_selected")


def test_mapping_is_installed_during_construction_before_initialize() -> None:
    class Base:
        def __init__(self) -> None:
            self.selected = torch.tensor(subject.NORMALIZED_DEPTH)

        def named_parameters(self) -> list[tuple[str, Any]]:
            return []

    seen: dict[str, Any] = {}

    def fake_initialize(adapter: Any, captures: Any, **kwargs: Any) -> Any:
        seen["mapping"] = tuple(adapter.selected.tolist())
        return [{"layer": i} for i in range(40)], [{"layer": i} for i in range(40)]

    original = subject.initialize_mapped_cuda_fp64
    subject.initialize_mapped_cuda_fp64 = fake_initialize
    try:
        sink: dict[str, Any] = {}
        cls = subject.mapped_ridge_adapter_class(
            Base, "primary_monotone", torch, sink
        )
        adapter = cls()
        adapter.initialize([{"source": 1, "target": 1}])
    finally:
        subject.initialize_mapped_cuda_fp64 = original
    assert seen["mapping"] == subject.PRIMARY_MONOTONE
    assert sink["mapping_sha256"] == subject.canonical(list(subject.PRIMARY_MONOTONE))


def _valid_rows(label: str) -> list[dict[str, Any]]:
    mapping = subject.mapping_for(label)
    return [
        {
            "arm": label,
            "mapping_sha256": subject.canonical(list(mapping)),
            "layer": layer,
            "source_layer": source,
            "ridge": 0.01,
            "backward_error_maximum": 1e-10,
            "backward_error": 1e-13,
            "finite": True,
            "objective_no_worse_than_zero_with_1e_10_tolerance": True,
        }
        for layer, source in enumerate(mapping)
    ]


def test_evidence_binds_every_layer_to_arm_mapping() -> None:
    rows = _valid_rows("primary_monotone")
    subject.validate_initialization_evidence(rows, "primary_monotone")
    rows[17]["source_layer"] = 16
    with pytest.raises(subject.SelectedLayerTrainingError, match="evidence changed"):
        subject.validate_initialization_evidence(rows, "primary_monotone")


def test_bf16_loader_requests_bf16_then_proves_exact_fp32_roundtrip() -> None:
    class Projection:
        def __init__(self) -> None:
            self.weight = torch.nn.Parameter(
                torch.tensor([1e-13, -2e-13], dtype=torch.bfloat16),
                requires_grad=False,
            )

    class Layer:
        def __init__(self) -> None:
            self.self_attn = SimpleNamespace(q_proj=Projection(), k_proj=Projection())

    class Model:
        def __init__(self) -> None:
            self.model = SimpleNamespace(layers=[Layer() for _ in range(30)])
            self.config = SimpleNamespace(model_type="granite")
            self.generation_config = SimpleNamespace(eos_token_id=1)
            self._parameters = [
                projection.weight
                for layer in self.model.layers
                for projection in (layer.self_attn.q_proj, layer.self_attn.k_proj)
            ]

        def parameters(self) -> list[Any]:
            return self._parameters

        def to(self, *, device: Any, dtype: Any) -> "Model":
            assert str(device) == "cpu"
            for parameter in self._parameters:
                parameter.data = parameter.data.to(dtype=dtype)
            return self

        def eval(self) -> "Model":
            return self

        def requires_grad_(self, value: bool) -> "Model":
            for parameter in self._parameters:
                parameter.requires_grad_(value)
            return self

        def register_forward_pre_hook(self, hook: Any, **_kwargs: Any) -> Any:
            return hook

    calls: list[dict[str, Any]] = []
    model = Model()
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_a, **_k: object()),
        AutoModelForCausalLM=SimpleNamespace(
            from_pretrained=lambda *_a, **kwargs: calls.append(kwargs) or model
        ),
    )
    roster = SimpleNamespace(
        NativeRuntime=type("NativeRuntime", (), {}),
        _verify_model_spec=lambda _spec: None,
        _validate_execution_domain=lambda _torch, value: all(
            parameter.dtype == torch.float32 for parameter in value.parameters()
        ),
        _final_cleanup=lambda *_a: {"strict_zero": True},
    )
    runtime = subject.build_bf16_runtime(
        {"path": Path("/model"), "identity": "granite-id",
         "artifact_manifest": {"manifest_sha256": "a" * 64}},
        torch=torch, transformers=transformers, rendering=object(), roster=roster,
        device="cpu",
    )
    assert calls[0]["dtype"] == torch.bfloat16
    assert runtime.load_precision_evidence["all_implicated_values_preserved_exactly"]
    assert all(
        row["execution_nonzero"] > 0
        for row in runtime.load_precision_evidence["implicated_coefficients"]
    )


def test_bf16_loader_rejects_underflowed_implicated_coefficients() -> None:
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        q_proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
                        k_proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
                    )
                )
                for _ in range(30)
            ]
        ),
        parameters=lambda: [torch.zeros(1, dtype=torch.bfloat16)],
    )
    with pytest.raises(subject.SelectedLayerTrainingError, match="retain implicated"):
        subject._loaded_precision_evidence(model, torch)


def test_bf16_constructor_cleans_actual_runtime_shape_on_late_eos_failure(
    monkeypatch: Any,
) -> None:
    parameter = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16), requires_grad=False)

    class Model:
        config = SimpleNamespace(model_type="granite")
        generation_config = SimpleNamespace(eos_token_id=[])

        def parameters(self) -> list[Any]:
            return [parameter]

        def to(self, *, device: Any, dtype: Any) -> "Model":
            parameter.data = parameter.data.to(dtype=dtype)
            return self

        def eval(self) -> "Model":
            return self

        def requires_grad_(self, _value: bool) -> "Model":
            return self

    cleaned: list[bool] = []

    def cleanup(_torch: Any, runtime: Any) -> dict[str, Any]:
        assert runtime.trace == []
        assert runtime.model is not None
        cleaned.append(True)
        return {"strict_zero": True}

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_a, **_k: object()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *_a, **_k: Model()),
    )
    roster = SimpleNamespace(
        NativeRuntime=type("NativeRuntime", (), {}),
        _verify_model_spec=lambda _spec: None,
        _validate_execution_domain=lambda *_args: None,
        _final_cleanup=cleanup,
    )
    monkeypatch.setattr(subject, "_loaded_precision_evidence", lambda *_a: {})
    monkeypatch.setattr(subject, "_complete_precision_evidence", lambda *_a: {})
    with pytest.raises(subject.SelectedLayerTrainingError, match="no EOS"):
        subject.build_bf16_runtime(
            {"path": Path("/model"), "identity": "granite-id",
             "artifact_manifest": {"manifest_sha256": "a" * 64}},
            torch=torch, transformers=transformers, rendering=object(), roster=roster,
            device="cpu",
        )
    assert cleaned == [True]
