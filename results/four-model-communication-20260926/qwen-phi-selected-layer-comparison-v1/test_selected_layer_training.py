from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import selected_layer_training as subject


def test_frozen_maps_are_exact_and_monotone() -> None:
    assert subject.NORMALIZED_DEPTH == tuple(round(i * 35 / 31) for i in range(32))
    assert subject.PRIMARY_MONOTONE == (
        1, 1, 2, 2, 7, 7, 8, 8, 9, 9, 9, 22, 22, 22, 22, 23,
        23, 23, 23, 26, 26, 27, 27, 27, 30, 30, 30, 30, 30, 35, 35, 35,
    )
    assert all(
        left <= right
        for left, right in zip(subject.PRIMARY_MONOTONE, subject.PRIMARY_MONOTONE[1:])
    )


def test_mapped_adapter_installs_treatment() -> None:
    class Base:
        def __init__(self) -> None:
            self.selected = torch.zeros(32, dtype=torch.long)

    adapter = subject.mapped_adapter_class(Base, "primary_monotone", torch)()
    assert tuple(adapter.selected.tolist()) == subject.PRIMARY_MONOTONE
    assert adapter._selected_layer_arm == "primary_monotone"


def test_initialization_evidence_requires_exact_32_layers() -> None:
    rows = [
        {
            "arm": "primary_monotone",
            "mapping_sha256": subject.canonical(list(subject.PRIMARY_MONOTONE)),
            "layer": layer,
            "source_layer": source,
            "ridge": 0.01,
            "backward_error_maximum": subject.BACKWARD_ERROR_MAX,
            "backward_error": 0.0,
            "finite": True,
            "objective_no_worse_than_zero_with_1e_10_tolerance": True,
        }
        for layer, source in enumerate(subject.PRIMARY_MONOTONE)
    ]
    subject.validate_initialization_evidence(rows, "primary_monotone")
    with pytest.raises(subject.SelectedLayerTrainingError):
        subject.validate_initialization_evidence(rows[:-1], "primary_monotone")


def test_fp16_runtime_requires_phi_fp32_execution() -> None:
    model = SimpleNamespace(parameters=lambda: [torch.nn.Parameter(torch.ones(1))])
    calls = []

    class NativeRuntime:
        def __init__(
            self,
            actual_torch: object,
            transformers: object,
            rendering: object,
            manifest: object,
            alias: str,
            device: str,
        ) -> None:
            calls.append((actual_torch, transformers, rendering, manifest, alias, device))
            self.alias = alias
            self.model = model

    roster = SimpleNamespace(NativeRuntime=NativeRuntime, _final_cleanup=lambda *_args: None)
    manifest = {"models": {"phi3": {}}}
    assert subject.build_fp16_runtime(
        manifest, torch=torch, transformers="transformers", rendering="rendering",
        roster=roster,
    ).alias == "phi3"
    assert calls == [(torch, "transformers", "rendering", manifest, "phi3", "cuda:0")]


def test_fp16_runtime_partial_constructor_failure_cleans_and_preserves_primary() -> None:
    cleaned = []

    class NativeRuntime:
        def __init__(self, *_args: object) -> None:
            self.model = object()
            raise RuntimeError("primary")

    def cleanup(_torch: object, runtime: object) -> None:
        assert getattr(runtime, "trace") == []
        assert getattr(runtime, "model") is not None
        cleaned.append(True)

    roster = SimpleNamespace(NativeRuntime=NativeRuntime, _final_cleanup=cleanup)
    with pytest.raises(RuntimeError, match="primary"):
        subject.build_fp16_runtime(
            {"models": {"phi3": {}}}, torch=torch, transformers=object(),
            rendering=object(), roster=roster,
        )
    assert cleaned == [True]


def test_fp16_runtime_postcondition_failure_also_cleans() -> None:
    cleaned = []

    class NativeRuntime:
        def __init__(self, *_args: object) -> None:
            self.alias = "foreign"
            self.model = SimpleNamespace(
                parameters=lambda: [torch.nn.Parameter(torch.ones(1))]
            )

    roster = SimpleNamespace(
        NativeRuntime=NativeRuntime,
        _final_cleanup=lambda _torch, runtime: cleaned.append(runtime.alias),
    )
    with pytest.raises(subject.SelectedLayerTrainingError, match="architecture"):
        subject.build_fp16_runtime(
            {"models": {"phi3": {}}}, torch=torch, transformers=object(),
            rendering=object(), roster=roster,
        )
    assert cleaned == ["foreign"]


def test_fp16_runtime_wrong_dtype_postcondition_also_cleans() -> None:
    cleaned = []

    class NativeRuntime:
        def __init__(self, *_args: object) -> None:
            self.alias = "phi3"
            self.model = SimpleNamespace(
                parameters=lambda: [torch.nn.Parameter(torch.ones(1, dtype=torch.float16))]
            )

    roster = SimpleNamespace(
        NativeRuntime=NativeRuntime,
        _final_cleanup=lambda _torch, runtime: cleaned.append(runtime.alias),
    )
    with pytest.raises(subject.SelectedLayerTrainingError, match="execution domain"):
        subject.build_fp16_runtime(
            {"models": {"phi3": {}}}, torch=torch, transformers=object(),
            rendering=object(), roster=roster,
        )
    assert cleaned == ["phi3"]


def test_unknown_mapping_is_rejected() -> None:
    with pytest.raises(subject.SelectedLayerTrainingError, match="unknown"):
        subject.mapping_for("foreign")
