from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
import torch


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
SOLVER = RESULTS / "qwen-granite-generalization-v1/upload-v1/selected_layer_training.py"
MAP_BINDING = (
    RESULTS / "qwen-granite-direct-map-quality-v1/training-v1/"
    "direct_map_initialization.py"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "fresh_exact_map_initializer", HERE / "exact_map_initializer.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = _load()


class TinyAdapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("selected", torch.zeros(40, dtype=torch.int64))
        self.encoder = torch.nn.Parameter(torch.randn(40, 4, 2) / 4)
        self.decoder = torch.nn.Parameter(torch.zeros(40, 2, 3))
        self.x_mean = torch.nn.Parameter(torch.zeros(40, 1, 4))
        self.x_scale = torch.nn.Parameter(torch.ones(40, 1, 4))
        self.y_mean = torch.nn.Parameter(torch.zeros(40, 1, 3))
        self.y_scale = torch.nn.Parameter(torch.ones(40, 1, 3))
        self.bias = torch.nn.Parameter(torch.randn(40, 3))


def _captures() -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(17)
    captures = []
    for tokens in (3, 4):
        captures.append(
            {
                "source": torch.randn(36, tokens, 2, generator=generator),
                "target": torch.randn(40, tokens, 3, generator=generator),
            }
        )
    return captures


@pytest.fixture
def cpu_cuda_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    original_to = cast(Any, torch.Tensor.to)

    def redirected_to(value: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        changed_args = args
        changed_kwargs = dict(kwargs)
        if args and args[0] == "cuda:0":
            changed_args = ("cpu", *args[1:])
        if changed_kwargs.get("device") == "cuda:0":
            changed_kwargs["device"] = "cpu"
        return original_to(value, *changed_args, **changed_kwargs)

    monkeypatch.setattr(torch.Tensor, "to", redirected_to)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def _adapter(arm: str, route: tuple[int, ...]) -> TinyAdapter:
    adapter_class = subject.exact_mapped_adapter_class(
        TinyAdapter, arm=arm, route=route, torch=torch
    )
    return adapter_class()


def test_accepted_source_bytes_and_exact_route_bindings_are_frozen() -> None:
    assert SOLVER.is_file() and MAP_BINDING.is_file()
    assert hashlib.sha256(SOLVER.read_bytes()).hexdigest() == (
        "a93dc942903284e0bd0f36b02ee236f57ecaa68d7e8408d653d55f2edb2d55aa"
    )
    assert hashlib.sha256(MAP_BINDING.read_bytes()).hexdigest() == (
        "895a78ff7edee430a6bb16da7736049efec536e5c9d17a6fb5b657532a1295a6"
    )
    assert subject.canonical(list(subject.NORMALIZED_DEPTH)) == (
        "b86162795edf2ca903da3fbcd42915b2d9349868b98d3a82e1a8e72a0e8a9da4"
    )
    assert subject.canonical(list(subject.EVALUATED_DIRECT)) == (
        "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"
    )
    assert subject.EVALUATED_DIRECT[0] == 0
    assert subject.HISTORICAL_PRIMARY_MONOTONE != subject.EVALUATED_DIRECT


@pytest.mark.parametrize(
    ("arm", "route"),
    [
        ("primary_monotone", subject.HISTORICAL_PRIMARY_MONOTONE),
        (subject.DIRECT_ARM, subject.HISTORICAL_PRIMARY_MONOTONE),
        ("unknown", subject.EVALUATED_DIRECT),
        (subject.DIRECT_ARM, (*subject.EVALUATED_DIRECT[:-1], 34)),
        (subject.DIRECT_ARM, (*subject.EVALUATED_DIRECT[:-1], True)),
        (subject.DIRECT_ARM, "0,4,7"),
    ],
)
def test_route_label_and_entry_drift_is_rejected(arm: str, route: Any) -> None:
    with pytest.raises(subject.ExactMapInitializerError):
        subject.exact_mapped_adapter_class(
            TinyAdapter, arm=arm, route=route, torch=torch
        )


def test_independent_construction_changes_only_selected() -> None:
    torch.manual_seed(2026100222)
    normalized = _adapter(subject.NORMALIZED_ARM, subject.NORMALIZED_DEPTH)
    torch.manual_seed(2026100222)
    direct = _adapter(subject.DIRECT_ARM, subject.EVALUATED_DIRECT)
    normalized_state = normalized.state_dict()
    direct_state = direct.state_dict()
    assert normalized_state.keys() == direct_state.keys()
    assert [
        name
        for name in normalized_state
        if not torch.equal(normalized_state[name], direct_state[name])
    ] == ["selected"]
    assert normalized.selected.dtype == direct.selected.dtype == torch.int64
    assert normalized.selected.device.type == direct.selected.device.type == "cpu"
    assert tuple(cast(Any, normalized.selected).tolist()) == subject.NORMALIZED_DEPTH
    assert tuple(cast(Any, direct.selected).tolist()) == subject.EVALUATED_DIRECT
    assert direct._selected_layer_sha256 == subject.EVALUATED_DIRECT_SHA256


@pytest.mark.parametrize(
    ("arm", "route"),
    [
        (subject.NORMALIZED_ARM, subject.NORMALIZED_DEPTH),
        (subject.DIRECT_ARM, subject.EVALUATED_DIRECT),
    ],
)
def test_all_40_layers_run_with_exact_cpu_reference(
    arm: str,
    route: tuple[int, ...],
    cpu_cuda_redirect: None,
) -> None:
    assert not torch.cuda.is_initialized()
    torch.manual_seed(4)
    adapter = _adapter(arm, route)
    captures = _captures()
    encoder = adapter.encoder.detach().clone()

    source_layer = route[1]
    xs = [
        torch.cat((row["source"][source_layer], row["source"][0]), -1)
        for row in captures
    ]
    ys = [row["target"][1] for row in captures]
    x, y = torch.cat(xs).float(), torch.cat(ys).float()
    expected_x_mean = x.mean(0, keepdim=True)
    expected_y_mean = y.mean(0, keepdim=True)
    expected_x_scale = x.std(0, keepdim=True).clamp_min(0.01)
    expected_y_scale = y.std(0, keepdim=True).clamp_min(0.01)
    x = (x - expected_x_mean) / expected_x_scale
    y = (y - expected_y_mean) / expected_y_scale
    latent = x @ encoder[1]
    gram = latent.T @ latent
    gram.diagonal().add_(subject.RIDGE * int(x.shape[0]))
    expected_decoder = torch.linalg.solve(
        gram.to(torch.float64), (latent.T @ y).to(torch.float64)
    ).to(torch.float32)

    reports, evidence = subject.initialize_exact_mapped_cuda_fp64(
        adapter,
        captures,
        arm=arm,
        route=route,
        torch=torch,
    )

    assert len(reports) == len(evidence) == 40
    assert [row["layer"] for row in evidence] == list(range(40))
    assert [row["source_layer"] for row in evidence] == list(route)
    assert {row["arm"] for row in evidence} == {arm}
    assert {row["mapping_sha256"] for row in evidence} == {
        subject.canonical(list(route))
    }
    assert all(row["finite"] is True for row in evidence)
    assert torch.equal(adapter.x_mean[1], expected_x_mean)
    assert torch.equal(adapter.x_scale[1], expected_x_scale)
    assert torch.equal(adapter.y_mean[1], expected_y_mean)
    assert torch.equal(adapter.y_scale[1], expected_y_scale)
    assert torch.equal(adapter.decoder[1], expected_decoder)
    assert tuple(cast(Any, adapter.selected).tolist()) == route
    assert not torch.cuda.is_initialized()


def test_route_and_selected_are_rechecked_between_layers(
    cpu_cuda_redirect: None,
) -> None:
    route = list(subject.EVALUATED_DIRECT)
    adapter = _adapter(subject.DIRECT_ARM, tuple(route))

    def mutate_route(row: dict[str, Any]) -> None:
        if row["layer"] == 0:
            route[1] = 5

    with pytest.raises(subject.ExactMapInitializerError, match="route"):
        subject.initialize_exact_mapped_cuda_fp64(
            adapter,
            _captures(),
            arm=subject.DIRECT_ARM,
            route=route,
            torch=torch,
            evidence_sink=mutate_route,
        )

    adapter = _adapter(subject.DIRECT_ARM, subject.EVALUATED_DIRECT)

    def mutate_selected(row: dict[str, Any]) -> None:
        if row["layer"] == 0:
            cast(Any, adapter.selected)[1] = 5

    with pytest.raises(subject.ExactMapInitializerError, match="selected"):
        subject.initialize_exact_mapped_cuda_fp64(
            adapter,
            _captures(),
            arm=subject.DIRECT_ARM,
            route=subject.EVALUATED_DIRECT,
            torch=torch,
            evidence_sink=mutate_selected,
        )


def test_drop_in_ridge_class_records_exact_diagnostics(
    cpu_cuda_redirect: None,
) -> None:
    diagnostics: dict[str, Any] = {}
    emitted: list[dict[str, Any]] = []
    adapter_class = subject.exact_mapped_ridge_adapter_class(
        TinyAdapter,
        arm=subject.DIRECT_ARM,
        route=subject.EVALUATED_DIRECT,
        torch=torch,
        diagnostics_sink=diagnostics,
        evidence_sink=emitted.append,
    )
    adapter = adapter_class()
    reports = adapter.initialize(_captures())
    assert len(reports) == len(emitted) == len(diagnostics["layers"]) == 40
    assert diagnostics["reports"] == reports
    assert diagnostics["arm"] == subject.DIRECT_ARM
    assert diagnostics["mapping_sha256"] == subject.EVALUATED_DIRECT_SHA256
    assert len(diagnostics["pre_initialize_parameters"]) == len(
        diagnostics["post_initialize_parameters"]
    )


@pytest.mark.parametrize("failure", ["empty", "unaligned", "nonfinite"])
def test_capture_failures_are_rejected(failure: str, cpu_cuda_redirect: None) -> None:
    adapter = _adapter(subject.NORMALIZED_ARM, subject.NORMALIZED_DEPTH)
    captures = _captures()
    if failure == "empty":
        captures = []
    elif failure == "unaligned":
        captures[0]["target"] = captures[0]["target"][:, :-1]
    else:
        captures[0]["source"][0, 0, 0] = float("nan")
    with pytest.raises(subject.ExactMapInitializerError):
        subject.initialize_exact_mapped_cuda_fp64(
            adapter,
            captures,
            arm=subject.NORMALIZED_ARM,
            route=subject.NORMALIZED_DEPTH,
            torch=torch,
        )


@pytest.mark.parametrize(("ridge", "maximum_tokens"), [(0.02, 16_384), (0.01, 16_383)])
def test_solver_configuration_is_exact(
    ridge: float, maximum_tokens: int, cpu_cuda_redirect: None
) -> None:
    adapter = _adapter(subject.NORMALIZED_ARM, subject.NORMALIZED_DEPTH)
    with pytest.raises(subject.ExactMapInitializerError, match="configuration"):
        subject.initialize_exact_mapped_cuda_fp64(
            adapter,
            _captures(),
            arm=subject.NORMALIZED_ARM,
            route=subject.NORMALIZED_DEPTH,
            torch=torch,
            ridge=ridge,
            maximum_tokens=maximum_tokens,
        )


def test_evidence_validator_rejects_rebinding(cpu_cuda_redirect: None) -> None:
    adapter = _adapter(subject.NORMALIZED_ARM, subject.NORMALIZED_DEPTH)
    _, rows = subject.initialize_exact_mapped_cuda_fp64(
        adapter,
        _captures(),
        arm=subject.NORMALIZED_ARM,
        route=subject.NORMALIZED_DEPTH,
        torch=torch,
    )
    changed = copy.deepcopy(rows)
    changed[2]["source_layer"] += 1
    with pytest.raises(subject.ExactMapInitializerError, match="evidence"):
        subject.validate_exact_initialization_evidence(
            changed, arm=subject.NORMALIZED_ARM, route=subject.NORMALIZED_DEPTH
        )
