from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "cache_error_metrics_under_test", HERE / "cache_error_metrics.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arrays() -> tuple[np.ndarray, np.ndarray]:
    native = np.zeros((40, 2, 2048), dtype=np.float32)
    native[:, 1, :] = 2.0
    mapped = native.copy()
    mapped[:, :, :1024] += 1.0
    mapped[:, :, 1024:] += 2.0
    return mapped, native


def test_exact_hand_computable_sse_sst_and_component_order() -> None:
    module = load()
    mapped, native = arrays()
    rows = module.compute_case_metrics(mapped, native)

    assert len(rows) == 80
    assert [(row["layer"], row["component"]) for row in rows[:4]] == [
        (0, "key"),
        (0, "value"),
        (1, "key"),
        (1, "value"),
    ]
    assert rows[0] == {
        "layer": 0,
        "component": "key",
        "sse": 2048.0,
        "sst": 2048.0,
        "normalized_error": 1.0,
    }
    assert rows[1] == {
        "layer": 0,
        "component": "value",
        "sse": 8192.0,
        "sst": 2048.0,
        "normalized_error": 4.0,
    }
    assert rows[-1]["layer"] == 39
    assert rows[-1]["component"] == "value"


def test_numpy_kernel_matches_scalar_left_to_right_reference() -> None:
    module = load()
    mapped, native = arrays()
    native[:, 0, :] = np.arange(2048, dtype=np.float32) / 1024.0
    native[:, 1, :] = native[:, 0, :] + 0.25
    mapped = native.copy()
    mapped[:, 0, :] += 0.125
    rows = module.compute_case_metrics(mapped, native)

    wanted_native = native[0, :, :1024].astype(np.float64)
    means = []
    for coordinate in range(1024):
        total = 0.0
        for token in range(2):
            total += float(wanted_native[token, coordinate])
        means.append(total / 2)
    expected_sse = 0.0
    expected_sst = 0.0
    for token in range(2):
        for coordinate in range(1024):
            residual = float(mapped[0, token, coordinate]) - float(
                native[0, token, coordinate]
            )
            centered = float(native[0, token, coordinate]) - means[coordinate]
            expected_sse += residual * residual
            expected_sst += centered * centered
    assert rows[0]["sse"] == expected_sse
    assert rows[0]["sst"] == expected_sst


def test_tiny_torch_cpu_input_is_supported_without_mutation() -> None:
    torch = pytest.importorskip("torch")
    module = load()
    mapped_array, native_array = arrays()
    mapped = torch.from_numpy(mapped_array)
    native = torch.from_numpy(native_array)
    mapped_before = mapped.clone()
    native_before = native.clone()

    rows = module.compute_case_metrics(mapped, native)

    assert rows[0]["normalized_error"] == 1.0
    assert rows[1]["normalized_error"] == 4.0
    assert torch.equal(mapped, mapped_before)
    assert torch.equal(native, native_before)


@pytest.mark.parametrize("failure", ["shape", "nan", "zero_variance", "dtype"])
def test_rejects_invalid_metric_inputs(failure: str) -> None:
    module = load()
    mapped, native = arrays()
    if failure == "shape":
        mapped = mapped[:, :, :-1]
    elif failure == "nan":
        mapped[7, 1, 33] = np.nan
    elif failure == "zero_variance":
        native[12, :, :1024] = 3.0
    else:
        mapped = mapped.astype(np.float64)
    with pytest.raises(module.CacheErrorMetricError):
        module.compute_case_metrics(mapped, native)


def metric_rows(error: float, sst: float) -> list[dict[str, Any]]:
    return [
        {
            "layer": layer,
            "component": component,
            "sse": error * sst,
            "sst": sst,
            "normalized_error": error,
        }
        for layer in range(40)
        for component in ("key", "value")
    ]


def test_e64_summary_uses_paired_deltas_and_pooled_denominators() -> None:
    module = load()
    case_order = [f"case-{index:02d}" for index in range(64)]
    bucket_by_case = {
        case: "approximately-256" if index < 32 else "approximately-512"
        for index, case in enumerate(case_order)
    }
    metrics: dict[str, dict[str, list[dict[str, Any]]]] = {
        module.ENDPOINTS[0]: {},
        module.ENDPOINTS[1]: {},
    }
    for index, case in enumerate(case_order):
        metrics[module.ENDPOINTS[0]][case] = metric_rows(1.0, 2.0)
        direct_error = 0.5 if index % 32 < 20 else 1.5
        direct_sst = 2.0 if index % 32 < 16 else 4.0
        metrics[module.ENDPOINTS[1]][case] = metric_rows(direct_error, direct_sst)

    summary = module.summarize_e64(case_order, bucket_by_case, metrics)
    assert summary["metric_rows"] == 10240
    assert summary["ranking_performed"] is False
    first = summary["buckets"]["approximately-256"][0]
    assert first["mean_direct_minus_control"] == -0.125
    assert first["strict_direct_improvements"] == 20
    assert first["endpoints"][module.ENDPOINTS[0]]["pooled_sse_over_sst"] == 1.0
    assert first["endpoints"][module.ENDPOINTS[1]]["pooled_sse_over_sst"] == 1.0


def test_e64_summary_rejects_missing_layer_and_duplicate_case() -> None:
    module = load()
    case_order = [f"case-{index:02d}" for index in range(64)]
    bucket_by_case = {
        case: "approximately-256" if index < 32 else "approximately-512"
        for index, case in enumerate(case_order)
    }
    metrics = {
        endpoint: {case: metric_rows(1.0, 2.0) for case in case_order}
        for endpoint in module.ENDPOINTS
    }
    metrics[module.ENDPOINTS[1]][case_order[0]].pop()
    with pytest.raises(module.CacheErrorMetricError):
        module.summarize_e64(case_order, bucket_by_case, metrics)
    with pytest.raises(module.CacheErrorMetricError):
        module.summarize_e64(case_order[:-1] + [case_order[0]], bucket_by_case, metrics)


@pytest.mark.parametrize("bad_value", ["1.0", 1e308])
def test_e64_summary_rejects_numeric_strings_and_aggregate_overflow(
    bad_value: Any,
) -> None:
    module = load()
    case_order = [f"case-{index:02d}" for index in range(64)]
    bucket_by_case = {
        case: "approximately-256" if index < 32 else "approximately-512"
        for index, case in enumerate(case_order)
    }
    metrics = {
        endpoint: {case: metric_rows(1.0, 2.0) for case in case_order}
        for endpoint in module.ENDPOINTS
    }
    if isinstance(bad_value, str):
        metrics[module.ENDPOINTS[0]][case_order[0]][0]["sse"] = bad_value
    else:
        for case in case_order:
            metrics[module.ENDPOINTS[0]][case][0] = {
                "layer": 0,
                "component": "key",
                "sse": bad_value,
                "sst": bad_value,
                "normalized_error": 1.0,
            }
    with pytest.raises(module.CacheErrorMetricError):
        module.summarize_e64(case_order, bucket_by_case, metrics)
