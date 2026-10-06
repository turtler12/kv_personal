from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
E = HERE.parent / "qwen-granite-direct-map-quality-v1" / "evaluation-v1"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "project_resources_under_test", HERE / "project_resources.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(relative: str) -> dict[str, Any]:
    value = json.loads((E / relative).read_text())
    assert isinstance(value, dict)
    return value


def actual_inputs() -> dict[str, Any]:
    config = read("protocol-gh200-v1.json")
    acceptance = read("evaluation-independent-acceptance-v1.json")
    comparison = read("comparison-v1.json")
    review = read("comparison-independent-review-v1.json")
    result = read("retrieved-evaluation-v1/run-v1/result.json")
    resources = [
        json.loads(row)
        for row in (E / "retrieved-evaluation-v1/run-v1/resources.jsonl")
        .read_text()
        .splitlines()
        if row
    ]
    return {
        "config": config,
        "config_binding": acceptance["config"],
        "data": read("upload-v1/data.json"),
        "data_binding": config["data"],
        "acceptance": acceptance,
        "acceptance_binding": review["evaluation_acceptance"],
        "comparison": comparison,
        "comparison_binding": review["comparison"],
        "comparison_review": review,
        "result": result,
        "result_binding": acceptance["result"],
        "native_manifest": read(
            "retrieved-evaluation-v1/run-v1/native/references.json"
        ),
        "native_manifest_binding": result["native_references"],
        "resources": resources,
        "resources_binding": result["resources"],
    }


def test_actual_accepted_e64_projection_fits_existing_caps() -> None:
    module = load()
    projection = module.project_resources(**actual_inputs())

    assert projection["cases"] == 64
    assert projection["metric_rows"] == 10240
    assert projection["maximum_granite_prefix_tokens"] == 711
    assert projection["granite_prefix_tokens_total"] == 31242
    assert projection["maximum_qwen_prefix_tokens"] == 643
    assert projection["qwen_prefix_tokens_total"] == 26127
    assert projection["historical_tensor_files_hashed"] == 0
    assert projection["tensor_files_created"] == 0
    assert projection["fp64_accumulator_bytes_maximum"] == (
        711 * 1024 * 3 * 8 + 1024 * 8 + 40 * 2 * 3 * 8 + 8 * 256
    )
    assert (
        projection["metric_row_serialized_bytes_maximum"]
        <= projection["metric_row_projected_bytes_maximum"]
        == 1024
    )
    assert (
        projection["projected_maxima"]["peak_reserved_bytes"]
        < projection["caps"]["allocator_limit_bytes"]
    )
    assert (
        projection["projected_maxima"]["process_gpu_bytes"]
        < projection["caps"]["process_ceiling_bytes"]
    )


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        (("comparison", "classification"), "DIRECT_MAP_SUPPORTED"),
        (("acceptance", "strict_zero_cleanup"), False),
        (
            (
                "data",
                "validation_cases",
                0,
                "render_checks",
                "granite",
                "prefix_tokens",
            ),
            712,
        ),
        (("native_manifest", "records", 0, "shape"), [40, 300, 2048]),
        (("config", "cuda", "allocator_limit_bytes"), 1),
    ],
)
def test_projection_rejects_changed_prerequisite_or_bound(
    path: tuple[Any, ...], replacement: Any
) -> None:
    module = load()
    inputs = copy.deepcopy(actual_inputs())
    target = inputs
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = replacement
    with pytest.raises(module.ResourceProjectionError):
        module.project_resources(**inputs)


def test_projection_rejects_reference_binding_replacement() -> None:
    module = load()
    inputs = actual_inputs()
    inputs["native_manifest_binding"] = {
        **inputs["native_manifest_binding"],
        "sha256": "0" * 64,
    }
    with pytest.raises(module.ResourceProjectionError):
        module.project_resources(**inputs)
