#!/usr/bin/env python3
"""Additive CUDA hook boundary around the frozen scientific stage implementation."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Iterator, Mapping

import cuda_device


class CudaStageError(RuntimeError):
    pass


def _code_sha256(value: Any) -> str:
    code = getattr(value, "__code__", None)
    if code is None:
        raise CudaStageError("frozen scientific function lacks Python code")
    return hashlib.sha256(code.co_code).hexdigest()


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(dict(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _frozen_module(name: str) -> ModuleType:
    value = sys.modules.get(name)
    if not isinstance(value, ModuleType):
        raise CudaStageError(f"frozen module is not loaded: {name}")
    return value


def _assert_plan(plan: Mapping[str, Any]) -> None:
    expected = {
        "device": "cuda:0",
        "source_dtype": "float16",
        "recipient_checkpoint_load_dtype": "float16",
        "recipient_execution_dtype": "float32",
        "adapter_dtype": "float32",
        "attention": "eager",
        "max_new_tokens": 32,
    }
    for key, value in expected.items():
        if plan.get(key) != value:
            raise CudaStageError(f"CUDA stage setting changed: {key}")


@contextmanager
def _scoped_frozen_hooks(
    plan: Mapping[str, Any], output: Path, core: Mapping[str, Any], stage: str
) -> Iterator[tuple[ModuleType, dict[str, str]]]:
    frozen = _frozen_module("runtime_stages")
    cache_tools = _frozen_module("runtime_cache")
    required = ("run_source", "run_recipient", "run_stage", "_new_runtime", "_cleanup", "_memory")
    if any(not callable(getattr(frozen, name, None)) for name in required):
        raise CudaStageError("frozen stage API changed")
    scientific = {name: _code_sha256(getattr(frozen, name)) for name in ("run_source", "run_recipient")}
    originals = {name: getattr(frozen, name) for name in ("_new_runtime", "_cleanup", "_memory")}
    frozen_cache_class = getattr(cache_tools, "CacheArtifact")
    fp32_cache_class = cuda_device.float32_cache_artifact_class(cache_tools)

    def new_runtime(
        received_plan: Mapping[str, Any], received_core: Mapping[str, Any],
        received_output: Path, received_stage: str,
    ) -> Any:
        if received_plan is not plan or received_core is not core or Path(received_output) != output or received_stage != stage:
            raise CudaStageError("frozen stage passed unexpected runtime-factory arguments")
        return cuda_device.build_runtime(plan, core, output, stage)

    def cleanup_device(_device: Any) -> None:
        cuda_device.cleanup(plan, output, stage, final=False)

    def memory(
        received_output: Path, received_stage: str, event: str, device: Any, **fields: Any
    ) -> None:
        if Path(received_output) != output or received_stage != stage:
            raise CudaStageError("frozen stage passed unexpected memory arguments")
        cuda_device.record_memory(plan, output, stage, event, device, **fields)

    cuda_device.cache_dtype_only_ast_proof(cache_tools, fp32_cache_class)
    setattr(frozen, "_new_runtime", new_runtime)
    setattr(frozen, "_cleanup", cleanup_device)
    setattr(frozen, "_memory", memory)
    setattr(cache_tools, "CacheArtifact", fp32_cache_class)
    try:
        with cuda_device.wrap_adapter_loader(plan, core["mesh_campaign"], output):
            yield frozen, scientific
    finally:
        setattr(frozen, "_new_runtime", originals["_new_runtime"])
        setattr(frozen, "_cleanup", originals["_cleanup"])
        setattr(frozen, "_memory", originals["_memory"])
        setattr(cache_tools, "CacheArtifact", frozen_cache_class)
        if any(getattr(frozen, name) is not value for name, value in originals.items()):
            raise CudaStageError("frozen stage hooks were not restored")
        if getattr(cache_tools, "CacheArtifact") is not frozen_cache_class:
            raise CudaStageError("frozen cache class was not restored")


def _tensor_free(value: Any) -> bool:
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        return False
    if isinstance(value, Mapping):
        return all(_tensor_free(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_tensor_free(item) for item in value)
    return True


def run_stage(
    stage: str,
    output: Path,
    plan: dict[str, Any],
    core: dict[str, Any],
    bundle: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> dict[str, Any]:
    """Run one frozen scientific stage under the reviewed CUDA execution hooks."""
    if stage not in {"source", "recipient"}:
        raise CudaStageError("unknown CUDA stage")
    _assert_plan(plan)
    output = Path(output)
    controls = cuda_device.configure_torch(plan)
    result: dict[str, Any] | None = None
    scientific: dict[str, str] = {}
    try:
        with _scoped_frozen_hooks(plan, output, core, stage) as (frozen, scientific):
            produced = getattr(frozen, "run_stage")(stage, output, plan, core, bundle)
            if not isinstance(produced, dict) or not _tensor_free(produced):
                raise CudaStageError("frozen stage returned invalid or tensor-retaining evidence")
            result = produced
    except BaseException:
        cuda_device.cleanup(plan, output, stage, final=False)
        raise
    if result is None:
        raise CudaStageError("frozen stage produced no result")
    _write_new(output / "scientific-stage-result.json", result)
    cleanup = cuda_device.cleanup(plan, output, stage, final=True)
    evidence = {
        "schema": "counterfactual-cuda-stage-boundary/v1",
        "stage": stage,
        "plan_sha256": plan["plan_sha256"],
        "frozen_scientific_code_sha256": scientific,
        "precision_controls": controls,
        "final_cleanup": cleanup,
        "cache_artifact_runtime_dtype": "torch.float32" if stage == "recipient" else "unused",
        "historical_tokenization_cache_dtype": "float16",
        "quality_certified": False,
        "promotion_allowed": False,
    }
    _write_new(output / "cuda-stage-boundary.json", evidence)
    return {**result, "cuda_stage_boundary": str((output / "cuda-stage-boundary.json").resolve())}


__all__ = ["run_stage"]
