from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cuda_device = _load("cuda_device", HERE / "cuda_device.py")
cuda_stages = _load("cuda_stages", HERE / "cuda_stages.py")


def _plan() -> dict[str, Any]:
    return {
        "device": "cuda:0", "source_dtype": "float16", "recipient_checkpoint_load_dtype": "float16",
        "recipient_execution_dtype": "float32", "adapter_dtype": "float32", "attention": "eager",
        "max_new_tokens": 32, "plan_sha256": "a" * 64,
    }


def _modules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, fail: bool = False) -> tuple[ModuleType, ModuleType, dict[str, Any]]:
    frozen = ModuleType("runtime_stages")
    calls: dict[str, Any] = {}

    def run_source(*_args: Any) -> dict[str, Any]:
        return {}

    def run_recipient(*_args: Any) -> dict[str, Any]:
        return {}

    def original_new(*_args: Any) -> None:
        return None

    def original_cleanup(*_args: Any) -> None:
        return None

    def original_memory(*_args: Any, **_kwargs: Any) -> None:
        return None

    def forbidden_runtime_manifest(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("frozen MPS runtime manifest validator must be unreachable")

    def run_stage(stage: str, output: Path, plan: dict[str, Any], core: dict[str, Any], bundle: Any) -> dict[str, Any]:
        calls["runtime"] = getattr(frozen, "_new_runtime")(plan, core, output, stage)
        getattr(frozen, "_memory")(output, stage, "case_complete", "cuda:0", case_id="case")
        if fail:
            raise RuntimeError("synthetic stage failure")
        return {"physical_rows": 384}

    setattr(frozen, "run_source", run_source)
    setattr(frozen, "run_recipient", run_recipient)
    setattr(frozen, "run_stage", run_stage)
    setattr(frozen, "_new_runtime", original_new)
    setattr(frozen, "_cleanup", original_cleanup)
    setattr(frozen, "_memory", original_memory)
    setattr(frozen, "_runtime_manifest", forbidden_runtime_manifest)
    cache = ModuleType("runtime_cache")

    class FrozenCache:
        pass

    setattr(cache, "CacheArtifact", FrozenCache)
    monkeypatch.setitem(sys.modules, "runtime_stages", frozen)
    monkeypatch.setitem(sys.modules, "runtime_cache", cache)
    monkeypatch.setattr(cuda_device, "configure_torch", lambda _plan: {"deterministic": True})
    monkeypatch.setattr(cuda_device, "build_runtime", lambda *_args: "runtime")
    monkeypatch.setattr(cuda_device, "record_memory", lambda *_args, **_kwargs: calls.setdefault("memory", True))
    cleanup_calls: list[bool] = []
    monkeypatch.setattr(cuda_device, "cleanup", lambda *_args, final, **_kwargs: cleanup_calls.append(final) or {"strict_zero_required": final})
    monkeypatch.setattr(cuda_device, "float32_cache_artifact_class", lambda base: type("Float32Cache", (base.CacheArtifact,), {}))
    monkeypatch.setattr(cuda_device, "cache_dtype_only_ast_proof", lambda *_args: {"constructor": True, "descriptor": True})

    class LoaderContext:
        def __enter__(self) -> None:
            calls["adapter_enter"] = True

        def __exit__(self, *_args: Any) -> None:
            calls["adapter_exit"] = True

    monkeypatch.setattr(cuda_device, "wrap_adapter_loader", lambda *_args: LoaderContext())
    calls["cleanup_calls"] = cleanup_calls
    calls["originals"] = (original_new, original_cleanup, original_memory, FrozenCache)
    return frozen, cache, calls


def test_stage_executes_frozen_function_and_restores_all_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frozen, cache, calls = _modules(monkeypatch, tmp_path)
    result = cuda_stages.run_stage("recipient", tmp_path, _plan(), {"mesh_campaign": SimpleNamespace()}, ({}, {}, {}))
    assert result["physical_rows"] == 384
    assert calls["runtime"] == "runtime"
    assert calls["memory"] is True
    assert calls["adapter_enter"] is True and calls["adapter_exit"] is True
    assert calls["cleanup_calls"] == [True]
    original_new, original_cleanup, original_memory, original_cache = calls["originals"]
    assert tuple(getattr(frozen, name) for name in ("_new_runtime", "_cleanup", "_memory")) + (getattr(cache, "CacheArtifact"),) == (original_new, original_cleanup, original_memory, original_cache)
    assert (tmp_path / "cuda-stage-boundary.json").is_file()
    assert (tmp_path / "scientific-stage-result.json").is_file()


def test_failure_restores_hooks_and_uses_nonfinal_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frozen, cache, calls = _modules(monkeypatch, tmp_path, fail=True)
    with pytest.raises(RuntimeError, match="synthetic"):
        cuda_stages.run_stage("source", tmp_path, _plan(), {"mesh_campaign": SimpleNamespace()}, ({}, {}, {}))
    assert calls["cleanup_calls"] == [False]
    original_new, original_cleanup, original_memory, original_cache = calls["originals"]
    assert tuple(getattr(frozen, name) for name in ("_new_runtime", "_cleanup", "_memory")) + (getattr(cache, "CacheArtifact"),) == (original_new, original_cleanup, original_memory, original_cache)


def test_plan_contract_rejects_dtype_or_inventory_changes() -> None:
    plan = _plan()
    plan["recipient_execution_dtype"] = "float16"
    with pytest.raises(cuda_stages.CudaStageError, match="recipient_execution_dtype"):
        cuda_stages._assert_plan(plan)
