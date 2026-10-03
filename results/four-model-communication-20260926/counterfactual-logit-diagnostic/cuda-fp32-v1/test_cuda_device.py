from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cuda_device = _load("cuda_device", HERE / "cuda_device.py")
runtime_cache = _load("runtime_cache", PARENT / "runtime_cache.py")


def _provenance() -> dict[str, Any]:
    h = "1" * 64
    return {
        "case_id": "case",
        "variant": "original",
        "kind": "split_native",
        "target_identity": runtime_cache.TARGET_IDENTITY,
        "geometry_sha256": h,
        "prefix_ids_sha256": h,
        "derivation": {"method": "native-prefill-kv", "model_artifacts_sha256": h},
    }


def test_float32_cache_is_dtype_only_subclass_and_preserves_prefix() -> None:
    cls = cuda_device.float32_cache_artifact_class(runtime_cache)
    assert issubclass(cls, runtime_cache.CacheArtifact)
    assert cls.new_cache is runtime_cache.CacheArtifact.new_cache
    assert cls.verify_instance_prefix is runtime_cache.CacheArtifact.verify_instance_prefix
    assert cls.evidence is runtime_cache.CacheArtifact.evidence
    assert cuda_device.cache_dtype_only_ast_proof(runtime_cache, cls) == {"constructor": True, "descriptor": True}
    pairs = [(torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4), torch.ones((1, 2, 3, 4), dtype=torch.float32))]
    artifact = cls.from_pairs(pairs, provenance=_provenance(), artifact_id="fp32")
    assert artifact.descriptor["dtype"] == "torch.float32"
    fresh_id, cache = artifact.new_cache()
    before = artifact.cache_snapshot(cache)
    cache.update(torch.zeros((1, 2, 1, 4)), torch.zeros((1, 2, 1, 4)), 0)
    evidence = artifact.evidence(cache, before)
    assert evidence["fresh_cache_id"] == fresh_id
    assert evidence["sequence_length_before"] == 3
    assert evidence["sequence_length_after"] == 4
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="float32"):
        cls.from_pairs([(pairs[0][0].half(), pairs[0][1].half())], provenance=_provenance())
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="float16"):
        runtime_cache.CacheArtifact.from_pairs(pairs, provenance=_provenance())


def test_environment_is_required_before_torch_import(tmp_path: Path) -> None:
    script = f"""
import importlib.util, json, os
spec=importlib.util.spec_from_file_location('cuda_device', {str(HERE / 'cuda_device.py')!r})
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
plan={{'device':'cuda:0','attention':'eager','cuda':{{'cublas_workspace_config':':4096:8'}}}}
print(json.dumps(m.configure_environment(plan), sort_keys=True))
"""
    environment = {key: value for key, value in dict(**__import__("os").environ).items() if key not in {"CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "CUDA_VISIBLE_DEVICES"}}
    result = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, env=environment)
    configured = json.loads(result.stdout)
    assert configured["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert configured["USE_TF"] == configured["USE_FLAX"] == "0"
    with pytest.raises(cuda_device.CudaRuntimeError, match="before Torch"):
        cuda_device.configure_environment({"device": "cuda:0", "attention": "eager", "cuda": {"cublas_workspace_config": ":4096:8"}})


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.5], dtype=torch.float16), requires_grad=False)
        self.config = SimpleNamespace(model_type="phi3")

    def float(self) -> FakeModel:
        self.weight = torch.nn.Parameter(self.weight.float(), requires_grad=False)
        return self


class OriginalLoader:
    calls: list[dict[str, Any]] = []

    @classmethod
    def from_pretrained(cls, _path: Any, **kwargs: Any) -> FakeModel:
        cls.calls.append(dict(kwargs))
        return FakeModel()


class FakeRuntime:
    def __init__(self, manifest: dict[str, Any], alias: str, device: str, dtype: str, attention: str) -> None:
        self.model = FakeCampaign.AutoModelForCausalLM.from_pretrained(manifest["models"][alias]["path"], dtype=getattr(torch, dtype), attn_implementation=attention, use_safetensors=True)
        self.identity = manifest["models"][alias]["identity"]
        self.geometry = (
            SimpleNamespace(model_type="qwen3", layers=36, kv_heads=8, head_dim=128, rotary_dim=128)
            if alias == "qwen3"
            else SimpleNamespace(model_type="phi3", layers=32, kv_heads=32, head_dim=96, rotary_dim=96)
        )
        self.device = torch.device("cpu")
        self.trace: list[Any] = []
        self.model_artifacts_sha256 = "a" * 64


class FakeCampaign:
    AutoModelForCausalLM: Any = OriginalLoader
    ModelRuntime = FakeRuntime


def _runtime_plan(tmp_path: Path) -> dict[str, Any]:
    qwen_path = tmp_path / "qwen"
    phi_path = tmp_path / "phi"
    for model_path in (qwen_path, phi_path):
        model_path.mkdir()
        (model_path / "config.json").write_text(json.dumps({"torch_dtype": "bfloat16"}))
    manifest = {
        "require_model_integrity": True,
        "maximum_prefix_tokens": 1024,
        "maximum_total_tokens": 2048,
        "models": {
            "qwen3": {"identity": cuda_device.SOURCE_IDENTITY, "path": str(qwen_path)},
            "phi3": {"identity": cuda_device.TARGET_IDENTITY, "path": str(phi_path)},
        },
        "device": "mps", "dtype": "float16",
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    manifest_sha = cuda_device.file_sha256(manifest_path)
    config = {"models": manifest["models"], "arguments": {"manifest": str(manifest_path)}, "manifest_sha256": manifest_sha}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    return {
        "device": "cuda:0", "source_dtype": "float16", "recipient_checkpoint_load_dtype": "float16",
        "recipient_execution_dtype": "float32", "adapter_dtype": "float32", "attention": "eager",
        "plan_sha256": "b" * 64, "bindings": {"checkpoint": {"sha256": "c" * 64}},
        "runtime_views": {
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "config": {"path": str(config_path), "sha256": cuda_device.file_sha256(config_path)},
        },
    }


def test_recipient_loader_uses_fp16_basis_then_fp32_and_restores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    OriginalLoader.calls.clear()
    plan = _runtime_plan(tmp_path)
    observed: list[tuple[torch.dtype, str]] = []
    memory: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(cuda_device, "_floating_domain", lambda _torch, module, dtype, device, _label: observed.append((dtype, device)))
    monkeypatch.setattr(
        cuda_device, "record_memory",
        lambda _plan, _output, stage, event, _device, **fields: memory.append((stage, event, fields)),
    )
    runtime = cuda_device.build_runtime(plan, {"mesh_campaign": FakeCampaign}, tmp_path, "recipient")
    assert FakeCampaign.AutoModelForCausalLM is OriginalLoader
    assert OriginalLoader.calls[-1]["dtype"] == torch.float16
    assert OriginalLoader.calls[-1]["local_files_only"] is True
    assert runtime.model.weight.dtype == torch.float32
    assert observed == [(torch.float16, "cpu"), (torch.float32, "cpu"), (torch.float32, "cuda")]
    evidence = [json.loads(line) for line in (tmp_path / "cuda-runtime-evidence.jsonl").read_text().splitlines()]
    assert evidence[-1]["checkpoint_load_dtype"] == "float16"
    assert evidence[-1]["execution_dtype"] == "float32"
    assert evidence[-1]["checkpoint_storage_dtype"] == "bfloat16"
    assert evidence[-1]["checkpoint_storage_dtype_source"] == "local-model-config:torch_dtype"
    assert evidence[-1]["basis"] == "CPU FP16 conversion of BF16 checkpoint / FP32 execution with FP16-valued coefficients"
    assert evidence[-1]["geometry"] == {
        "model_type": "phi3", "layers": 32, "kv_heads": 32, "head_dim": 96, "rotary_dim": 96,
    }
    assert memory == [("recipient", "model_loaded", {"model": cuda_device.TARGET_IDENTITY})]


def test_source_loader_uses_qwen_fp16_eager_local_only_and_audits_domains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    OriginalLoader.calls.clear()
    plan = _runtime_plan(tmp_path)
    observed: list[tuple[torch.dtype, str, str]] = []
    memory: list[tuple[str, str, dict[str, Any]]] = []

    def observe(_torch: Any, _module: Any, dtype: torch.dtype, device: str, label: str) -> None:
        observed.append((dtype, device, label))

    monkeypatch.setattr(cuda_device, "_floating_domain", observe)
    monkeypatch.setattr(
        cuda_device, "record_memory",
        lambda _plan, _output, stage, event, _device, **fields: memory.append((stage, event, fields)),
    )
    runtime = cuda_device.build_runtime(plan, {"mesh_campaign": FakeCampaign}, tmp_path, "source")
    assert FakeCampaign.AutoModelForCausalLM is OriginalLoader
    assert runtime.identity == cuda_device.SOURCE_IDENTITY
    assert OriginalLoader.calls[-1] == {
        "dtype": torch.float16,
        "attn_implementation": "eager",
        "use_safetensors": True,
        "local_files_only": True,
    }
    assert runtime.model.weight.dtype == torch.float16
    assert observed == [
        (torch.float16, "cpu", "source checkpoint"),
        (torch.float16, "cuda", "source runtime"),
    ]
    evidence = [json.loads(line) for line in (tmp_path / "cuda-runtime-evidence.jsonl").read_text().splitlines()]
    assert evidence[-1]["identity"] == cuda_device.SOURCE_IDENTITY
    assert evidence[-1]["checkpoint_load_dtype"] == "float16"
    assert evidence[-1]["execution_dtype"] == "float16"
    assert evidence[-1]["checkpoint_storage_dtype"] == "bfloat16"
    assert evidence[-1]["checkpoint_storage_dtype_source"] == "local-model-config:torch_dtype"
    assert evidence[-1]["basis"] == "CPU FP16 conversion of BF16 checkpoint / FP16 execution"
    assert evidence[-1]["geometry"] == {
        "model_type": "qwen3", "layers": 36, "kv_heads": 8, "head_dim": 128, "rotary_dim": 128,
    }
    assert memory == [("source", "model_loaded", {"model": cuda_device.SOURCE_IDENTITY})]


def test_runtime_rejects_non_bf16_local_model_config_before_loader(tmp_path: Path) -> None:
    OriginalLoader.calls.clear()
    plan = _runtime_plan(tmp_path)
    manifest = json.loads(Path(plan["runtime_views"]["manifest"]["path"]).read_text())
    config_path = Path(manifest["models"]["qwen3"]["path"]) / "config.json"
    config_path.write_text(json.dumps({"torch_dtype": "float32"}))
    with pytest.raises(cuda_device.CudaRuntimeError, match="storage dtype is not bfloat16"):
        cuda_device.build_runtime(plan, {"mesh_campaign": FakeCampaign}, tmp_path, "source")
    assert OriginalLoader.calls == []


def test_runtime_rejects_wrong_actual_geometry_and_restores_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _runtime_plan(tmp_path)

    def wrong_runtime(*args: Any, **kwargs: Any) -> FakeRuntime:
        runtime = FakeRuntime(*args, **kwargs)
        runtime.geometry = SimpleNamespace(
            model_type="phi3", layers=31, kv_heads=32, head_dim=96, rotary_dim=96
        )
        return runtime

    monkeypatch.setattr(FakeCampaign, "ModelRuntime", wrong_runtime)
    monkeypatch.setattr(cuda_device, "_floating_domain", lambda *_args: None)
    with pytest.raises(cuda_device.CudaRuntimeError, match="recipient runtime geometry changed"):
        cuda_device.build_runtime(plan, {"mesh_campaign": FakeCampaign}, tmp_path, "recipient")
    assert FakeCampaign.AutoModelForCausalLM is OriginalLoader


def test_adapter_wrapper_never_casts_and_restores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = torch.nn.Linear(1, 1).float()
    saved = {"schema": "mesh-directed-adapter/v2", "step": 4608}
    campaign = SimpleNamespace(load_adapter=lambda *_args, **_kwargs: (adapter, saved))
    original = campaign.load_adapter
    monkeypatch.setattr(cuda_device, "_floating_domain", lambda *_args: None)
    plan = {"adapter_dtype": "float32", "bindings": {"checkpoint": {"sha256": "d" * 64}}}
    with cuda_device.wrap_adapter_loader(plan, campaign, tmp_path):
        returned, _ = campaign.load_adapter(Path("checkpoint"), "cuda:0")
        assert returned is adapter
        assert next(returned.parameters()).dtype == torch.float32
    assert campaign.load_adapter is original


def test_adapter_wrapper_restores_when_original_loader_raises(tmp_path: Path) -> None:
    def raising(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("checkpoint read failed")

    campaign = SimpleNamespace(load_adapter=raising)
    original = campaign.load_adapter
    plan = {"adapter_dtype": "float32", "bindings": {"checkpoint": {"sha256": "d" * 64}}}
    with pytest.raises(RuntimeError, match="checkpoint read failed"):
        with cuda_device.wrap_adapter_loader(plan, campaign, tmp_path):
            campaign.load_adapter(Path("checkpoint"), "cuda:0")
    assert campaign.load_adapter is original


def test_adapter_wrapper_rejects_wrong_dtype_and_restores(tmp_path: Path) -> None:
    adapter = torch.nn.Linear(1, 1).half()
    saved = {"schema": "mesh-directed-adapter/v2", "step": 4608}
    campaign = SimpleNamespace(load_adapter=lambda *_args, **_kwargs: (adapter, saved))
    original = campaign.load_adapter
    plan = {"adapter_dtype": "float32", "bindings": {"checkpoint": {"sha256": "d" * 64}}}
    with pytest.raises(cuda_device.CudaRuntimeError, match="floating dtype/device/finite"):
        with cuda_device.wrap_adapter_loader(plan, campaign, tmp_path):
            campaign.load_adapter(Path("checkpoint"), "cuda:0")
    assert campaign.load_adapter is original


def test_admission_checks_nearest_existing_parent_for_new_output(tmp_path: Path) -> None:
    outputs = iter([
        "0, NVIDIA GH200 480GB, GPU-test, 580.105.08, 97871, 70000\n",
        "25085, service, 1024\n",
    ])

    def runner(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(stdout=next(outputs))

    plan = {"cuda": {"disk_bytes": 1, "gpu_uuid": "GPU-test", "driver_version": "580.105.08", "minimum_free_bytes": 64 << 30, "preserved_service_pid": 25085}}
    snapshot = cuda_device.admission(plan, tmp_path / "new" / "nested" / "output", runner=runner)
    assert snapshot["gpu"]["uuid"] == "GPU-test"


def test_final_cleanup_records_post_clear_memory_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 17)
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: None, raising=False)
    monkeypatch.setattr(
        cuda_device, "record_memory",
        lambda _plan, _output, stage, event, _device, **fields: calls.append((stage, event, fields)),
    )
    record = cuda_device.cleanup({"device": "cuda:0"}, tmp_path, "recipient", final=True)
    assert record["allocated_after_cublas_clear"] == 0
    assert calls == [(
        "recipient", "final_cleanup_observed",
        {"allocated_after_cublas_clear": 0, "reserved_after_cleanup": 17},
    )]
