#!/usr/bin/env python3
"""CUDA-only execution boundary for the frozen counterfactual diagnostic."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import ast
import gc
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import time
from typing import Any, Iterator, Mapping, Sequence
import uuid
import inspect


SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
CACHE_UTILS_SHA256 = "f4e11caf14c75bdefa5e3003b93ef0e8b97fb6103375705ad944b0b344d7da8a"
MODELING_PHI3_SHA256 = "2b242b7d45a968747f0edbc73a55a2824673d0dc0e073981b11a32cd73f35c0f"
MODELING_QWEN3_SHA256 = "d96eeea4c000abaa70a7c0277437d0843b5b2d005ab233e0ffcaf860a357f1aa"
TRANSFORMERS_VERSION = "4.57.3"


class CudaRuntimeError(RuntimeError):
    """Raised when the reviewed CUDA execution contract is not met."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _append(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(dict(value), sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _cuda(plan: Mapping[str, Any]) -> Mapping[str, Any]:
    value = plan.get("cuda")
    if not isinstance(value, Mapping):
        raise CudaRuntimeError("CUDA plan block is missing")
    return value


def configure_environment(plan: Mapping[str, Any]) -> dict[str, str]:
    """Validate and set process environment before Torch or Transformers imports."""
    if "torch" in sys.modules or "transformers" in sys.modules:
        raise CudaRuntimeError("configure_environment must run before Torch/Transformers import")
    cuda = _cuda(plan)
    if plan.get("device") != "cuda:0" or plan.get("attention") != "eager":
        raise CudaRuntimeError("reviewed CUDA device/attention changed")
    expected = str(cuda.get("cublas_workspace_config"))
    if expected != ":4096:8":
        raise CudaRuntimeError("reviewed cuBLAS workspace config changed")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise CudaRuntimeError("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 is forbidden")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (None, expected):
        raise CudaRuntimeError("inherited CUBLAS_WORKSPACE_CONFIG differs")
    if os.environ.get("NVIDIA_TF32_OVERRIDE") not in (None, "0"):
        raise CudaRuntimeError("inherited NVIDIA_TF32_OVERRIDE differs")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        raise CudaRuntimeError("CUDA_VISIBLE_DEVICES remapping is forbidden")
    updates = {
        "CUBLAS_WORKSPACE_CONFIG": expected,
        "NVIDIA_TF32_OVERRIDE": "0",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "USE_TF": "0",
        "USE_FLAX": "0",
    }
    os.environ.update(updates)
    return updates


def _gpu_rows(text: str) -> list[dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 6:
            raise CudaRuntimeError("unexpected nvidia-smi GPU row")
        rows.append({"index": int(fields[0]), "name": fields[1], "uuid": fields[2], "driver_version": fields[3], "total_bytes": int(fields[4]) << 20, "free_bytes": int(fields[5]) << 20})
    return rows


def _process_rows(text: str) -> list[dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        if not line.strip() or "No running processes" in line:
            continue
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 3 or fields[2] in {"N/A", "[Not Supported]"}:
            raise CudaRuntimeError("required nvidia-smi process telemetry is unavailable")
        rows.append({"pid": int(fields[0]), "name": fields[1], "used_bytes": int(fields[2]) << 20})
    return rows


def _snapshot(runner: Any = subprocess.run) -> dict[str, Any]:
    gpu = runner(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    processes = runner(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    rows = _gpu_rows(gpu.stdout)
    if len(rows) != 1 or rows[0]["index"] != 0:
        raise CudaRuntimeError("reviewed single-GPU inventory changed")
    return {"gpu": rows[0], "processes": _process_rows(processes.stdout)}


def _ancestors(pid: int | None = None) -> set[int]:
    current = os.getpid() if pid is None else pid
    result = {current}
    while current > 1:
        try:
            stat = Path(f"/proc/{current}/stat").read_text().split()
        except (FileNotFoundError, PermissionError):
            break
        current = int(stat[3])
        result.add(current)
    return result


def admission(plan: Mapping[str, Any], output: Path, allow_self: bool = False, *, runner: Any = subprocess.run) -> dict[str, Any]:
    """Fail before model import/load when disk, GPU, service, or peer state differs."""
    cuda = _cuda(plan)
    disk_root = Path(output).resolve()
    while not disk_root.exists() and disk_root != disk_root.parent:
        disk_root = disk_root.parent
    if shutil.disk_usage(disk_root).free < int(cuda["disk_bytes"]):
        raise CudaRuntimeError("free disk is below the frozen reservation")
    snapshot = _snapshot(runner)
    gpu = snapshot["gpu"]
    if gpu["uuid"] != cuda["gpu_uuid"] or gpu["driver_version"] != cuda["driver_version"]:
        raise CudaRuntimeError("reviewed GPU UUID or driver changed")
    if gpu["free_bytes"] < int(cuda["minimum_free_bytes"]):
        raise CudaRuntimeError("free GPU memory is below 64 GiB")
    protected = int(cuda["preserved_service_pid"])
    pids = {item["pid"] for item in snapshot["processes"]}
    if protected not in pids:
        raise CudaRuntimeError("protected CUDA service is absent")
    allowed = {protected}
    if allow_self:
        allowed.update(_ancestors())
    conflicts = sorted(pids - allowed)
    if conflicts:
        raise CudaRuntimeError(f"conflicting CUDA compute processes: {conflicts}")
    return snapshot


def configure_torch(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Import Torch only after environment/admission and freeze CUDA math controls."""
    import torch

    cuda = _cuda(plan)
    cuda_runtime = getattr(getattr(torch, "version", None), "cuda", None)
    if not torch.cuda.is_available() or not torch.__version__.startswith("2.7.") or cuda_runtime != "12.8":
        raise CudaRuntimeError("reviewed Torch 2.7 CUDA runtime is unavailable")
    if not callable(getattr(torch._C, "_cuda_clearCublasWorkspaces", None)):
        raise CudaRuntimeError("reviewed Torch cuBLAS workspace cleanup hook is unavailable")
    transformers = importlib.import_module("transformers")
    if importlib.metadata.version("transformers") != TRANSFORMERS_VERSION or transformers.__file__ is None:
        raise CudaRuntimeError("reviewed Transformers runtime differs")
    root = Path(transformers.__file__).resolve().parent
    hashes = {
        "cache_utils": file_sha256(root / "cache_utils.py"),
        "modeling_phi3": file_sha256(root / "models" / "phi3" / "modeling_phi3.py"),
        "modeling_qwen3": file_sha256(root / "models" / "qwen3" / "modeling_qwen3.py"),
    }
    expected = {"cache_utils": CACHE_UTILS_SHA256, "modeling_phi3": MODELING_PHI3_SHA256, "modeling_qwen3": MODELING_QWEN3_SHA256}
    if any(cuda.get(key) != value for key, value in (("transformers_cache_utils_sha256", CACHE_UTILS_SHA256), ("modeling_phi3_sha256", MODELING_PHI3_SHA256), ("modeling_qwen3_sha256", MODELING_QWEN3_SHA256))):
        raise CudaRuntimeError("plan Transformers implementation hashes differ")
    if hashes != expected:
        raise CudaRuntimeError("bound Transformers implementation hashes differ")
    device = torch.device(str(plan["device"]))
    torch.cuda.set_device(device)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(int(cuda["allocator_limit_bytes"]) / total, 0.95), device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if not hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        raise CudaRuntimeError("reviewed FP16 accumulation control is unavailable")
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    record = {
        "torch": torch.__version__, "torch_cuda_runtime": cuda_runtime, "transformers": TRANSFORMERS_VERSION,
        "implementation_sha256": hashes, "device": str(device),
        "gpu_total_bytes": int(total), "allocator_limit_bytes": int(cuda["allocator_limit_bytes"]),
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "fp16_accumulation": torch.backends.cuda.matmul.allow_fp16_accumulation,
        "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "memory_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp": torch.backends.cuda.math_sdp_enabled(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if any(record[key] is not False for key in ("matmul_tf32", "cudnn_tf32", "fp16_reduced_precision_reduction", "fp16_accumulation", "flash_sdp", "memory_efficient_sdp")) or record["math_sdp"] is not True or record["deterministic"] is not True or record["float32_matmul_precision"] != "highest":
        raise CudaRuntimeError("CUDA precision controls did not take effect")
    return record


def _runtime_view(plan: Mapping[str, Any], name: str) -> dict[str, Any]:
    record = plan.get("runtime_views", {}).get(name)
    if not isinstance(record, Mapping) or set(record) not in ({"path", "sha256"}, {"path", "sha256", "bytes"}):
        raise CudaRuntimeError(f"derived runtime {name} binding changed")
    path = Path(str(record["path"]))
    if not path.is_file() or file_sha256(path) != record["sha256"] or ("bytes" in record and path.stat().st_size != record["bytes"]):
        raise CudaRuntimeError(f"derived runtime {name} changed")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise CudaRuntimeError(f"derived runtime {name} must be an object")
    return value


def _validate_runtime_views(plan: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    config = _runtime_view(plan, "config")
    manifest = _runtime_view(plan, "manifest")
    manifest_record = plan["runtime_views"]["manifest"]
    arguments = config.get("arguments")
    if not isinstance(arguments, Mapping) or arguments.get("manifest") != manifest_record["path"] or config.get("manifest_sha256") != manifest_record["sha256"]:
        raise CudaRuntimeError("derived config/manifest crosslink changed")
    if config.get("models") != manifest.get("models"):
        raise CudaRuntimeError("derived config/manifest models differ")
    models = manifest.get("models")
    if not isinstance(models, Mapping) or models.get("qwen3", {}).get("identity") != SOURCE_IDENTITY or models.get("phi3", {}).get("identity") != TARGET_IDENTITY:
        raise CudaRuntimeError("derived runtime model identities changed")
    if manifest.get("require_model_integrity") is not True:
        raise CudaRuntimeError("derived manifest disabled model integrity")
    for key in ("maximum_prefix_tokens", "maximum_total_tokens"):
        if not isinstance(manifest.get(key), int) or isinstance(manifest[key], bool) or manifest[key] <= 0:
            raise CudaRuntimeError("derived manifest token budgets are invalid")
    if manifest["maximum_prefix_tokens"] > manifest["maximum_total_tokens"]:
        raise CudaRuntimeError("derived manifest token budgets are inconsistent")
    return config, manifest


def _checkpoint_storage_evidence(manifest: Mapping[str, Any], alias: str) -> dict[str, str]:
    models = manifest.get("models")
    model = models.get(alias) if isinstance(models, Mapping) else None
    if not isinstance(model, Mapping):
        raise CudaRuntimeError("derived runtime model record changed")
    config_path = Path(str(model.get("path", ""))) / "config.json"
    if not config_path.is_file():
        raise CudaRuntimeError("bound local model config is missing")
    try:
        config = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise CudaRuntimeError("bound local model config is unreadable") from error
    if not isinstance(config, Mapping) or config.get("torch_dtype") != "bfloat16":
        raise CudaRuntimeError("bound checkpoint storage dtype is not bfloat16")
    return {
        "checkpoint_storage_dtype": "bfloat16",
        "checkpoint_storage_dtype_source": "local-model-config:torch_dtype",
        "checkpoint_config_sha256": file_sha256(config_path),
    }


def _tensor_hash(torch: Any, tensor: Any) -> str:
    cpu = tensor.detach().float().cpu().contiguous()
    header = json.dumps({"shape": list(cpu.shape), "dtype": "torch.float32"}, sort_keys=True).encode()
    return hashlib.sha256(header + b"\0" + cpu.view(torch.uint8).numpy().tobytes()).hexdigest()


def parameter_manifest(torch: Any, model: Any) -> dict[str, Any]:
    tensors = []
    for name, tensor in sorted(model.state_dict().items()):
        if tensor.is_floating_point():
            tensors.append({"name": name, "shape": list(tensor.shape), "count": tensor.numel(), "canonical_fp32_sha256": _tensor_hash(torch, tensor)})
    record = {"tensor_count": len(tensors), "tensors": tensors}
    record["manifest_sha256"] = canonical_sha256(record)
    return record


def _floating_domain(torch: Any, module: Any, dtype: Any, device_type: str, label: str) -> None:
    values = [value for value in module.state_dict().values() if value.is_floating_point()]
    if not values or any(value.dtype != dtype or value.device.type != device_type or not bool(torch.isfinite(value).all()) for value in values):
        raise CudaRuntimeError(f"{label} floating dtype/device/finite contract changed")


def float32_cache_artifact_class(cache_tools: Any) -> type:
    """Return the frozen CacheArtifact with only its explicit dtype contract changed."""
    import torch

    frozen = cache_tools.CacheArtifact

    class Float32CacheArtifact(frozen):
        """Immutable CPU FP32 K/V prefix; all behavior is inherited from frozen code."""

        def __init__(
            self,
            pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
            *,
            provenance: dict[str, Any],
            artifact_id: str | None = None,
            resident_limit: int = cache_tools.RESIDENT_COPY_LIMIT,
        ) -> None:
            if not pairs:
                raise cache_tools.RuntimeEvidenceError("cache artifact needs at least one layer")
            total_bytes = 0
            prefix_length: int | None = None
            validated = []
            for index, pair in enumerate(pairs):
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise cache_tools.RuntimeEvidenceError(f"cache layer {index} must be a K/V pair")
                key, value = pair
                if key.dtype != torch.float32 or value.dtype != torch.float32:
                    raise cache_tools.RuntimeEvidenceError("cache K/V tensors must be float32")
                if key.ndim != 4 or key.shape != value.shape:
                    raise cache_tools.RuntimeEvidenceError("cache K/V tensors must share [batch, head, token, dim] shape")
                if key.shape[-2] <= 0:
                    raise cache_tools.RuntimeEvidenceError("cache token dimension must be nonempty")
                if prefix_length is None:
                    prefix_length = int(key.shape[-2])
                elif key.shape[-2] != prefix_length:
                    raise cache_tools.RuntimeEvidenceError("cache layers disagree on prefix token length")
                cache_tools._validate_finite(key, f"cache layer {index} key")
                cache_tools._validate_finite(value, f"cache layer {index} value")
                total_bytes += key.numel() * key.element_size() + value.numel() * value.element_size()
                validated.append((key, value))
            cache_tools.check_resident_budget(total_bytes * 2, limit=resident_limit)
            self._pairs = tuple((cache_tools._cpu_clone(key), cache_tools._cpu_clone(value)) for key, value in validated)
            self._resident_limit = resident_limit
            self._bytes = total_bytes
            self._prefix_length = int(prefix_length or 0)
            self._artifact_id = artifact_id or f"cache-{uuid.uuid4()}"
            if not self._artifact_id:
                raise cache_tools.RuntimeEvidenceError("artifact ID must be nonempty")
            self._prefix_sha256 = cache_tools._pairs_digest(self._pairs)
            self._provenance = cache_tools._validate_cache_provenance(provenance)
            artifact_body = {
                "artifact_id": self._artifact_id,
                "prefix_sha256": self._prefix_sha256,
                "layer_count": len(self._pairs),
                "prefix_length": self._prefix_length,
                "bytes": self._bytes,
                "dtype": "torch.float32",
                "shapes": [list(key.shape) for key, _ in self._pairs],
                "provenance": self._provenance,
            }
            self._artifact_sha256 = hashlib.sha256(cache_tools._canonical_bytes(artifact_body)).hexdigest()

        @property
        def descriptor(self) -> dict[str, Any]:
            return {
                "artifact_id": self._artifact_id,
                "artifact_sha256": self._artifact_sha256,
                "prefix_sha256": self._prefix_sha256,
                "prefix_length": self._prefix_length,
                "layer_count": len(self._pairs),
                "bytes": self._bytes,
                "dtype": "torch.float32",
                "shapes": [list(key.shape) for key, _ in self._pairs],
                "provenance": self.provenance,
            }

    Float32CacheArtifact.__name__ = "Float32CacheArtifact"
    return Float32CacheArtifact


def cache_dtype_only_ast_proof(cache_tools: Any, candidate: type) -> dict[str, bool]:
    """Prove constructor/descriptor differ from frozen AST only by dtype."""

    class Normalize(ast.NodeTransformer):
        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            visited = self.generic_visit(node)
            if not isinstance(visited, ast.Attribute):
                return visited
            if isinstance(visited.value, ast.Name) and visited.value.id == "cache_tools":
                return ast.copy_location(ast.Name(id=visited.attr, ctx=visited.ctx), visited)
            if isinstance(visited.value, ast.Name) and visited.value.id == "torch" and visited.attr == "float32":
                visited.attr = "float16"
            return visited

        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if node.value == "cache K/V tensors must be float32":
                node.value = "cache K/V tensors must be float16"
            if node.value == "torch.float32":
                node.value = "torch.float16"
            return node

        def visit_arg(self, node: ast.arg) -> ast.AST:
            node.annotation = None
            return node

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            visited = self.generic_visit(node)
            if not isinstance(visited, ast.FunctionDef):
                return visited
            visited.returns = None
            return visited

    def function_ast(value: Any) -> str:
        parsed = ast.parse(textwrap.dedent(inspect.getsource(value)))
        normalized = Normalize().visit(parsed)
        ast.fix_missing_locations(normalized)
        return ast.dump(normalized, include_attributes=False)

    frozen_descriptor = cache_tools.CacheArtifact.descriptor.fget
    candidate_descriptor = candidate.descriptor.fget
    if frozen_descriptor is None or candidate_descriptor is None:
        raise CudaRuntimeError("cache descriptor property changed")
    result = {
        "constructor": function_ast(cache_tools.CacheArtifact.__init__) == function_ast(candidate.__init__),
        "descriptor": function_ast(frozen_descriptor) == function_ast(candidate_descriptor),
    }
    if not all(result.values()):
        raise CudaRuntimeError("FP32 CacheArtifact override differs beyond dtype contract")
    return result


def _runtime_evidence_path(output: Path) -> Path:
    return output / "cuda-runtime-evidence.jsonl"


def _cache_domain(torch: Any, cache: Any, dtype: Any, device_type: str) -> None:
    if cache is None:
        return
    pairs = list(cache.to_legacy_cache())
    if not pairs:
        raise CudaRuntimeError("observed cache is empty")
    for key, value in pairs:
        if key.dtype != dtype or value.dtype != dtype or key.device.type != device_type or value.device.type != device_type:
            raise CudaRuntimeError("observed cache dtype/device changed")


def _install_domain_hooks(torch: Any, runtime: Any, expected_dtype: Any) -> None:
    observations: list[dict[str, Any]] = []

    def before(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        input_tensor: Any = input_ids
        if not isinstance(input_tensor, torch.Tensor) or input_tensor.dtype != torch.long or input_tensor.device.type != "cuda":
            raise CudaRuntimeError("observed input IDs dtype/device changed")
        cache = kwargs.get("past_key_values")
        _cache_domain(torch, cache, expected_dtype, "cuda")
        observations.append({"input_shape": list(input_tensor.shape), "cache_present": cache is not None, "expected_dtype": str(expected_dtype)})

    def after(_module: Any, _args: tuple[Any, ...], _kwargs: dict[str, Any], output: Any) -> None:
        logits = output.get("logits") if isinstance(output, Mapping) else getattr(output, "logits", None)
        cache = output.get("past_key_values") if isinstance(output, Mapping) else getattr(output, "past_key_values", None)
        logits_tensor: Any = logits
        if not isinstance(logits_tensor, torch.Tensor) or logits_tensor.dtype != expected_dtype or logits_tensor.device.type != "cuda":
            raise CudaRuntimeError("observed logits dtype/device changed")
        _cache_domain(torch, cache, expected_dtype, "cuda")
        observations[-1].update({"logits_shape": list(logits_tensor.shape), "logits_dtype": str(logits_tensor.dtype), "cache_returned": cache is not None})

    runtime._cuda_domain_observations = observations
    runtime._cuda_domain_handles = (
        runtime.model.register_forward_pre_hook(before, with_kwargs=True),
        runtime.model.register_forward_hook(after, with_kwargs=True),
    )


def _runtime_geometry(runtime: Any, stage: str) -> dict[str, Any]:
    geometry = deepcopy(getattr(runtime, "geometry", None))
    fields = ("model_type", "layers", "kv_heads", "head_dim", "rotary_dim")
    try:
        record = {name: getattr(geometry, name) for name in fields}
    except AttributeError as error:
        raise CudaRuntimeError("runtime geometry evidence is incomplete") from error
    expected = (
        {"model_type": "qwen3", "layers": 36, "kv_heads": 8, "head_dim": 128, "rotary_dim": 128}
        if stage == "source"
        else {"model_type": "phi3", "layers": 32, "kv_heads": 32, "head_dim": 96, "rotary_dim": 96}
    )
    if record != expected:
        raise CudaRuntimeError(f"{stage} runtime geometry changed")
    return record


def build_runtime(plan: Mapping[str, Any], core: Mapping[str, Any], output: Path, stage: str) -> Any:
    """Construct the frozen runtime with stage-specific CUDA coefficient semantics."""
    import torch

    if stage not in {"source", "recipient"}:
        raise CudaRuntimeError("unknown CUDA stage")
    config, manifest = _validate_runtime_views(plan)
    campaign = core["mesh_campaign"]
    alias = "qwen3" if stage == "source" else "phi3"
    dtype = str(plan["source_dtype"] if stage == "source" else plan["recipient_execution_dtype"])
    coefficient_evidence: dict[str, Any] = {
        "stage": stage,
        "basis": (
            "CPU FP16 conversion of BF16 checkpoint / FP16 execution"
            if stage == "source"
            else "CPU FP16 conversion of BF16 checkpoint / FP32 execution with FP16-valued coefficients"
        ),
        **_checkpoint_storage_evidence(manifest, alias),
    }
    original_loader = campaign.AutoModelForCausalLM
    proxy_state: dict[str, Any] = {}

    if stage == "source":
        if dtype != "float16":
            raise CudaRuntimeError("source FP16 execution contract changed")

        class SourceLoader:
            @staticmethod
            def from_pretrained(path: Any, **kwargs: Any) -> Any:
                if kwargs.get("dtype") != torch.float16 or kwargs.get("attn_implementation") != "eager" or kwargs.get("use_safetensors") is not True:
                    raise CudaRuntimeError("frozen runtime requested unexpected source load settings")
                kwargs["local_files_only"] = True
                model = original_loader.from_pretrained(path, **kwargs)
                _floating_domain(torch, model, torch.float16, "cpu", "source checkpoint")
                proxy_state.update({"coefficient_manifest": parameter_manifest(torch, model), "checkpoint_load_dtype": "float16", "execution_dtype": "float16"})
                return model

        campaign.AutoModelForCausalLM = SourceLoader
    else:
        if plan.get("recipient_checkpoint_load_dtype") != "float16" or dtype != "float32":
            raise CudaRuntimeError("recipient FP16-basis/FP32 execution contract changed")

        class RecipientLoader:
            @staticmethod
            def from_pretrained(path: Any, **kwargs: Any) -> Any:
                if kwargs.get("dtype") != torch.float32 or kwargs.get("attn_implementation") != "eager" or kwargs.get("use_safetensors") is not True:
                    raise CudaRuntimeError("frozen runtime requested unexpected recipient load settings")
                kwargs["dtype"] = torch.float16
                kwargs["local_files_only"] = True
                model = original_loader.from_pretrained(path, **kwargs)
                _floating_domain(torch, model, torch.float16, "cpu", "recipient checkpoint basis")
                before = parameter_manifest(torch, model)
                model.float()
                _floating_domain(torch, model, torch.float32, "cpu", "recipient upcast")
                after = parameter_manifest(torch, model)
                if before != after:
                    raise CudaRuntimeError("recipient FP16-valued coefficient manifest changed on upcast")
                proxy_state.update({"coefficient_manifest": before, "checkpoint_load_dtype": "float16", "execution_dtype": "float32"})
                return model

        campaign.AutoModelForCausalLM = RecipientLoader
    try:
        runtime = campaign.ModelRuntime(manifest, alias, str(plan["device"]), dtype, str(plan["attention"]))
    finally:
        campaign.AutoModelForCausalLM = original_loader
    expected_dtype = torch.float16 if stage == "source" else torch.float32
    _floating_domain(torch, runtime.model, expected_dtype, "cuda", f"{stage} runtime")
    runtime_geometry = _runtime_geometry(runtime, stage)
    _install_domain_hooks(torch, runtime, expected_dtype)
    coefficient_evidence.update(proxy_state)
    runtime.process_artifact_id = f"cuda-counterfactual-{stage}-{os.getpid()}"
    runtime.process_artifact_sha256 = str(plan["plan_sha256"])
    runtime.checkpoint_sha256 = str(plan["bindings"]["checkpoint"]["sha256"])
    runtime.source_identity = config["models"]["qwen3"]["identity"]
    runtime.runtime_file_sha256 = {name: item["sha256"] for name, item in plan["bindings"].items() if name.startswith("runtime_") and name.endswith(".py")}

    def cleanup_callback() -> None:
        if runtime._cuda_domain_observations:
            _append(_runtime_evidence_path(output), {"event": "forward_domain_batch", "time": time.time(), "stage": stage, "calls": list(runtime._cuda_domain_observations)})
            runtime._cuda_domain_observations.clear()
        cleanup(plan, output, stage, final=False)
        runtime.trace.clear()

    runtime.cleanup_callback = cleanup_callback
    record_memory(plan, output, stage, "model_loaded", runtime.device, model=runtime.identity)
    _append(_runtime_evidence_path(output), {"event": "model_loaded", "time": time.time(), "identity": runtime.identity, "actual_device": str(runtime.device), "actual_dtype": str(expected_dtype), "geometry": runtime_geometry, "historical_tokenization_dtype": "float16", **coefficient_evidence})
    return runtime


@contextmanager
def wrap_adapter_loader(plan: Mapping[str, Any], campaign: Any, output: Path) -> Iterator[None]:
    """Verify the unchanged step-04608 adapter remains CUDA FP32."""
    import torch

    original = campaign.load_adapter

    def checked(*args: Any, **kwargs: Any) -> Any:
        adapter, saved = original(*args, **kwargs)
        if plan.get("adapter_dtype") != "float32" or saved.get("schema") != "mesh-directed-adapter/v2" or saved.get("step") != 4608:
            raise CudaRuntimeError("frozen adapter metadata changed")
        _floating_domain(torch, adapter, torch.float32, "cuda", "step-04608 adapter")
        _append(_runtime_evidence_path(output), {"event": "adapter_loaded", "time": time.time(), "dtype": "torch.float32", "device": str(next(adapter.parameters()).device), "state_manifest": parameter_manifest(torch, adapter), "checkpoint_sha256": plan["bindings"]["checkpoint"]["sha256"]})
        return adapter, saved

    campaign.load_adapter = checked
    try:
        yield
    finally:
        campaign.load_adapter = original


def record_memory(plan: Mapping[str, Any], output: Path, stage: str, event: str, device: Any, **fields: Any) -> None:
    import torch

    snapshot = _snapshot()
    own = next((item for item in snapshot["processes"] if item["pid"] == os.getpid()), None)
    if own is None:
        raise CudaRuntimeError("own-process CUDA telemetry is missing")
    cuda = torch.cuda
    record = {"event": event, "time": time.time(), "stage": stage, "device": str(device), "allocated": int(cuda.memory_allocated(device)), "reserved": int(cuda.memory_reserved(device)), "peak_allocated": int(cuda.max_memory_allocated(device)), "peak_reserved": int(cuda.max_memory_reserved(device)), "own_process_bytes": own["used_bytes"], "free_bytes": snapshot["gpu"]["free_bytes"], **fields}
    limits = _cuda(plan)
    if max(record["peak_allocated"], record["peak_reserved"]) > int(limits["allocator_limit_bytes"]):
        raise CudaRuntimeError("CUDA allocator peak exceeded the reviewed limit")
    if record["own_process_bytes"] > int(limits["observed_process_ceiling_bytes"]):
        raise CudaRuntimeError("own-process CUDA memory exceeded the reviewed ceiling")
    _append(output / "cuda-memory.jsonl", record)


def cleanup(plan: Mapping[str, Any], output: Path, stage: str, *, final: bool) -> dict[str, Any]:
    """Clear process-local workspaces; final cleanup additionally requires zero live bytes."""
    import torch

    device = torch.device(str(plan["device"]))
    gc.collect()
    torch.cuda.synchronize(device)
    before = int(torch.cuda.memory_allocated(device))
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if not callable(clear):
        raise CudaRuntimeError("pinned Torch runtime lacks _cuda_clearCublasWorkspaces")
    clear()
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.synchronize(device)
    after = int(torch.cuda.memory_allocated(device))
    reserved = int(torch.cuda.memory_reserved(device))
    record = {"event": "final_cleanup" if final else "physical_call_cleanup", "time": time.time(), "stage": stage, "allocated_before_cublas_clear": before, "allocated_after_cublas_clear": after, "reserved_after_cleanup": reserved, "strict_zero_required": final}
    _append(output / "cuda-memory.jsonl", record)
    if final:
        record_memory(
            plan, output, stage, "final_cleanup_observed", device,
            allocated_after_cublas_clear=after, reserved_after_cleanup=reserved,
        )
    if final and after != 0:
        raise CudaRuntimeError(f"CUDA allocation remained after final cleanup: allocated={after} reserved={reserved}")
    return record
