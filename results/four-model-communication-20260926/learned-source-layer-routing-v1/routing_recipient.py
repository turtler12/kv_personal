"""Recipient, capture-residency, and endpoint boundaries for routing."""

from __future__ import annotations

from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping


PARENT_SHA256 = "cf1cd7b4a3ebfb0ef3f2399da613c5def0272d68d6ae47e7e9ad73b6d330063b"
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
ENDPOINT_SCHEMA = "learned-source-layer-routing-endpoint/v1"
ENDPOINT_PAYLOAD_FIELDS = {
    "schema", "step", "arm", "parent_checkpoint_sha256", "source_identity",
    "target_identity", "dimensions", "base_state", "router_state",
    "optimizer_state_included", "quality_certified", "promotion_allowed",
}


class RoutingRecipientError(RuntimeError):
    """The recipient, capture residency, or endpoint contract changed."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_parameter_manifest(model: Any, manifest: Any) -> None:
    if (
        not isinstance(manifest, Mapping)
        or set(manifest) != {"tensor_count", "tensors", "manifest_sha256"}
        or not isinstance(manifest.get("tensor_count"), int)
        or isinstance(manifest.get("tensor_count"), bool)
        or not isinstance(manifest.get("tensors"), list)
        or manifest["tensor_count"] != len(manifest["tensors"])
        or manifest["tensor_count"] < 1
    ):
        raise RoutingRecipientError("recipient parameter manifest schema changed")
    actual = [
        (name, tensor)
        for name, tensor in sorted(model.state_dict().items())
        if tensor.is_floating_point()
    ]
    if len(actual) != manifest["tensor_count"]:
        raise RoutingRecipientError("recipient parameter manifest inventory changed")
    for record, (name, tensor) in zip(manifest["tensors"], actual, strict=True):
        if (
            not isinstance(record, Mapping)
            or set(record) != {"name", "shape", "count", "canonical_fp32_sha256"}
            or record.get("name") != name
            or record.get("shape") != list(tensor.shape)
            or record.get("count") != tensor.numel()
            or not isinstance(record.get("canonical_fp32_sha256"), str)
            or len(record["canonical_fp32_sha256"]) != 64
            or any(character not in "0123456789abcdef"
                   for character in record["canonical_fp32_sha256"])
        ):
            raise RoutingRecipientError("recipient parameter manifest inventory changed")
    body = {"tensor_count": manifest["tensor_count"], "tensors": manifest["tensors"]}
    canonical = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    if manifest.get("manifest_sha256") != canonical:
        raise RoutingRecipientError("recipient parameter manifest hash changed")


def build_frozen_recipient(
    torch: Any,
    plan: Mapping[str, Any],
    core: Mapping[str, Any],
    device: Any,
    output: Path,
) -> tuple[Any, Mapping[str, Any]]:
    """Build the actual frozen Phi recipient through the reviewed device API."""

    if "coverage_stage" not in core:
        raise RoutingRecipientError("coverage recipient validator is missing")
    runtime = device.build_runtime(plan, core, output, "recipient")
    core["coverage_stage"]._validate_recipient_runtime(runtime)
    if any(parameter.requires_grad for parameter in runtime.model.parameters()):
        raise RoutingRecipientError("recipient parameters are not frozen")
    manifest = device.parameter_manifest(torch, runtime.model)
    _validate_parameter_manifest(runtime.model, manifest)
    return runtime, manifest


def load_fresh_parent(
    torch: Any,
    path: Path,
    binding: Mapping[str, Any],
    *,
    campaign: Any,
    device: Any,
    parameter_manifest: Callable[[Any], Mapping[str, Any]],
) -> tuple[Any, Mapping[str, Any]]:
    """Load the exact rank-1 broad endpoint without optimizer state."""

    if (
        set(binding) != {"path", "sha256", "bytes"}
        or binding.get("sha256") != PARENT_SHA256
        or Path(str(binding.get("path", ""))).resolve() != path.resolve()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != binding.get("bytes")
        or file_sha256(path) != PARENT_SHA256
    ):
        raise RoutingRecipientError("rank-1 parent physical binding changed")
    adapter, saved = campaign.load_adapter(
        path,
        str(device),
        source_identity=SOURCE_IDENTITY,
        target_identity=TARGET_IDENTITY,
    )
    if (
        saved.get("schema") != "mesh-directed-adapter/v2"
        or saved.get("step") != 116
        or any("optim" in key.lower() for key in saved)
    ):
        raise RoutingRecipientError("rank-1 parent logical checkpoint changed")
    manifest = dict(parameter_manifest(adapter))
    values = [value for value in adapter.state_dict().values() if value.is_floating_point()]
    if (
        not values
        or any(value.dtype != torch.float32 or str(value.device) != str(device)
               or not bool(torch.isfinite(value).all()) for value in values)
    ):
        raise RoutingRecipientError("rank-1 parent is not finite FP32 on the active device")
    return adapter, manifest


class VerifiedCaptureStore:
    """Verify all artifacts sequentially and expose at most one loaded pair."""

    def __init__(
        self,
        prepared: Mapping[str, Any],
        manifest_path: Path,
        *,
        routing_capture: Any,
        runtime_cache: Any,
    ) -> None:
        self._prepared = prepared
        self._runtime_cache = runtime_cache
        self.manifest = routing_capture.validate_capture_manifest(
            manifest_path, prepared=prepared
        )
        self._pairs = {row["case_id"]: row for row in prepared["pairs"]}
        self._captures = {
            (row["case_id"], row["variant"]): row for row in self.manifest["captures"]
        }
        self._open_case: str | None = None

    def verify_all(self) -> dict[str, Any]:
        verified_bytes = 0
        maximum_bytes = 0
        for row in self.manifest["captures"]:
            artifact = row["artifact"]
            tensor = self._runtime_cache.load_content(artifact["path"], artifact, mmap=True)
            verified_bytes += int(artifact["bytes"])
            maximum_bytes = max(maximum_bytes, int(artifact["bytes"]))
            del tensor
            gc.collect()
        if verified_bytes != self.manifest["raw_content_bytes"]:
            raise RoutingRecipientError("verified capture byte count changed")
        return {
            "captures": 128,
            "cases": 64,
            "raw_content_bytes": verified_bytes,
            "maximum_one_capture_bytes": maximum_bytes,
            "maximum_open_pairs": 1,
        }

    @contextmanager
    def open_pair(
        self,
        case_id: str,
        pair_factory: Callable[[Mapping[str, Any], Mapping[str, Any]], Any],
    ) -> Iterator[Any]:
        if self._open_case is not None or case_id not in self._pairs:
            raise RoutingRecipientError("capture pair residency or identity changed")
        self._open_case = case_id
        sources: dict[str, Any] = {}
        try:
            for variant in ("original", "counterfactual"):
                row = self._captures[(case_id, variant)]
                artifact = row["artifact"]
                tensor = self._runtime_cache.load_content(
                    artifact["path"], artifact, mmap=True
                )
                expected = self._pairs[case_id]["variants"][variant]["source_geometry"]
                if (
                    list(tensor.shape) != expected["content_shape"]
                    or str(tensor.dtype) != "torch.float32"
                    or tensor.device.type != "cpu"
                ):
                    raise RoutingRecipientError("loaded source capture domain changed")
                sources[variant] = tensor
            yield pair_factory(self._pairs[case_id], sources)
        finally:
            sources.clear()
            gc.collect()
            self._open_case = None


def _cpu_state(torch: Any, module: Any) -> dict[str, Any]:
    state = {}
    for name, value in module.state_dict().items():
        if not isinstance(value, torch.Tensor):
            raise RoutingRecipientError("endpoint state contains a non-tensor")
        copied = value.detach().cpu().clone()
        if copied.is_floating_point() and (
            copied.dtype != torch.float32 or not bool(torch.isfinite(copied).all())
        ):
            raise RoutingRecipientError("endpoint state is not finite FP32")
        state[name] = copied
    return state


def save_endpoint(
    torch: Any,
    destination: Path,
    adapter: Any,
    *,
    arm: str,
    source_identity: str = SOURCE_IDENTITY,
    target_identity: str = TARGET_IDENTITY,
) -> dict[str, Any]:
    """Write and reload one explicit optimizer-free step-128 endpoint."""

    if arm not in {"fixed", "routed"} or destination.exists() or destination.is_symlink():
        raise RoutingRecipientError("endpoint arm or exclusive destination changed")
    adapter.router.validate_state()
    payload = {
        "schema": ENDPOINT_SCHEMA,
        "step": 128,
        "arm": arm,
        "parent_checkpoint_sha256": PARENT_SHA256,
        "source_identity": source_identity,
        "target_identity": target_identity,
        "dimensions": dict(adapter.dimensions),
        "base_state": _cpu_state(torch, adapter.base),
        "router_state": _cpu_state(torch, adapter.router),
        "optimizer_state_included": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        # Preserve a partial exclusive destination as failure evidence.
        raise
    parent_descriptor = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(parent_descriptor)
    finally:
        os.close(parent_descriptor)
    loaded = torch.load(destination, map_location="cpu", weights_only=True)
    if (
        not isinstance(loaded, dict)
        or loaded.keys() != payload.keys()
        or any(loaded[key] != payload[key] for key in (
            "schema", "step", "arm", "parent_checkpoint_sha256", "source_identity",
            "target_identity", "dimensions", "optimizer_state_included",
            "quality_certified", "promotion_allowed",
        ))
        or set(loaded["base_state"]) != set(payload["base_state"])
        or set(loaded["router_state"]) != set(payload["router_state"])
        or any(not torch.equal(loaded["base_state"][key], value)
               for key, value in payload["base_state"].items())
        or any(not torch.equal(loaded["router_state"][key], value)
               for key, value in payload["router_state"].items())
    ):
        raise RoutingRecipientError("endpoint reload differs from serialized state")
    return {
        "path": str(destination.resolve()),
        "sha256": file_sha256(destination),
        "bytes": destination.stat().st_size,
        "schema": ENDPOINT_SCHEMA,
        "step": 128,
        "arm": arm,
        "parent_checkpoint_sha256": PARENT_SHA256,
        "source_identity": source_identity,
        "target_identity": target_identity,
    }


def load_endpoint(
    torch: Any,
    path: Path,
    binding: Mapping[str, Any],
    base_adapter: Any,
    *,
    routing: Any,
    routing_adapter: Any,
) -> Any:
    """Reload an endpoint into a fresh parent-architecture adapter."""

    if (
        set(binding) != {
            "path", "sha256", "bytes", "schema", "step", "arm",
            "parent_checkpoint_sha256", "source_identity", "target_identity",
        }
        or binding.get("schema") != ENDPOINT_SCHEMA
        or binding.get("step") != 128
        or binding.get("arm") not in {"fixed", "routed"}
        or binding.get("parent_checkpoint_sha256") != PARENT_SHA256
        or binding.get("source_identity") != SOURCE_IDENTITY
        or binding.get("target_identity") != TARGET_IDENTITY
        or Path(str(binding.get("path", ""))).resolve() != path.resolve()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != binding.get("bytes")
        or file_sha256(path) != binding.get("sha256")
    ):
        raise RoutingRecipientError("endpoint physical binding changed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, Mapping)
        or set(payload) != ENDPOINT_PAYLOAD_FIELDS
        or any(
            payload.get(field) != binding.get(field)
            for field in (
                "schema", "step", "arm", "parent_checkpoint_sha256",
                "source_identity", "target_identity",
            )
        )
        or payload.get("dimensions") != base_adapter.dimensions
        or payload.get("optimizer_state_included") is not False
        or payload.get("quality_certified") is not False
        or payload.get("promotion_allowed") is not False
    ):
        raise RoutingRecipientError("endpoint logical binding changed")
    base_adapter.load_state_dict(payload["base_state"], strict=True)
    router = routing.from_adapter(base_adapter)
    router.load_state_dict(payload["router_state"], strict=True)
    router.validate_state()
    return routing_adapter.RoutedPositionAdapter(base_adapter, router)


__all__ = [
    "ENDPOINT_SCHEMA",
    "PARENT_SHA256",
    "RoutingRecipientError",
    "VerifiedCaptureStore",
    "build_frozen_recipient",
    "file_sha256",
    "load_endpoint",
    "load_fresh_parent",
    "save_endpoint",
]
