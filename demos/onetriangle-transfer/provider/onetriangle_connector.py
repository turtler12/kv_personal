"""Consumer-only mapped-KV connector for vLLM 0.31.0 FlashAttention.

This is a real V1 scheduler/worker integration using a shared-filesystem
reference transport. Provider-managed BIS attachment is a separate capability.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import vllm
from safetensors import SafetensorError
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.kv_cache_interface import FullAttentionSpec

from cache_exchange import (
    load_ipc_cache,
    load_layer,
    read_manifest,
    scatter_layer,
    validate_target_config,
)

from profiles import get_profile, validate_snapshot_path

logger = init_logger("vllm.onetriangle_connector")


@dataclass
class ImportRequest:
    request_id: str
    cache_id: str
    prefix_length: int
    block_ids: list[int]
    prompt_ids: list[int]


@dataclass
class ImportMetadata(KVConnectorMetadata):
    requests: list[ImportRequest] = field(default_factory=list)


class OneTriangleConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config: Any, role: KVConnectorRole, kv_cache_config: Any):
        super().__init__(vllm_config, role, kv_cache_config)
        if vllm.__version__ != "0.31.0":
            raise ValueError("OneTriangleConnector requires tested vLLM 0.31.0")
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError(
                "disable prefix caching to isolate native and mapped KV state"
            )
        parallel = vllm_config.parallel_config
        if (
            parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
        ):
            raise ValueError("pipeline/decode-context parallelism is unsupported")
        self.tp_size = parallel.tensor_parallel_size
        if self.tp_size not in {1, 2, 4}:
            raise ValueError("unsupported tensor parallel size")
        self.profile = get_profile(
            self._kv_transfer_config.get_from_extra_config("profile", "qwen3-8b-to-32b")
        )
        profile = self.profile
        if profile.query_heads % self.tp_size or profile.kv_heads % self.tp_size:
            raise ValueError("tensor parallel size must divide query and KV heads")
        model = vllm_config.model_config
        config = model.hf_config
        identity_matches = model.model == profile.target_model
        if not identity_matches:
            try:
                validate_snapshot_path(
                    model.model, profile.target_model, profile.target_revision
                )
                identity_matches = True
            except ValueError:
                pass
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            head_dim = config.hidden_size // config.num_attention_heads
        if (
            not identity_matches
            or model.revision != profile.target_revision
            or config.model_type != profile.target_type
            or config.num_hidden_layers != profile.layers
            or config.num_key_value_heads != profile.kv_heads
            or head_dim != profile.head_dim
            or getattr(config, "num_attention_heads", profile.query_heads)
            != profile.query_heads
            or getattr(config, "vocab_size", profile.vocab_size) != profile.vocab_size
            or model.dtype != torch.bfloat16
            or model.quantization is not None
            or getattr(model, "hf_overrides", None)
        ):
            raise ValueError(
                "decoder identity/geometry must match the pinned BF16 profile"
            )
        validate_target_config(config, profile=profile)
        if vllm_config.cache_config.cache_dtype not in {"auto", "bfloat16"}:
            raise ValueError("quantized KV caches are unsupported")
        if (
            not self._kv_transfer_config.is_kv_consumer
            or self._kv_transfer_config.is_kv_producer
        ):
            raise ValueError("OneTriangleConnector is consumer-only")
        self.block_size = vllm_config.cache_config.block_size
        if kv_cache_config is None:
            raise ValueError("decoder cache configuration is required")
        groups = kv_cache_config.kv_cache_groups
        if len(groups) != 1 or kv_cache_config.kv_tp_replicas != 1:
            raise ValueError("expected one nonreplicated full-attention cache group")
        group = groups[0]
        spec = group.kv_cache_spec
        expected_names = {
            f"model.layers.{i}.self_attn.attn" for i in range(self.profile.layers)
        }
        if (
            set(group.layer_names) != expected_names
            or len(group.layer_names) != self.profile.layers
            or not group.enable_kv_transfer
            or group.host_resident
            or group.is_eagle_group
            or type(spec) is not FullAttentionSpec
            or spec.num_kv_heads != self.profile.kv_heads // self.tp_size
            or spec.head_size != self.profile.head_dim
            or spec.head_size_v != self.profile.head_dim
            or spec.dtype != torch.bfloat16
            or spec.block_size != self.block_size
            or spec.kv_quant_mode.name != "NONE"
            or spec.sliding_window is not None
            or spec.attention_chunk_size is not None
            or spec.non_causal
        ):
            raise ValueError("unsupported decoder cache allocation specification")
        self.root = Path(
            self._kv_transfer_config.get_from_extra_config("shared_storage_path", "")
        )
        self.allow_cuda_ipc = self._kv_transfer_config.get_from_extra_config(
            "allow_cuda_ipc", False
        )
        if type(self.allow_cuda_ipc) is not bool:
            raise ValueError("CUDA IPC requires explicit boolean enablement")
        if not self.root.is_absolute():
            raise ValueError(
                "shared_storage_path must be an absolute private directory"
            )
        self.pending: dict[str, tuple[Any, dict[str, Any]]] = {}
        self.load_errors: set[int] = set()
        self.kv_caches: dict[str, torch.Tensor] = {}

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        expected = {
            f"model.layers.{i}.self_attn.attn" for i in range(self.profile.layers)
        }
        if set(kv_caches) != expected:
            raise ValueError(
                "decoder must register exactly the profile target attention caches"
            )
        for cache in kv_caches.values():
            if (
                cache.ndim != 4
                or tuple(cache.shape[1:])
                != (
                    self.profile.kv_heads // self.tp_size,
                    self.block_size,
                    2 * self.profile.head_dim,
                )
                or cache.dtype != torch.bfloat16
                or cache.device.type != "cuda"
            ):
                raise ValueError("unsupported allocated decoder cache view")
            extent = 1
            for stride, size in sorted(zip(cache.stride(), cache.shape)):
                if size > 1:
                    if stride < extent:
                        raise ValueError("decoder cache view overlaps itself")
                    extent = stride * size
        self.kv_caches = dict(kv_caches)

    def _manifest(self, request: Any) -> dict[str, Any] | None:
        params = request.kv_transfer_params
        if params is None:
            return (
                None  # Explicit native request, useful for an identical-engine control.
            )
        if not isinstance(params, dict) or set(params) != {"onetriangle_cache_id"}:
            raise ValueError("unsupported OneTriangle transfer parameters")
        return read_manifest(
            self.root,
            params["onetriangle_cache_id"],
            prompt_ids=request.prompt_token_ids,
            block_size=self.block_size,
            allow_cuda_ipc=self.allow_cuda_ipc,
            identity=self.profile.identity,
        )

    def get_num_new_matched_tokens(self, request: Any, num_computed_tokens: int):
        manifest = self._manifest(request)
        if manifest is None:
            return 0, False
        prefix = manifest["prefix_length"]
        return max(0, prefix - num_computed_tokens), False

    def update_state_after_alloc(
        self, request: Any, blocks: Any, num_external_tokens: int
    ):
        if num_external_tokens > 0:
            manifest = self._manifest(request)
            if manifest is None:
                raise RuntimeError("allocated external cache without a manifest")
            self.pending[request.request_id] = (request, manifest)

    def build_connector_meta(self, scheduler_output: Any) -> ImportMetadata:
        result = ImportMetadata()

        def add(request_id: str, block_ids: Any) -> None:
            item = self.pending.pop(request_id, None)
            if item is None:
                return
            request, manifest = item
            if block_ids is None or len(block_ids) != 1:
                raise ValueError("expected one full-attention cache group")
            result.requests.append(
                ImportRequest(
                    request_id,
                    manifest["cache_id"],
                    manifest["prefix_length"],
                    list(block_ids[0]),
                    list(request.prompt_token_ids),
                )
            )
            logger.info(
                "ONETRIANGLE_SCHEDULE request=%s prefix=%d target_scheduled=%d prompt=%d",
                request_id,
                manifest["prefix_length"],
                scheduler_output.num_scheduled_tokens[request_id],
                len(request.prompt_token_ids),
            )

        for request in scheduler_output.scheduled_new_reqs:
            add(request.req_id, request.block_ids)
        cached = scheduler_output.scheduled_cached_reqs
        for index, request_id in enumerate(cached.req_ids):
            if request_id in cached.resumed_req_ids:
                add(request_id, cached.new_block_ids[index])
        return result

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, ImportMetadata):
            raise TypeError("unexpected connector metadata")
        if not metadata.requests:
            return
        rank = get_tensor_model_parallel_rank()
        destinations = self.kv_caches
        if len(destinations) != self.profile.layers:
            raise RuntimeError("decoder cache registration did not complete")
        for request in metadata.requests:
            start = time.perf_counter()
            count = request.prefix_length // self.block_size
            failed_blocks = request.block_ids[:count]
            if (
                not count
                or request.prefix_length % self.block_size
                or len(failed_blocks) != count
            ):
                raise RuntimeError("invalid external cache block allocation")
            try:
                manifest = read_manifest(
                    self.root,
                    request.cache_id,
                    prompt_ids=request.prompt_ids,
                    block_size=self.block_size,
                    allow_cuda_ipc=self.allow_cuda_ipc,
                    identity=self.profile.identity,
                )
                if manifest["prefix_length"] != request.prefix_length:
                    raise ValueError("cache prefix changed after scheduling")
                # Validate all payloads before modifying any decoder cache page.
                packed = None
                with gpu_sync_allowed():
                    if manifest.get("transport") == "cuda-ipc":
                        packed = load_ipc_cache(
                            self.root, manifest, tp_rank=rank, tp_size=self.tp_size
                        )
                        staged = [
                            (
                                layer[..., : self.profile.head_dim],
                                layer[..., self.profile.head_dim :],
                            )
                            for layer in packed
                        ]
                    else:
                        staged = [
                            load_layer(self.root, manifest, i)
                            for i in range(self.profile.layers)
                        ]
                imported: set[int] = set()
                for name, destination in destinations.items():
                    match = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn\.attn$", name)
                    if match is None:
                        raise ValueError(f"unsupported decoder attention layer: {name}")
                    index = int(match.group(1))
                    if not 0 <= index < self.profile.layers or index in imported:
                        raise ValueError("unexpected or duplicated decoder cache layer")
                    key, value = staged[index]
                    with gpu_sync_allowed():
                        scatter_layer(
                            destination,
                            key,
                            value,
                            request.block_ids,
                            block_size=self.block_size,
                            tp_rank=0 if packed is not None else rank,
                            tp_size=1 if packed is not None else self.tp_size,
                        )
                    imported.add(index)
                if len(imported) != self.profile.layers:
                    raise ValueError(
                        f"loaded {len(imported)} of {self.profile.layers} target layers"
                    )
                del staged
                del packed
                with gpu_sync_allowed():
                    torch.cuda.synchronize()
            except (OSError, ValueError, SafetensorError) as error:
                with gpu_sync_allowed():
                    for destination in destinations.values():
                        blocks = torch.tensor(
                            failed_blocks, dtype=torch.long, device=destination.device
                        )
                        destination[blocks] = 0
                    torch.cuda.synchronize()
                self.load_errors.update(failed_blocks)
                logger.error(
                    "ONETRIANGLE_IMPORT_FAILED request=%s error=%s",
                    request.request_id,
                    error,
                )
                continue
            logger.info(
                "ONETRIANGLE_IMPORT request=%s cache=%s rank=%d tokens=%d layers=%d ms=%.3f",
                request.request_id,
                request.cache_id,
                rank,
                request.prefix_length,
                len(imported),
                (time.perf_counter() - start) * 1000,
            )

    def get_block_ids_with_load_errors(self) -> set[int]:
        errors, self.load_errors = self.load_errors, set()
        return errors

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self, layer_name: str, kv_layer: Any, attn_metadata: Any, **kwargs: Any
    ) -> None:
        return

    def wait_for_save(self) -> None:
        return

    def request_finished(self, request: Any, block_ids: list[int]):
        self.pending.pop(request.request_id, None)
        return False, None
