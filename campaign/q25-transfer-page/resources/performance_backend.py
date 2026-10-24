"""Real CUDA resource factory for ``q25-transfer-page``.

Deployment example::

    KVT_SHARD="q25-72B=cuda:1,2,3" python campaign/q25-transfer-page/cli.py run \
      --resource-factory resources.performance_backend:create \
      --sweep sweeps/1018_g2n8_3b.json --output results/q25-transfer-page.jsonl

Run the command from ``campaign/q25-transfer-page`` (or put that directory on
``PYTHONPATH``).  Model and mapper revisions are resolved by the same registry,
run-config, and artifact-store APIs used by ``q25-full-benchmark/resources.py``.
``KVT_SHARD`` is deliberately not interpreted here: ``kvt.registry.load_model``
owns that convention and distributes the 72B decoder layers and their KV cache.
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ANCHOR_TOKENS = 128
MODEL_NAMES = ("q25-3B", "q25-7B", "q25-72B")


def _device(kind: str) -> str:
    return os.environ.get(
        f"Q25_TRANSFER_{kind.upper()}_DEVICE",
        os.environ.get("Q25_TRANSFER_DEVICE", "cuda:0" if kind == "source" else "cuda:1"),
    )


def _model_limit(model: Any) -> int | None:
    config = model.config
    values = [getattr(config, name, None) for name in ("max_position_embeddings", "max_sequence_length")]
    values = [int(value) for value in values if isinstance(value, (int, float)) and value > 0]
    return min(values) if values else None


def deterministic_token_ids(tokenizer: Any, length: int, seed: int) -> list[int]:
    """Return a reproducible, non-special Qwen token stream of exactly ``length``."""
    if length < 1:
        raise ValueError("context length must be positive")
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
    special = {int(value) for value in getattr(tokenizer, "all_special_ids", ())}
    candidates = [token for token in range(min(vocab_size, 8192)) if token not in special]
    if not candidates:
        raise ValueError("tokenizer has no usable non-special token IDs")
    # A full-period LCG drives indexing. Repetition is intentional: it avoids text
    # tokenization drift while constructing arbitrarily long, exact-size inputs.
    state = seed & 0xFFFFFFFF
    output: list[int] = []
    for _ in range(length):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        output.append(candidates[state % len(candidates)])
    return output


def _model_devices(model: Any) -> tuple[Any, ...]:
    import torch

    found: dict[str, Any] = {}
    for parameter in model.parameters():
        if parameter.device.type == "cuda":
            found[str(parameter.device)] = parameter.device
    if not found:
        device = torch.device(next(model.parameters()).device)
        if device.type == "cuda":
            found[str(device)] = device
    return tuple(found.values())


class PerformanceBackend:
    """One-process CUDA executor. Each ``measure`` call is exactly one repetition."""

    def __init__(self, resources: Mapping[str, Any]) -> None:
        self.models = resources["models"]
        self.tokenizers = resources["tokenizers"]
        self.mapper = resources["mapper"]
        self.source_rope = resources["source_rope"]
        self.target_rope = resources["target_rope"]
        self.mapper_path = str(resources["mapper_path"])
        self.mapper_digest = str(resources["mapper_digest"])
        self._prepared: tuple[str, int, int, int] | None = None
        self._tokens: Any = None
        self._oom: dict[tuple[str, int], str] = {}

    def metadata(self) -> Mapping[str, Any]:
        import torch

        return {
            "implementation": "q25-transfer-page/resources/performance_backend.py",
            "models": list(self.models),
            "mapper_path": self.mapper_path,
            "mapper_digest": self.mapper_digest,
            "anchor_tokens": ANCHOR_TOKENS,
            "boundary_protocol": "mapped sink1 retained in prefix plus native anchor128",
            "torch": torch.__version__,
            "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "kvt_shard": os.environ.get("KVT_SHARD", ""),
        }

    def feasibility(self, arm: Any, context_length: int, config: Any) -> tuple[bool, str | None]:
        if context_length <= ANCHOR_TOKENS and arm.kind == "transfer":
            return False, f"transfer requires more than anchor128 ({ANCHOR_TOKENS}) tokens"
        for name in filter(None, (arm.source_model, arm.model)):
            limit = _model_limit(self.models[name])
            required = context_length + int(config.decode_tokens)
            if limit is not None and required > limit:
                return False, f"{name} context limit {limit} < context+decode {required}"
        reason = self._oom.get((arm.name, context_length))
        if reason:
            return False, reason
        estimate = self._estimated_kv_bytes(arm, context_length + int(config.decode_tokens))
        free = self._free_cuda_bytes(arm)
        if free and estimate > int(sum(free.values()) * 0.85):
            return False, f"estimated KV/cache requirement {estimate} bytes exceeds CUDA headroom {sum(free.values())} bytes"
        return True, None

    def _estimated_kv_bytes(self, arm: Any, length: int) -> int:
        names = [arm.model] + ([arm.source_model] if arm.kind == "transfer" else [])
        total = 0
        for name in names:
            cfg = self.models[name].config
            layers = int(cfg.num_hidden_layers)
            heads = int(cfg.num_key_value_heads)
            dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
            total += 2 * layers * heads * dim * length * 2
        return total

    def _free_cuda_bytes(self, arm: Any) -> dict[str, int]:
        import torch

        devices: dict[str, int] = {}
        for name in filter(None, (arm.source_model, arm.model)):
            for device in _model_devices(self.models[name]):
                free, _total = torch.cuda.mem_get_info(device)
                devices[str(device)] = int(free)
        return devices

    def prepare(self, arm: Any, context_length: int, config: Any) -> None:
        import torch

        key = (arm.name, context_length, int(config.seed), int(config.decode_tokens))
        if self._prepared == key:
            return
        tokenizer = self.tokenizers[arm.source_model or arm.model]
        ids = deterministic_token_ids(tokenizer, context_length, int(config.seed))
        self._tokens = torch.tensor([ids], dtype=torch.long, device="cpu")
        self._prepared = key
        gc.collect()
        torch.cuda.empty_cache()
        # ``run_campaign`` owns the exact warmup count. Keeping prepare free of
        # model execution avoids silently doubling warmups and makes resumed runs
        # follow the same protocol as fresh runs.

    def measure(self, arm: Any, context_length: int, config: Any) -> Mapping[str, Any]:
        key = (arm.name, context_length, int(config.seed), int(config.decode_tokens))
        if self._prepared != key:
            self.prepare(arm, context_length, config)
        return self._run(arm, config, record=True)

    @staticmethod
    def _sync(devices: Sequence[Any]) -> None:
        import torch

        for device in devices:
            torch.cuda.synchronize(device)

    @staticmethod
    def _elapsed(devices: Sequence[Any], operation: Any) -> tuple[Any, float]:
        PerformanceBackend._sync(devices)
        started = time.perf_counter()
        value = operation()
        PerformanceBackend._sync(devices)
        return value, (time.perf_counter() - started) * 1000.0

    def _run(self, arm: Any, config: Any, *, record: bool) -> Mapping[str, Any]:
        import torch
        from kvt import arm as arm_mod

        target = self.models[arm.model]
        source = self.models.get(arm.source_model) if arm.source_model else None
        devices = tuple(dict.fromkeys((*(_model_devices(source) if source else ()), *_model_devices(target))))
        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)
        self._sync(devices)
        total_start = time.perf_counter()
        source_ms = mapping_ms = native_sink_ms = 0.0
        tokens = self._tokens

        if arm.kind == "transfer":
            prefix, anchor = tokens[:, :-ANCHOR_TOKENS], tokens[:, -ANCHOR_TOKENS:]
            source_output, source_ms = self._elapsed(
                devices,
                lambda: source(input_ids=prefix.to(next(source.parameters()).device), use_cache=True, logits_to_keep=1),
            )
            cache, mapping_ms = self._elapsed(
                devices,
                lambda: arm_mod.bridge_cache(source, target, self.mapper, source_output.past_key_values,
                                             bridge="mapped", source_rope=self.source_rope,
                                             target_rope=self.target_rope),
            )
            # Match the frozen quality recipe exactly: replace the mapped KV at
            # position zero with a native 72B sink token, then recompute the final
            # 128 context tokens natively on top of the hybrid cache.
            native_sink, native_sink_ms = self._elapsed(
                devices,
                lambda: arm_mod.native_prefix_cache(target, tokens[:, :1]),
            )
            cache = arm_mod.splice_native_sink(native_sink, cache, 1)
            boundary, boundary_ms = self._elapsed(devices, lambda: arm_mod.run_on_prefix(target, anchor, cache))
        else:
            # Native TTFT is a single non-overlapping boundary phase: exact context
            # prefill through the logits used to select the first generated token.
            def native_boundary() -> Any:
                prefix_cache = arm_mod.native_prefix_cache(target, tokens[:, :-1])
                return arm_mod.run_on_prefix(target, tokens[:, -1:], prefix_cache)
            boundary, boundary_ms = self._elapsed(devices, native_boundary)

        next_token = torch.argmax(boundary.logits, dim=-1, keepdim=True).to("cpu")
        cache = boundary.cache

        def decode() -> None:
            nonlocal cache, next_token
            for _ in range(int(config.decode_tokens)):
                result = arm_mod.run_on_prefix(target, next_token, cache)
                cache = result.cache
                next_token = torch.argmax(result.logits, dim=-1, keepdim=True).to("cpu")

        _unused, decode_ms = self._elapsed(devices, decode)
        self._sync(devices)
        total_ms = (time.perf_counter() - total_start) * 1000.0
        peak = sum(int(torch.cuda.max_memory_allocated(device)) for device in devices)
        result = {
            "total_latency_ms": total_ms,
            "target_first_token_ms": boundary_ms,
            "decode_tokens": int(config.decode_tokens),
            "decode_ms": decode_ms,
            "peak_gpu_memory_bytes": peak,
        }
        if arm.kind == "transfer":
            result.update(source_prefill_ms=source_ms, mapping_ms=mapping_ms,
                          native_sink_ms=native_sink_ms)
        del cache, boundary
        if record:
            return result
        return result

    def close(self) -> None:
        import torch

        self._tokens = None
        self._prepared = None
        gc.collect()
        torch.cuda.empty_cache()


def create(*, arms: Sequence[Any], sweep_path: str | Path, provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Load pinned 3B/7B/72B checkpoints and the frozen 3B-to-72B mapper."""
    del provenance
    from kvt import store
    from kvt.mapper import load_mapper_artifact
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model
    from kvt.runconfig import RunConfig, register

    required: list[str] = []
    for arm in arms:
        for name in (arm.source_model, arm.model):
            if name and name not in required:
                required.append(name)
    if not required:
        raise ValueError("at least one performance arm is required")

    models: dict[str, Any] = {}
    tokenizers: dict[str, Any] = {}
    for name in required:
        kind = "source" if name == "q25-3B" else "target"
        bundle = load_model(name, device=_device(kind), dtype="bfloat16")
        models[name], tokenizers[name] = bundle.model.eval(), bundle.tokenizer

    resources: dict[str, Any] = {
        "models": models,
        "tokenizers": tokenizers,
        "mapper": None,
        "mapper_path": "",
        "mapper_digest": "",
        "source_rope": None,
        "target_rope": None,
    }
    if any(arm.kind == "transfer" for arm in arms):
        rc = RunConfig.from_dict(json.loads(Path(sweep_path).read_text()))
        calibration = rc.calibration_spec()
        register(rc)
        record = store.find("q25-3B", "q25-72B", lam=rc.ridge_lambda,
                            stride=calibration.capture_stride, standardize=False,
                            calib_key=calibration.key(), method=rc.method, k=None)
        if record is None:
            raise FileNotFoundError(
                f"missing frozen mapper q25-3B->q25-72B @ {calibration.key()} ({rc.method})"
            )
        resources.update(
            mapper=load_mapper_artifact(record.path, device=_device("target")),
            mapper_path=record.path,
            mapper_digest=record.digest,
            source_rope=QwenRotaryAdapter(models["q25-3B"]),
            target_rope=QwenRotaryAdapter(models["q25-72B"]),
        )
    resources["performance_backend"] = PerformanceBackend(resources)
    return resources
