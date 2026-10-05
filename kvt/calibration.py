"""FineWeb calibration selection + content-space KV capture.

Lifted logic from the research capture stage: for each calibration document, run the
model with use_cache, strip RoPE off the keys (content space; values untouched),
subsample the sequence by a stride, and stack into a [layers, 1, heads, seq, dim]
tensor. Prefill and decode caches MUST be captured from identical tokens + stride so
their (batch, kv-heads, seq) axes line up for the ridge fit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from .cache_adapter import to_legacy_cache
from .data import load_and_select_dataset_samples, tokenize_samples
from .decode import _torch, model_device, runtime_dtype
from .modeling import QwenRotaryAdapter
from .registry import FINEWEB, DatasetPin


@dataclass(frozen=True, slots=True)
class CalibrationSpec:
    dataset: DatasetPin = FINEWEB
    train_sequences: int = 64
    sequence_length: int = 1024
    capture_stride: int = 4
    scan_limit: int = 10_000
    namespace: str = "kvt-fineweb-v1"

    def key(self) -> str:
        payload = {
            "dataset_id": self.dataset.dataset_id,
            "name": self.dataset.name,
            "split": self.dataset.split,
            "revision": self.dataset.revision,
            "train_sequences": self.train_sequences,
            "sequence_length": self.sequence_length,
            "capture_stride": self.capture_stride,
            "namespace": self.namespace,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["dataset"] = asdict(self.dataset)
        out["key"] = self.key()
        return out


def select_calibration_tokens(spec: CalibrationSpec, tokenizer: Any) -> list[list[int]]:
    """Deterministically select + tokenize calibration documents to exact length."""

    # Overscan: exact-length tokenization drops short docs, so select extra.
    manifest = load_and_select_dataset_samples(
        path=spec.dataset.dataset_id,
        name=spec.dataset.name,
        split=spec.dataset.split,
        count=min(spec.train_sequences * 8, spec.scan_limit),
        text_key=spec.dataset.text_key,
        namespace=spec.namespace,
        streaming=True,
        loader_kwargs={"revision": spec.dataset.revision},
        max_rows=spec.scan_limit,
    )
    tokenized = tokenize_samples(
        manifest.samples,
        tokenizer,
        sequence_length=spec.sequence_length,
        add_special_tokens=False,
        require_exact_length=True,
    )
    batches = [list(sample.token_ids) for sample in tokenized[: spec.train_sequences]]
    if len(batches) < spec.train_sequences:
        raise ValueError(
            f"only {len(batches)} calibration docs reached {spec.sequence_length} tokens; "
            f"needed {spec.train_sequences} (raise scan_limit)"
        )
    return batches


def capture_content_cache(
    model: Any, token_batches: list[list[int]], *, stride: int, dtype: str
) -> tuple[Any, Any]:
    """Return (keys, values) each shaped [layers, 1, kv_heads, seq_total, head_dim].

    Keys are in content space (RoPE stripped); values are untouched. Captured on the
    model's device, moved to CPU for stacking.
    """

    torch = _torch()
    rotary = QwenRotaryAdapter(model)
    device = model_device(model)
    rt_dtype = runtime_dtype(dtype)
    per_layer_keys: list[list[Any]] = []
    per_layer_values: list[list[Any]] = []
    for tokens in token_batches:
        input_ids = torch.tensor([tokens], device=device, dtype=torch.long)
        with torch.inference_mode():
            output = model(input_ids=input_ids, use_cache=True)
        legacy = to_legacy_cache(output.past_key_values)
        positions = torch.arange(input_ids.shape[1], device=device)
        if not per_layer_keys:
            per_layer_keys = [[] for _ in legacy]
            per_layer_values = [[] for _ in legacy]
        for layer_index, (key, value) in enumerate(legacy):
            content_key = rotary.strip_keys(key.float(), positions).to(dtype=rt_dtype)
            per_layer_keys[layer_index].append(content_key[:, :, ::stride, :].cpu())
            per_layer_values[layer_index].append(value.to(dtype=rt_dtype)[:, :, ::stride, :].cpu())
        del input_ids, output, legacy
    keys = torch.stack([torch.cat(chunks, dim=2) for chunks in per_layer_keys])
    values = torch.stack([torch.cat(chunks, dim=2) for chunks in per_layer_values])
    return keys, values
