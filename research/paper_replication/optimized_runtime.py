"""Bounded, request-local HeteroFold inference and explicit context repair.

The cache producer retains source tokenization metadata. Receiver timing includes
validation, receiver tokenization, alignment, payload copy, all target prefix
work, mapping, and replay. No target context work is hidden in source setup.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from benchmark_latency import (
    Table4Benchmark, _pad_batch, _raw_bytes, _transfer_raw, timed_stage,
)
from heterofold import (
    OffsetAlignmentError, encode_with_offsets, rotate_half, shared_boundary_alignment,
)


@dataclass(frozen=True)
class SourceRecord:
    text_sha256: str
    ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]


class SourceRawCache(dict):
    """K/V mapping with immutable producer-side row/token provenance attached."""

    def __init__(self, raw: Mapping[str, Sequence[Tensor]], records: Sequence[SourceRecord]):
        super().__init__(raw)
        self.records = tuple(records)

    @property
    def metadata(self) -> dict[str, Any]:
        return {"text_sha256": [record.text_sha256 for record in self.records],
                "source_ids": [list(record.ids) for record in self.records],
                "source_offsets": [list(record.offsets) for record in self.records],
                "source_offsets_retained_at_capture": True}


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encode_token_ids(tokenizer: Any, text: str) -> list[int]:
    """Encode one plain-text partition without offsets or round-trip decoding.

    Match encode_with_offsets' no-special-token policy, including its Tekken
    fallback, while omitting alignment-only work from the native baseline.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_attention_mask=False)
    except (TypeError, ValueError, NotImplementedError, AttributeError) as error:
        try:
            raw = tokenizer.tokenizer.instruct_tokenizer.tokenizer
        except AttributeError:
            raise ValueError("tokenizer has neither token-ID API nor Tekken backend") from error
        return [int(token) for token in raw.encode(text, bos=False, eos=False)]
    return [int(token) for token in encoded["input_ids"]]


# Tokenizer vocabularies are frozen during a benchmark. Hold backend objects with
# the cache to prevent object-ID reuse, and bound both retained backends/pieces.
_TEKKEN_PIECE_CACHES: OrderedDict[int, tuple[Any, dict[int, bytes]]] = OrderedDict()
_MAX_PIECE_BACKENDS = 2
_MAX_CACHED_PIECES = 65536


def fast_encode_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Exact receiver offsets with vectorized UTF-8 boundary counting for Tekken.

    Ordinary HF tokenizers retain the existing verified offset path. The Tekken
    vocabulary must stay frozen; byte pieces are cached per backend identity,
    never per input text. Every call still verifies its complete byte roundtrip.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    try:
        raw = tokenizer.tokenizer.instruct_tokenizer.tokenizer
    except AttributeError:
        return encode_with_offsets(tokenizer, text)
    if not callable(getattr(raw, "id_to_byte_piece", None)):
        return encode_with_offsets(tokenizer, text)
    key = id(raw)
    if key not in _TEKKEN_PIECE_CACHES:
        _TEKKEN_PIECE_CACHES[key] = (raw, {})
        if len(_TEKKEN_PIECE_CACHES) > _MAX_PIECE_BACKENDS:
            _TEKKEN_PIECE_CACHES.popitem(last=False)
    _TEKKEN_PIECE_CACHES.move_to_end(key)
    _backend, cache = _TEKKEN_PIECE_CACHES[key]
    try:
        ids = [int(token) for token in raw.encode(text, bos=False, eos=False)]
        pieces = []
        for token in ids:
            piece = cache.get(token)
            if piece is None:
                piece = raw.id_to_byte_piece(token)
                if not isinstance(piece, bytes):
                    raise OffsetAlignmentError("Tekken byte pieces must be bytes")
                if len(cache) < _MAX_CACHED_PIECES:
                    cache[token] = piece
            pieces.append(piece)
    except OffsetAlignmentError:
        raise
    except Exception as error:
        raise OffsetAlignmentError("Tekken lossless encoding failed") from error
    payload = text.encode("utf-8")
    if b"".join(pieces) != payload:
        raise OffsetAlignmentError("Tekken pieces do not reproduce input bytes")

    # At byte boundary b count only complete Unicode characters, exactly as
    # bisect_right(character_byte_ends, b) does in the reference implementation.
    # A byte ends its character when the following byte is not a continuation.
    complete = np.empty(len(payload) + 1, dtype=np.int64)
    complete[0] = 0
    if payload:
        octets = np.frombuffer(payload, dtype=np.uint8)
        ends_character = np.empty(len(payload), dtype=np.bool_)
        ends_character[:-1] = (octets[1:] & 0xC0) != 0x80
        ends_character[-1] = True
        np.cumsum(ends_character, dtype=np.int64, out=complete[1:])
    boundaries = np.empty(len(pieces) + 1, dtype=np.int64)
    boundaries[0] = 0
    np.cumsum(np.fromiter(map(len, pieces), dtype=np.int64, count=len(pieces)),
              out=boundaries[1:])
    characters = complete[boundaries].tolist()
    return ids, list(zip(characters[:-1], characters[1:]))


def repair_boundaries(length: int, anchor_tokens: int, replay_tokens: int) -> tuple[int, int]:
    """Anchor gets precedence when requested repairs would overlap."""
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
           for value in (length, anchor_tokens, replay_tokens)):
        raise ValueError("token counts must be nonnegative integers")
    anchor = min(anchor_tokens, length)
    return anchor, min(replay_tokens, length - anchor)


class RequestMapper:
    """Reuse gathered source projections until their final consuming layer."""

    def __init__(self, mapper: Any, raw: Mapping[str, Sequence[Tensor]], alignment: Tensor):
        self.mapper, self.raw, self.alignment = mapper, raw, alignment
        self.last_use = {source: layer for layer, neighbors in enumerate(mapper.neighbors)
                         for source in neighbors}
        self.gathered: dict[tuple[str, int], Tensor] = {}
        self.gather_count = 0
        self.peak_entries = 0

    def map_layer(self, layer: int, kind: str) -> Tensor:
        features = []
        for source in self.mapper.neighbors[layer]:
            key = (kind, source)
            if key not in self.gathered:
                tensor = self.raw[kind][source]
                indices = self.alignment.to(tensor.device)[:, :, None].expand(
                    -1, -1, tensor.shape[-1])
                self.gathered[key] = tensor.gather(1, indices)
                self.gather_count += 1
                self.peak_entries = max(self.peak_entries, len(self.gathered))
            features.append(self.gathered[key])
        # Keep the original concatenation, cast, divide, matmul, add order.
        x = torch.cat(features, dim=-1).to(self.mapper.device, self.mapper.dtype)
        entry = self.mapper.maps[kind][layer]
        output = (x / entry["rms"]) @ entry["affine"] + entry["bias"]
        for source in set(self.mapper.neighbors[layer]):
            if self.last_use[source] == layer:
                del self.gathered[kind, source]
        return output


def append_with_rope(target: Any, cache: Any, raw_k: Tensor, raw_v: Tensor,
                     layer: int, cos: Tensor, sin: Tensor) -> None:
    """Original decoder cache arithmetic with request-shared rotary factors."""
    batch, length, _ = raw_k.shape
    keys = raw_k.to(target.device, target.dtype).reshape(
        batch, length, target.kv_heads, target.head_dim)
    norm = getattr(target.layers[layer].self_attn, "k_norm", None)
    if norm is not None:
        keys = norm(keys)
    keys = keys.transpose(1, 2)
    keys = keys * cos[:, None] + rotate_half(keys) * sin[:, None]
    values = raw_v.to(target.device, target.dtype).reshape(
        batch, length, target.kv_heads, target.head_dim).transpose(1, 2)
    cache.update(keys, values, layer)


class OptimizedTable4Benchmark(Table4Benchmark):
    @torch.no_grad()
    def prepare_source(self, rows: Sequence[Mapping[str, Any]]) -> tuple[SourceRawCache, dict[str, Any]]:
        if not rows:
            raise ValueError("empty source batch")
        records = []
        for row in rows:
            text = str(row["text"])
            ids, offsets = encode_with_offsets(self.source_tokenizer, text)
            if not ids:
                raise ValueError("empty source context")
            records.append(SourceRecord(_text_hash(text), tuple(ids), tuple(offsets)))
        ids, mask = _pad_batch([record.ids for record in records], self.source.device)
        raw = SourceRawCache(self.source.capture_gpu(ids, mask), records)
        return raw, raw.metadata

    def capture_source_only(self, rows: Sequence[Mapping[str, Any]]) -> SourceRawCache:
        return self.prepare_source(rows)[0]

    def _receiver_tokens(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not rows:
            raise ValueError("empty receiver batch")
        articles, offsets, suffixes = [], [], []
        for row in rows:
            article, spans = fast_encode_with_offsets(self.receiver_tokenizer, str(row["text"]))
            suffix, _ = fast_encode_with_offsets(self.receiver_tokenizer, "\n\n" + str(row["question"]))
            articles.append(article)
            offsets.append(spans)
            suffixes.append(suffix + list(self.framing.back))
        if len({len(ids) for ids in articles}) != 1:
            raise ValueError("receiver article lengths differ inside batch")
        if len({len(ids) for ids in suffixes}) != 1:
            raise ValueError("receiver suffix lengths differ inside batch")
        return {"receiver_ids": articles, "receiver_offsets": offsets, "suffix_ids": suffixes}

    def _validate_source(self, rows: Sequence[Mapping[str, Any]], source_raw: SourceRawCache) -> None:
        if not isinstance(source_raw, SourceRawCache):
            raise ValueError("source cache lacks producer tokenization metadata")
        if len(rows) != len(source_raw.records):
            raise ValueError("source cache batch mismatch")
        for row, record in zip(rows, source_raw.records, strict=True):
            if _text_hash(str(row["text"])) != record.text_sha256:
                raise ValueError("source cache text hash mismatch")
        for kind in ("k", "v"):
            if len(source_raw[kind]) != self.mapper.geometry.source_layers:
                raise ValueError("source cache layer count mismatch")
            for tensor in source_raw[kind]:
                if (tensor.ndim != 3 or tensor.shape[0] != len(rows)
                        or tensor.shape[1] != max(len(record.ids) for record in source_raw.records)
                        or tensor.shape[2] != self.mapper.geometry.source_width):
                    raise ValueError("source cache tensor geometry mismatch")

    @torch.no_grad()
    def build_transfer_cache(self, rows: Sequence[Mapping[str, Any]], source_raw: SourceRawCache,
                             *, anchor_tokens: int = 0, replay_tokens: int = 0
                             ) -> tuple[Any, Tensor, dict[str, Any]]:
        stages: dict[str, float] = {}
        with timed_stage(stages, "tokenization_alignment_ms", self.devices):
            self._validate_source(rows, source_raw)
            tokens = self._receiver_tokens(rows)
            length = len(tokens["receiver_ids"][0])
            anchor, replay = repair_boundaries(length, anchor_tokens, replay_tokens)
            end = length - replay
            alignment = torch.as_tensor([
                shared_boundary_alignment(record.offsets, offsets)[anchor:end]
                for record, offsets in zip(source_raw.records, tokens["receiver_offsets"], strict=True)
            ], dtype=torch.long, device=self.target.device)
            front = torch.as_tensor([list(self.framing.front) + article[:anchor]
                                    for article in tokens["receiver_ids"]],
                                   dtype=torch.long, device=self.target.device)
            suffix = torch.as_tensor([article[end:] + question for article, question in zip(
                tokens["receiver_ids"], tokens["suffix_ids"], strict=True)],
                dtype=torch.long, device=self.target.device)
        with timed_stage(stages, "source_to_target_payload_ms", self.devices):
            transferred = _transfer_raw(source_raw, self.target.device) if end > anchor else None
        gather_count = peak_entries = 0
        with timed_stage(stages, "mapping_cache_construction_ms", self.devices):
            cache = self.target.prefix_cache(front)
            if end > anchor:
                start = len(self.framing.front) + anchor
                positions = torch.arange(start, len(self.framing.front) + end,
                                         device=self.target.device)[None].expand(len(rows), -1)
                cos, sin = self.target._rope(end - anchor, positions, len(rows))
                request = RequestMapper(self.mapper, transferred, alignment)
                for layer in range(self.mapper.geometry.receiver_layers):
                    mapped_k = request.map_layer(layer, "k")
                    mapped_v = request.map_layer(layer, "v")
                    append_with_rope(self.target, cache, mapped_k, mapped_v, layer, cos, sin)
                    del mapped_k, mapped_v
                gather_count, peak_entries = request.gather_count, request.peak_entries
                if request.gathered:
                    raise RuntimeError("request gather cache did not evict all entries")
        metadata = {
            "batch_size": len(rows), "receiver_article_tokens": length,
            "anchor_tokens_requested": anchor_tokens, "replay_tokens_requested": replay_tokens,
            "anchor_tokens": anchor, "replay_tokens": replay,
            "mapped_context_tokens": end - anchor,
            "receiver_context_prefill_tokens": anchor + replay,
            "receiver_prefix_tokens": front.shape[1], "receiver_suffix_tokens": suffix.shape[1],
            "receiver_question_and_chat_back_tokens": len(tokens["suffix_ids"][0]),
            "cache_prefix_tokens": len(self.framing.front) + end,
            "target_native_tokens_total": front.shape[1] + suffix.shape[1],
            "source_offsets_retained_at_capture": True,
            "payload_bytes": _raw_bytes(source_raw) if transferred is not None else 0,
            "gather_count": gather_count, "peak_gather_entries": peak_entries,
            "repair_note": "anchor is exact native; replay attends to the hybrid prefix",
        }
        return cache, suffix, {"stages": stages, "metadata": metadata}

    @torch.no_grad()
    def transfer_once(self, rows: Sequence[Mapping[str, Any]], source_raw: SourceRawCache,
                      mark_receiver_baseline: Any | None = None, *, anchor_tokens: int = 0,
                      replay_tokens: int = 0) -> dict[str, Any]:
        if mark_receiver_baseline is not None:
            mark_receiver_baseline()
        cache, suffix, details = self.build_transfer_cache(
            rows, source_raw, anchor_tokens=anchor_tokens, replay_tokens=replay_tokens)
        stages = details["stages"]
        with timed_stage(stages, "receiver_question_to_first_logit_ms", self.devices):
            logits = self.target.first_logits(suffix, cache)
            _ = logits[:, -1, :].float().sum().item()
        return {"total_ms": sum(stages.values()), "stages": stages,
                "metadata": details["metadata"], "payload_bytes": details["metadata"]["payload_bytes"],
                "first_token_argmax": logits[:, -1, :].argmax(-1).tolist()}

    @torch.no_grad()
    def native_once(self, rows: Sequence[Mapping[str, Any]],
                    mark_receiver_baseline: Any | None = None) -> dict[str, Any]:
        if mark_receiver_baseline is not None:
            mark_receiver_baseline()
        stages: dict[str, float] = {}
        with timed_stage(stages, "tokenization_template_ms", self.devices):
            if not rows:
                raise ValueError("empty receiver batch")
            articles, suffixes = [], []
            for row in rows:
                articles.append(encode_token_ids(self.receiver_tokenizer, str(row["text"])))
                suffixes.append(encode_token_ids(self.receiver_tokenizer, "\n\n" + str(row["question"]))
                                + list(self.framing.back))
            if len({len(article) for article in articles}) != 1:
                raise ValueError("receiver article lengths differ inside batch")
            if len({len(suffix) for suffix in suffixes}) != 1:
                raise ValueError("receiver suffix lengths differ inside batch")
            ids = torch.as_tensor([list(self.framing.front) + article + suffix
                                   for article, suffix in zip(articles, suffixes, strict=True)],
                                  dtype=torch.long, device=self.target.device)
        with timed_stage(stages, "native_prefill_to_first_logit_ms", self.devices):
            logits = self.target.first_logits(ids)
            _ = logits[:, -1, :].float().sum().item()
        return {"total_ms": sum(stages.values()), "stages": stages,
                "first_token_argmax": logits[:, -1, :].argmax(-1).tolist()}

    @torch.no_grad()
    def fresh_source_once(self, rows: Sequence[Mapping[str, Any]],
                          mark_receiver_baseline: Any | None = None, *, anchor_tokens: int = 0,
                          replay_tokens: int = 0) -> dict[str, Any]:
        if mark_receiver_baseline is not None:
            mark_receiver_baseline()
        stages: dict[str, float] = {}
        with timed_stage(stages, "fresh_source_tokenization_prefill_ms", self.devices):
            raw, _ = self.prepare_source(rows)
        result = self.transfer_once(rows, raw, anchor_tokens=anchor_tokens, replay_tokens=replay_tokens)
        stages.update(result["stages"])
        return {**result, "stages": stages, "total_ms": sum(stages.values())}
