"""Opt-in reusable prefix metadata and overlapped CPU preparation.

One session has one caller and fixed, immutable tokenizer artifacts. Pass artifact
hashes (including tokenizer configuration), not mutable model names, as identities.
Changing either tokenizer requires a new session. No model/cache tensors are stored.
Only target tokenization and alignment run in the worker; source prefill stays on
the calling thread. Copies returned to callers isolate the bounded internal LRU.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from threading import Lock
from typing import Any, Iterator, TypeVar

import torch
from torch import Tensor

from .cross_family_alignment import token_overlap_weights
from .cross_family_alignment_fast import SparseTokenAlignment, token_overlap_plan

Result = TypeVar("Result")
Plan = Tensor | SparseTokenAlignment


@dataclass(frozen=True, slots=True)
class Tokenization:
    ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class PreparedPrefix:
    identity: str
    source: Tokenization
    target: Tokenization
    plan: Plan


def _copy_plan(plan: Plan) -> Plan:
    if isinstance(plan, Tensor):
        return plan.clone()
    return plan.clone()


def _copy_prepared(item: PreparedPrefix) -> PreparedPrefix:
    return PreparedPrefix(item.identity, item.source, item.target, _copy_plan(item.plan))


def _payload_bytes(item: PreparedPrefix) -> int:
    """Account encoded data, not Python allocator/RSS; entry cap also bounds objects."""
    tokens = len(item.source.ids) + len(item.target.ids)
    if isinstance(item.plan, Tensor):
        plan_bytes = item.plan.numel() * item.plan.element_size()
    else:
        plan_bytes = sum(t.numel() * t.element_size() for t in (
            item.plan.target_index, item.plan.source_index, item.plan.weight,
        )) + 8 * item.plan.target_tokens
        for bucket in item.plan._degree_buckets or ():
            plan_bytes += sum(t.numel() * t.element_size() for t in (
                bucket.target_index, bucket.edge_index,
            ))
    return len(item.identity) + 24 * tokens + plan_bytes


class PrefixPreprocessor:
    """Bounded single-caller metadata cache with optional preparation overlap.

    Simultaneous prepare/prefill/clear/close calls fail immediately. Close during
    an active operation fails as well; finish that operation before closing. A
    worker or callback failure leaves no new cache entry and drains worker work.
    max_bytes bounds accounted payload, not total interpreter/process memory.
    """

    def __init__(
        self, source_tokenizer: Any, target_tokenizer: Any, *,
        source_fingerprint: str, target_fingerprint: str, renderer_version: str,
        alignment: str = "sparse", max_entries: int = 16,
        max_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        if alignment not in {"sparse", "dense"}:
            raise ValueError("alignment must be sparse or dense overlap; right-edge is unsupported")
        if not all(isinstance(x, str) and x for x in (
            source_fingerprint, target_fingerprint, renderer_version,
        )):
            raise ValueError("tokenizer fingerprints and renderer version must be nonempty strings")
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 1
               for x in (max_entries, max_bytes)):
            raise ValueError("cache limits must be positive integers")
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self._alignment = alignment
        self._identity = json.dumps({
            "source": source_fingerprint, "target": target_fingerprint,
            "renderer": renderer_version, "algorithm": "character-overlap-v2",
            "representation": alignment, "add_special_tokens": False,
            "return_offsets_mapping": True,
        }, sort_keys=True, separators=(",", ":"))
        self._max_entries, self._max_bytes = max_entries, max_bytes
        self._cache: OrderedDict[str, tuple[PreparedPrefix, int]] = OrderedDict()
        self._bytes = self._hits = self._misses = self._evictions = 0
        self._busy = Lock()
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefix-preparation")

    @contextmanager
    def _operation(self) -> Iterator[None]:
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("PrefixPreprocessor is single-caller; an operation is active")
        try:
            if self._closed:
                raise RuntimeError("PrefixPreprocessor is closed")
            yield
        finally:
            self._busy.release()

    @property
    def stats(self) -> Mapping[str, int]:
        with self._operation():
            return {"hits": self._hits, "misses": self._misses,
                    "entries": len(self._cache), "payload_bytes": self._bytes,
                    "evictions": self._evictions}

    def _key(self, prefix: str) -> str:
        if not isinstance(prefix, str):
            raise TypeError("prefix must be text")
        return sha256((self._identity + "\0" + prefix).encode("utf-8")).hexdigest()

    @staticmethod
    def _encode(tokenizer: Any, prefix: str) -> Tokenization:
        encoded = tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
        ids = tuple(encoded["input_ids"])
        offsets = tuple(tuple(pair) for pair in encoded["offset_mapping"])
        if len(ids) != len(offsets) or any(type(x) is not int for x in ids):
            raise ValueError("tokenizer must return one integer ID and offset per token")
        return Tokenization(ids, offsets)

    def _finish(self, key: str, prefix: str, source: Tokenization) -> PreparedPrefix:
        target = self._encode(self.target_tokenizer, prefix)
        if self._alignment == "sparse":
            plan: Plan = token_overlap_plan(source.offsets, target.offsets, text_length=len(prefix))
        else:
            plan = torch.tensor(token_overlap_weights(
                source.offsets, target.offsets, text_length=len(prefix),
            ), dtype=torch.float32).reshape(len(target.ids), len(source.ids))
        return PreparedPrefix(key, source, target, plan)

    def _remember(self, item: PreparedPrefix) -> None:
        size = _payload_bytes(item)
        if size > self._max_bytes:
            return
        while self._cache and (len(self._cache) >= self._max_entries
                               or self._bytes + size > self._max_bytes):
            _, (_, old_size) = self._cache.popitem(last=False)
            self._bytes -= old_size
            self._evictions += 1
        self._cache[item.identity] = (item, size)
        self._bytes += size

    def _execute(
        self, prefix: str, callback: Callable[[tuple[int, ...]], Result], overlap: bool,
    ) -> tuple[PreparedPrefix, Result]:
        key = self._key(prefix)
        if key in self._cache:
            self._hits += 1
            item, _ = self._cache[key]
            self._cache.move_to_end(key)
            value = callback(item.source.ids)
            return _copy_prepared(item), value
        self._misses += 1
        source = self._encode(self.source_tokenizer, prefix)
        if overlap:
            future = self._executor.submit(self._finish, key, prefix, source)
            try:
                value = callback(source.ids)
            except BaseException:
                future.cancel()
                try:
                    future.result()
                except BaseException:
                    pass  # Preserve the callback failure after draining the worker.
                raise
            item = future.result()
        else:
            item = self._finish(key, prefix, source)
            value = callback(source.ids)
        self._remember(item)
        return _copy_prepared(item), value

    def prepare(self, prefix: str) -> PreparedPrefix:
        with self._operation():
            item, _ = self._execute(prefix, lambda ids: None, False)
            return item

    def prefill(
        self, prefix: str, source_prefill: Callable[[tuple[int, ...]], Result], *,
        overlap: bool = True,
    ) -> tuple[PreparedPrefix, Result]:
        with self._operation():
            return self._execute(prefix, source_prefill, overlap)

    def clear(self) -> None:
        with self._operation():
            self._cache.clear()
            self._bytes = 0

    def close(self) -> None:
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("PrefixPreprocessor is single-caller; an operation is active")
        try:
            if not self._closed:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._cache.clear()
                self._bytes = 0
                self._closed = True
        finally:
            self._busy.release()

    def __enter__(self) -> PrefixPreprocessor:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
