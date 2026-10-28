"""A mapped arm's source prefilled on a long-lived vLLM server (``configs/vllm.toml``, ``source_backend``):
:class:`VllmSource` is a drop-in for the HF source adapter in :func:`kvt.maps.bridge.mapped_prefix`. Per document it
asks the server once (``/v1/completions``, one token, ``kvt_capture`` params), reads the rows file the connector's
cache plugin writes (``kvt_vllm.layout.RowsFile``) and yields the adapter's RoPE-free slots range by range (an
adapter whose cache keeps only some rows converts them itself, ``slots_from_rows``); token features read the embedding
table, loaded alone from the checkpoint. :meth:`VllmSource.capture_stride` and :class:`VllmTeacher` give training rows
(stride positions, final hidden states)."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from kvt import paths
from kvt.config.schema import ModelSpec, VllmServer
from kvt.models.base import CacheSpec, ForwardOut, Slots

if TYPE_CHECKING:
    import httpx

    from kvt.maps.artifact import SlotMap

__all__ = ["CAPTURE_DIR", "VllmSource", "VllmTeacher", "check_map", "embedding", "snapshot"]

CAPTURE_DIR = "capture"
"""Capture files under the server's run directory."""


def snapshot(spec: ModelSpec) -> Path:
    """The local checkpoint directory of ``spec``'s pinned revision."""
    if Path(spec.hf_id).is_dir():
        return Path(spec.hf_id)
    org, name = spec.hf_id.split("/", 1)
    return paths.weights_cache(spec.hf_cache) / f"models--{org}--{name}" / "snapshots" / spec.revision


def _spec_tokenizer(spec: ModelSpec) -> Path:
    """The directory holding ``spec``'s pinned tokenizer files (``tokenizer_id@tokenizer_revision``)."""
    if Path(spec.tokenizer_id).is_dir():
        return Path(spec.tokenizer_id)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(spec.tokenizer_id, revision=spec.tokenizer_revision,
                                  cache_dir=str(paths.weights_cache(spec.hf_cache)),
                                  allow_patterns=["tokenizer*", "special_tokens_map.json", "chat_template*"]))


def checkpoint_tensor(spec: ModelSpec, suffix: str, device: str | torch.device = "cpu") -> Tensor:
    """The tensor of ``spec``'s checkpoint whose key is the shortest ending in ``.<suffix>``, as stored."""
    from safetensors import safe_open

    root = snapshot(spec)
    index = root / "model.safetensors.index.json"
    names = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    if names is None:
        with safe_open(str(root / "model.safetensors"), framework="pt") as f:
            names = {k: "model.safetensors" for k in f.keys()}
    keys = sorted((k for k in names if k == suffix or k.endswith("." + suffix)), key=len)
    if not keys:
        raise KeyError(f"{spec.name}: no {suffix} in {root}")
    with safe_open(str(root / names[keys[0]]), framework="pt", device="cpu") as f:
        return f.get_tensor(keys[0]).to(device)


def embedding(spec: ModelSpec, device: str | torch.device = "cpu") -> Tensor:
    """The input embedding table [V, d] of ``spec``'s checkpoint as stored (the HF adapter's own weight), under the
    first of the adapter's ``EMBED_KEYS`` the checkpoint has."""
    from kvt.models import registry

    keys = getattr(registry.adapter_class(spec.adapter), "EMBED_KEYS", ("embed_tokens.weight",))
    for k in keys[:-1]:
        try:
            return checkpoint_tensor(spec, k, device)
        except KeyError:
            pass
    return checkpoint_tensor(spec, keys[-1], device)


class _Embeddings(nn.Module):
    """``model.get_input_embeddings()`` of a weightless source (what :func:`kvt.maps.tokfeat.table` reads)."""

    def __init__(self, load: Callable[[], Tensor]) -> None:
        super().__init__()
        self._load, self._emb = load, None

    def get_input_embeddings(self) -> nn.Embedding:
        if self._emb is None:
            self._emb = nn.Embedding.from_pretrained(self._load(), freeze=True)
        return self._emb


def check_map(slot_map: SlotMap, captured: tuple[str, ...], spec: ModelSpec) -> None:
    """Every source slot ``slot_map`` reads is captured by the server's cache plugin or is a token feature; else a
    ValueError naming the slot."""
    from kvt.maps import tokfeat

    reads = {slot for lm in slot_map.layers for _layer, slot in lm.inputs}
    missing = sorted(reads - set(captured) - set(tokfeat.KINDS.values()))
    if missing:
        raise ValueError(f"{spec.name}: the map reads source slots {missing} that vLLM's KV cache does not hold (the "
                         f"cache plugin captures {list(captured)}); this map cannot take its source from vLLM")


def _complete(server: VllmServer, http: httpx.Client, ids: list[int], params: dict[str, Any], user: str,
              sleep: Callable[[float], None]) -> dict[str, Any]:
    """The reply's ``kv_transfer_params`` of a one-token completion of ``ids`` carrying ``params`` (retried on
    transport errors and 5xx)."""
    import httpx

    if len(ids) + 1 > server.max_model_len:
        raise ValueError(f"{len(ids)} prompt tokens > max_model_len {server.max_model_len} of vLLM server "
                         f"{server.name}")
    body = {"model": server.model, "prompt": list(ids), "max_tokens": 1, "temperature": 0.0, "n": 1, "user": user,
            "kv_transfer_params": params}
    err, reply = None, None
    for a in range(server.attempts):
        try:
            resp = http.post(f"{server.url}/v1/completions", json=body)
        except httpx.TransportError as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"
        else:
            if resp.status_code == 200:
                reply = resp.json()
                break
            err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code < 500:
                break
        sleep(min(30.0, 2.0 ** a))
    if reply is None:
        raise RuntimeError(f"vLLM server {server.name}: {user} of {len(ids)} tokens failed: {err}")
    return reply.get("kv_transfer_params") or {}


def _wait_file(server: VllmServer, path: Path, wait_s: float, poll_s: float, sleep: Callable[[float], None]) -> Path:
    """``path`` once the connector's writer renamed it into place; raises on its ``.err`` or after ``wait_s``."""
    err = Path(str(path) + ".err")
    end = time.monotonic() + wait_s
    while not path.is_file():
        if err.is_file():
            text = err.read_text().strip()
            err.unlink(missing_ok=True)
            raise RuntimeError(f"vLLM server {server.name}: {path.name} failed: {text}")
        if time.monotonic() > end:
            raise TimeoutError(f"vLLM server {server.name}: no file {path} after {wait_s} s")
        sleep(poll_s)
    return path


def _fresh_path(server: VllmServer) -> Path:
    """A fresh file path in ``server``'s capture directory."""
    out = paths.vllm_run_root() / server.name / CAPTURE_DIR
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{os.getpid()}-{uuid.uuid4().hex[:12]}.safetensors"


def _check_served(server: VllmServer, spec: ModelSpec, rec: dict[str, str], tp1: bool) -> None:
    """Raise :class:`kvt.gen.vllm.ServerMismatch` unless ``rec`` serves ``spec``'s revision and tokenizer (and TP 1
    when ``tp1``)."""
    from kvt.gen.vllm import ServerMismatch
    from kvt_vllm import tokenizer_sha

    want = {"revision": spec.revision, "tokenizer": tokenizer_sha(_spec_tokenizer(spec)), **({"tp": "1"} if tp1 else {})}
    diff = {k: (v, rec.get(k)) for k, v in want.items() if rec.get(k) != v}
    if diff:
        raise ServerMismatch(f"vLLM server {server.name} does not serve {spec.name} as kvt pins it (want, running): "
                             f"{diff}")


class VllmSource:
    """The source adapter surface of :func:`kvt.maps.bridge.mapped_prefix` / :class:`kvt.evals.arms.MappedPrefix` /
    :mod:`kvt.maps.tokfeat` on a running server of ``server``; the slot schema is the source adapter's cache spec.
    Rows sit on ``device``."""

    weightless = False
    prefill_chunk: int | None = None

    def __init__(self, server: VllmServer, spec: ModelSpec, *, device: str | torch.device = "cpu",
                 client: httpx.Client | None = None, check: bool = True, poll_s: float = 0.05,
                 wait_s: float = 1800.0, cache: CacheSpec | None = None) -> None:
        from kvt.models import registry
        from kvt.models.rope import RotaryCodec

        if server.model != spec.name:
            raise ValueError(f"vLLM server {server.name} serves {server.model}, not the source {spec.name}")
        self.server, self.spec, self.check = server, spec, check
        cls = registry.adapter_class(spec.adapter)
        self.kind = cls.kind
        cfg = registry.hf_config(spec)
        get = getattr(cfg, "get_text_config", None)
        self.model_type = str((get(decoder=True) if get is not None else cfg).model_type)
        self.cache = cls.cache_spec_for(spec, cfg) if cache is None else cache
        bad = [s.name for s in self.cache.slots if not s.per_token]
        if bad:
            raise ValueError(f"{spec.name}: slots {bad} are not one row per token; VllmSource captures token rows only")
        self.layer_devices = tuple(torch.device(device) for _ in range(self.cache.n_layers))
        self.dtype = torch.bfloat16
        self.model = _Embeddings(lambda: embedding(spec, device))
        self._layout = cls.layout_only(spec, str(device)) if hasattr(cls, "slots_from_rows") else None
        self._codecs = {} if self._layout is not None else \
            {s.name: RotaryCodec(s.rope, s.head_dim) for s in self.cache.slots if s.rope is not None}
        self._scales = cls.row_scales(spec, cfg, lambda key: checkpoint_tensor(spec, key))   # a key normed after RoPE
        self.http, self._own = client, client is None
        self.poll_s, self.wait_s = poll_s, wait_s
        self.served: dict[str, str] | None = None
        self.sleep: Callable[[float], None] = time.sleep
        self.captures = 0

    @property
    def input_device(self) -> torch.device:
        return self.layer_devices[0]

    # -- the server
    def connect(self) -> dict[str, str]:
        """``served.json`` of the live server: this config and connector code (``kvt.gen.vllm.connect``), the source's
        revision and tokenizer, a TP 1 server unless the plugin's cache is ``replicated``; else
        :class:`kvt.gen.vllm.ServerMismatch`."""
        from kvt.gen.vllm import connect
        from kvt_vllm import arch

        if self.http is None:
            import httpx

            self.http = httpx.Client(timeout=httpx.Timeout(7200.0, connect=30.0))
        rec = connect(self.server, self.http, check=self.check, sleep=self.sleep)
        if self.check:
            _check_served(self.server, self.spec, rec,
                          not getattr(arch.for_model_type(self.model_type), "replicated", False))
        self.served = rec
        return rec

    def provenance(self) -> dict[str, str]:
        """What every mapped row built from this source records (``served``)."""
        rec = self.served or {}
        return {"source_engine": f"{rec.get('engine', 'vllm')}:{self.server.name}"}

    def captured(self) -> tuple[str, ...]:
        """Source slots the cache plugin of the source's model type captures (none when it does not capture)."""
        from kvt_vllm import arch

        have = set(self.cache.slot_names)
        return tuple(s for s in getattr(arch.for_model_type(self.model_type), "captured", ()) if s in have)

    def kept(self, slot: str, layer: int, n: int) -> Tensor | None:
        """Positions of an ``n``-token capture at which ``slot`` holds rows (None: every position)."""
        return None if self._layout is None else self._layout.kept_columns(slot, layer, n)

    def check_map(self, slot_map: SlotMap) -> None:
        """:func:`check_map` against this server's plugin."""
        check_map(slot_map, self.captured(), self.spec)

    def _path(self) -> Path:
        """A fresh rows-file path in this server's capture directory."""
        return _fresh_path(self.server)

    def _ask(self, ids: list[int], path: Path, at: list[int] | None = None) -> Path:
        """Capture ``ids``' rows on the server into ``path`` (``at``: a strided capture at those positions); returns it
        once written."""
        if self.served is None:
            self.connect()
        assert self.http is not None
        kv: dict[str, Any] = {"kvt_capture": str(path), "kvt_capture_n": len(ids)}
        if at is not None:
            kv["kvt_capture_at"] = list(at)
        params = _complete(self.server, self.http, ids, kv, f"capture/{path.stem}", self.sleep)
        if params.get("kvt_capture") != str(path) or "kvt_capture_error" in params:
            raise RuntimeError(f"vLLM server {self.server.name} did not capture {len(ids)} rows: {params or 'no reply '
                               'params (is its connector this checkout?)'}")
        return self._wait(path)

    def _wait(self, path: Path) -> Path:
        """The file once the connector's writer renamed it into place; raises on its ``.err`` or after ``wait_s``."""
        return _wait_file(self.server, path, self.wait_s, self.poll_s, self.sleep)

    def _open(self, path: Path, n: int, names: tuple[str, ...] | None = None) -> Any:
        from kvt_vllm import code_digest
        from kvt_vllm.layout import RowsFile

        f = RowsFile(path)
        want = {"n": n, "revision": self.spec.revision, "connector": code_digest()}
        got = {"n": f.n, "revision": f.extra.get("revision"), "connector": f.extra.get("connector")}
        if self.check and got != want:
            raise RuntimeError(f"{path}: captured {got}, want {want}")
        names = self.captured() if names is None else names
        for s in names:
            missing = [i for i in self.cache.slot(s).layers if not f.has(s, i)]
            if missing:
                raise RuntimeError(f"{path}: slot {s} has no rows on layers {missing}")
        return f

    # -- capture (the adapter surface)
    def _slots(self, f: Any, start: int, end: int, stride: int) -> Slots:
        """RoPE-free slots [1, rows, width] of positions start, start + stride, ... < end (strip in float32, rounded
        once, as the HF adapters' ``to_slots``)."""
        dev = self.input_device
        pos = torch.arange(start, end, stride, device=dev)
        if self._layout is not None:   # the rows the cache keeps, as the adapter's cache_rows
            names = self.captured()
            rows = {s: [f.get(s, i, 0, f.n) for i in range(self.cache.n_layers)] for s in names}
            got = self._layout.slots_from_rows(rows, f.n, pos)
            return {s: [None if x is None else x.to(dev) for x in got[s]] for s in names}
        out: Slots = {}
        for name in self.captured():
            s = self.cache.slot(name)
            per: list[Tensor | None] = [None] * self.cache.n_layers
            scale = self._scales.get(name, [None] * self.cache.n_layers)
            for i in s.layers:
                x = f.get(name, i, start, end)[::stride][None].to(dev)
                if s.rope is None:
                    per[i] = x
                    continue
                y = x.float()
                if scale[i] is not None:
                    y = (y.unflatten(-1, (-1, s.head_dim)) * scale[i].to(dev)).flatten(-2)
                per[i] = self._codecs[name].strip_slot(y, pos).to(x.dtype)
            out[name] = per
        return out

    def capture_chunks(self, ids: Tensor, *, stride: int, chunk: int) -> Iterator[Slots]:
        """The base-class contract: one server capture, then rows [n * chunk, (n + 1) * chunk) per piece."""
        if chunk % stride:
            raise ValueError(f"chunk {chunk} must be a multiple of stride {stride}")
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError(f"VllmSource captures one sequence [1, T], got {tuple(ids.shape)}")
        seq = [int(t) for t in ids[0].tolist()]
        path = self._path()
        try:
            self._ask(seq, path)
            f = self._open(path, len(seq))
            self.captures += 1
            for a in range(0, len(seq), chunk):
                box = [self._slots(f, a, min(len(seq), a + chunk), stride)]
                yield box.pop()
            f.close()
        finally:
            path.unlink(missing_ok=True)

    def stride_slots(self) -> tuple[str, ...]:
        """Slots :meth:`capture_stride` returns: every captured slot whose per-token rows the server computes (the
        plugin's ``step_slots`` + ``block_slots`` when it has them)."""
        from kvt_vllm import arch

        plug = arch.for_model_type(self.model_type)
        if not hasattr(plug, "step_slots"):
            return self.captured()
        ok = set(plug.step_slots) | set(getattr(plug, "block_slots", ()))
        return tuple(s for s in self.captured() if s in ok)

    def capture_stride(self, ids: Tensor | list[int], positions: Tensor | list[int],
                       slots: tuple[str, ...] | None = None) -> Slots:
        """The adapter's ``to_slots`` columns ``positions`` (increasing) of ``ids`` from one server capture: slot -> per
        layer [1, p, w] on the input device, for ``slots`` (default :meth:`stride_slots`); the compressor states are
        refused (their per-token rows never exist in vLLM's cache)."""
        names = self.stride_slots() if slots is None else tuple(slots)
        bad = [s for s in names if s not in self.stride_slots()]
        if bad:
            raise ValueError(f"{self.spec.name}: vLLM computes no per-token rows of {bad} (its cache holds only "
                             f"their tails); capture_stride gives {list(self.stride_slots())}")
        t = torch.as_tensor(ids)
        seq = [int(x) for x in (t[0] if t.ndim == 2 else t).tolist()]
        at = torch.as_tensor(positions).long().cpu()
        if self._layout is None or not hasattr(self._layout, "slots_from_strided"):   # a cache keeping every row
            got = self.capture_slots(torch.tensor([seq]))
            return {s: [None if x is None else x[:, at.to(x.device)] for x in got[s]] for s in names}
        path = self._path()
        try:
            self._ask(seq, path, at.tolist())
            f = self._open(path, len(seq), names)
            self.captures += 1
            rows = {s: [f.get(s, i, 0, f.n) for i in range(self.cache.n_layers)] for s in names}
            got = self._layout.slots_from_strided(rows, len(seq), at)
            f.close()
        finally:
            path.unlink(missing_ok=True)
        dev = self.input_device
        return {s: [None if x is None else x.to(dev) for x in got[s]] for s in names}

    def capture_slots(self, ids: Tensor, *, stride: int = 1, chunk: int | None = None) -> Slots:
        """The base-class contract (``chunk`` is the server's business)."""
        n = max(1, int(ids.shape[-1]))
        parts = list(self.capture_chunks(ids, stride=stride, chunk=-(-n // stride) * stride))
        return {k: [None if parts[0][k][i] is None else torch.cat([p[k][i] for p in parts], dim=1)
                    for i in range(self.cache.n_layers)] for k in parts[0]}

    def prefill(self, ids: Tensor, *, logits_to_keep: int = 1, **kwargs: Any) -> ForwardOut:
        """A capture standing in for a prefill: ``cache`` = its RoPE-free slots (read by :meth:`to_slots`), no
        logits."""
        return ForwardOut(logits=torch.empty(0), cache=self.capture_slots(ids))

    def to_slots(self, cache: Slots, *, stride: int = 1, positions: Tensor | None = None) -> Slots:
        if positions is not None:
            raise ValueError("VllmSource captures unpadded sequences at positions 0..T-1")
        return {k: [None if x is None else x[:, ::stride] for x in per] for k, per in cache.items()}

    def capture_bytes(self) -> tuple[int, int]:
        """(rows bytes per token, 0): the server runs the forward."""
        return self.dtype.itemsize * sum(s.width * len(s.layers) for s in self.cache.slots), 0

    def stream_bytes(self, tokens: int) -> int:
        """Nothing held on the device across pieces (the rows file is read range by range)."""
        return 0

    def mappable_prefix(self, length: int) -> int:
        return int(length)

    def close(self) -> None:
        if self._own and self.http is not None:
            self.http.close()
            self.http = None


class VllmTeacher:
    """A model's final hidden states (its output embedding's input) from one prefill on a running server of
    ``server`` (``kvt_hidden``: the connector's runner hook saves them; no logits computed)."""

    def __init__(self, server: VllmServer, spec: ModelSpec, *, client: httpx.Client | None = None, check: bool = True,
                 poll_s: float = 0.05, wait_s: float = 1800.0) -> None:
        if server.model != spec.name:
            raise ValueError(f"vLLM server {server.name} serves {server.model}, not {spec.name}")
        self.server, self.spec, self.check = server, spec, check
        self.http, self._own = client, client is None
        self.poll_s, self.wait_s = poll_s, wait_s
        self.served: dict[str, str] | None = None
        self.sleep: Callable[[float], None] = time.sleep

    def connect(self) -> dict[str, str]:
        """``served.json`` of the live server: this config and connector code, ``spec``'s revision and tokenizer."""
        from kvt.gen.vllm import connect

        if self.http is None:
            import httpx

            self.http = httpx.Client(timeout=httpx.Timeout(7200.0, connect=30.0))
        rec = connect(self.server, self.http, check=self.check, sleep=self.sleep)
        if self.check:
            _check_served(self.server, self.spec, rec, False)
        self.served = rec
        return rec

    def hidden(self, ids: Tensor | list[int], start: int) -> Tensor:
        """Final hidden states [len(ids) - start, hidden] (bf16, CPU) at prompt positions [start, len(ids))."""
        from kvt_vllm import code_digest
        from kvt_vllm.layout import load_hidden

        t = torch.as_tensor(ids)
        seq = [int(x) for x in (t[0] if t.ndim == 2 else t).tolist()]
        if not 0 <= start < len(seq):
            raise ValueError(f"hidden-state start {start} outside a {len(seq)}-token prompt")
        if self.served is None:
            self.connect()
        assert self.http is not None
        path = _fresh_path(self.server)
        try:
            params = _complete(self.server, self.http, seq, {"kvt_hidden": str(path), "kvt_hidden_start": int(start)},
                               f"hidden/{path.stem}", self.sleep)
            if params.get("kvt_hidden") != str(path):
                raise RuntimeError(f"vLLM server {self.server.name} did not save hidden states: {params or 'no reply '
                                   'params (is its connector this checkout?)'}")
            x, meta = load_hidden(_wait_file(self.server, path, self.wait_s, self.poll_s, self.sleep))
        finally:
            path.unlink(missing_ok=True)
        want = {"start": start, "n": len(seq), "revision": self.spec.revision, "connector": code_digest()}
        got = {"start": meta["start"], "n": meta["n"], "revision": meta["extra"].get("revision"),
               "connector": meta["extra"].get("connector")}
        if self.check and got != want:
            raise RuntimeError(f"{path}: hidden states of {got}, want {want}")
        return x

    def close(self) -> None:
        if self._own and self.http is not None:
            self.http.close()
            self.http = None
