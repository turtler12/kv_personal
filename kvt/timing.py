"""timing: the CANONICAL split-GPU TTFT protocol, on exactly the prompts evaluate-benchmark scores.

Protocol = research/router/research/real_kv_transfer/split_gpu_ttft_cost.py (the harness behind
the headline Qwen3 8B->32B "time saved" table, results/qwen3-8b-to-32b-*/report/RESULTS.md):

  * prefill model A resident on --source-device (cuda:0), decode model B + mapper resident on
    --target-device (cuda:1), both loaded for the whole run;
  * kvt.latency.synchronized_benchmark (byte-identical copy of research latency.py): perf_counter
    between synchronizations of BOTH devices around every call; 10 warmups + 30 repetitions
    (>= 30 enforced); p50 / p95 / mean;
  * native arms use logits_to_keep=1 and return last-position logits; cache-transfer source
    prefills call the verified Qwen text backbone directly because only its cache is consumed;
  * arms:
        native(B)     = B prefills the whole prompt                    ("target_native")
        native(A)     = A prefills the whole prompt (small model alone; extra, not a baseline)
        A->B(full)    = A prefills all but the last token (chat: the whole user turn), sync,
                        copy the cache cuda:0 -> cuda:1, sync, ridge map (strip A RoPE, map,
                        apply B RoPE), B decodes the boundary token     ("ridge_mapped_e2e")
        A->B(ctx)     = same, but A prefills only the document and B decodes the question
                        (extension for context+question benchmarks; not in the research harness)
  * components (each benchmarked on its own, as research): A prefill, cache transfer, mapping
    only, injection (B decodes the boundary on the mapped cache);
  * speedup = native(bigger model) p50 / A->B e2e p50 ("always-big").

Only the prompts differ from the research harness (which sliced one calibration-text stream to
fixed lengths): here they are the scored rows -- same spec, --option-format, --examples,
tokenization and hand-off points; `samples` of them per benchmark (one question per document
for split benchmarks). Models that need CPU offload (KVT_MAX_GPU_GB) are refused.

Every measurement is cached under $KVT_CACHE_ROOT/timing/<gpu>/<suite>.json, keyed per item.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from functools import wraps
import inspect
import os
import time
from typing import Any

import numpy as np

from . import cache as cache_mod
from . import store
from .benchmarks import get_specs, load_benchmark_rows
from .benchmarks.spec import with_bos, with_chat_options, with_letter_options
from .calibration import CALIBRATIONS
from .decode import _torch, empty_cuda
from .device import cache_to_device
from .latency import PhaseTimingSummary, synchronized_benchmark
from .mapper import load_mapper_artifact
from .modeling import QwenRotaryAdapter
from .registry import gpu_budget_gb, load_model, resolve

_LAMBDA, _STRIDE, _STANDARDIZE = 0.01, 4, False  # same mapper settings as evaluate_benchmark
_SOURCE_PREFILL_MODE = "cache-only-qwen-base-model-v1"


def _tokenizer(name: str) -> Any:
    from transformers import AutoTokenizer  # lazy; tokenizer only, no weights

    pin = resolve(name)
    return AutoTokenizer.from_pretrained(pin.model_id, revision=pin.revision)


def scored_spec(benchmark: str, option_format: str, bos: bool = False) -> Any:
    """The exact spec evaluate-benchmark scores for (benchmark, option_format, bos)."""

    (spec,) = get_specs([benchmark])
    if option_format == "letters":
        spec = with_letter_options(spec)
    elif option_format == "chat":
        spec = with_chat_options(spec)
    elif option_format != "text":
        raise ValueError(f"unknown option_format {option_format!r}")
    return with_bos(spec) if bos else spec


def _items(spec: Any, tok: Any, *, examples: int | None, samples: int) -> list[dict[str, Any]]:
    """Items to time, drawn from EXACTLY the rows evaluate-benchmark scores (same spec, same
    --examples), tokenized and split by the evaluation's own helpers:
    {'id', 'ids' (full prompt tokens), 'ctx' (ctx-mode hand-off) or None, 'full' (full-mode hand-off)}.
    Split benchmarks: one question per document, spread across documents."""

    from .evaluate_benchmark import _encode, _split_tokens, _user_turn_end

    rows = load_benchmark_rows(spec, examples=examples)
    if rows[0].context is not None:
        seen: set[str] = set()
        rows = [r for r in rows if not (r.context in seen or seen.add(r.context))]
    items = []
    for row in rows[:samples]:
        if row.context is not None:
            ctx, tail = _split_tokens(tok, row)
            cut = _user_turn_end(tok, tail)
            cut = len(tail) - 1 if cut is None else cut
            items.append({"id": row.exact_id, "ids": ctx + tail, "ctx": len(ctx), "full": len(ctx) + cut})
        else:
            ids = _encode(tok, row.prompt, bos=row.bos)
            cut = _user_turn_end(tok, ids)
            items.append({"id": row.exact_id, "ids": ids, "ctx": None,
                          "full": len(ids) - 1 if cut is None else cut})
    return items


_SPLIT_PROTOCOL = "split-gpu-v1"
_COLOCATED_PROTOCOL = "colocated-v1"
_MAX_WARMUPS = 100
_MAX_REPETITIONS = 500
_MAP_ENV_DEFAULTS = {
    "KVT_MAP_FUSED": "0",
    "KVT_MAP_FP32": "0",
    "KVT_MAP_FUSED_CHUNK_MB": "1024",
    "KVT_MAP_FUSED_CACHE": "4",
}


def _canonical_device_name(value: Any) -> str:
    text = str(value).strip().lower()
    if text == "cuda":
        return "cuda:0"
    if text.startswith("cuda:"):
        try:
            return f"cuda:{int(text.split(':', 1)[1])}"
        except ValueError:
            return text
    return text


def _effective_map_environment() -> dict[str, str]:
    return {name: os.environ.get(name, default) for name, default in _MAP_ENV_DEFAULTS.items()}


@contextmanager
def _fused_map_environment(enabled: bool) -> Any:
    """Temporarily select fused or reference mapping without leaking env state."""

    name = "KVT_MAP_FUSED"
    previous = os.environ.get(name)
    os.environ[name] = "1" if enabled else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _with_fused_map_environment(fn: Any) -> Any:
    signature = inspect.signature(fn)

    @wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind_partial(*args, **kwargs)
        with _fused_map_environment(bool(bound.arguments.get("fused_map", False))):
            return fn(*args, **kwargs)
    return wrapped


def _source_prefix_cache(arm_module: Any, model: Any, prefix: Any) -> Any:
    """Canonical timing source prefill: cache only, with no Qwen causal LM head."""

    return arm_module.native_prefix_cache(model, prefix, cache_only=True)


def _bridged_source_prefix(
    arm_module: Any,
    prefill_model: Any,
    decode_model: Any,
    artifact: Any,
    tokens: Any,
    *,
    window: int,
    source_rope: Any,
    target_rope: Any,
) -> Any:
    """Canonical end-to-end timing bridge using the same cache-only source path."""

    return arm_module.bridged_prefix_with_native_window(
        prefill_model,
        decode_model,
        artifact,
        tokens,
        window=window,
        bridge="mapped",
        source_rope=source_rope,
        target_rope=target_rope,
        cache_only_source=True,
    )


class _Phases:
    """Times + caches individual phases with both devices synchronized (research protocol)."""

    def __init__(self, suite: str, devices: tuple[str, ...], dtype: str, warmups: int,
                 repetitions: int, protocol: str, fused_map: bool, map_env: dict[str, str]) -> None:
        torch = _torch()
        self.torch, self.devices, self.dtype = torch, tuple(dict.fromkeys(devices)), dtype
        self.protocol = protocol
        self.fused_map = fused_map
        self.map_env = map_env
        self.warmups, self.repetitions = warmups, repetitions
        self.gpu = "+".join(dict.fromkeys(torch.cuda.get_device_name(d).replace(" ", "_") for d in devices))
        self.store = cache_mod.ResultCache(cache_mod.CACHE_ROOT / "timing" / self.gpu / f"{suite}.json")

    def sync(self) -> None:
        for device in self.devices:
            self.torch.cuda.synchronize(device)

    def key(self, item: str, phase: str, who: str) -> tuple[str, dict[str, Any]]:
        comp = {"item": item, "phase": phase, "who": who, "dtype": self.dtype, "gpu": self.gpu,
                "protocol": self.protocol, "devices": list(self.devices),
                "source_prefill_mode": _SOURCE_PREFILL_MODE,
                "fused_map": self.fused_map,
                "map_env": self.map_env,
                "warmups": self.warmups, "repetitions": self.repetitions}
        return cache_mod.make_key(comp), comp

    def get(self, item: str, phase: str, who: str) -> Any:
        return self.store.get(self.key(item, phase, who)[0])

    def run(self, item: str, phase: str, who: str, fn: Any) -> dict[str, Any]:
        key, comp = self.key(item, phase, who)
        cached = self.store.get(key)
        if cached is not None:
            return cached
        try:
            s = synchronized_benchmark(fn, phase=phase, warmups=self.warmups,
                                       repetitions=self.repetitions, synchronize=self.sync)
            value = s.to_dict(include_samples=True)
        except self.torch.OutOfMemoryError:
            value = {"oom": True}
        self.store.put(key, comp, value)
        self.store.flush()
        return value

    def run_pair(
        self,
        left: tuple[str, str, str, Any],
        right: tuple[str, str, str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Benchmark two arms in alternating order when neither result is cached."""

        left_item, left_phase, left_who, left_fn = left
        right_item, right_phase, right_who, right_fn = right
        left_key, left_comp = self.key(left_item, left_phase, left_who)
        right_key, right_comp = self.key(right_item, right_phase, right_who)
        left_cached = self.store.get(left_key)
        right_cached = self.store.get(right_key)
        if left_cached is not None or right_cached is not None:
            return (
                left_cached or self.run(left_item, left_phase, left_who, left_fn),
                right_cached or self.run(right_item, right_phase, right_who, right_fn),
            )

        def invoke(fn: Any, *, measure: bool) -> float:
            self.sync()
            started = time.perf_counter() if measure else 0.0
            fn()
            self.sync()
            return (time.perf_counter() - started) * 1000.0 if measure else 0.0

        try:
            for index in range(self.warmups):
                order = (left_fn, right_fn) if index % 2 == 0 else (right_fn, left_fn)
                for fn in order:
                    invoke(fn, measure=False)
            left_samples: list[float] = []
            right_samples: list[float] = []
            for index in range(self.repetitions):
                order = ((left_fn, left_samples), (right_fn, right_samples))
                if index % 2:
                    order = tuple(reversed(order))
                for fn, samples in order:
                    samples.append(invoke(fn, measure=True))
            left_value = PhaseTimingSummary.from_samples(
                left_phase, left_samples, warmups=self.warmups
            ).to_dict(include_samples=True)
            right_value = PhaseTimingSummary.from_samples(
                right_phase, right_samples, warmups=self.warmups
            ).to_dict(include_samples=True)
        except self.torch.OutOfMemoryError:
            left_value = right_value = {"oom": True}
        self.store.put(left_key, left_comp, left_value)
        self.store.put(right_key, right_comp, right_value)
        self.store.flush()
        return left_value, right_value


@_with_fused_map_environment
def run_timing(
    prefill_name: str,
    decode_name: str,
    benchmarks: Sequence[str],
    *,
    calibration: str | None = None,
    map_method: str | None = None,
    mapper_file: str | None = None,
    native_window: int = 0,
    option_format: str = "text",
    bos: bool = False,
    examples: int | None = None,
    samples: int = 12,
    warmups: int = 10,
    repetitions: int = 30,
    source_device: str = "cuda:0",
    target_device: str = "cuda:1",
    dtype: str = "bfloat16",
    colocated: bool = False,
    fused_map: bool = False,
) -> dict[str, Any]:
    if warmups < 0 or warmups > _MAX_WARMUPS:
        raise ValueError(f"warmups must be between 0 and {_MAX_WARMUPS}")
    if repetitions < 30:
        mode = "colocated" if colocated else "split-GPU"
        raise ValueError(f"repetitions must be >= 30 (research {mode} protocol)")
    if repetitions > _MAX_REPETITIONS:
        raise ValueError(f"repetitions must be <= {_MAX_REPETITIONS}")
    source_device = _canonical_device_name(source_device)
    target_device = _canonical_device_name(target_device)
    if colocated and source_device != target_device:
        raise ValueError("colocated timing requires source_device == target_device")
    if not colocated and source_device == target_device:
        raise ValueError("split-GPU timing needs two different devices (A on one, B on the other)")
    if native_window < 0:
        raise ValueError("native_window must be non-negative")
    for name in (prefill_name, decode_name):
        if gpu_budget_gb(name) is not None:
            raise ValueError(f"{name} has a KVT_MAX_GPU_GB offload budget; offloaded timings are meaningless")
    protocol = _COLOCATED_PROTOCOL if colocated else _SPLIT_PROTOCOL
    mode = "colocated" if colocated else "split"
    map_env = _effective_map_environment()
    torch = _torch()
    direct_artifact = None
    rec = None
    if mapper_file:
        from pathlib import Path

        direct = Path(mapper_file).expanduser().resolve()
        if not direct.is_file():
            raise ValueError(f"mapper file does not exist: {direct}")
        try:
            from .qwen35_map import load as load_qwen35_map

            direct_artifact = load_qwen35_map(direct, device="cpu")
        except ValueError:
            direct_artifact = load_mapper_artifact(str(direct), device="cpu")
        mapper_digest, mapper_k, mapper_path = direct_artifact.digest(), None, str(direct)
    else:
        if not calibration or not map_method:
            raise ValueError("pass mapper_file, or both calibration and map_method")
        spec = CALIBRATIONS[calibration]
        rec = store.find(prefill_name, decode_name, lam=_LAMBDA, stride=spec.capture_stride,
                         standardize=_STANDARDIZE, calib_key=spec.key(), method=map_method)
        if rec is None:
            raise RuntimeError(f"no selected {map_method} mapper for {prefill_name}->{decode_name} @ {calibration}; "
                               "run `kvt learn` first")
        mapper_digest, mapper_k, mapper_path = rec.digest, rec.k, rec.path
    pair = f"{prefill_name}->{decode_name}@{mapper_digest[:12]}+win{native_window}"
    devices = tuple(dict.fromkeys((source_device, target_device)))
    tok = _tokenizer(decode_name)
    report: dict[str, Any] = {"command": "timing", "protocol": protocol, "mode": mode,
                              "source_prefill_mode": _SOURCE_PREFILL_MODE,
                              "fused_map": fused_map, "prefill": prefill_name,
                              "decode": decode_name, "calibration": calibration, "map_method": map_method,
                              "mapper_file": mapper_path if mapper_file else None,
                              "mapper_k": mapper_k, "mapper_digest": mapper_digest,
                              "native_window": native_window,
                              "map_env": map_env,
                              "warmups": warmups, "repetitions": repetitions,
                              "source_device": source_device, "target_device": target_device, "suites": {}}
    models: dict[str, Any] = {}

    def resident() -> dict[str, Any]:
        if not models:
            models["A"] = load_model(prefill_name, device=source_device, dtype=dtype).model.eval()
            models["B"] = load_model(decode_name, device=target_device, dtype=dtype).model.eval()
            if direct_artifact is not None and hasattr(direct_artifact, "to"):
                models["artifact"] = direct_artifact.to(device=target_device)
            else:
                models["artifact"] = load_mapper_artifact(mapper_path, device=target_device)
            from .qwen35 import is_qwen35_model

            srope = None if is_qwen35_model(models["A"]) else QwenRotaryAdapter(models["A"])
            trope = None if is_qwen35_model(models["B"]) else QwenRotaryAdapter(models["B"])
            models["srope"] = srope
            models["trope"] = trope
        return models

    for benchmark in benchmarks:
        spec = scored_spec(benchmark, option_format, bos)
        suite = spec.name  # cache/report under the scored variant's name (e.g. quality_abcd)
        items = _items(spec, tok, examples=examples, samples=samples)
        ph = _Phases(suite, devices, dtype, warmups, repetitions, protocol, fused_map, map_env)
        report["gpu"] = ph.gpu

        def splits(it: dict[str, Any]) -> list[tuple[str, int]]:
            out = [("full", it["full"])]
            if it["ctx"] is not None:
                out.append(("ctx", it["ctx"]))
            return [(s, n) for s, n in out if 1 <= n < len(it["ids"])]  # both sides non-empty

        for it in items:
            m = None
            ids_a = ids_b = None

            def need(phase: str, who: str) -> bool:
                return ph.get(it["id"], phase, who) is None

            phases = [("native", prefill_name), ("native", decode_name)] + [
                (f"{c}_{s}", prefill_name if c == "prefill" else pair)
                for s, _ in splits(it)
                for c in ("e2e", "prefill", "transfer", "map", "native_window", "decode")]
            if not any(need(p, w) for p, w in phases):
                continue
            m = resident()
            A, B, artifact, srope, trope = m["A"], m["B"], m["artifact"], m["srope"], m["trope"]
            ids_a = torch.tensor([it["ids"]], device=source_device, dtype=torch.long)
            ids_b = torch.tensor([it["ids"]], device=target_device, dtype=torch.long)
            from . import arm as arm_mod

            if not colocated:
                ph.run(it["id"], "native", decode_name, lambda: arm_mod.run_native(B, ids_b).logits)
            ph.run(it["id"], "native", prefill_name, lambda: arm_mod.run_native(A, ids_a).logits)
            for split, n in splits(it):
                replay = min(native_window, n - 1) if split == "ctx" else 0
                source_n = n - replay
                prefix = ids_a[:, :source_n]
                native_suffix = ids_b[:, source_n:n]
                boundary = ids_b[:, n:]

                def source_prefill(p=prefix) -> Any:
                    return _source_prefix_cache(arm_mod, A, p)

                def transfer(cache: Any) -> Any:
                    from .qwen35 import Qwen35Cache

                    if isinstance(cache, Qwen35Cache):
                        from .qwen35_fit import cache_to

                        return cache_to(cache, target_device)
                    return cache_to_device(cache, target_device)

                def ridge_map(cache: Any) -> Any:
                    return arm_mod.bridge_cache(A, B, artifact, cache, bridge="mapped",
                                                source_rope=srope, target_rope=trope)

                def replay_native(mapped: Any, suffix=native_suffix) -> Any:
                    return mapped if suffix.shape[1] == 0 else arm_mod.run_on_prefix(B, suffix, mapped).cache

                def inject(mapped: Any, b=boundary) -> Any:
                    return arm_mod.run_on_prefix(B, b, mapped).logits

                def e2e() -> Any:
                    mapped = _bridged_source_prefix(
                        arm_mod, A, B, artifact, ids_a[:, :n], window=replay,
                        source_rope=srope, target_rope=trope,
                    )
                    return inject(mapped)

                with torch.inference_mode():  # one untimed pass: sample inputs for the components
                    sample_out = source_prefill()
                    sample_moved = transfer(sample_out)
                    sample_mapped = ridge_map(sample_moved)
                    sample_replayed = replay_native(sample_mapped)
                    logits = inject(sample_replayed)
                    if not bool(torch.isfinite(logits).all().item()):
                        raise ValueError(f"non-finite transfer logits for {it['id']} ({split})")
                if colocated and split == "full":
                    ph.run_pair(
                        (it["id"], "native", decode_name, lambda: arm_mod.run_native(B, ids_b).logits),
                        (it["id"], f"e2e_{split}", pair, e2e),
                    )
                else:
                    ph.run(it["id"], f"e2e_{split}", pair, e2e)
                ph.run(it["id"], f"prefill_{split}", prefill_name, source_prefill)
                ph.run(it["id"], f"transfer_{split}", pair, lambda c=sample_out: transfer(c))
                ph.run(it["id"], f"map_{split}", pair, lambda c=sample_moved: ridge_map(c))
                ph.run(it["id"], f"native_window_{split}", pair, lambda c=sample_mapped: replay_native(c))
                ph.run(it["id"], f"decode_{split}", pair, lambda c=sample_replayed: inject(c))
                del sample_out, sample_moved, sample_mapped, sample_replayed, logits
                empty_cuda()
        report["suites"][suite] = summarize(ph, items, prefill_name, decode_name, pair)
    models.clear()
    empty_cuda()
    return report


def model_size(name: str) -> float:
    """Parameter count in billions from a registry short name ("1.7B" -> 1.7, "ernie-21B" -> 21)."""
    from .registry import model_size_b

    return model_size_b(name)


def summarize(ph: _Phases, items: list[dict[str, Any]], a: str, b: str, pair: str) -> dict[str, Any]:
    """Per-item arm totals (p50 sums) and medians over items."""

    def p50(item: str, phase: str, who: str) -> float | None:
        v = ph.get(item, phase, who)
        return None if v is None or v.get("oom") else v["p50_ms"]

    per_item = []
    for it in items:
        row = {"id": it["id"], "tokens": len(it["ids"]), "ctx_tokens": it["ctx"],
               "native_A": p50(it["id"], "native", a), "native_B": p50(it["id"], "native", b)}
        for split in ("full", "ctx"):
            row[f"A->B({split})"] = p50(it["id"], f"e2e_{split}", pair)  # end-to-end, one timer
            row[f"A->B({split})_parts"] = {  # components, each timed on its own
                "A_prefill": p50(it["id"], f"prefill_{split}", a), "transfer": p50(it["id"], f"transfer_{split}", pair),
                "map": p50(it["id"], f"map_{split}", pair),
                "B_native_window": p50(it["id"], f"native_window_{split}", pair),
                "B_decode": p50(it["id"], f"decode_{split}", pair)}
        per_item.append(row)

    def med(key: str) -> float | None:
        vals = [r[key] for r in per_item if r.get(key) is not None]
        return float(np.median(vals)) if vals else None

    summary = {k: med(k) for k in ("native_A", "native_B", "A->B(full)", "A->B(ctx)")}
    # Speedup is ALWAYS relative to running the bigger model end to end ("always-big"):
    # small->big compares with native B, big->small with native A (big->big).
    big_key = "native_A" if model_size(a) > model_size(b) else "native_B"
    summary["big_model"] = a if big_key == "native_A" else b
    summary["native_big"] = summary[big_key]
    for arm in ("A->B(full)", "A->B(ctx)"):
        if summary[arm] and summary["native_big"]:
            summary[f"speedup_vs_big[{arm}]"] = summary["native_big"] / summary[arm]
            summary[f"ms_saved_vs_big[{arm}]"] = summary["native_big"] - summary[arm]
    summary["median_tokens"] = float(np.median([r["tokens"] for r in per_item]))
    return {"summary": summary, "items": per_item}
