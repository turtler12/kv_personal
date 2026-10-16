"""timing: the CANONICAL split-GPU TTFT protocol, on exactly the prompts evaluate-benchmark scores.

Protocol = research/router/research/real_kv_transfer/split_gpu_ttft_cost.py (the harness behind
the headline Qwen3 8B->32B "time saved" table, results/qwen3-8b-to-32b-*/report/RESULTS.md):

  * prefill model A resident on --source-device (cuda:0), decode model B + mapper resident on
    --target-device (cuda:1), both loaded for the whole run;
  * kvt.latency.synchronized_benchmark (byte-identical copy of research latency.py): perf_counter
    between synchronizations of BOTH devices around every call; 10 warmups + 30 repetitions
    (>= 30 enforced); p50 / p95 / mean;
  * every prefill uses logits_to_keep=1 and returns last-position logits;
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

import time
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np


from . import cache as cache_mod
from . import store
from .benchmarks import get_specs, load_benchmark_rows
from .benchmarks.spec import with_chat_options, with_letter_options
from .calibration import CALIBRATIONS, CalibrationSpec
from .decode import _torch, decode_boundary, empty_cuda
from .device import cache_to_device, source_cache_rope_for_device
from .latency import synchronized_benchmark
from .map_fused import map_cache
from .mapper import load_mapper_artifact
from .modeling import QwenRotaryAdapter
from .registry import gpu_budget_gb, load_model, resolve

_LAMBDA, _STRIDE, _STANDARDIZE = 0.01, 4, False  # same mapper settings as evaluate_benchmark


def sync_all_cuda() -> None:
    """Synchronize every visible CUDA device (no-op without CUDA)."""

    torch = _torch()
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(index)


class PhaseTimer:
    """Accumulate CUDA-synced wall time per named phase (round 3 W-B instrumentation).

    Each ``with timer.phase(name):`` block synchronizes all devices before and after and
    adds the elapsed milliseconds to ``totals[name]``. Phases may nest (e.g. "strip" inside
    "map_total"); the outer phase then includes the inner syncs, so nested totals are an
    upper bound on the unsynced cost. ``reset()`` between repetitions; ``snapshot()`` to read.
    """

    def __init__(self, synchronize: Any | None = None) -> None:
        self.synchronize = synchronize if synchronize is not None else sync_all_cuda
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        self.synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1e3
            self.totals[name] = self.totals.get(name, 0.0) + elapsed_ms
            self.counts[name] = self.counts.get(name, 0) + 1

    def snapshot(self) -> dict[str, float]:
        return dict(self.totals)

    def reset(self) -> None:
        self.totals.clear()
        self.counts.clear()


def _tokenizer(name: str) -> Any:
    from transformers import AutoTokenizer  # lazy; tokenizer only, no weights

    pin = resolve(name)
    return AutoTokenizer.from_pretrained(pin.model_id, revision=pin.revision)


def scored_spec(benchmark: str, option_format: str) -> Any:
    """The exact spec evaluate-benchmark scores for (benchmark, option_format)."""

    (spec,) = get_specs([benchmark])
    if option_format == "letters":
        return with_letter_options(spec)
    if option_format == "chat":
        return with_chat_options(spec)
    if option_format != "text":
        raise ValueError(f"unknown option_format {option_format!r}")
    return spec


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
            ids = _encode(tok, row.prompt)
            cut = _user_turn_end(tok, ids)
            items.append({"id": row.exact_id, "ids": ids, "ctx": None,
                          "full": len(ids) - 1 if cut is None else cut})
    return items


_PROTOCOL = "split-gpu-v1"


class _Phases:
    """Times + caches individual phases with both devices synchronized (research protocol)."""

    def __init__(self, suite: str, devices: tuple[str, str], dtype: str, warmups: int, repetitions: int) -> None:
        torch = _torch()
        self.torch, self.devices, self.dtype = torch, devices, dtype
        self.warmups, self.repetitions = warmups, repetitions
        self.gpu = "+".join(dict.fromkeys(torch.cuda.get_device_name(d).replace(" ", "_") for d in devices))
        self.store = cache_mod.ResultCache(cache_mod.CACHE_ROOT / "timing" / self.gpu / f"{suite}.json")

    def sync(self) -> None:
        for device in self.devices:
            self.torch.cuda.synchronize(device)

    def key(self, item: str, phase: str, who: str) -> tuple[str, dict[str, Any]]:
        comp = {"item": item, "phase": phase, "who": who, "dtype": self.dtype, "gpu": self.gpu,
                "protocol": _PROTOCOL, "devices": list(self.devices),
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
            value = {"p50_ms": s.p50_ms, "p95_ms": s.p95_ms, "mean_ms": s.mean_ms}
        except self.torch.OutOfMemoryError:
            value = {"oom": True}
        self.store.put(key, comp, value)
        self.store.flush()
        return value


def _forward(model: Any, ids: Any) -> Any:
    """TTFT forward: prefill `ids`, keep only last-position logits (as the research baseline)."""
    torch = _torch()
    with torch.inference_mode():
        return model(input_ids=ids, use_cache=True, logits_to_keep=1)


def run_timing(
    prefill_name: str,
    decode_name: str,
    benchmarks: Sequence[str],
    *,
    calibration: str,
    map_method: str,
    option_format: str = "text",
    examples: int | None = None,
    samples: int = 12,
    warmups: int = 10,
    repetitions: int = 30,
    source_device: str = "cuda:0",
    target_device: str = "cuda:1",
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    if repetitions < 30:
        raise ValueError("repetitions must be >= 30 (research split-GPU protocol)")
    if source_device == target_device:
        raise ValueError("split-GPU timing needs two different devices (A on one, B on the other)")
    for name in (prefill_name, decode_name):
        if gpu_budget_gb(name) is not None:
            raise ValueError(f"{name} has a KVT_MAX_GPU_GB offload budget; offloaded timings are meaningless")
    torch = _torch()
    spec = CALIBRATIONS[calibration]  # time EXACTLY the mapper that was evaluated (its calibration + method)
    rec = store.find(prefill_name, decode_name, lam=_LAMBDA, stride=spec.capture_stride, standardize=_STANDARDIZE,
                     calib_key=spec.key(), method=map_method)
    if rec is None:
        raise RuntimeError(f"no selected {map_method} mapper for {prefill_name}->{decode_name} @ {calibration}; "
                           "run `kvt learn` first")
    pair = f"{prefill_name}->{decode_name}@{rec.digest[:12]}"
    devices = (source_device, target_device)
    tok = _tokenizer(decode_name)
    report: dict[str, Any] = {"command": "timing", "protocol": _PROTOCOL, "prefill": prefill_name,
                              "decode": decode_name, "calibration": calibration, "map_method": map_method,
                              "mapper_k": rec.k, "mapper_digest": rec.digest,
                              "warmups": warmups, "repetitions": repetitions,
                              "source_device": source_device, "target_device": target_device, "suites": {}}
    models: dict[str, Any] = {}

    def resident() -> dict[str, Any]:
        if not models:
            models["A"] = load_model(prefill_name, device=source_device, dtype=dtype).model.eval()
            models["B"] = load_model(decode_name, device=target_device, dtype=dtype).model.eval()
            models["artifact"] = load_mapper_artifact(rec.path, device=target_device)
            srope, trope = QwenRotaryAdapter(models["A"]), QwenRotaryAdapter(models["B"])
            models["trope"] = trope
            models["map_srope"] = source_cache_rope_for_device(
                source_model=models["A"], target_model=models["B"], source_rope=srope, target_rope=trope,
                source_device=source_device, target_device=target_device)
        return models

    for benchmark in benchmarks:
        spec = scored_spec(benchmark, option_format)
        suite = spec.name  # cache/report under the scored variant's name (e.g. quality_abcd)
        items = _items(spec, tok, examples=examples, samples=samples)
        ph = _Phases(suite, devices, dtype, warmups, repetitions)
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
                for s, _ in splits(it) for c in ("e2e", "prefill", "transfer", "map", "decode")]
            if not any(need(p, w) for p, w in phases):
                continue
            m = resident()
            A, B, artifact, trope, map_srope = m["A"], m["B"], m["artifact"], m["trope"], m["map_srope"]
            ids_a = torch.tensor([it["ids"]], device=source_device, dtype=torch.long)
            ids_b = torch.tensor([it["ids"]], device=target_device, dtype=torch.long)
            ph.run(it["id"], "native", decode_name, lambda: _forward(B, ids_b).logits[:, -1, :])
            ph.run(it["id"], "native", prefill_name, lambda: _forward(A, ids_a).logits[:, -1, :])
            for split, n in splits(it):
                prefix, boundary = ids_a[:, :n], ids_b[:, n:]
                positions = torch.arange(n, device=target_device)

                def source_prefill(p=prefix) -> Any:
                    return _forward(A, p)

                def transfer(cache: Any) -> Any:
                    return cache_to_device(cache, target_device)

                def ridge_map(cache: Any, pos=positions) -> Any:
                    return map_cache(cache, artifact, positions=pos,  # KVT_MAP_FUSED as the eval path
                                                            source_rope=map_srope, target_rope=trope)

                def inject(mapped: Any, b=boundary) -> Any:
                    legacy = tuple((layer.keys, layer.values) for layer in mapped)
                    return decode_boundary(B, b, legacy).logits[:, -1, :]

                def e2e() -> Any:
                    out = source_prefill()
                    ph.sync()
                    moved = transfer(out.past_key_values)
                    ph.sync()
                    return inject(ridge_map(moved))

                with torch.inference_mode():  # one untimed pass: sample inputs for the components
                    sample_out = source_prefill()
                    sample_moved = transfer(sample_out.past_key_values)
                    sample_mapped = ridge_map(sample_moved)
                    logits = inject(sample_mapped)
                    if not bool(torch.isfinite(logits).all().item()):
                        raise ValueError(f"non-finite transfer logits for {it['id']} ({split})")
                ph.run(it["id"], f"e2e_{split}", pair, e2e)
                ph.run(it["id"], f"prefill_{split}", prefill_name, source_prefill)
                ph.run(it["id"], f"transfer_{split}", pair, lambda c=sample_out.past_key_values: transfer(c))
                ph.run(it["id"], f"map_{split}", pair, lambda c=sample_moved: ridge_map(c))
                ph.run(it["id"], f"decode_{split}", pair, lambda c=sample_mapped: inject(c))
                del sample_out, sample_moved, sample_mapped, logits
                empty_cuda()
        report["suites"][suite] = summarize(ph, items, prefill_name, decode_name, pair)
    models.clear()
    empty_cuda()
    return report


def model_size(name: str) -> float:
    """Parameter count in billions from a registry short name ("1.7B" -> 1.7)."""
    return float(name.rstrip("Bb"))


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
                "map": p50(it["id"], f"map_{split}", pair), "B_decode": p50(it["id"], f"decode_{split}", pair)}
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
