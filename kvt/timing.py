"""timing: cached, CUDA-synchronized time-to-first-answer (TTFT) for every arm.

Follows the research END-TO-END TTFT protocol (research/router/research/real_kv_transfer/
four_way_ttft.py, split_gpu_ttft_cost.py) -- the one behind the headline 8B->32B tables --
(the earlier POC latency stage, which excluded source prefill and used random tokens, is gone):

  * perf_counter around torch.cuda.synchronize (kvt.latency is a verbatim copy of the
    research timer), warmups + repetitions, p50 / p95 / mean, peak VRAM per phase;
  * every prefill uses logits_to_keep=1 (TTFT needs only the last position);
  * the transfer arm INCLUDES the source (A) prefill:

        native(M)   = M prefills the full prompt
        A->B(full)  = A prefills up to the full hand-off (all but the last token; chat: the whole
                      user turn) + map into B + B decodes the rest
        A->B(ctx)   = A prefills the context  + map into B + B decodes the tail (question)

Timing ALWAYS uses exactly the prompts evaluate-benchmark scores: same benchmark spec, same
--option-format and --examples (so the same rows), the evaluation's own tokenization and A/B
hand-off points; `samples` documents are drawn from those scored rows (one question per document
for split benchmarks).

Single-GPU adaptation: each model is timed while resident ALONE (A phase, then B+mapper) and
the transfer phases are summed; same-GPU the A->B cache hand-off is a no-op, so it is not
timed (the split-GPU research harness times it as a device-to-device copy). Models that need
CPU offload (KVT_MAX_GPU_GB) are refused -- their timings would be meaningless.

Every phase is cached under $KVT_CACHE_ROOT/timing/<gpu>/<suite>.json, keyed per item, so a
model's native timing is measured once and reused by every pair it appears in.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from . import arm as arm_mod
from . import cache as cache_mod
from . import store
from .benchmarks import get_specs, load_benchmark_rows
from .benchmarks.spec import with_chat_options, with_letter_options
from .cache_adapter import to_legacy_cache
from .calibration import CalibrationSpec
from .decode import _torch, decode_boundary, empty_cuda
from .latency import _benchmark_with_setup, torch_cuda_synchronizer
from .mapper import load_mapper_artifact
from .modeling import QwenRotaryAdapter
from .registry import gpu_budget_gb, load_model, resolve

_LAMBDA, _STRIDE, _STANDARDIZE = 0.01, 4, False  # same mapper settings as evaluate_benchmark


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


class _Phases:
    """Times + caches individual phases on one device."""

    def __init__(self, suite: str, device: str, dtype: str, warmups: int, repetitions: int) -> None:
        torch = _torch()
        self.torch, self.device, self.dtype = torch, device, dtype
        self.warmups, self.repetitions = warmups, repetitions
        self.gpu = torch.cuda.get_device_name(device).replace(" ", "_")
        self.store = cache_mod.ResultCache(cache_mod.CACHE_ROOT / "timing" / self.gpu / f"{suite}.json")
        self.sync = torch_cuda_synchronizer(device)

    def key(self, item: str, phase: str, who: str) -> tuple[str, dict[str, Any]]:
        comp = {"item": item, "phase": phase, "who": who, "dtype": self.dtype, "gpu": self.gpu,
                "warmups": self.warmups, "repetitions": self.repetitions}
        return cache_mod.make_key(comp), comp

    def get(self, item: str, phase: str, who: str) -> Any:
        return self.store.get(self.key(item, phase, who)[0])

    def run(self, item: str, phase: str, who: str, fn: Any, setup: Any = None) -> dict[str, Any]:
        key, comp = self.key(item, phase, who)
        cached = self.store.get(key)
        if cached is not None:
            return cached
        torch = self.torch
        empty_cuda()
        torch.cuda.reset_peak_memory_stats(self.device)
        try:
            s = _benchmark_with_setup(
                setup=setup, fn=fn if setup is not None else (lambda _p: fn()), phase=phase,
                warmups=self.warmups, repetitions=self.repetitions, synchronize=self.sync, timer=None,
            )
            value = {"p50_ms": s.p50_ms, "p95_ms": s.p95_ms, "mean_ms": s.mean_ms,
                     "peak_gb": torch.cuda.max_memory_allocated(self.device) / 2**30}
        except torch.OutOfMemoryError:
            value = {"oom": True}
        self.store.put(key, comp, value)
        self.store.flush()
        empty_cuda()
        return value


def _forward(model: Any, ids: Any) -> Any:
    """TTFT forward: prefill `ids`, keep only last-position logits (as the research baseline)."""
    torch = _torch()
    with torch.inference_mode():
        return model(input_ids=ids, use_cache=True, logits_to_keep=1)


def _rope_compatible(a: str, b: str) -> None:
    """Single-GPU timing maps A's cache using B's rotary module as a stand-in for A's (A is not
    resident). That is exact only when the two RoPE configs match, as they do across Qwen3."""
    from transformers import AutoConfig  # lazy

    fields = ("rope_theta", "head_dim", "rope_scaling", "max_position_embeddings")
    ca, cb = (AutoConfig.from_pretrained(resolve(n).model_id, revision=resolve(n).revision) for n in (a, b))
    diff = {f: (getattr(ca, f, None), getattr(cb, f, None)) for f in fields
            if getattr(ca, f, None) != getattr(cb, f, None)}
    if diff:
        raise ValueError(f"RoPE configs differ for {a}->{b}: {diff}")


def run_timing(
    prefill_name: str,
    decode_name: str,
    benchmarks: Sequence[str],
    *,
    option_format: str = "text",
    examples: int | None = None,
    samples: int = 12,
    warmups: int = 5,
    repetitions: int = 20,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    for name in (prefill_name, decode_name):
        if gpu_budget_gb(name) is not None:
            raise ValueError(f"{name} has a KVT_MAX_GPU_GB offload budget; offloaded timings are meaningless")
    _rope_compatible(prefill_name, decode_name)
    torch = _torch()
    rec = store.find(prefill_name, decode_name, lam=_LAMBDA, stride=_STRIDE, standardize=_STANDARDIZE,
                     calib_key=CalibrationSpec(capture_stride=_STRIDE).key())
    if rec is None:
        raise RuntimeError(f"no cached mapper for {prefill_name}->{decode_name}; run `kvt learn` first")
    pair = f"{prefill_name}->{decode_name}@{rec.digest[:12]}"
    tok = _tokenizer(decode_name)
    report: dict[str, Any] = {"command": "timing", "prefill": prefill_name, "decode": decode_name,
                              "mapper_k": rec.k, "warmups": warmups, "repetitions": repetitions,
                              "suites": {}}

    for benchmark in benchmarks:
        spec = scored_spec(benchmark, option_format)
        suite = spec.name  # cache/report under the scored variant's name (e.g. quality_abcd)
        items = _items(spec, tok, examples=examples, samples=samples)
        ph = _Phases(suite, device, dtype, warmups, repetitions)
        report["gpu"] = ph.gpu

        def splits(it: dict[str, Any]) -> list[tuple[str, int]]:
            out = [("full", it["full"])]
            if it["ctx"] is not None:
                out.append(("ctx", it["ctx"]))
            return [(s, n) for s, n in out if 1 <= n < len(it["ids"])]  # both sides non-empty

        def b_missing(it: dict[str, Any]) -> bool:
            return any(ph.get(it["id"], f"{p}_{s}", pair) is None
                       for s, _ in splits(it) for p in ("map", "decode"))

        # ---- A phase: A alone on the GPU --------------------------------------------------
        need_a = [it for it in items if b_missing(it) or ph.get(it["id"], "native", prefill_name) is None
                  or any(ph.get(it["id"], f"prefill_{s}", prefill_name) is None for s, _ in splits(it))]
        a_caches: dict[tuple[str, str], tuple] = {}
        if need_a:
            a_model = load_model(prefill_name, device=device, dtype=dtype).model.eval()
            for it in need_a:
                full = torch.tensor([it["ids"]], device=device)
                ph.run(it["id"], "native", prefill_name, lambda f=full: _forward(a_model, f))
                for split, n in splits(it):
                    pre = full[:, :n]
                    ph.run(it["id"], f"prefill_{split}", prefill_name, lambda p=pre: _forward(a_model, p))
                    if b_missing(it):  # keep A's cache (CPU) for the B phase
                        out = _forward(a_model, pre)
                        a_caches[(it["id"], split)] = tuple(
                            (k.to("cpu"), v.to("cpu")) for k, v in to_legacy_cache(out.past_key_values))
                        del out
            del a_model
            empty_cuda()
            print(f"[timing] {suite}: freed {prefill_name}; "
                  f"{torch.cuda.memory_allocated(device) / 2**30:.2f} GB still allocated", flush=True)

        # ---- B phase: B + mapper alone on the GPU -----------------------------------------
        need_b = [it for it in items if b_missing(it) or ph.get(it["id"], "native", decode_name) is None]
        if need_b:
            b_model = load_model(decode_name, device=device, dtype=dtype).model.eval()
            rope = QwenRotaryAdapter(b_model)
            artifact = load_mapper_artifact(rec.path, device=device)
            for it in need_b:
                full = torch.tensor([it["ids"]], device=device)
                ph.run(it["id"], "native", decode_name, lambda f=full: _forward(b_model, f))
                for split, n in splits(it):
                    src = a_caches.get((it["id"], split))
                    if src is None:
                        continue  # already cached

                    def bridge(s=src):
                        on_gpu = tuple((k.to(device), v.to(device)) for k, v in s)
                        return arm_mod.bridge_cache(b_model, b_model, artifact, on_gpu, bridge="mapped",
                                                    source_rope=rope, target_rope=rope)

                    # map timing excludes the host->device copy of A's cache (same-GPU in practice)
                    resident = tuple((k.to(device), v.to(device)) for k, v in src)
                    ph.run(it["id"], f"map_{split}", pair,
                           lambda r=resident: arm_mod.bridge_cache(b_model, b_model, artifact, r, bridge="mapped",
                                                                   source_rope=rope, target_rope=rope))
                    del resident
                    tail = full[:, n:]
                    ph.run(it["id"], f"decode_{split}", pair,
                           lambda mapped, t=tail: decode_boundary(b_model, t, mapped), setup=bridge)
            del b_model, artifact, rope  # the rotary adapter holds a model reference
            empty_cuda()

        report["suites"][suite] = summarize(ph, items, prefill_name, decode_name, pair)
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
            parts = [p50(it["id"], f"prefill_{split}", a), p50(it["id"], f"map_{split}", pair),
                     p50(it["id"], f"decode_{split}", pair)]
            row[f"A->B({split})"] = sum(parts) if all(x is not None for x in parts) else None
            row[f"A->B({split})_parts"] = parts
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
