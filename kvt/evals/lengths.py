"""Per-item token lengths and the context-window rule: ONE rule for the eval step (which items it runs), the step's
done check (which rows it waits for) and the plots (which items a bar averages; the length axis).

* **Lengths** (:class:`ItemLength`, per eval x decoding model x arm kind): ``context`` = the context piece of the
  item's prompt (the prefill a mapped arm maps; the plots' length axis), ``prompt`` = the whole prompt, ``need`` =
  ``prompt`` + the eval's largest decode (generate / traces: ``budget_retry``, else ``budget_first``; choice: the
  longest option continuation). Built with :func:`kvt.evals.protocol.build_prompt` (the exact ids the step runs) and
  cached as ``_hot/tokcache/lengths-<eval>-<h16>.json`` (only ever grows).
* **Window**: a model's ``ModelSpec.context_max`` (its native window), capped by ``globals [runner].eval_window`` when
  that is set (default none: pair-dependent windows). An arm's window = its decoding model's, and also its source's
  for a mapped arm; a pair's = the smaller of its two. A pipeline step is sized for the longest item it runs
  (``kvt.pipeline.dag._Builder.eval_tokens``, node args ``tokens``), never for a fixed length.
* **Rule**: an item fits a window when ``need <= window``; it is never truncated and never dropped from the eval.
* **Eval size (D29, user 2026-10-23; :func:`pair_walk`)**: a pair's item set of size n = the first n ANSWERABLE items
  of the eval's canonical (fill) order, walking it and skipping every item beyond the PAIR window (min of source /
  receiver window) counted in EACH model's own tokenizer and chat format (the source's prompt for the source, the
  receiver's for the receiver and the mapped arms); ``k`` = the items skipped on the way. Every arm of the pair (source
  native, receiver native, qonly, maps, controls) answers exactly these items; the screen (``runner.screen_n``, 100)
  is the first items of the full set (``runner.full_n``, 500); a dataset that runs out gives fewer than n, reported.
  An item a model's native ENDPOINT refuses is beyond the window too (:func:`endpoint_refused`: OpenRouter gates a
  request on its own over-estimate, ``OpenRouterEndpoint.context`` / ``chars_per_token``; the walk skips and counts
  it, so no arm requests an item its pair cannot answer natively).
  Nothing about fitting is stored in result files (rows are keyed by item id), so a larger window later makes more
  items wanted and resumable runs fill them in.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kvt import paths
from kvt.config.keys import h16
from kvt.config.schema import BackendId, EvalSpec, GlobalsConfig, ModelSpec, OpenRouterEndpoint, PairConfig
from kvt.evals.base import ArmId, BenchItem
from kvt.store.atomic import write_text_atomic

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.evals.protocol import Prompt

__all__ = ["ItemLength", "arm_window", "endpoint_refused", "gen_budget", "item_length", "item_lengths", "model_window",
           "pair_lengths", "pair_refused", "pair_walk", "pair_window", "within_window"]


@dataclass(frozen=True)
class ItemLength:
    """Token counts of one item's prompt for one decoding model (module doc)."""

    context: int
    prompt: int
    need: int


def item_length(spec: EvalSpec, prompt: Prompt) -> ItemLength:
    """The :class:`ItemLength` of a built prompt (module doc)."""
    n = len(prompt.ids)
    decode = max((len(o) for o in prompt.options), default=1) if spec.mode == "choice" else gen_budget(spec)
    return ItemLength(context=prompt.context_len, prompt=n, need=n + decode)


def gen_budget(spec: EvalSpec) -> int:
    """The largest decode of a generate / traces eval (``budget_retry``, else ``budget_first``)."""
    assert spec.budget_first is not None
    return spec.budget_retry if spec.budget_retry is not None else spec.budget_first


def item_lengths(spec: EvalSpec, items: Sequence[BenchItem], model: ModelSpec, tok: PreTrainedTokenizerBase, *,
                 bench_version: str, qonly: bool = False) -> dict[str, ItemLength]:
    """item id -> :class:`ItemLength` of ``items`` under ``spec`` for decoding model ``model`` (cached; module doc)."""
    from kvt.evals.benches.sources import tokenizer_digest
    from kvt.evals.protocol import build_prompt

    # everything build_prompt reads of the model (tokenizer, chat format, BOS prefix, thinking capability): models of
    # one family share the table (e.g. every Qwen3 size)
    key = h16({"bench": spec.bench, "version": bench_version, "protocol": spec.protocol(), "chat": model.chat,
               "chat_options": dict(model.chat_options), "seq_prefix": list(model.seq_prefix),
               "thinking": model.thinking, "qonly": qonly, "tok": tokenizer_digest(tok)})
    path = paths.tokcache_dir() / f"lengths-{spec.id}-{key}.json"
    have: dict[str, list[int]] = json.loads(path.read_text()) if path.exists() else {}
    todo = [it for it in items if it.id not in have]
    if todo:
        def one(it: BenchItem) -> list[int]:
            n = item_length(spec, build_prompt(spec, it, model, tok, qonly=qonly))
            return [n.context, n.prompt, n.need]

        # a first plan builds every prompt of an eval (long contexts: minutes on one core); forked workers share the
        # loaded tokenizer and items, results come back in item order
        jobs = min(len(todo) // 16, os.cpu_count() or 1, 32)
        if jobs > 1:
            global _TODO
            _TODO = (one, todo)
            with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("fork")) as pool:
                rows = list(pool.map(_one, range(len(todo)), chunksize=4))
            _TODO = None
        else:
            rows = [one(it) for it in todo]
        for it, row in zip(todo, rows, strict=True):
            have[it.id] = row
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps(have, sort_keys=True))
    return {it.id: ItemLength(*have[it.id]) for it in items}


_TODO: tuple[Callable[[BenchItem], list[int]], Sequence[BenchItem]] | None = None


def _one(i: int) -> list[int]:
    """One item of the forked :func:`item_lengths` pool (reads the fork-inherited ``_TODO``)."""
    assert _TODO is not None
    one, todo = _TODO
    return one(todo[i])


def model_window(model: ModelSpec, rules: GlobalsConfig) -> int:
    """The tokens one sequence of ``model`` may hold in an eval (module doc)."""
    from kvt.models.placement import model_window as window

    return window(model, rules)


def arm_window(arm: ArmId, models: Mapping[str, ModelSpec], rules: GlobalsConfig) -> int:
    """The window of an arm: its decoding model's, and its source's for a mapped arm."""
    w = model_window(models[arm.model], rules)
    return w if arm.source is None else min(w, model_window(models[arm.source], rules))


def pair_window(pair: PairConfig, models: Mapping[str, ModelSpec], rules: GlobalsConfig) -> int:
    """The window every arm of ``pair`` is compared on: the smaller of its source's and receiver's."""
    return min(model_window(models[pair.source], rules), model_window(models[pair.receiver], rules))


def pair_walk(ids: Sequence[str], n: int, window: int, lengths: Sequence[Mapping[str, ItemLength]],
              refused: Collection[str] = ()) -> tuple[list[str], int]:
    """(answered, skipped) of the D29 rule (module doc): walk ``ids`` (fill order) and keep each item whose ``need``
    fits ``window`` under EVERY model's ``lengths`` (the pair's source and receiver) and that no native endpoint of the
    pair refuses (``refused``: :func:`pair_refused`), until ``n`` are kept; ``skipped`` = the items walked past (beyond
    the window). Fewer than ``n`` kept = the eval ran out."""
    kept: list[str] = []
    skipped = 0
    for i in ids:
        if len(kept) == n:
            break
        if i not in refused and all(L[i].need <= window for L in lengths):
            kept.append(i)
        else:
            skipped += 1
    return kept, skipped


def pair_lengths(spec: EvalSpec, items: Sequence[BenchItem], pair: PairConfig, models: Mapping[str, ModelSpec],
                 tokenizer: Callable[[str], PreTrainedTokenizerBase], *, bench_version: str
                 ) -> list[Mapping[str, ItemLength]]:
    """The :func:`item_lengths` of ``items`` for the pair's source and receiver, each in its own tokenizer and chat
    format (what :func:`pair_walk` checks)."""
    return [item_lengths(spec, items, models[m], tokenizer(m), bench_version=bench_version)
            for m in (pair.source, pair.receiver)]


def endpoint_refused(spec: EvalSpec, items: Sequence[BenchItem], backend: BackendId, *,
                     qonly: bool = False) -> frozenset[str]:
    """The ids of ``items`` whose request ``backend`` refuses before generating (module doc): on an OpenRouter
    endpoint with a known gate, those whose estimate ``ceil(message chars / chars_per_token)`` + the largest decode
    exceeds ``context``; none on hf, on choice evals (natives score them locally) or an endpoint without a gate."""
    ep = backend.endpoint
    if backend.kind != "openrouter" or ep is None or ep.context is None or spec.mode == "choice":
        return frozenset()
    return frozenset(it.id for it in items if _endpoint_need(spec, it, ep, qonly) > ep.context)


def _endpoint_need(spec: EvalSpec, item: BenchItem, ep: OpenRouterEndpoint, qonly: bool) -> int:
    import math

    from kvt.evals.protocol import api_messages

    assert ep.chars_per_token is not None
    chars = sum(len(str(m["content"])) for m in api_messages(spec, item, qonly=qonly))
    return math.ceil(chars / ep.chars_per_token) + gen_budget(spec)


def pair_refused(spec: EvalSpec, items: Sequence[BenchItem], pair: PairConfig,
                 endpoints: Mapping[str, OpenRouterEndpoint]) -> frozenset[str]:
    """The items the native endpoint of the pair's source or receiver refuses (:func:`endpoint_refused` on their
    ``pair.backends.natives``): :func:`pair_walk` skips them for every arm of the pair."""
    out: set[str] = set()
    for m in (pair.source, pair.receiver):
        b = pair.backends.natives.get(m)
        if b is not None:
            out |= endpoint_refused(spec, items, BackendId.parse(b, endpoints))
    return frozenset(out)


def within_window(spec: EvalSpec, items: Sequence[BenchItem], arm: ArmId, *, models: Mapping[str, ModelSpec],
                  rules: GlobalsConfig, tok: PreTrainedTokenizerBase, bench_version: str,
                  max_tokens: int | None = None) -> list[BenchItem]:
    """The ``items`` an arm runs: those whose prompt plus largest decode fits the arm's window (module doc) and, in a
    pipeline step, the tokens the step was sized for (``max_tokens``, node args: smaller only when this pod cannot
    hold the longest items; those stay pending), less the items the arm's endpoint refuses (:func:`endpoint_refused`)."""
    lengths = item_lengths(spec, items, models[arm.model], tok, bench_version=bench_version,
                           qonly=arm.kind == "qonly")
    window = arm_window(arm, models, rules)
    if max_tokens is not None:
        window = min(window, max_tokens)
    refused = endpoint_refused(spec, items, arm.backend, qonly=arm.kind == "qonly")
    return [it for it in items if lengths[it.id].need <= window and it.id not in refused]
