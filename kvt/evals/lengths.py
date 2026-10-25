"""Per-item token lengths and the context-window rule: ONE rule for the eval step (which items it runs), the step's
done check (which rows it waits for) and the plots (which items a bar averages; the length axis).

* **Lengths** (:class:`ItemLength`, per eval x decoding model x arm kind): ``context`` = the context piece of the
  item's prompt (the prefill a mapped arm maps; the plots' length axis), ``prompt`` = the whole prompt, ``need`` =
  ``prompt`` + the eval's largest decode (generate / traces: ``budget_retry``, else ``budget_first``; choice: the
  longest option continuation). Built with :func:`kvt.evals.protocol.build_prompt` (the exact ids the step runs) and
  cached as ``<hot>/tokcache/lengths-<eval>-<h16>.json`` (durable; only ever grows).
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
* **Fast first plan** (docs/DATA.md "Fast data builds"): the walk, the step sizing and the plots read lengths through
  :class:`LazyLengths`, which builds prompts only for the items asked for, a chunk of the fill order at a time (forked
  workers), so a first plan tokenizes the items the walk reaches (n answered + the skipped + under one chunk of
  margin), never the whole eval.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

from kvt import paths
from kvt.config.keys import h16
from kvt.config.schema import BackendId, EvalSpec, GlobalsConfig, ModelSpec, OpenRouterEndpoint, PairConfig
from kvt.evals.base import ArmId, BenchItem
from kvt.store.atomic import write_text_atomic

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import PreTrainedTokenizerBase

    from kvt.evals.protocol import Prompt

__all__ = ["ItemLength", "LazyLengths", "arm_window", "endpoint_refused", "fork_map", "gen_budget", "item_length",
           "item_lengths", "model_window", "pair_lengths", "pair_refused", "pair_walk", "pair_window", "walk_chunk",
           "within_window"]
T = TypeVar("T")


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


def _cache_path(spec: EvalSpec, model: ModelSpec, tok: PreTrainedTokenizerBase, *, bench_version: str,
                qonly: bool) -> Path:
    """``<hot>/tokcache/lengths-<eval>-<h16>.json``: everything build_prompt reads of the model (tokenizer, chat
    format, BOS prefix, thinking capability), so models of one family share the table (e.g. every Qwen3 size)."""
    from kvt.evals.benches.sources import tokenizer_digest

    key = h16({"bench": spec.bench, "version": bench_version, "protocol": spec.protocol(), "chat": model.chat,
               "chat_options": dict(model.chat_options), "seq_prefix": list(model.seq_prefix),
               "thinking": model.thinking, "qonly": qonly, "tok": tokenizer_digest(tok)})
    return paths.token_table(f"lengths-{spec.id}-{key}.json")


def item_lengths(spec: EvalSpec, items: Sequence[BenchItem], model: ModelSpec, tok: PreTrainedTokenizerBase, *,
                 bench_version: str, qonly: bool = False) -> dict[str, ItemLength]:
    """item id -> :class:`ItemLength` of ``items`` under ``spec`` for decoding model ``model`` (cached; module doc)."""
    from kvt.evals.protocol import build_prompt

    path = _cache_path(spec, model, tok, bench_version=bench_version, qonly=qonly)
    have: dict[str, list[int]] = json.loads(path.read_text()) if path.exists() else {}
    todo = [it for it in items if it.id not in have]
    if todo:
        def one(it: BenchItem) -> list[int]:
            n = item_length(spec, build_prompt(spec, it, model, tok, qonly=qonly))
            return [n.context, n.prompt, n.need]

        rows = fork_map(one, todo)   # a first plan builds every prompt of an eval (long contexts: minutes on one core)
        for it, row in zip(todo, rows, strict=True):
            have[it.id] = row
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps(have, sort_keys=True))
    return {it.id: ItemLength(*have[it.id]) for it in items}


class LazyLengths(Mapping[str, ItemLength]):
    """item id -> :class:`ItemLength` of ``items`` (fill order) under :func:`item_lengths`, built on first access: a
    miss reads the shared length cache, and when the item is not there builds the uncached items of
    ``[k, k + max(chunk, k))`` (k = its position; forked workers, cached), so a walk in fill order that stops after m
    items builds under ``max(chunk, 2 m)`` prompts (``chunk`` = :func:`walk_chunk`: usually one round)."""

    def __init__(self, spec: EvalSpec, items: Sequence[BenchItem], model: ModelSpec, tok: PreTrainedTokenizerBase, *,
                 bench_version: str, qonly: bool = False, chunk: int = 128) -> None:
        self._spec, self._model, self._tok, self._version, self._qonly = spec, model, tok, bench_version, qonly
        self._items = list(items)
        self._pos = {it.id: k for k, it in enumerate(self._items)}
        self._have: dict[str, ItemLength] | None = None
        self._chunk = chunk
        self.built = 0                                  # prompts this mapping built (not read from the cache)

    def __getitem__(self, key: str) -> ItemLength:
        if self._have is None or key not in self._have:      # (another mapping of the same table may have built it)
            path = _cache_path(self._spec, self._model, self._tok, bench_version=self._version, qonly=self._qonly)
            d = json.loads(path.read_text()) if path.exists() else {}
            self._have = {i: ItemLength(*d[i]) for i in self._pos if i in d}
        if key not in self._have:
            k = self._pos[key]
            todo = [it for it in self._items[k: k + max(self._chunk, k)] if it.id not in self._have]
            self._have.update(item_lengths(self._spec, todo, self._model, self._tok, bench_version=self._version,
                                           qonly=self._qonly))
            self.built += len(todo)
        return self._have[key]

    def __iter__(self):  # noqa: ANN204 - Iterator[str]
        return iter(self._pos)

    def __len__(self) -> int:
        return len(self._items)

    @property
    def computed(self) -> int:
        """Items whose length is known here (built or read from the cache)."""
        return len(self._have or {})


_TODO: tuple[Callable[[BenchItem], object], Sequence[BenchItem]] | None = None


def fork_map(fn: Callable[[BenchItem], T], items: Sequence[BenchItem], workers: int | None = None) -> list[T]:
    """``[fn(it) for it in items]`` on forked workers (they share the loaded tokenizer and items; one per 16 items, at
    most ``workers`` or 32), in item order."""
    jobs = min(len(items) // 16, workers or os.cpu_count() or 1, 32)
    if jobs <= 1:
        return [fn(it) for it in items]
    global _TODO
    _TODO = (fn, items)
    try:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("fork")) as pool:
            return list(pool.map(_one, range(len(items)), chunksize=4))   # type: ignore[arg-type]
    finally:
        _TODO = None


def _one(i: int) -> object:
    """One item of a :func:`fork_map` pool (reads the fork-inherited ``_TODO``)."""
    assert _TODO is not None
    fn, items = _TODO
    return fn(items[i])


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


WALK_CHARS_PER_TOKEN = 3.0
"""Fast first plan: :func:`walk_chunk` estimates an item's tokens as chars / 3 (fewer chars per token than any eval's
text, so items look longer, more look beyond the window, and the estimate errs toward one long round)."""


def walk_chunk(spec: EvalSpec, items: Sequence[BenchItem], n: int, window: int) -> int:
    """How many items of the fill order a :func:`pair_walk` to ``n`` answered items is expected to read, from the
    items' chars (:data:`WALK_CHARS_PER_TOKEN`) + a quarter: the first :class:`LazyLengths` round, so a first plan
    builds the walk's prompts in about one round of forked workers (an estimate only: the walk uses exact lengths)."""
    decode = 1 if spec.mode == "choice" else gen_budget(spec)
    fit = 0
    for i, it in enumerate(items):
        chars = len(it.context) + len(it.question) + sum(map(len, it.options)) + sum(len(m.content) for m in it.history)
        fit += chars / WALK_CHARS_PER_TOKEN + decode <= window
        if fit >= n:
            return min(len(items), i + 1 + (i + 1) // 4 + 16)
    return len(items)


def pair_lengths(spec: EvalSpec, items: Sequence[BenchItem], pair: PairConfig, models: Mapping[str, ModelSpec],
                 tokenizer: Callable[[str], PreTrainedTokenizerBase], *, bench_version: str, n: int | None = None,
                 window: int | None = None) -> list[Mapping[str, ItemLength]]:
    """The item lengths of ``items`` for the pair's source and receiver, each in its own tokenizer and chat format
    (what :func:`pair_walk` checks), as :class:`LazyLengths`: only the items the walk reaches are built (``n`` /
    ``window`` = the walk's target and window: the first round = :func:`walk_chunk`)."""
    chunk = 128 if n is None or window is None else walk_chunk(spec, items, n, window)
    return [LazyLengths(spec, items, models[m], tokenizer(m), bench_version=bench_version, chunk=chunk)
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
