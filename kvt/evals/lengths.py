"""Per-item token lengths and the context-window rule, shared by the eval step, its done check and the plots.
:class:`ItemLength`: ``context`` / ``prompt`` / ``need`` (= prompt + the eval's largest decode), cached in ``<hot>/tokcache``.
An item fits a window when ``need <= window`` (never truncated). A pair's item set of size n (:func:`pair_walk`) =
the first n items of the fill order that fit the pair window in EACH model's tokenizer and that no native endpoint
refuses; every arm of the pair answers exactly these. :class:`LazyLengths` builds only the prompts the walk reaches.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Callable, Container, Mapping, Sequence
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
           "item_lengths", "model_window", "pair_lengths", "PairRefused", "pair_refused", "pair_walk", "pair_window",
           "strata_of", "walk_chunk",
           "within_window"]
T = TypeVar("T")


@dataclass(frozen=True)
class ItemLength:
    """Token counts of one item's prompt for one decoding model."""

    context: int
    prompt: int
    need: int


def item_length(spec: EvalSpec, prompt: Prompt) -> ItemLength:
    """The :class:`ItemLength` of a built prompt."""
    n = len(prompt.ids)
    decode = max((len(o) for o in prompt.options), default=1) if spec.mode == "choice" else gen_budget(spec)
    return ItemLength(context=prompt.context_len, prompt=n, need=n + decode)


def gen_budget(spec: EvalSpec) -> int:
    """The largest decode of a generate / traces eval (``budget_retry``, else ``budget_first``)."""
    assert spec.budget_first is not None
    return spec.budget_retry if spec.budget_retry is not None else spec.budget_first


def _cache_path(spec: EvalSpec, model: ModelSpec, tok: PreTrainedTokenizerBase, *, bench_version: str,
                qonly: bool) -> Path:
    """``<hot>/tokcache/lengths-<eval>-<h16>.json``, keyed on what build_prompt reads of the model (so one family shares it)."""
    from kvt.evals.benches import bench
    from kvt.evals.benches.sources import tokenizer_digest
    from kvt.fit import _code_digest

    code = _code_digest("kvt.evals.protocol", "kvt.models.chat", type(bench(spec.bench)).__module__)
    key = h16({"bench": spec.bench, "version": bench_version, "protocol": spec.protocol(), "chat": model.chat,
               "chat_options": dict(model.chat_options), "seq_prefix": list(model.seq_prefix),
               "thinking": model.thinking, "qonly": qonly, "tok": tokenizer_digest(tok), "code": code})
    return paths.token_table(f"lengths-{spec.id}-{key}.json")


def item_lengths(spec: EvalSpec, items: Sequence[BenchItem], model: ModelSpec, tok: PreTrainedTokenizerBase, *,
                 bench_version: str, qonly: bool = False) -> dict[str, ItemLength]:
    """item id -> :class:`ItemLength` of ``items`` under ``spec`` for decoding model ``model`` (cached)."""
    from kvt.evals.protocol import build_prompt

    path = _cache_path(spec, model, tok, bench_version=bench_version, qonly=qonly)
    have: dict[str, list[int]] = json.loads(path.read_text()) if path.exists() else {}
    todo = [it for it in items if it.id not in have]
    if todo:
        def one(it: BenchItem) -> list[int]:
            n = item_length(spec, build_prompt(spec, it, model, tok, qonly=qonly))
            return [n.context, n.prompt, n.need]

        rows = fork_map(one, todo)
        for it, row in zip(todo, rows, strict=True):
            have[it.id] = row
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps(have, sort_keys=True))
    return {it.id: ItemLength(*have[it.id]) for it in items}


class LazyLengths(Mapping[str, ItemLength]):
    """item id -> :class:`ItemLength` built on first access: a miss builds the uncached items of
    ``[k, k + max(chunk, k))``, so a fill-order walk stopping after m items builds under ``max(chunk, 2 m)`` prompts.
    """

    def __init__(self, spec: EvalSpec, items: Sequence[BenchItem], model: ModelSpec, tok: PreTrainedTokenizerBase, *,
                 bench_version: str, qonly: bool = False, chunk: int = 128) -> None:
        self._spec, self._model, self._tok, self._version, self._qonly = spec, model, tok, bench_version, qonly
        self._items = list(items)
        self._pos = {it.id: k for k, it in enumerate(self._items)}
        self._have: dict[str, ItemLength] | None = None
        self._chunk = chunk
        self.built = 0                                  # not read from the cache

    def __getitem__(self, key: str) -> ItemLength:
        if self._have is None or key not in self._have:      # another mapping of the same table may have built it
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
        """Items whose length is known here."""
        return len(self._have or {})


_TODO: tuple[Callable[[BenchItem], object], Sequence[BenchItem]] | None = None


def fork_map(fn: Callable[[BenchItem], T], items: Sequence[BenchItem], workers: int | None = None) -> list[T]:
    """``[fn(it) for it in items]`` on forked workers (sharing the loaded tokenizer), in item order."""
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
    """The tokens one sequence of ``model`` may hold in an eval."""
    from kvt.models.placement import model_window as window

    return window(model, rules)


def arm_window(arm: ArmId, models: Mapping[str, ModelSpec], rules: GlobalsConfig) -> int:
    """The window of an arm: its decoding model's, and its source's for a mapped arm."""
    w = model_window(models[arm.model], rules)
    return w if arm.source is None else min(w, model_window(models[arm.source], rules))


def pair_window(pair: PairConfig, models: Mapping[str, ModelSpec], rules: GlobalsConfig) -> int:
    """The window every arm of ``pair`` is compared on: min of source's and receiver's."""
    return min(model_window(models[pair.source], rules), model_window(models[pair.receiver], rules))


def pair_walk(ids: Sequence[str], n: int, window: int, lengths: Sequence[Mapping[str, ItemLength]],
              refused: Container[str] = (), strata: Mapping[str, str] | None = None) -> tuple[list[str], int]:
    """(answered, skipped): walk ``ids`` in fill order, keeping items whose ``need`` fits ``window`` under EVERY
    model's ``lengths`` and not in ``refused``, until ``n`` are kept (with ``strata``, item -> stratum: ``n`` per
    stratum; a smaller ``n`` keeps a subset). Fewer than ``n`` kept = the eval ran out."""
    kept: list[str] = []
    skipped = 0
    if strata is None:
        for i in ids:
            if len(kept) == n:
                break
            if i not in refused and all(L[i].need <= window for L in lengths):
                kept.append(i)
            else:
                skipped += 1
        return kept, skipped
    count = dict.fromkeys((strata[i] for i in ids), 0)
    open_ = sum(n > 0 for _ in count)
    for i in ids:
        if not open_:
            break
        s = strata[i]
        if count[s] == n:      # full stratum: no lengths built for it
            continue
        if i not in refused and all(L[i].need <= window for L in lengths):
            kept.append(i)
            count[s] += 1
            open_ -= count[s] == n
        else:
            skipped += 1
    return kept, skipped


def strata_of(spec: EvalSpec, ids: Sequence[str], meta: Mapping[str, Mapping[str, str]]) -> dict[str, str] | None:
    """item -> its ``spec.strata`` meta value (None for an unstratified eval); every item must carry the key."""
    if spec.strata is None:
        return None
    missing = [i for i in ids if spec.strata not in meta.get(i, {})]
    if missing:
        raise ValueError(f"{spec.id}: {len(missing)} items lack meta {spec.strata!r} (strata), e.g. {missing[:3]}")
    return {i: meta[i][spec.strata] for i in ids}


WALK_CHARS_PER_TOKEN = 3.0
"""Fast first plan: :func:`walk_chunk` estimates an item's tokens as chars / 3 (fewer chars per token than any eval's
text, so items look longer, more look beyond the window, and the estimate errs toward one long round)."""


def walk_chunk(spec: EvalSpec, items: Sequence[BenchItem], n: int, window: int) -> int:
    """Estimated items of the fill order a :func:`pair_walk` to ``n`` reads (from chars, + a quarter); an estimate only."""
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
    """Lazy item lengths of ``items`` for the pair's source and receiver, each in its own tokenizer and chat format."""
    chunk = 128 if n is None or window is None else walk_chunk(spec, items, n, window)
    return [LazyLengths(spec, items, models[m], tokenizer(m), bench_version=bench_version, chunk=chunk)
            for m in (pair.source, pair.receiver)]


def endpoint_refused(spec: EvalSpec, items: Sequence[BenchItem], backend: BackendId, *, qonly: bool = False,
                     lengths: Mapping[str, ItemLength] | None = None) -> frozenset[str]:
    """Ids of ``items`` an OpenRouter endpoint refuses: its listed ``refused`` items and, with a gate, those over it
    (none on hf or choice evals). With ``chars_per_token``, OpenRouter's own pre-check (message chars /
    chars_per_token + the largest decode > ``context``); without, the provider's real token limit (``lengths``: the
    endpoint model's rendered items, ``need`` > ``context``).
    """
    ep = backend.endpoint
    if backend.kind != "openrouter" or ep is None or spec.mode == "choice":
        return frozenset()
    listed = frozenset(ep.refused.get(spec.id, ())) & {it.id for it in items}
    if ep.context is None:
        return listed
    if ep.chars_per_token is None:
        if lengths is None:
            raise ValueError(f"{ep.name} gates on real tokens: endpoint_refused needs the items' lengths")
        return listed | {it.id for it in items if lengths[it.id].need > ep.context}
    return listed | {it.id for it in items if _endpoint_need(spec, it, ep, qonly) > ep.context}


def _endpoint_need(spec: EvalSpec, item: BenchItem, ep: OpenRouterEndpoint, qonly: bool) -> int:
    import math

    from kvt.evals.protocol import api_messages

    assert ep.chars_per_token is not None
    chars = sum(len(str(m["content"])) for m in api_messages(spec, item, qonly=qonly))
    return math.ceil(chars / ep.chars_per_token) + gen_budget(spec)


@dataclass(frozen=True)
class PairRefused:
    """``in``: an item a native endpoint of the pair refuses: ``fixed`` (char pre-checks over every item) or ``need``
    over a token gate (``gates``: native lengths, context), checked per item as the walk reaches it."""

    fixed: frozenset[str]
    gates: tuple[tuple[Mapping[str, ItemLength], int], ...] = ()

    def __contains__(self, i: object) -> bool:
        return i in self.fixed or any(L[i].need > cap for L, cap in self.gates)  # type: ignore[index]


def pair_refused(spec: EvalSpec, items: Sequence[BenchItem], pair: PairConfig,
                 endpoints: Mapping[str, OpenRouterEndpoint],
                 lengths_of: Callable[[str], Mapping[str, ItemLength]] | None = None) -> PairRefused:
    """Items the native endpoint of the pair's source or receiver refuses; :func:`pair_walk` skips them for every arm.
    A token-gated endpoint reads ``lengths_of(model)`` (its model's native item lengths) lazily."""
    fixed: set[str] = set()
    gates: list[tuple[Mapping[str, ItemLength], int]] = []
    for m in (pair.source, pair.receiver):
        b = pair.backends.natives.get(m)
        if b is None:
            continue
        backend = BackendId.parse(b, endpoints)
        ep = backend.endpoint
        if ep is not None and ep.context is not None and ep.chars_per_token is None and spec.mode != "choice":
            if lengths_of is None:
                raise ValueError(f"{ep.name} gates on real tokens: pair_refused needs lengths_of")
            gates.append((lengths_of(m), ep.context))
            fixed |= set(ep.refused.get(spec.id, ()))
        else:
            fixed |= endpoint_refused(spec, items, backend)
    return PairRefused(frozenset(fixed), tuple(gates))


def within_window(spec: EvalSpec, items: Sequence[BenchItem], arm: ArmId, *, models: Mapping[str, ModelSpec],
                  rules: GlobalsConfig, tok: PreTrainedTokenizerBase, bench_version: str,
                  max_tokens: int | None = None) -> list[BenchItem]:
    """The ``items`` an arm runs: those fitting the arm's window and ``max_tokens`` (the step's sizing),
    less the items the arm's endpoint refuses.
    """
    lengths = item_lengths(spec, items, models[arm.model], tok, bench_version=bench_version,
                           qonly=arm.kind == "qonly")
    window = arm_window(arm, models, rules)
    if max_tokens is not None:
        window = min(window, max_tokens)
    refused = endpoint_refused(spec, items, arm.backend, qonly=arm.kind == "qonly", lengths=lengths)
    return [it for it in items if lengths[it.id].need <= window and it.id not in refused]
