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
* **Rule**: an item fits a window when ``need <= window``; it is never truncated and never dropped from the eval: an
  arm runs only the items that fit its window, every plot bar of a pair averages only the items that fit the pair's
  window, and the plots count the rest as "beyond the window". Nothing about fitting is stored in result files, so a
  larger window later simply makes more items wanted (resumable runs fill them in).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kvt import paths
from kvt.config.keys import h16
from kvt.config.schema import EvalSpec, GlobalsConfig, ModelSpec, PairConfig
from kvt.evals.base import ArmId, BenchItem
from kvt.store.atomic import write_text_atomic

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.evals.protocol import Prompt

__all__ = ["ItemLength", "arm_window", "item_length", "item_lengths", "model_window", "pair_window", "within_window"]


@dataclass(frozen=True)
class ItemLength:
    """Token counts of one item's prompt for one decoding model (module doc)."""

    context: int
    prompt: int
    need: int


def item_length(spec: EvalSpec, prompt: Prompt) -> ItemLength:
    """The :class:`ItemLength` of a built prompt (module doc)."""
    n = len(prompt.ids)
    if spec.mode == "choice":
        decode = max((len(o) for o in prompt.options), default=1)
    else:
        assert spec.budget_first is not None
        decode = spec.budget_retry if spec.budget_retry is not None else spec.budget_first
    return ItemLength(context=prompt.context_len, prompt=n, need=n + decode)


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
        for it in todo:
            n = item_length(spec, build_prompt(spec, it, model, tok, qonly=qonly))
            have[it.id] = [n.context, n.prompt, n.need]
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps(have, sort_keys=True))
    return {it.id: ItemLength(*have[it.id]) for it in items}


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


def within_window(spec: EvalSpec, items: Sequence[BenchItem], arm: ArmId, *, models: Mapping[str, ModelSpec],
                  rules: GlobalsConfig, tok: PreTrainedTokenizerBase, bench_version: str,
                  max_tokens: int | None = None) -> list[BenchItem]:
    """The ``items`` an arm runs: those whose prompt plus largest decode fits the arm's window (module doc) and, in a
    pipeline step, the tokens the step was sized for (``max_tokens``, node args: smaller only when this pod cannot
    hold the longest items; those stay pending)."""
    lengths = item_lengths(spec, items, models[arm.model], tok, bench_version=bench_version,
                           qonly=arm.kind == "qonly")
    window = arm_window(arm, models, rules)
    if max_tokens is not None:
        window = min(window, max_tokens)
    return [it for it in items if lengths[it.id].need <= window]
