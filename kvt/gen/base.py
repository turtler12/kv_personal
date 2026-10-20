"""Generation interface: requests, results and the ``Generator`` protocol over the two backends (local HF on
``kvt/engine/*``, pinned OpenRouter). Owner: phase 1 (types); ``kvt/gen/*`` (agent F) implements.

Answer sets, native / qonly / mapped / control eval rows and task traces all go through a Generator. OpenRouter rows
are re-tokenised with the receiver tokenizer; native prompt-token COUNTS are compared and recorded, not asserted
(critic #23); ``strict_prompt_ids`` (answer sets built from whole-turn text) asserts the re-encoded prompt ids.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from kvt.config.schema import BackendId, Sampling

if TYPE_CHECKING:
    from kvt.config.schema import ModelSpec, SpeedConfig
    from kvt.models.base import Placement, PrefixProvider

__all__ = ["ANSWERS_FORMAT", "AnswerRow", "AnswerSetHeader", "GenRequest", "GenResult", "Generator", "Sampling",
           "make_generator"]

Finish = Literal["stop", "length", "error"]
ANSWERS_FORMAT = "kvt-answers-v1"


@dataclass(frozen=True)
class GenRequest:
    """One generation. ``prompt_ids`` = the full prompt the decoding model sees (after any ``prefix``, which covers the
    first ``prefix.length`` of them); ``messages`` = the chat turns OpenRouter receives (None for local-only requests);
    ``thinking`` = the mode resolved by ``kvt.models.thinking`` (never re-derived by a generator); ``seed`` =
    ``item_seed(...)`` of the row's stream; ``stop_ids`` = the chat stop tokens (kept in ``ids`` when hit);
    ``stop_loops`` = end a row early once its tail loops (eval generations, as the old ``reason.generate``); answer
    sets and student rollouts keep loops to the full budget (False)."""

    row_id: str
    prompt_ids: tuple[int, ...]
    messages: tuple[Mapping[str, str], ...] | None
    thinking: bool
    max_new: int
    sampling: Sampling | None
    seed: int
    stop_ids: frozenset[int]
    prefix: PrefixProvider | None = None
    strict_prompt_ids: bool = False
    stop_loops: bool = False


@dataclass(frozen=True)
class GenResult:
    """One finished (or failed) row. ``ids`` = generated token ids (stop token included when finished; OpenRouter:
    the re-tokenised text); ``finish`` ``length`` = out of budget; ``prompt_tokens`` = the backend's count (OpenRouter:
    its usage report) and ``prompt_tokens_local`` = len(prompt_ids); ``served`` = provenance (hf: {"revision", "gpu",
    "tf", "torch"}; openrouter: {"slug" (dated), "provider", "quantization", "reasoning": field | inline | none}).
    ``reasoning`` / ``content`` = the reply's two texts as the provider returned them (OpenRouter; ``text`` is their
    ``ChatFormat.join_turn``); None for local rows. ``error`` rows are never marked done."""

    row_id: str
    ids: tuple[int, ...]
    text: str
    finish: Finish
    prompt_tokens: int
    prompt_tokens_local: int
    gen_tokens: int
    served: Mapping[str, str]
    error: str | None = None
    reasoning: str | None = None
    content: str | None = None


class Generator(Protocol):
    """Runs requests, streaming results to ``sink`` as rows finish (any order); skips ``done`` row ids. Local:
    continuous batching with per-item streams; OpenRouter: ``workers`` threads behind the cross-process rate limiter
    (``kvt/gen/ratelimit.py``), served-slug drift raises."""

    backend: BackendId

    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], None], *, done: frozenset[str]) -> None: ...

    def close(self) -> None: ...


def make_generator(spec: ModelSpec, backend: BackendId, *, placement: Placement | None,
                   speed: SpeedConfig) -> Generator:
    """The generator of ``backend`` for model ``spec`` (local needs a ``placement``). ``OpenRouterGenerator`` also
    takes keyword-only test / answer-set hooks with defaults (``client``, ``api_key``, ``tok``, ``lock_dir``,
    ``raw_path``, ``served_pin``, ``sleep``) that this factory never passes."""
    if backend.kind == "hf":
        if placement is None:
            raise ValueError("a local generator needs a placement")
        from kvt.gen.local import LocalGenerator

        return LocalGenerator(spec, placement=placement, speed=speed)
    from kvt.gen.openrouter import OpenRouterGenerator

    assert backend.endpoint is not None
    return OpenRouterGenerator(spec, backend.endpoint, speed=speed)


# ------------------------------------------------------------------------------------------------- answer sets
@dataclass(frozen=True, kw_only=True)
class AnswerSetHeader:
    """``policy/<receiver>/<answers_key>/header.json`` (immutable once written; SCHEMAS.md "Answer sets").

    ``cap`` = the cap on tail + turn tokens (the generation budget of a row is ``cap - len(tail_ids[flag])``; legacy
    ``cont_len``); stage 2 needs ``cont.length <= cap`` and truncates, so the sampled length stays separate from the
    trained length. A recipe names its set by ``SelfStudyData.answers_cap`` (= ``cap``; DECISIONS #5); ``sampling`` =
    ``GlobalsConfig.sampling`` (recorded here, hashed via the globals section). ``backend`` = ``BackendId.identity()``, or for a migrated mixed-provider set
    ``{"kind": "legacy-multi-provider", "endpoints": [...]}`` built from ``BackendsConfig.legacy``. ``sampling`` per
    thinking flag ("think" / "nothink"); ``thinking_rule`` = ``ModelSpec.thinking`` (toggle: per-row flags of the prompt
    set; always / never: every row). ``seed_rule``: row r is sampled from ``item_seed(seed, str(seed_index[r]), salt)``
    with ``seed_index`` from ``index_map.json`` (legacy migrated sets: the legacy fit index, critic #8: train rows
    0..n_train-1, held-out rows n_train..; new sets: prompt-set order). ``stop`` = chat stop ids (kept in a finished
    turn). Hashed into answers_key (``kvt.config.keys.answers_key``): receiver identity (chat, chat_options), prompt_sha,
    cap, thinking_rule, seed_rule, index_rule, stop_ids, backend and the globals ``sampling`` + ``reask``. Not hashed:
    the prompt-set name, the index map, row count, provenance."""

    format: str
    receiver: str
    receiver_identity: Mapping[str, object]
    prompt_set: str
    prompt_sha: str
    cap: int
    sampling: Mapping[str, Sampling]
    thinking_rule: Literal["toggle", "always", "never"]
    chat: str
    chat_options: Mapping[str, str]
    tail_ids: Mapping[str, tuple[int, ...]]          # "think" / "nothink" -> assistant-open tail ids
    stop_ids: tuple[int, ...]
    seed_rule: Mapping[str, object]                  # {"fn": "item_seed", "seed": 0, "item_id": "str(seed_index)", "salt": ""}
    index_rule: str                                  # "legacy_fit_order(n_train=1280,n_heldout=100)" | "prompt_order"
    backend: Mapping[str, object]                    # BackendId.identity()
    answers_key: str
    notes: tuple[str, ...]                           # e.g. "answers truncated from cap 4096" (migration)
    created: str


@dataclass(frozen=True, kw_only=True)
class AnswerRow:
    """One line of ``rows.jsonl``: the receiver's turn for prompt row ``row`` (``rid`` = row id). ``ids`` = generated
    ids after the tail (stop id kept when ``finish == "stop"``); ``thinking`` = the row's resolved flag
    (``kvt.models.thinking.prompt_row_thinking``); ``prompt_sha`` = sha256 (16 hex) of the prompt ids the turn was
    generated from; ``served``, ``reasoning`` and ``content`` as in :class:`GenResult` (the two reply texts are kept
    next to the joined turn for OpenRouter rows)."""

    rid: str
    seed_index: int
    prompt_sha: str
    thinking: bool
    ids: tuple[int, ...]
    text: str
    finish: Finish
    prompt_tokens: int
    gen_tokens: int
    served: Mapping[str, str]
    reasoning: str | None = None
    content: str | None = None
