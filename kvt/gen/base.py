"""Generation interface: requests, results and the ``Generator`` protocol over the two backends (local HF on
``kvt/engine/*``, pinned OpenRouter). OpenRouter rows are re-tokenised with the receiver tokenizer; native
prompt-token counts are recorded, not asserted (``strict_prompt_ids`` asserts the re-encoded prompt ids)."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from kvt.config.schema import BackendId, Sampling

if TYPE_CHECKING:
    from kvt.models.base import PrefixProvider

__all__ = ["ANSWERS_FORMAT", "AnswerRow", "AnswerSetHeader", "GenRequest", "GenResult", "Generator", "Heartbeat",
           "Sampling"]

Finish = Literal["stop", "length", "error"]
ANSWERS_FORMAT = "kvt-answers-v1"


@dataclass(frozen=True)
class GenRequest:
    """One generation: ``prompt_ids`` = the full prompt the decoding model sees (``prefix`` covers its first
    ``prefix.length``); ``thinking`` is resolved upstream, never re-derived by a generator."""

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
    """One finished (or failed) row: ``ids`` include the stop token when finished; ``served`` = backend provenance.
    ``error`` rows are never marked done."""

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
    sampler: str | None = None          # None: the backend's own (kvt.engine.base / OpenRouter); else e.g. vLLM's


class Generator(Protocol):
    """Runs requests, streaming results to ``sink`` as rows finish (any order) and skipping ``done`` ids; follow-up
    requests ``sink`` returns run in the same call."""

    backend: BackendId

    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], Iterable[GenRequest] | None], *,
            done: frozenset[str]) -> None: ...

    def close(self) -> None: ...


# ------------------------------------------------------------------------------------------------- answer sets
@dataclass(frozen=True, kw_only=True)
class AnswerSetHeader:
    """``policy/<receiver>/<answers_key>/header.json``, immutable once written. ``cap`` bounds tail + turn tokens; stage
    2 truncates to ``cont.length <= cap``. Every field except name, index map, row count and provenance is hashed
    into ``answers_key``."""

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
    backend: Mapping[str, object]
    answers_key: str
    notes: tuple[str, ...]
    created: str


@dataclass(frozen=True, kw_only=True)
class AnswerRow:
    """One line of ``rows.jsonl``: the receiver's turn for prompt row ``row``; ``ids`` follow the tail (stop id kept
    when ``finish == "stop"``), ``prompt_sha`` = sha256 (16 hex) of the prompt ids."""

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


class Heartbeat:
    """``engine heartbeat`` lines every ``every_s`` while a backend decodes (rows done and per minute, decode tok/s,
    mean decode width of its slots, rows queued); ``kvt status`` parses them (``kvt.pipeline.status``)."""

    def __init__(self, label: str, every_s: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.label, self.every_s, self.clock = label, every_s, clock
        self.t0 = self.t = clock()
        self.last = (0, 0, 0, 0)   # rows, tokens, width sum, width samples at the last line

    def tick(self, *, rows: int, tokens: int, width_sum: int, samples: int, slots: int, queued: int) -> str | None:
        """Cumulative counters of this backend; logs and returns the line when one is due."""
        now = self.clock()
        dt = now - self.t
        if dt < self.every_s:
            return None
        r0, k0, w0, s0 = self.last
        width = (width_sum - w0) / max(1, samples - s0)
        line = (f"engine heartbeat {self.label}: rows {rows} ({60 * (rows - r0) / dt:.2f}/min, "
                f"{60 * rows / max(now - self.t0, 1e-9):.2f}/min overall), decode {(tokens - k0) / dt:.0f} tok/s, "
                f"mean width {width:.1f} of {slots} slots, queued {queued}, up {now - self.t0:.0f}s")
        self.t, self.last = now, (rows, tokens, width_sum, samples)
        print(line, flush=True)   # the step log (INFO is not shown there)
        return line
