"""Greedy speculative decoding for Qwen3.5/3.8 hybrid-cache models.

Campaign: ``campaign/SPECDEC_QWEN38_27B_TO_QWEN35_0P8B_SWEEP.md``.

Arms share this loop:

* ``N``  (native draft): the draft prefills the prompt itself.
* ``M``  (mapped draft): the caller passes a draft cache built from the
  verifier's prompt state through a trained mapper.
* ``V``  (no speculation): :func:`native_greedy`.

Exactness contract: committed tokens are always the verifier's own greedy
decisions, so every speculative arm must reproduce :func:`native_greedy`
token for token (asserted in tests and per-sample in the campaign driver).

DeltaNet rollback: recurrent/conv state cannot be cropped token-wise, so the
loop never rolls a cache back.  The committed ``Qwen35Cache`` is the snapshot:
``to_dynamic`` clones linear state and attention rows are concatenated into
fresh tensors, so a verify/propose forward never mutates its typed parent.
On partial acceptance the committed cache is advanced by replaying exactly
the accepted prefix; on full acceptance the forward's own cache is reused
(zero replay cost).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .qwen35 import Qwen35Cache, from_dynamic, input_device, length, prefill, prefill_cache, to_dynamic

__all__ = [
    "RoundStats",
    "SpecDecodeResult",
    "NativeGreedyResult",
    "forward_all_logits",
    "native_greedy",
    "spec_decode",
]


@dataclass(frozen=True, slots=True)
class RoundStats:
    proposed: int
    accepted: int
    draft_ms: float
    verify_ms: float


@dataclass(slots=True)
class SpecDecodeResult:
    tokens: list[int]
    rounds: list[RoundStats] = field(default_factory=list)
    prompt_tokens: int = 0
    ttft_ms: float = 0.0
    draft_setup_ms: float = 0.0
    total_ms: float = 0.0
    stopped_on_eos: bool = False

    @property
    def acceptance_rate(self) -> float:
        proposed = sum(r.proposed for r in self.rounds)
        return (sum(r.accepted for r in self.rounds) / proposed) if proposed else 0.0

    @property
    def mean_accepted_length(self) -> float:
        return (sum(r.accepted for r in self.rounds) / len(self.rounds)) if self.rounds else 0.0

    @property
    def decode_tps(self) -> float:
        decode_s = max(self.total_ms - self.ttft_ms, 1e-9) / 1000.0
        return max(len(self.tokens) - 1, 0) / decode_s


@dataclass(slots=True)
class NativeGreedyResult:
    tokens: list[int]
    prompt_tokens: int = 0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    stopped_on_eos: bool = False

    @property
    def decode_tps(self) -> float:
        decode_s = max(self.total_ms - self.ttft_ms, 1e-9) / 1000.0
        return max(len(self.tokens) - 1, 0) / decode_s


def _argmax(logits: Any) -> int:
    return int(logits.reshape(-1).argmax().item())


def forward_all_logits(model: Any, ids: Sequence[int], cache: Qwen35Cache | None) -> tuple[Any, Qwen35Cache]:
    """One forward over ``ids`` returning logits at every position plus the extended cache.

    The typed parent ``cache`` is never mutated (see module docstring), which is what
    makes rejection-free rollback possible.
    """

    import torch

    device = input_device(model)
    ids_t = torch.as_tensor(list(ids), dtype=torch.long, device=device).reshape(1, -1)
    if ids_t.shape[1] == 0:
        raise ValueError("verification forward needs at least one token")
    start = length(cache)
    dyn = to_dynamic(model, cache)
    positions = torch.arange(start, start + ids_t.shape[1], device=device).unsqueeze(0)
    with torch.inference_mode():
        out = model(input_ids=ids_t, past_key_values=dyn, position_ids=positions, use_cache=True)
    dyn = getattr(out, "past_key_values", None)
    if dyn is None:  # pragma: no cover - model contract guard
        raise RuntimeError("verification forward did not return a cache")
    return out.logits[0].detach(), from_dynamic(dyn)


def native_greedy(
    model: Any,
    prompt_ids: Sequence[int],
    *,
    max_new: int,
    eos_ids: Sequence[int] = (),
    now: Callable[[], float] = time.perf_counter,
) -> NativeGreedyResult:
    """Arm V: plain greedy decoding with explicit EOS IDs (never checkpoint defaults)."""

    eos = set(int(t) for t in eos_ids)
    t0 = now()
    logits, cache = prefill(model, list(prompt_ids))
    token = _argmax(logits)
    ttft_ms = (now() - t0) * 1000.0
    tokens = [token]
    stopped = token in eos
    while len(tokens) < max_new and not stopped:
        logits, cache = prefill(model, [tokens[-1]], cache)
        token = _argmax(logits)
        tokens.append(token)
        stopped = token in eos
    return NativeGreedyResult(
        tokens=tokens,
        prompt_tokens=len(list(prompt_ids)),
        ttft_ms=ttft_ms,
        total_ms=(now() - t0) * 1000.0,
        stopped_on_eos=stopped,
    )


def spec_decode(
    verifier: Any,
    draft: Any,
    prompt_ids: Sequence[int],
    *,
    k: int,
    max_new: int,
    eos_ids: Sequence[int] = (),
    draft_cache: Qwen35Cache | None = None,
    draft_cache_builder: Callable[[Qwen35Cache], Qwen35Cache] | None = None,
    now: Callable[[], float] = time.perf_counter,
) -> SpecDecodeResult:
    """Greedy speculative decoding; committed tokens are exactly the verifier's greedy path.

    Draft initialization, one of:

    * neither ``draft_cache`` nor ``draft_cache_builder``: the draft prefills
      ``prompt_ids`` itself (arm ``N``);
    * ``draft_cache``: a ready prompt-level draft cache (arm ``M``, offline map);
    * ``draft_cache_builder``: called with the **verifier's** prompt cache and must
      return a draft prompt cache (arm ``M``, online map; its runtime is billed to
      ``draft_setup_ms``).
    """

    if k < 1:
        raise ValueError(f"proposal length k must be >= 1, got {k}")
    if draft_cache is not None and draft_cache_builder is not None:
        raise ValueError("pass draft_cache or draft_cache_builder, not both")
    prompt = [int(t) for t in prompt_ids]
    eos = set(int(t) for t in eos_ids)

    t0 = now()
    v_logits, v_cache = prefill(verifier, prompt)
    first = _argmax(v_logits)
    ttft_ms = (now() - t0) * 1000.0

    td = now()
    if draft_cache_builder is not None:
        d_cache: Qwen35Cache | None = draft_cache_builder(v_cache)
    elif draft_cache is not None:
        d_cache = draft_cache
    else:
        d_cache = prefill_cache(draft, prompt)
    draft_setup_ms = (now() - td) * 1000.0

    # Invariant: v_cache and d_cache both contain prompt + committed[:-1].
    committed = [first]
    rounds: list[RoundStats] = []
    stopped = first in eos

    while len(committed) < max_new and not stopped:
        budget = max_new - len(committed)
        k_round = min(k, budget)

        # Draft proposes k_round tokens, extending a working copy of its committed cache.
        td = now()
        proposals: list[int] = []
        d_logits, d_work = prefill(draft, [committed[-1]], d_cache)
        proposals.append(_argmax(d_logits))
        while len(proposals) < k_round:
            d_logits, d_work = prefill(draft, [proposals[-1]], d_work)
            proposals.append(_argmax(d_logits))
        draft_ms = (now() - td) * 1000.0

        # Verifier scores [last committed] + proposals in one forward.
        tv = now()
        inputs = [committed[-1], *proposals]
        all_logits, v_full = forward_all_logits(verifier, inputs, v_cache)
        greedy = [_argmax(all_logits[j]) for j in range(len(inputs))]
        verify_ms = (now() - tv) * 1000.0

        accepted = 0
        while accepted < k_round and proposals[accepted] == greedy[accepted]:
            accepted += 1
        new_tokens = [*proposals[:accepted], greedy[accepted]]

        if accepted == k_round:
            # Full acceptance: the verify forward's cache contains exactly
            # prompt + committed[:-1] + inputs = prompt + new committed[:-1].
            # The draft emitted proposals[-1] without feeding it, so advance
            # its working cache by that one token to restore the invariant.
            v_cache = v_full
            d_cache = prefill_cache(draft, [proposals[-1]], d_work)
        else:
            # Partial acceptance: replay only the accepted prefix on the
            # committed snapshots (DeltaNet-safe rollback; parents unmutated).
            v_cache = prefill_cache(verifier, inputs[: accepted + 1], v_cache)
            d_cache = prefill_cache(draft, inputs[: accepted + 1], d_cache)

        rounds.append(RoundStats(proposed=k_round, accepted=accepted, draft_ms=draft_ms, verify_ms=verify_ms))
        for token in new_tokens:
            committed.append(token)
            if token in eos:
                stopped = True
                break

    return SpecDecodeResult(
        tokens=committed[:max_new],
        rounds=rounds,
        prompt_tokens=len(prompt),
        ttft_ms=ttft_ms,
        draft_setup_ms=draft_setup_ms,
        total_ms=(now() - t0) * 1000.0,
        stopped_on_eos=stopped,
    )
