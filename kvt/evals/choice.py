"""Choice mode (old ``evaluate-benchmark``; local HF only): ``letters`` = argmax over the single-token letter
continuations plus the option mass (probability on the letters), ``option_nll`` = the option text continuation with
the lowest mean token NLL (``globals [evals].option_score = "mean_nll"``; argmin, first minimum). One row per item,
``pass = "first"``.

Per item the arm's document prefix (``PrefixProvider``) is built once per consecutive run of items with the same
prefix key (one document's questions share it). The rest of the prompt runs ONCE on a copy of it (the boundary
forward), whose last logits score every option's first token; options with more tokens branch from that boundary
cache: it is placed in one decode-state slot per option (``SpeedConfig.option_batch`` options at a time, ``"auto"`` =
all) and the remaining tokens are teacher-forced token by token (``DecodeState.step``). NLLs are fp32 cross entropies
of the fp32 logits, summed over the option's tokens and divided by its length (old ``decode.score_continuation``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from kvt.config.schema import EvalSpec, SpeedConfig
from kvt.evals.base import ArmId, BenchItem, ResultRow
from kvt.evals.protocol import Prompt
from kvt.models.base import ModelAdapter, NativeCache, PrefixProvider

__all__ = ["ChoiceJob", "option_scores", "run_choice"]


@dataclass(frozen=True)
class ChoiceJob:
    """One item: its prompt and the arm's prefix over ``prompt.ids[:prompt.context_len]``."""

    item: BenchItem
    prompt: Prompt
    prefix: PrefixProvider


def option_scores(decoder: ModelAdapter, cache: NativeCache, prompt: Prompt, *,
                  option_batch: int | None) -> tuple[list[float], float | None]:
    """(mean NLL per option, option mass or None) of ``prompt`` given the prefix ``cache`` of its first
    ``prompt.context_len`` tokens (left unchanged). Option mass = total softmax probability on the options' first
    tokens, when every option is a single token (old letters reliability check)."""
    opts = [list(o) for o in prompt.options]
    if not opts or any(not o for o in opts):
        raise ValueError("choice scoring needs non-empty option continuations")
    n = len(prompt.ids)
    if n == prompt.context_len:
        raise ValueError("choice scoring needs at least one prompt token after the prefix")
    tail = torch.tensor([prompt.ids[prompt.context_len:]], dtype=torch.long, device=decoder.input_device)
    with torch.inference_mode():
        boundary = decoder.clone_cache(cache)
        logp = decoder.prefill(tail, cache=boundary).logits[0, -1].float().log_softmax(-1)
        sums = [-float(logp[o[0]]) for o in opts]
        multi = [i for i, o in enumerate(opts) if len(o) > 1]
        width = max(1, len(multi) if option_batch is None else min(option_batch, len(multi)))
        if multi:
            state = decoder.new_decode_state(width, n + max(len(opts[i]) for i in multi))
        for a in range(0, len(multi), width):
            group = [opts[i] for i in multi[a:a + width]]
            for s in range(len(group)):
                state.insert(s, boundary, n)
            for t in range(1, max(len(o) for o in group)):
                live = [t < len(o) for o in group] + [False] * (width - len(group))
                feed = torch.tensor([o[t - 1] if t < len(o) else 0 for o in group] + [0] * (width - len(group)))
                step = state.step(feed, torch.tensor(live)).float().log_softmax(-1)
                for s, o in enumerate(group):
                    if t < len(o):
                        sums[multi[a + s]] -= float(step[s, o[t]])
            for s in range(len(group)):
                state.evict(s)
    nll = [total / len(o) for total, o in zip(sums, opts, strict=True)]
    mass = float(sum(logp[o[0]].exp() for o in opts)) if not multi else None
    return nll, mass


def run_choice(spec: EvalSpec, arm: ArmId, jobs: Sequence[ChoiceJob], decoder: ModelAdapter, *, speed: SpeedConfig,
               served: dict[str, str], sink: Callable[[ResultRow], None]) -> None:
    """Score every job on ``decoder`` (the arm's decoding model; module doc) and hand each row to ``sink``."""
    if spec.mode != "choice":
        raise ValueError(f"{spec.id} is not a choice eval")
    option_batch = None if speed.option_batch == "auto" else int(speed.option_batch)
    key, cache = None, None
    for job in jobs:
        if job.prefix.length != job.prompt.context_len:
            raise ValueError(f"{job.item.id}: prefix covers {job.prefix.length} tokens, prompt says "
                             f"{job.prompt.context_len}")
        if job.prefix.key != key:
            cache = None
            cache, key = job.prefix.build(decoder), job.prefix.key
        nll, mass = option_scores(decoder, cache, job.prompt, option_batch=option_batch)
        pred = spec.prompt.letters[min(range(len(nll)), key=nll.__getitem__)]
        sink(ResultRow(id=job.item.id, doc=job.item.doc, arm=arm.label, pass_="first", pred=pred, gold=job.item.gold,
                       correct=pred == job.item.gold, score=None, finish=None, looped=False, think_closed=False,
                       think_tokens=0, gen_tokens=0, prompt_tokens=len(job.prompt.ids),
                       context_tokens=job.prompt.context_len, max_new=None, text=None, gen_ids=None,
                       option_nll=tuple(nll) if spec.format == "option_nll" else None,
                       option_mass=mass if spec.format == "letters" else None, sampler=None, served=dict(served)))
