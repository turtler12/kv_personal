"""Choice mode (old ``evaluate-benchmark``; local HF only): ``letters`` = argmax over the single-token letter
continuations plus the option mass (probability on the letters), ``option_nll`` = the option text continuation with
the lowest mean token NLL (``np.argmin``: first minimum). One row per item, ``pass = "first"``.

Per item the arm's document prefix (``PrefixProvider``) is built once per consecutive run of items with the same
prefix key (one document's questions share it), copied into a decode state, the rest of the prompt runs on top
(``DecodeState.extend``: the boundary logits) and each option's remaining tokens are teacher-forced token by token
(``DecodeState.step``), options batched over the state's slots (``SpeedConfig.option_batch``, ``"auto"`` = all).
NLLs are fp32 cross entropies of the fp32 logits, summed over the option's tokens and divided by its length (old
``decode.score_continuation``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from kvt.config.schema import EvalSpec, SpeedConfig
from kvt.evals.base import ArmId, BenchItem, ResultRow
from kvt.evals.benches.templates import Templates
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
    ``prompt.context_len`` tokens. Option mass = total softmax probability on the options' first tokens, when every
    option is a single token (old letters reliability check)."""
    opts = [list(o) for o in prompt.options]
    if not opts or any(not o for o in opts):
        raise ValueError("choice scoring needs non-empty option continuations")
    tail = torch.tensor(prompt.ids[prompt.context_len:], dtype=torch.long)
    if len(tail) == 0:
        raise ValueError("choice scoring needs at least one prompt token after the prefix")
    width = len(opts) if option_batch is None else max(1, min(option_batch, len(opts)))
    longest = max(len(o) for o in opts)
    state = decoder.new_decode_state(width, len(prompt.ids) + longest)
    nll: list[float] = []
    boundary: torch.Tensor | None = None
    with torch.inference_mode():
        for a in range(0, len(opts), width):
            group = opts[a:a + width]
            for s in range(len(group)):
                state.insert(s, cache, prompt.context_len)
                logits = state.extend(s, tail).float()
                boundary = logits if boundary is None else boundary
                first = torch.tensor([group[s][0]], device=logits.device)
                nll.append(float(F.cross_entropy(logits[None], first, reduction="sum")))
            sums = [nll[a + s] for s in range(len(group))]
            for i in range(1, max(len(o) for o in group)):
                feed = torch.zeros(width, dtype=torch.long)
                active = torch.zeros(width, dtype=torch.bool)
                for s, o in enumerate(group):
                    if i < len(o):
                        feed[s], active[s] = o[i - 1], True
                step = state.step(feed, active).float()
                for s, o in enumerate(group):
                    if i < len(o):
                        tgt = torch.tensor([o[i]], device=step.device)
                        sums[s] += float(F.cross_entropy(step[s][None], tgt, reduction="sum"))
            for s, o in enumerate(group):
                nll[a + s] = sums[s] / len(o)
                state.evict(s)
    mass = None
    if all(len(o) == 1 for o in opts):
        assert boundary is not None
        probs = boundary.softmax(-1)
        mass = float(sum(probs[o[0]] for o in opts))
    return nll, mass


def run_choice(spec: EvalSpec, arm: ArmId, jobs: Sequence[ChoiceJob], decoder: ModelAdapter, *, templates: Templates,
               speed: SpeedConfig, served: dict[str, str], sink: Callable[[ResultRow], None]) -> None:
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
        pred = templates.letters[min(range(len(nll)), key=nll.__getitem__)]
        sink(ResultRow(id=job.item.id, doc=job.item.doc, arm=arm.label, pass_="first", pred=pred, gold=job.item.gold,
                       correct=pred == job.item.gold, score=None, finish=None, looped=False, think_closed=False,
                       think_tokens=0, gen_tokens=0, prompt_tokens=len(job.prompt.ids),
                       context_tokens=job.prompt.context_len, max_new=None, text=None, gen_ids=None,
                       option_nll=tuple(nll) if spec.format == "option_nll" else None,
                       option_mass=mass if spec.format == "letters" else None, sampler=None, served=dict(served)))
