"""Choice mode (old ``evaluate-benchmark``; local HF only): ``letters`` = argmax over the single-token letter
continuations plus the option mass (probability on the letters), ``option_nll`` = the option text continuation with
the lowest mean token NLL (``globals [evals].option_score = "mean_nll"``; argmin, first minimum). One row per item,
``pass = "first"``.

Per item the arm's document prefix (``PrefixProvider``) is built once per consecutive run of items with the same
prefix key (one document's questions share it). The option tokens are known, so nothing is decoded token by token:
every option is one row ``rest of the prompt + option[:-1]`` (right-padded; padding sits after every real token, so
causal attention never lets it reach a scored position) on its own copy of the prefix, ``SpeedConfig.option_batch``
rows per forward (``"auto"`` = as many as the free memory holds, :class:`OptionWidth`; one GPU: halved and the group
retried on an OOM), and the logits at the last prompt token and the option tokens score the option. Single-token
options (letters) need only one row. NLLs are fp32 cross entropies of the fp32 logits, summed over the option's tokens
and divided by its length (old ``decode.score_continuation``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from kvt.config.schema import EvalSpec, SpeedConfig
from kvt.dist import tp
from kvt.evals.base import ArmId, BenchItem, ResultRow
from kvt.evals.protocol import Prompt
from kvt.models.base import ModelAdapter, NativeCache, PrefixProvider
from kvt.models.placement import is_oom, room
from kvt.train.batching import vocab_size

__all__ = ["ChoiceJob", "OptionWidth", "option_scores", "run_choice"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChoiceJob:
    """One item: its prompt and the arm's prefix over ``prompt.ids[:prompt.context_len]``."""

    item: BenchItem
    prompt: Prompt
    prefix: PrefixProvider


@dataclass
class OptionWidth:
    """Options per forward: ``fixed`` (``SpeedConfig.option_batch``; None = ``"auto"``, sized from free memory), at
    most ``cap``, which an OOM sets to half the width that failed (for the rest of the run)."""

    fixed: int | None = None
    cap: int | None = None

    def __call__(self, decoder: ModelAdapter, context: int, tail: int, keep: int, n: int) -> int:
        """The rows of one forward for ``n`` options of ``keep`` scored tokens after a ``context``-token prefix and a
        ``tail``-token prompt rest."""
        width = self.fixed
        if width is None:
            tokens = tail + keep
            kv = decoder.cache_bytes(context + tokens)   # the row's own prefix copy and its new tokens
            acts = tokens * decoder.capture_bytes()[1]
            logits = keep * vocab_size(decoder) * (decoder.dtype.itemsize + 8)
            width = room(decoder.input_device) // max(1, kv + acts + logits)
            if tp.active:                                # every rank runs the same forwards
                width = tp.agree_min(width)
        return max(1, min(n, width, self.cap or n))

    def halve(self, width: int, e: BaseException) -> bool:
        """After an OOM at ``width`` rows: cap the width at half of it (one GPU, ``width`` > 1); False = raise."""
        if tp.world > 1 or width <= 1 or not is_oom(e):
            return False
        self.cap = width // 2
        log.warning("choice scoring: out of memory at %d options per forward (%s): at most %d from now on", width,
                    str(e).splitlines()[0][:200] if str(e) else type(e).__name__, self.cap)
        return True


def option_scores(decoder: ModelAdapter, cache: NativeCache, prompt: Prompt, *,
                  option_batch: int | None | OptionWidth) -> tuple[list[float], float | None]:
    """(mean NLL per option, option mass or None) of ``prompt`` given the prefix ``cache`` of its first
    ``prompt.context_len`` tokens (left unchanged). Option mass = total softmax probability on the options' first
    tokens, when every option is a single token (old letters reliability check)."""
    opts = [list(o) for o in prompt.options]
    if not opts or any(not o for o in opts):
        raise ValueError("choice scoring needs non-empty option continuations")
    tail = list(prompt.ids[prompt.context_len:])
    if not tail:
        raise ValueError("choice scoring needs at least one prompt token after the prefix")
    if all(len(o) == 1 for o in opts):   # one row: the next-token distribution after the prompt
        with torch.inference_mode():
            ids = torch.tensor([tail], dtype=torch.long, device=decoder.input_device)
            logp = decoder.prefill(ids, cache=decoder.clone_cache(cache)).logits[0, -1].float().log_softmax(-1)
            first = logp[[o[0] for o in opts]]
        return (-first).tolist(), float(first.exp().sum())
    sizer = option_batch if isinstance(option_batch, OptionWidth) else OptionWidth(option_batch)
    nll: list[float] = []
    with torch.inference_mode():
        while len(nll) < len(opts):
            a = len(nll)
            width = sizer(decoder, prompt.context_len, len(tail), max(map(len, opts[a:])), len(opts) - a)
            group = opts[a:a + width]
            keep = max(map(len, group))                   # logits from the last prompt token on
            rows = [tail + o[:-1] + [0] * (keep - len(o)) for o in group]
            try:
                ids = torch.tensor(rows, dtype=torch.long, device=decoder.input_device)
                logits = decoder.prefill(ids, cache=decoder.clone_cache(cache, len(group)), logits_to_keep=keep).logits
                logp = logits.float().log_softmax(-1)
            except Exception as e:
                if not sizer.halve(len(group), e):
                    raise
                logits = logp = None
            if logp is None:                              # the failed forward's memory is free once out of except
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            for r, o in enumerate(group):
                nll.append(-float(logp[r, torch.arange(len(o)), torch.tensor(o)].double().sum()) / len(o))
            del logits, logp
    return nll, None


def run_choice(spec: EvalSpec, arm: ArmId, jobs: Sequence[ChoiceJob], decoder: ModelAdapter, *, speed: SpeedConfig,
               served: dict[str, str], sink: Callable[[ResultRow], None]) -> None:
    """Score every job on ``decoder`` (the arm's decoding model; module doc) and hand each row to ``sink``. Items
    whose options are single tokens (letters) are scored together through the decode engine
    (``PaddedEngine.next_logprobs``: many questions per forward, a document's prefix built once and shared); the
    others one item at a time (:func:`option_scores`)."""
    from kvt.engine.padded import PaddedEngine
    from kvt.gen.base import GenRequest

    if spec.mode != "choice":
        raise ValueError(f"{spec.id} is not a choice eval")
    option_batch = OptionWidth(None if speed.option_batch == "auto" else int(speed.option_batch))
    by_id: dict[str, ChoiceJob] = {}
    for job in jobs:
        if job.prefix.length != job.prompt.context_len:
            raise ValueError(f"{job.item.id}: prefix covers {job.prefix.length} tokens, prompt says "
                             f"{job.prompt.context_len}")
        if not job.prompt.options or any(not o for o in job.prompt.options):
            raise ValueError("choice scoring needs non-empty option continuations")
        if len(job.prompt.ids) <= job.prompt.context_len:
            raise ValueError("choice scoring needs at least one prompt token after the prefix")
        by_id[job.item.id] = job

    def row(job: ChoiceJob, nll: list[float], mass: float | None) -> None:
        pred = spec.prompt.letters[min(range(len(nll)), key=nll.__getitem__)]
        sink(ResultRow(id=job.item.id, doc=job.item.doc, arm=arm.label, pass_="first", pred=pred, gold=job.item.gold,
                       correct=pred == job.item.gold, score=None, finish=None, looped=False, think_closed=False,
                       think_tokens=0, gen_tokens=0, prompt_tokens=len(job.prompt.ids),
                       context_tokens=job.prompt.context_len, max_new=None, text=None, gen_ids=None,
                       option_nll=tuple(nll) if spec.format == "option_nll" else None,
                       option_mass=mass if spec.format == "letters" else None, sampler=None, served=dict(served)))

    single = [j for j in jobs if all(len(o) == 1 for o in j.prompt.options)]
    if single:
        reqs = [GenRequest(row_id=j.item.id, prompt_ids=j.prompt.ids, messages=None, thinking=False, max_new=1,
                           sampling=None, seed=0, stop_ids=frozenset(), prefix=j.prefix) for j in single]
        firsts = {j.item.id: [o[0] for o in j.prompt.options] for j in single}
        engine = PaddedEngine(decoder, loop=None, slots=speed.ring_slots, cuda_graphs=False)
        with torch.inference_mode():
            engine.next_logprobs(reqs, lambda r: firsts[r.row_id],
                                 lambda r, lp: row(by_id[r.row_id], (-lp).tolist(), float(lp.exp().sum())))
    key, cache = None, None
    for job in jobs:
        if all(len(o) == 1 for o in job.prompt.options):
            continue
        if job.prefix.key != key:
            cache = None
            cache, key = job.prefix.build(decoder), job.prefix.key
        nll, mass = option_scores(decoder, cache, job.prompt, option_batch=option_batch)
        row(job, nll, mass)
