"""evaluate_benchmark: QA accuracy for A->A / A->B / B->B across one or many decode models.

Cache-aware and reuse-aware:
  - Native results (A->A, B->B) are the SAME computation ("native model M") and are cached
    per MODEL, so in a fan-out A->{B,C,D} the A->A column is computed once and reused, and
    each B->B is cached per decode model.
  - Transfer results (A->B) are cached per (prefill, decode) pair + mapper digest.
Each prompt's full result (per-choice NLLs) is flushed immediately, so a rerun resumes
from the last completed prompt and a fully-cached run loads no models. The mapper digest
is read from the store manifest without loading the mapper.

Scoring = per-choice continuation NLL, prediction = argmin.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import arm as arm_mod
from . import cache as cache_mod
from . import store
from .benchmarks import get_specs, load_benchmark_rows
from .benchmarks.spec import BenchmarkRow, with_bos, with_chat_options, with_letter_options
from .calibration import CALIBRATIONS, DEFAULT_CALIBRATION
from .cache_adapter import create_dynamic_cache, to_legacy_cache
from .decode import _torch, decode_boundary, empty_cuda, model_device, score_continuation
from .evaluate import bootstrap_ci, compute_task_retention
from .learn import learn
from .mapper import load_mapper_artifact
from .modeling import QwenRotaryAdapter
from .registry import gpu_budget_gb, load_model, resolve

_K = 1
_LAMBDA = 0.01
_FLUSH_EVERY_S = float(__import__("os").environ.get("KVT_FLUSH_EVERY_S", "60"))
_STRIDE = 4
_STANDARDIZE = False


def _chat_family(tokenizer: Any) -> Any:
    """The tokenizer's chat format (kvt.chat) when it is NOT Qwen3, else None (None = the historical Qwen3 path: the
    benchmark rows carry Qwen3 markup, tokenised as they are). Tokenizers of no known family also get None."""
    from .chat import QWEN3, for_tokenizer

    try:
        fmt = for_tokenizer(tokenizer)
    except KeyError:
        return None
    return None if fmt is QWEN3 else fmt


def _family_chat_ids(tokenizer: Any, fmt: Any, text: str) -> list[int] | None:
    """Ids of a text that ends with the Qwen3 assistant header (chat option format, kvt.benchmarks.spec CHAT_CLOSE)
    in the family ``fmt``'s markup, tokenised piecewise: [user part] + [assistant header] (kvt.chat.rewrap_qwen_chat;
    the header is the family's thinking-off turn opening, as CHAT_CLOSE is Qwen3's). None: not a chat text."""
    from .benchmarks.spec import CHAT_CLOSE
    from .chat import rewrap_qwen_chat

    if not text.endswith(CHAT_CLOSE):
        if any(m in text for m in ("<|im_start|>", "<|im_end|>")):
            raise ValueError(f"{fmt.family} tokenizer: text carries Qwen3 chat markup that kvt cannot re-wrap")
        return None
    user, close = rewrap_qwen_chat(text, fmt, close=CHAT_CLOSE)
    return tokenizer.encode(user, add_special_tokens=False) + tokenizer.encode(close, add_special_tokens=False)


def _prepend_bos(tokenizer: Any, ids: list[int]) -> list[int]:
    """[BOS] + ids for a BOS-variant row (kvt.benchmarks.spec.with_bos). Refuses a tokenizer without a BOS token
    (Qwen3: its raw no-BOS prompt already is its natural input) and ids that already start with it. A family with a
    multi-token sequence start (GLM: [gMASK] <sop>, kvt.chat.start_ids) gets that start instead."""
    fmt = _chat_family(tokenizer)
    if fmt is not None and fmt.start_tokens:
        from .chat import start_ids

        pre = start_ids(fmt, tokenizer)
        if [int(i) for i in ids[:len(pre)]] == pre:
            raise ValueError(f"--bos: the ids already start with the sequence start {pre}")
        return [*pre, *ids]
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is None:
        raise ValueError(f"--bos: tokenizer {getattr(tokenizer, 'name_or_path', type(tokenizer).__name__)!r} has no "
                         "bos_token_id (Qwen3 has none; evaluate it without --bos)")
    if ids and ids[0] == bos:
        raise ValueError(f"--bos: the ids already start with the BOS token {bos}")
    return [int(bos), *ids]


def _encode(tokenizer: Any, text: str, *, bos: bool = False) -> list[int]:
    """Prompt ids of an unsplit row (every arm, incl. the bridged A->B ids); ``bos`` (the row's ``BenchmarkRow.bos``,
    raw text only): [BOS] + the raw ids. A family with ``requires_bos`` (Mistral 3, kvt.chat.check_bos): the ids must
    open with BOS exactly once, so only chat-format or --bos rows pass."""
    from .chat import check_bos

    fmt = _chat_family(tokenizer)
    if fmt is not None:  # non-Qwen family: chat-format prompts re-wrapped (letters / text prompts carry no markup)
        ids = _family_chat_ids(tokenizer, fmt, text)
        if ids is not None:
            if bos:
                raise ValueError("--bos is for raw-text prompts, not chat-format rows")
            return check_bos(fmt, tokenizer, ids, "evaluate-benchmark prompt")
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < 2:
        ids = tokenizer.encode("Question: " + text, add_special_tokens=False)
    if bos:
        ids = _prepend_bos(tokenizer, ids)
    return check_bos(fmt, tokenizer, ids, "evaluate-benchmark prompt")


# Cache-key tag for split rows: their context prefill is computed once per document and the
# tail decoded on top (all arms), which is numerically ~equal to -- but not bit-identical
# with -- a single full-prompt pass, so these results get their own cache entries.
_AMORTIZED = "amortized-ctx-v1"
# Latency-cache tag: bump if what the inline timer covers changes.
_LATENCY_VERSION = "ttft-inline-v1"


def _size(name: str) -> float:
    """Parameter count from a registry short name ("0.6B" -> 0.6) to tell which model is bigger."""

    match = re.search(r"([0-9.]+)B", name)
    return float(match.group(1)) if match else 0.0


class _PrefixCache:
    """Context-prefix KV caches for the CURRENT document only, keyed by role.

    Roles: "A" (prefill model's native context cache, shared by A->A and both transfer arms),
    "B" (decode model's native context cache, for B->B) and "bridged:<bridge>" (A's context
    cache mapped into B, shared by every A->B(ctx) question). Rows arrive grouped by document
    (`group_key` selection), so holding one document at a time gives full reuse at bounded
    memory; a new context evicts the old one.
    """

    def __init__(self, clock: Any = None) -> None:
        self.clock = clock  # _Clock when measuring latency: each prefix is timed when computed
        self.context: str | None = None
        self.caches: dict[str, Any] = {}
        self.ms: dict[str, float] = {}

    def get(self, context: str, role: str, compute: Any, lat: dict[str, float] | None = None) -> Any:
        """`lat` (latency phases of the question being run): charged this prefix's compute time
        whether it is computed now or reused -- a question served alone pays it in full."""

        if context != self.context:
            self.context, self.caches, self.ms = context, {}, {}
        if role not in self.caches:
            if self.clock is None:
                self.caches[role] = compute()
            else:
                self.caches[role], self.ms[role] = self.clock(compute)
        if lat is not None and role in self.ms:
            lat[role] = self.ms[role]
        return self.caches[role]

    def clear(self) -> None:
        self.context, self.caches, self.ms = None, {}, {}


class _Clock:
    """CUDA-synchronized wall time of one phase, in ms (perf_counter between device syncs, the
    kvt.latency / research timer protocol), single-shot: every scored prompt is timed once."""

    def __init__(self, device: str, all_devices: bool = False) -> None:
        self.torch = _torch()
        self.device = self.torch.device(device)
        # a multi-GPU (device_map) model in the arm: sync EVERY visible GPU (1018 mistral-128B)
        self.devices = ([self.torch.device("cuda", i) for i in range(self.torch.cuda.device_count())]
                        if all_devices else [self.device])

    def _sync(self) -> None:
        for d in self.devices:
            self.torch.cuda.synchronize(d)

    def __call__(self, fn: Any) -> tuple[Any, float]:
        self._sync()
        start = time.perf_counter()
        out = fn()
        self._sync()
        return out, (time.perf_counter() - start) * 1000.0


def _timed(clock: Any, lat: dict[str, float] | None, phase: str, fn: Any) -> Any:
    if clock is None or lat is None:
        return fn()
    out, ms = clock(fn)
    lat[phase] = lat.get(phase, 0.0) + ms
    return out


def _split_tokens(tokenizer: Any, row: BenchmarkRow) -> tuple[list[int], list[int]]:
    """(context ids, tail ids) of a split row; every arm (native and transfer) tokenises the row through here, so the
    native sequence is exactly context ids + tail ids. A non-Qwen chat family (kvt.chat) re-wraps chat-format rows:
    context = the family head + the document part, tail = [question part] + [the family's assistant header].
    A BOS-variant row (``row.bos``, raw text only): context ids = [BOS] + the raw context ids; tail unchanged.
    A family with ``requires_bos`` (Mistral 3, kvt.chat.check_bos): the context ids must open with BOS exactly once."""
    from .chat import check_bos

    fmt = _chat_family(tokenizer)
    if fmt is not None:
        from .chat import rewrap_qwen_prompt  # strips QWEN3.head == spec.CHAT_OPEN (tests/kvt/test_chat_family.py)

        tail_ids = _family_chat_ids(tokenizer, fmt, row.tail)
        if tail_ids is not None:
            if row.bos:
                raise ValueError(f"--bos is for raw-text prompts, not chat-format rows ({row.exact_id})")
            ctx_ids = tokenizer.encode(rewrap_qwen_prompt(row.context, fmt), add_special_tokens=False)
            if not ctx_ids or not tail_ids:
                raise ValueError(f"split row {row.exact_id} has empty context or tail after tokenization")
            return check_bos(fmt, tokenizer, ctx_ids, f"split row {row.exact_id} context"), tail_ids
        if any(m in row.context for m in ("<|im_start|>", "<|im_end|>")):
            raise ValueError(f"{fmt.family} tokenizer: split row {row.exact_id} context carries Qwen3 chat markup")
    ctx_ids = tokenizer.encode(row.context, add_special_tokens=False)
    tail_ids = tokenizer.encode(row.tail, add_special_tokens=False)
    if not ctx_ids or not tail_ids:
        raise ValueError(f"split row {row.exact_id} has empty context or tail after tokenization")
    if row.bos:
        ctx_ids = _prepend_bos(tokenizer, ctx_ids)
    return check_bos(fmt, tokenizer, ctx_ids, f"split row {row.exact_id} context"), tail_ids


def _user_turn_end(tokenizer: Any, ids: list[int]) -> int | None:
    """Index of the chat end-of-user-turn token (<|im_end|>) in `ids`, else None. In chat format
    the assistant turn (header + prefill + answer) belongs to model B: A->B hands off there.

    A non-Qwen family (kvt.chat; ERNIE-4.5 ends the user turn with ``\\nAssistant: ``, no single special token):
    chat ids are built piecewise (_family_chat_ids: [user part] + [assistant header]), so the hand-off is where the
    header's ids start when `ids` ends with them, else None."""

    fmt = _chat_family(tokenizer)
    if fmt is not None:
        close = tokenizer.encode(fmt.assistant_open(False), add_special_tokens=False)
        return len(ids) - len(close) if len(ids) > len(close) and ids[-len(close):] == close else None
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    eot = convert("<|im_end|>") if convert is not None else None
    return ids.index(eot) if isinstance(eot, int) and eot in ids else None


def _prefill(model: Any, ids: list[int]) -> tuple:
    torch = _torch()
    return arm_mod.run_native(model, torch.tensor([ids], dtype=torch.long)).cache


def _decode_tail(model: Any, tail_ids: list[int], prefix_cache: tuple) -> tuple[Any, tuple]:
    """Run `tail_ids` on `model` over a (reused) prefix cache -> (next-token logits, full cache).
    The prefix cache is not mutated, so it can serve the next question of the document."""

    torch = _torch()
    tail = torch.tensor([tail_ids], device=model_device(model), dtype=torch.long)
    out = decode_boundary(model, tail, prefix_cache)
    cache = arm_mod._detached_legacy(out.past_key_values)  # (a GLM-5 RowCache keeps its indexer keys)
    return out.logits[:, -1, :].detach(), cache


def shard_rows(rows: Sequence[BenchmarkRow], index: int, count: int) -> list[BenchmarkRow]:
    """Rows of shard `index` of `count` for multi-GPU evaluation, in their original order.

    A document's questions stay together (one shared context prefill per document, exactly as
    on one GPU); short rows are their own group. Groups go largest-first to the least-loaded
    shard (by question count), deterministically, so every worker computes the same partition.
    """

    keys = [row.context if row.context is not None else f"\0{i}" for i, row in enumerate(rows)]
    sizes: dict[str, int] = {}
    for key in keys:
        sizes[key] = sizes.get(key, 0) + 1
    load, owner = [0] * count, {}
    for key in sorted(sizes, key=lambda g: -sizes[g]):  # stable: ties keep first-seen order
        target = min(range(count), key=lambda s: (load[s], s))
        load[target] += sizes[key]
        owner[key] = target
    return [row for row, key in zip(rows, keys) if owner[key] == index]


class MissingMapperError(RuntimeError):
    """The requested mapper is not in the store. Evaluation never fits learned-stage mappers itself: `kvt learn`
    with the run's full config must run first (an eval-side fit would silently use DEFAULT learned-stage settings
    and save them under the requested key -- the 2026-10-08 incident)."""


def _missing(prefill: str, decode: str, calibration: str, map_method: str) -> MissingMapperError:
    return MissingMapperError(
        f"no selected {map_method} mapper for {prefill}->{decode} @ {calibration}. Fit it first with the run's "
        f"full config: `kvt learn --prefill {prefill} --decode {decode} --map-method {map_method} "
        f"--calibration {calibration} <stage flags>` (or `--run-config <json>`). Only closed-form ridge may be "
        "fitted from an eval, and only with --fit-missing.")


def ensure_mappers(prefill_name: str, decode_names: Sequence[str], *, calibration: str,
                   k: int | None = None, device: str = "cuda:0", dtype: str = "bfloat16",
                   map_method: str = "ridge", fit_missing: bool = False) -> None:
    """Check every mapper exists before sharding (parallel workers only ever READ the store). A missing mapper
    raises MissingMapperError, except closed-form ridge with ``fit_missing`` (no learned stage to get wrong)."""

    calib = CALIBRATIONS[calibration]
    for decode_name in decode_names:
        if store.find(prefill_name, decode_name, lam=_LAMBDA, stride=calib.capture_stride,
                      standardize=_STANDARDIZE, calib_key=calib.key(), method=map_method, k=k) is None:
            if not (fit_missing and map_method == "ridge"):
                raise _missing(prefill_name, decode_name, calibration, map_method)
            learn(prefill_name, decode_name, ridge_lambda=_LAMBDA, calibration=calib,
                  device=device, dtype=dtype, k=k, map_method=map_method)


def parse_choice(text: str, letters: str, options: Sequence[str] = (), *, final: bool = True) -> str | None:
    """Which option letter does a generated reply pick? Most explicit evidence first.

    Explicit forms ("answer is B", "**B**", a leading "B." / "(B)") are safe to stop generation on;
    with final=True also: a reply that is just the letter, a delimited letter anywhere ("B)" /
    "B."), or exactly one option's text appearing verbatim.
    """

    L = f"[{letters}]"
    explicit = [rf"answer is\W{{0,4}}\(?\**({L})\b", rf"\*\*\(?({L})[\).:*\s]", rf"^\W*\(?({L})[\).:]"]
    tail = [rf"^\W*({L})\W*$", rf"(?<![A-Za-z])\(?({L})[\).]"]
    for pattern in explicit + (tail if final else []):
        m = re.search(pattern, text)
        if m:
            return m.group(1)
    if final and options:
        low = text.lower()
        hits = [letters[i] for i, o in enumerate(options) if o and o.lower() in low]
        if len(hits) == 1:
            return hits[0]
    return None


def _generate_and_parse(model: Any, tokenizer: Any, row: BenchmarkRow, logits: Any, cache: tuple,
                        *, max_new_tokens: int = 48) -> dict[str, Any]:
    """Greedy-generate the reply from (logits, cache) and parse the chosen option. Stops at the end
    of turn or as soon as an explicit answer appears. Parse failure counts as incorrect."""

    torch = _torch()
    from .glm5 import RowCache

    if isinstance(cache, RowCache):
        raise NotImplementedError("chat-format (generative) rows on a GLM-5 model: use --option-format letters --bos")
    letters = "".join(row.choices)
    options = [t for _, t in re.findall(r"\n([A-J])\. (.*)", row.prompt)][-len(letters):]
    stop = {tokenizer.eos_token_id}
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    fmt = _chat_family(tokenizer)
    if fmt is not None:  # non-Qwen family: its end-of-turn tokens (kvt.chat; ERNIE <|end_of_sentence|>, </s>)
        stop |= fmt.stop_ids(tokenizer)
    elif convert is not None:
        stop.add(convert("<|im_end|>"))
    dynamic = create_dynamic_cache(to_legacy_cache(cache))
    position = int(to_legacy_cache(cache)[0][0].shape[2])
    next_logits, out = logits, []
    for step in range(max_new_tokens):
        token = int(next_logits.argmax(-1))
        if token in stop:
            break
        out.append(token)
        if parse_choice(tokenizer.decode(out, skip_special_tokens=True), letters, final=False):
            break
        ids = torch.tensor([[token]], device=next_logits.device)
        pos = torch.tensor([position + step], device=next_logits.device)
        with torch.inference_mode():
            o = model(input_ids=ids, past_key_values=dynamic, cache_position=pos,
                      position_ids=pos.unsqueeze(0), use_cache=True)
        dynamic, next_logits = o.past_key_values, o.logits[:, -1, :]
    text = tokenizer.decode(out, skip_special_tokens=True)
    letter = parse_choice(text, letters, options)
    pred = letters.index(letter) if letter else None
    return {"generated": text, "predicted": pred, "label": row.label, "correct": pred == row.label,
            "parse_failed": letter is None, "gen_tokens": len(out)}


def _score(model: Any, tokenizer: Any, row: BenchmarkRow, logits: Any, cache: tuple) -> dict[str, Any]:
    if row.generative:  # chat format: generate the reply, parse the chosen option
        return _generate_and_parse(model, tokenizer, row, logits, cache)
    torch = _torch()
    dev = model_device(model)
    choices = [
        torch.tensor([tokenizer.encode(c, add_special_tokens=False)], device=dev, dtype=torch.long)
        for c in row.choices
    ]
    nlls = [score_continuation(model, logits, cache, c) for c in choices]
    pred = int(np.argmin(np.asarray(nlls)))
    out = {"choice_nll": nlls, "predicted": pred, "label": row.label, "correct": pred == row.label}
    if all(c.shape[1] == 1 for c in choices):  # single-token options: how much of the model's
        # next-token probability actually lands on them (reliability of letter scoring; want ~1)
        probs = logits.float().softmax(-1)[0]
        out["option_mass"] = float(sum(probs[int(c[0, 0])] for c in choices))
    return out


def _native_result(
    model: Any, tokenizer: Any, row: BenchmarkRow, prefixes: _PrefixCache, role: str,
    lat: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Native prefill+decode+score on one model (A->A or B->B) -- never a mapped cache.

    Split rows reuse the document's context cache (`role` "A"/"B") and decode only the tail.
    `lat` collects the time-to-first-token phases (scoring the options is not timed).
    """

    torch = _torch()
    clock = prefixes.clock
    if row.context is None:
        prompt = torch.tensor([_encode(tokenizer, row.prompt, bos=row.bos)], dtype=torch.long)
        res = _timed(clock, lat, "prefill", lambda: arm_mod.run_native(model, prompt))
        return _score(model, tokenizer, row, res.logits, res.cache)
    ctx_ids, tail_ids = _split_tokens(tokenizer, row)
    ctx_cache = prefixes.get(row.context, role, lambda: _prefill(model, ctx_ids), lat)
    logits, cache = _timed(clock, lat, "tail", lambda: _decode_tail(model, tail_ids, ctx_cache))
    return _score(model, tokenizer, row, logits, cache)


def _transfer_split_result(
    pmodel: Any, dmodel: Any, dtok: Any, artifact: Any, row: BenchmarkRow, prefixes: _PrefixCache,
    *, split: str, bridge: str, srope: Any, trope: Any, sink: int = 0, window: int = 0,
    key_renorm: bool = False, lat: dict[str, float] | None = None,
) -> dict[str, Any]:
    """A->B on a split row with the context prefill amortized across the document's questions.

    "ctx":  A's context cache is bridged into B ONCE per document; B decodes each question's
            tail on that shared bridged cache.
    "full": A's context cache is reused; A extends it with tail[:-1], the whole prefix is
            bridged (per question, since it includes the question), and B decodes the final token.
            Chat format: A extends with the user part of the tail only (up to <|im_end|>); B
            decodes the whole assistant turn (header + prefill) -- A only ever sees user text.
            Identical split to the non-amortized `run_bridged` default (all-but-last on A).

    Optional native anchoring for "ctx" (both cheap, both exact for the tokens they cover):
      sink=S:   B computes the first S context tokens itself and they replace the mapped KV at
                positions [0, S) -- by causality B's KV there depends only on those S tokens.
                Targets attention sinks, which every query attends to heavily in every layer.
      window=W: hand off W tokens earlier -- A prefills context[:-W], and B natively processes
                the last W context tokens + the question on top of the mapped prefix.
    """

    ctx_ids, tail_ids = _split_tokens(dtok, row)
    clock = prefixes.clock

    def _bridge(source: tuple) -> tuple:
        return arm_mod.bridge_cache(pmodel, dmodel, artifact, source, bridge=bridge,
                                    source_rope=srope, target_rope=trope, key_renorm=key_renorm)

    if split == "ctx":
        w = min(window, len(ctx_ids) - max(sink, 1)) if window else 0
        pre_ids, b_ids = (ctx_ids[:-w], ctx_ids[-w:] + tail_ids) if w else (ctx_ids, tail_ids)
        a_pre = prefixes.get(row.context, f"A:-{w}" if w else "A", lambda: _prefill(pmodel, pre_ids), lat)

        def _anchored() -> tuple:
            bridged = _bridge(a_pre)
            if not sink:
                return bridged
            native = prefixes.get(row.context, f"Bsink:{sink}", lambda: _prefill(dmodel, ctx_ids[:sink]))
            torch = _torch()
            return tuple((torch.cat([nk.to(bk.device), bk[:, :, sink:]], dim=2),
                          torch.cat([nv.to(bv.device), bv[:, :, sink:]], dim=2))
                         for (nk, nv), (bk, bv) in zip(native, bridged))

        # (the sink prefill inside _anchored is timed as part of this bridged prefix)
        bridged = prefixes.get(row.context, f"bridged:{bridge}:s{sink}:w{w}:kn{int(key_renorm)}", _anchored, lat)
        logits, cache = _timed(clock, lat, "tail", lambda: _decode_tail(dmodel, b_ids, bridged))
    else:
        a_ctx = prefixes.get(row.context, "A", lambda: _prefill(pmodel, ctx_ids), lat)
        cut = _user_turn_end(dtok, tail_ids)  # chat: A gets the whole user turn, B the assistant turn
        cut = len(tail_ids) - 1 if cut is None else cut
        a_prefix = a_ctx if cut == 0 else _timed(
            clock, lat, "A-extend", lambda: _decode_tail(pmodel, tail_ids[:cut], a_ctx)[1])
        bridged = _timed(clock, lat, "bridge", lambda: _bridge(a_prefix))
        logits, cache = _timed(clock, lat, "tail", lambda: _decode_tail(dmodel, tail_ids[cut:], bridged))
    return _score(dmodel, dtok, row, logits, cache)


def evaluate_benchmark(
    benchmarks: Sequence[str],
    prefill_name: str,
    decode_names: Sequence[str],
    *,
    examples: int | None = None,
    include_direct: bool = False,
    transfer_splits: Sequence[str] = ("ctx", "full"),
    option_format: str = "text",
    native_sink: int = 0,
    native_window: int = 0,
    bos: bool = False,
    calibration: str,
    key_renorm: bool = False,
    k: int | None = None,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    shard: tuple[int, int] | None = None,
    latency: bool = False,
    map_method: str = "ridge",
    fit_missing: bool = False,
    mapper_file: str | None = None,
) -> dict[str, Any]:
    """`latency`: also time every scored prompt in the same pass (`_Clock`, time-to-first-token:
    everything up to the next-token logits, never the option scoring), per arm, cached per GPU
    model under $KVT_CACHE_ROOT/latency/<gpu>/; rows already scored but not yet timed on this GPU
    are re-run for timing only. Natives (A->A, B->B) are plain native runs, never bridged.

    `shard=(i, n)` (multi-GPU worker): compute + cache only this shard's rows (`shard_rows`)
    and return no report rows; the parent merges the shards and re-runs fully cached.

    `transfer_splits` picks the A->B hand-off for split (context+tail) benchmarks: "ctx"
    (A prefills context, B runs the question) and/or "full" (A prefills everything, B decodes
    the answer). Non-split benchmarks always run their single (full) A->B arm.

    `bos`: the BOS variant of the (text / letters) benchmarks (`kvt.benchmarks.spec.with_bos`, cached as
    `<name>[_abcd]_bos`): every arm prepends the tokenizer's BOS id (prompt ids, or the context ids of split rows)."""

    unknown = set(transfer_splits) - {"ctx", "full"}
    if unknown or not transfer_splits:
        raise ValueError(f"transfer_splits must be a non-empty subset of ctx/full, got {transfer_splits}")
    torch = _torch()
    if option_format not in ("text", "letters", "chat"):
        raise ValueError(f"option_format must be 'text', 'letters' or 'chat', got {option_format!r}")
    specs = get_specs(benchmarks)
    # Native-anchored ctx variants get their own arm label (and so their own cache entries).
    # Transfer arms from a non-default calibration get an "@name" suffix: own labels, own results.
    at = "" if calibration == DEFAULT_CALIBRATION else f"@{calibration}"
    if mapper_file:  # a mapper from the reasoning store (kvt/reason_distill.py), not the campaign store
        at = f"@file:{mapper_file}"
    if k is not None:  # a specific cached k instead of the NRMSE-selected one: own arm labels
        at += f"@k{k}"
    anchors = ([f"sink{native_sink}"] * bool(native_sink) + [f"win{native_window}"] * bool(native_window)
               + ["kn"] * bool(key_renorm))
    ctx_arm = (f"A->B(ctx+{'+'.join(anchors)})" if anchors else "A->B(ctx)") + at
    full_arm = ("A->B(full+kn)" if key_renorm else "A->B") + at
    if option_format == "letters":  # same rows, options listed A-D, cached as <name>_abcd
        specs = [with_letter_options(s) for s in specs]
    elif option_format == "chat":  # same rows, Qwen3 chat template, cached as <name>_chat
        specs = [with_chat_options(s) for s in specs]
    if bos:  # same rows/text, [BOS] + ids in every arm, cached as <name>_bos (applied after the letters variant)
        specs = [with_bos(s) for s in specs]
    rows_by_bench = {s.name: load_benchmark_rows(s, examples=examples) for s in specs}
    if shard is not None:
        rows_by_bench = {name: shard_rows(rows, *shard) for name, rows in rows_by_bench.items()}
    source_pin = resolve(prefill_name)
    calib = CALIBRATIONS[calibration]
    calib_key = calib.key()

    _src: dict[str, Any] = {}

    def get_prefill() -> tuple[Any, Any, Any]:
        if "model" not in _src:
            bundle = load_model(prefill_name, device=device, dtype=dtype)
            _src["model"] = bundle.model.eval()
            _src["tok"] = bundle.tokenizer
            from .qwen35 import is_qwen35_model

            _src["rope"] = None if is_qwen35_model(_src["model"]) else QwenRotaryAdapter(_src["model"])
        return _src["model"], _src["tok"], _src["rope"]

    gpu = torch.cuda.get_device_name(device).replace(" ", "_") if latency and torch.cuda.is_available() else None

    def lat_key(comp: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        lcomp = {**comp, "gpu": gpu, "latency": _LATENCY_VERSION}
        if n_gpus > 1:  # a device_map arm: its own latency rows (single-GPU keys unchanged)
            lcomp["gpus"] = n_gpus
        return cache_mod.make_key(lcomp), lcomp

    report_rows: list[dict[str, Any]] = []
    for decode_name in decode_names:
        target_pin = resolve(decode_name)
        offloaded = [m for m in (prefill_name, decode_name) if gpu_budget_gb(m) is not None]
        if gpu and offloaded:
            print(f"[latency] skipped {prefill_name}->{decode_name}: {offloaded} CPU-offloaded")
        from .reason import model_gpus

        n_gpus = max(model_gpus(prefill_name), model_gpus(decode_name))
        clock = _Clock(device, all_devices=n_gpus > 1) if gpu and not offloaded else None
        if mapper_file:
            direct = Path(mapper_file).expanduser()
            if direct.is_file():
                try:
                    from .qwen35_map import load as load_qwen35_map

                    _file_art = load_qwen35_map(direct, device="cpu")
                except ValueError:
                    _file_art = load_mapper_artifact(str(direct), device=device)
            else:
                from .reason import reason_mapper_path

                _file_art = load_mapper_artifact(str(reason_mapper_path(mapper_file)), device=device)
            if _file_art.metadata.get("key_renorm") == "1" and not key_renorm:
                raise SystemExit(f"{mapper_file} was trained with key renorm: pass --key-renorm")
            rec = None
            _dst: dict[str, Any] = {"digest": _file_art.digest(), "artifact": _file_art}
        else:
            rec = store.find(prefill_name, decode_name, lam=_LAMBDA, stride=calib.capture_stride,
                             standardize=_STANDARDIZE, calib_key=calib_key, method=map_method, k=k)
            _dst = {"digest": rec.digest if rec else None}

        def get_decode() -> tuple[Any, Any, Any]:
            if "model" not in _dst:
                target_device = __import__("os").environ.get("KVT_QWEN_TARGET_DEVICE", device)
                bundle = load_model(decode_name, device=target_device, dtype=dtype)
                _dst["model"] = bundle.model.eval()
                _dst["tok"] = bundle.tokenizer
                from .qwen35 import is_qwen35_model

                _dst["rope"] = None if is_qwen35_model(_dst["model"]) else QwenRotaryAdapter(_dst["model"])
            return _dst["model"], _dst["tok"], _dst["rope"]

        def get_mapper() -> Any:
            # Use the already-selected cached mapper; only run learn() (candidate sweep)
            # if no mapper is cached for this pair yet. Evaluation never expands candidates.
            if "artifact" not in _dst:
                if rec is not None:
                    _dst["artifact"] = load_mapper_artifact(rec.path, device=device)
                    _dst["digest"] = rec.digest
                else:  # never fit a learned-stage mapper from an eval (see MissingMapperError)
                    if not (fit_missing and map_method == "ridge"):
                        raise _missing(prefill_name, decode_name, calibration, map_method)
                    lm = learn(prefill_name, decode_name, ridge_lambda=_LAMBDA, calibration=calib,
                               device=device, dtype=dtype, k=k, map_method=map_method)
                    _dst["artifact"] = lm.artifact
                    _dst["digest"] = lm.artifact.digest()
            return _dst["artifact"]

        if _dst["digest"] is None:  # no cached mapper -> fit so A->B keys use the real digest
            get_mapper()
        digest = _dst["digest"]

        def warmup() -> None:
            """Before the first timed prompt: a few untimed passes through every timed code path
            (prefills, the bridge/mapper, a tail decode), so CUDA/cuBLAS init and allocator growth
            don't land in the first prompts' latencies."""

            if clock is None or _dst.get("warm"):
                return
            pmodel, _, srope = get_prefill()
            dmodel, _, trope = get_decode()
            ids = list(range(1000, 1256))
            for _ in range(3):
                _prefill(dmodel, ids)
                a_cache = _prefill(pmodel, ids)
                bridged = arm_mod.bridge_cache(pmodel, dmodel, get_mapper(), a_cache, bridge="mapped",
                                               source_rope=srope, target_rope=trope)
                _decode_tail(dmodel, ids[:8], bridged)
            torch.cuda.synchronize(torch.device(device))
            _dst["warm"] = True

        for spec in specs:
            rows = rows_by_bench[spec.name]
            aa_store = cache_mod.native_cache(prefill_name, spec.name)
            bb_store = cache_mod.native_cache(decode_name, spec.name)
            ab_store = cache_mod.transfer_cache(prefill_name, decode_name, spec.name)
            correct: dict[str, list[float]] = {"A->A": [], "B->B": []}
            ttft: dict[str, list[float]] = {}
            prefixes = _PrefixCache(clock)  # one document's context caches, reused across its questions
            aa_lat = bb_lat = ab_lat = None
            if clock is not None:
                aa_lat = cache_mod.latency_cache(gpu, prefill_name, spec.name)
                bb_lat = cache_mod.latency_cache(gpu, decode_name, spec.name)
                ab_lat = cache_mod.latency_cache(gpu, f"{prefill_name}-to-{decode_name}", spec.name)

            def timing_needed(lat_store: Any, comp: dict[str, Any]) -> bool:
                return clock is not None and lat_store.get(lat_key(comp)[0]) is None

            def record_latency(arm: str, lat_store: Any, comp: dict[str, Any], lat: dict[str, float] | None) -> None:
                if clock is None:
                    return
                key, lcomp = lat_key(comp)
                if lat:  # measured just now
                    lat_store.put(key, lcomp, {"ttft_ms": sum(lat.values()), "phases": lat})
                got = lat_store.get(key)
                ttft.setdefault(arm, []).append(got["ttft_ms"] if got else float("nan"))

            for row in rows:
                base = {"benchmark": spec.name, "exact_id": row.exact_id, "dtype": dtype}
                if row.context is not None:
                    base["prefill"] = _AMORTIZED

                # B->B == native(decode)
                bb_comp = {**base, "arm": "native", "model_id": target_pin.model_id,
                           "model_rev": target_pin.revision}
                bb_key = cache_mod.make_key(bb_comp)
                bb = bb_store.get_fresh(bb_key)  # natives may be filled concurrently (native_eval)
                lat = None
                if bb is None or timing_needed(bb_lat, bb_comp):
                    warmup()
                    model, tok, _ = get_decode()
                    lat = {} if clock is not None else None
                    res = _native_result(model, tok, row, prefixes, "B", lat)
                    if bb is None:
                        bb = res
                        bb_store.put(bb_key, bb_comp, bb)
                correct["B->B"].append(float(bb["correct"]))
                record_latency("B->B", bb_lat, bb_comp, lat)

                # A->A == native(prefill)
                aa_comp = {**base, "arm": "native", "model_id": source_pin.model_id,
                           "model_rev": source_pin.revision}
                aa_key = cache_mod.make_key(aa_comp)
                aa = aa_store.get_fresh(aa_key)
                lat = None
                if aa is None or (aa.get("correct") is not None and timing_needed(aa_lat, aa_comp)):
                    warmup()
                    lat = {} if clock is not None else None
                    try:
                        model, tok, _ = get_prefill()
                        res = _native_result(model, tok, row, prefixes, "A", lat)
                    except Exception as exc:  # noqa: BLE001 - A->A must not sink the eval
                        res, lat = {"error": str(exc), "correct": None}, None
                    if aa is None:
                        aa = res
                        aa_store.put(aa_key, aa_comp, aa)
                correct["A->A"].append(float("nan") if aa.get("correct") is None else float(aa["correct"]))
                record_latency("A->A", aa_lat, aa_comp, lat)

                # A->B transfer arms. `split` sets where prefill (A) hands off to decode (B):
                #   "ctx"  -> A prefills the context only; B runs the tail (question) + scores.
                #   "full" -> A prefills the whole prompt (chat: the whole user turn; B gets the
                #             assistant turn); B only decodes the answer (historical
                #             last-token boundary). Non-split benchmarks have only the "full" arm.
                arm_plan: list[tuple[str, str, str]] = []
                if row.context is not None and "ctx" in transfer_splits:
                    arm_plan.append((ctx_arm, "mapped", "ctx"))
                if row.context is None or "full" in transfer_splits:
                    arm_plan.append((full_arm, "mapped", "full"))
                if include_direct:
                    arm_plan.append(("A->B(direct)", "direct", "full"))

                for arm_label, bridge, split in arm_plan:
                    comp = {**base, "arm": arm_label, "prefill_id": source_pin.model_id,
                            "prefill_rev": source_pin.revision, "decode_id": target_pin.model_id,
                            "decode_rev": target_pin.revision, "mapper_digest": digest}
                    key = cache_mod.make_key(comp)
                    val = ab_store.get(key)
                    lat = None
                    if val is None or timing_needed(ab_lat, comp):
                        warmup()
                        pmodel, _, srope = get_prefill()
                        dmodel, dtok, trope = get_decode()
                        artifact = get_mapper()  # loaded before the clock starts (not per-prompt work)
                        lat = {} if clock is not None else None
                        if row.context is not None:
                            res = _transfer_split_result(
                                pmodel, dmodel, dtok, artifact, row, prefixes,
                                split=split, bridge=bridge, srope=srope, trope=trope,
                                sink=native_sink if split == "ctx" else 0,
                                window=native_window if split == "ctx" else 0,
                                key_renorm=key_renorm, lat=lat,
                            )
                        else:
                            ids = _encode(dtok, row.prompt, bos=row.bos)
                            prompt = torch.tensor([ids], dtype=torch.long)
                            out = _timed(clock, lat, "A-prefill+bridge+B", lambda: arm_mod.run_bridged(
                                pmodel, dmodel, artifact, prompt, bridge=bridge, source_rope=srope,
                                target_rope=trope, prefix_len=_user_turn_end(dtok, ids), key_renorm=key_renorm))
                            res = _score(dmodel, dtok, row, out.logits, out.cache)
                        if val is None:
                            val = res
                            ab_store.put(key, comp, val)
                    correct.setdefault(arm_label, []).append(float(val["correct"]))
                    record_latency(arm_label, ab_lat, comp, lat)

                # Durability -> resumable, at most every KVT_FLUSH_EVERY_S seconds (default 60): each flush
                # re-reads + rewrites the whole cache file, which on network storage dominated the eval.
                for st in (aa_store, bb_store, ab_store, aa_lat, bb_lat, ab_lat):
                    if st is not None:
                        st.maybe_flush(_FLUSH_EVERY_S)
                if clock is None:  # timing: keep the allocator warm (an emptied cache would put
                    empty_cuda()   # cudaMalloc inside the next prompt's timed region)
            for st in (aa_store, bb_store, ab_store, aa_lat, bb_lat, ab_lat):  # final flush of this benchmark
                if st is not None:
                    st.flush()
            prefixes.clear()
            if clock is not None:
                empty_cuda()
            if shard is not None:  # partial rows: the parent reports from the merged cache
                continue

            acc = {arm: float(np.nanmean(v)) for arm, v in correct.items()}

            def _ci(vals: list[float]) -> list[float] | None:
                finite = [x for x in vals if x == x]  # drop NaN (e.g. A->A errors)
                if not finite:
                    return None
                c = bootstrap_ci(finite, n_resamples=2000)
                return [round(c.lower, 4), round(c.upper, 4)]

            # Chance = mean of 1/n_options over the actual rows (exact for variable-option
            # benchmarks like ARC), not a hardcoded floor.
            chance = float(np.mean([1.0 / len(row.choices) for row in rows]))
            row_out: dict[str, Any] = {
                "decode": decode_name, "benchmark": spec.name, "n": len(rows), "chance": chance,
            }
            for arm in ("A->A", "A->B(ctx)", ctx_arm, "A->B", full_arm, "A->B(direct)", "B->B"):
                if arm in acc:
                    row_out[arm] = acc[arm]
                    row_out[f"{arm}_ci"] = _ci(correct[arm])
            for arm, field in ((full_arm, "retention"), (ctx_arm, "retention_ctx")):
                if arm in acc:
                    row_out[field] = compute_task_retention(
                        spec.name, oracle_score=acc["B->B"], candidate_score=acc[arm],
                        chance_floor=chance, min_oracle_margin=0.01,
                    ).floor_normalized_retention
            if ttft:  # time-to-first-token per arm; speedup vs always running the BIGGER model natively
                big = "B->B" if _size(decode_name) >= _size(prefill_name) else "A->A"
                row_out["latency_gpu"] = gpu
                for arm, ms in ttft.items():
                    vals = np.asarray(ms, dtype=float)
                    row_out[f"{arm}_ttft_ms"] = float(np.nanmedian(vals)) if np.isfinite(vals).any() else None
                    paired = np.isfinite(vals) & np.isfinite(np.asarray(ttft.get(big, []), dtype=float))
                    if arm != big and big in ttft and paired.any():
                        row_out[f"{arm}_speedup_vs_big"] = float(
                            np.asarray(ttft[big], dtype=float)[paired].sum() / vals[paired].sum())
            report_rows.append(row_out)

        # Drop EVERYTHING for this decode model -- the rotary adapter also references the model
        # (a cycle), so leaving it pinned the previous decode model through the next load (OOM
        # in fan-out runs, e.g. 0.6B -> {4B, 8B}).
        _dst.clear()
        empty_cuda()

    return {
        "command": "evaluate-benchmark", "prefill": prefill_name,
        "decode_names": list(decode_names), "benchmarks": [s.name for s in specs],
        "examples": examples, "include_direct": include_direct,
        "transfer_splits": list(transfer_splits), "option_format": option_format, "bos": bos,
        "rows": report_rows,
    }
