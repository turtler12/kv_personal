"""Reasoning evals with KV-cache transfer: the decode model THINKS (Qwen3 thinking mode) and its answer is checked.

Prompt = the Qwen3 chat template for ONE user turn with thinking enabled (the template adds no empty think block):

    <|im_start|>user\\n{context}\\n\\n{question}<|im_end|>\\n<|im_start|>assistant\\n

tokenised in two pieces -- [head + context + "\\n\\n"] and [question + end-of-turn + assistant header] -- so the
context/question boundary is a token boundary and EVERY arm sees identical token ids. Arms:

  B      decode model alone (full prompt, native)          A      prefill model alone (full prompt, native)
  Bq     decode model, question only (no context)          Aq     prefill model, question only
  A->B@<cfg>  prefill model prefills [head + context], its cache is mapped (kvt.arm.bridge_cache, the same path
              as evaluate-benchmark's ctx split) into the decode model, which runs the question + header and then
              generates the whole reasoning trace and answer itself.

Generation (:func:`generate`): sampled (Qwen3's recommended thinking settings: temperature 0.6, top-p 0.95, top-k 20;
greedy decoding loops in thinking mode) from a per-ITEM random stream (:func:`item_seed`: seed + item id), with
CONTINUOUS batching: a fixed pool of slots decodes together in ONE preallocated StaticCache used as a ring (length
aligned to 64), and a row that ends is refilled at once with the next item. An item's tokens therefore do not depend on
the batch size, its slot or the other items (up to bf16 kernel numerics). A document's prefix cache (A's bridged cache
for a transfer arm) is computed once for all its questions. The per-token forward is CUDA-graph compiled
(``--no-compile`` for eager). A row stops at <|im_end|> / <|endoftext|> or after ``max_new`` tokens (then ``finished``
= False), or early when it LOOPS (``is_looping``: the tail is one 4-256-token block repeated >= 3x; checked every 256
of the row's tokens; ``looped`` = True, scored wrong). Loops are a diagnostic of a damaged cache only -- never a
training signal. Rows written by this generator carry ``"sampler": "continuous-v1"``; rows without it come from the
former static-batch sampler (batch-offset RNG) and are kept as they are -- a run only ADDS the missing items.

Model families (1018, kvt.chat): the markup is the ChatFormat of the generating model's tokenizer -- Qwen3 (the literals
above, unchanged) or ERNIE 4.5 (``<|begin_of_sentence|>User: {context}\n\n{question}\nAssistant: ``, stop at
<|end_of_sentence|> / </s>). ERNIE has NO thinking toggle: a thinking-on bench is served the plain turn (the same prompt as
thinking-off), its whole generation is the answer (final_part / think_answer), and its rows have ``think_closed`` False /
``think_tokens`` 0; sampling stays the bench's (SAMPLING / SAMPLING_NOTHINK) so a bench samples alike in every family.
A non-Qwen run's settings carry ``"chat": <family>`` (Qwen3 keys unchanged); read_results / the scorers read it from the
result header. The prefill and decode models of a run must share one family and one vocabulary (asserted). Models
that cannot be compiled fullgraph (MoE: data-dependent expert routing, e.g. ERNIE-4.5-21B-A3B) decode eagerly.

Results (one JSON line per item, resumable): ``$KVT_ROOT/reason/<bench>/<A>-to-<B>/<arm>-<settings hash>.jsonl``
with the full generated text, the extracted answer, correctness, generated / thinking token counts.

    python -m kvt.reason --bench <name> --prefill 1.7B --decode 8B --arms B A Bq Aq \\
        --cfg kv_r16_d500_v2@fineweb-16k-s16-n200 --examples 300 --max-new 8192 --batch 16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .chat import FORMATS, QWEN3, ChatFormat, check_bos, for_name, for_tokenizer

HEAD = QWEN3.head  # Qwen3 literals, kept for importers (kvt.taskdata, ...); per-family markup: kvt.chat
TAIL = QWEN3.tail
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
SAMPLING_NOTHINK = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}  # Qwen3's recommended non-thinking settings
REASON_VERSION = "v1"


@dataclass(frozen=True)
class ReasonItem:
    id: str
    context: str
    question: str
    answer: Any
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ReasonBench:
    """A reasoning benchmark: items + how to read the final answer out of the post-thinking text + how to check it."""

    name: str
    load: Callable[[], list[ReasonItem]]
    extract: Callable[[str], Any]
    check: Callable[[Any, ReasonItem], bool]
    max_new: int = 8192
    note: str = ""
    # graded metric (e.g. token F1, row F1) on the post-thinking text -> float, averaged as "score"; None = binary only
    score: Callable[[str, ReasonItem], float] | None = None
    thinking: bool = True  # False = Qwen3 non-thinking template (empty think block appended to the prompt)


REASON_BENCHES: dict[str, ReasonBench] = {}


def register(bench: ReasonBench) -> ReasonBench:
    REASON_BENCHES[bench.name] = bench
    return bench


# ---- answer extraction helpers ----

def final_part(text: str, chat: ChatFormat | None = None) -> str:
    """The text after the LAST </think> (the visible answer); the whole text if thinking never closed. ``chat`` = the
    generating model's format (None = Qwen3); a family without a reasoning block: the whole text. Stop-token strings
    are removed (stored text keeps the stop token; never part of the answer)."""
    fmt = chat or QWEN3
    close = fmt.think_close
    i = text.rfind(close) if close else -1
    out = text[i + len(close):] if i >= 0 else text
    return fmt.strip_stops(out)


def think_answer(text: str, chat: ChatFormat | None = None) -> str | None:
    """Thinking-on generation -> the visible answer after the LAST </think> (:func:`final_part`); None when thinking
    never closed (no answer). The post-think scorers of ``deveval_think`` / ``bcb_think`` read code only from this.
    A family without a reasoning block (ERNIE: served the plain turn): the whole text is the answer."""
    fmt = chat or QWEN3
    if fmt.think_close is None:
        return final_part(text, fmt)
    return final_part(text, fmt) if fmt.think_close in text else None


def chat_of_settings(settings: dict[str, Any] | None) -> ChatFormat:
    """The chat format a result set was generated with (its settings' ``chat``; absent = Qwen3, every run before
    2026-10-18)."""
    return FORMATS[(settings or {}).get("chat", QWEN3.family)]


def boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (balanced braces)."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j:k].strip()
    return None


def unwrap_tex(s: str) -> str:
    """Strip LaTeX text wrappers the model puts inside \\boxed{} (\\text{C}, \\mathrm{C}, \\textbf{C}, $...$)."""
    for _ in range(3):
        s = re.sub(r"\\(?:text|mathrm|textbf|mathbf|mbox)\s*\{([^{}]*)\}", r"\1", s)
    return s.replace("$", "").strip()


def answer_line(text: str) -> str | None:
    m = re.findall(r"(?im)^\s*\**\s*(?:final\s+)?answer\s*\**\s*[:：]\s*\**\s*(.+?)\s*\**\s*$", text)
    return m[-1].strip() if m else None


def last_number(text: str) -> float | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    for n in reversed(nums):
        try:
            return float(n.replace(",", ""))
        except ValueError:
            continue
    return None


# ---- prompt / ids ----

NO_THINK = QWEN3.no_think  # Qwen3 chat template with enable_thinking=False appends this to the prompt

try:
    from weakref import WeakKeyDictionary

    _TOK_CHAT: Any = WeakKeyDictionary()
except ImportError:  # pragma: no cover
    _TOK_CHAT = {}


def chat_format(tok: Any) -> ChatFormat:
    """The chat format of a tokenizer (kvt.chat.for_tokenizer, memoised per tokenizer: it reads the vocabulary). A
    stand-in without a vocabulary (unit-test stubs) is Qwen3, the format every such stub imitates."""
    try:
        return _TOK_CHAT[tok]
    except (KeyError, TypeError):
        pass
    inner = getattr(tok, "tokenizer", tok)
    fmt = for_tokenizer(tok) if hasattr(inner, "get_vocab") else QWEN3
    try:
        _TOK_CHAT[tok] = fmt
    except TypeError:  # not weak-referenceable
        pass
    return fmt


def build_ids(tok: Any, item: ReasonItem, *, with_context: bool = True, thinking: bool = True,
              chat: ChatFormat | None = None) -> tuple[list[int], int]:
    """(token ids, split) -- split = number of leading tokens that belong to the context span (A prefills them).
    Markup = ``chat`` or the tokenizer's family (:func:`chat_format`): head + context + blank line | question + the
    assistant opening (thinking-off: + the empty think block, for a family that has the toggle). A family with
    ``requires_bos`` (Mistral 3): the ids must open with BOS exactly once (kvt.chat.check_bos)."""
    ids, split = _build_ids(tok, item, with_context=with_context, thinking=thinking, chat=chat)
    return check_bos(chat or chat_format(tok), tok, ids, f"kvt.reason prompt {item.id}"), split


def _build_ids(tok: Any, item: ReasonItem, *, with_context: bool, thinking: bool,
               chat: ChatFormat | None) -> tuple[list[int], int]:
    fmt = chat or chat_format(tok)
    # no question (chat_arena: context = the whole user turn) -> the user turn VERBATIM = the exact chat template;
    # otherwise context and question are joined by a blank line
    ctx = (item.context.strip() + "\n\n" if item.question.strip() else item.context) if with_context else ""
    first = fmt.head + ctx
    rest = item.question.strip() + fmt.assistant_open(thinking)
    if fmt.family != QWEN3.family and first.endswith(" "):
        # a piece ending in a space (ERNIE's head "User: " when there is no context): SentencePiece glues that space
        # to the next word ("▁What"), so piecewise ids would differ from the chat template's. Tokenise the turn whole;
        # the prefix = the tokens of the text before the trailing space (asserted to be a token boundary).
        # Qwen3 ids are frozen (piecewise, as always).
        whole = tok.encode(first + rest, add_special_tokens=False)
        a = tok.encode(first.rstrip(" "), add_special_tokens=False)
        if whole[:len(a)] != a:
            raise ValueError(f"build_ids: {first.rstrip(' ')!r} is not a token boundary of the {fmt.family} turn")
        return whole, len(a)
    a = tok.encode(first, add_special_tokens=False)
    b = tok.encode(rest, add_special_tokens=False)
    return a + b, len(a)


# ---- generation ----

LOOP_MIN_PERIOD, LOOP_MAX_PERIOD, LOOP_REPEATS, LOOP_CHECK_EVERY = 4, 256, 3, 256


def is_looping(tokens: list[int]) -> bool:
    """DIAGNOSTIC (never a training signal): the tail is one block of p tokens repeated >= LOOP_REPEATS times
    back to back (4 <= p <= 256) -- a degenerate generation that would otherwise burn the whole budget."""
    n = len(tokens)
    for p in range(LOOP_MIN_PERIOD, min(LOOP_MAX_PERIOD, n // LOOP_REPEATS) + 1):
        block = tokens[n - p:]
        if all(tokens[n - (r + 1) * p:n - r * p] == block for r in range(1, LOOP_REPEATS)):
            return True
    return False



SAMPLER = "continuous-v1"  # tag on every row this generator writes (rows without it: the former static-batch sampler)
CACHE_ALIGN = 64  # cache length rounded up to this: bf16 matmuls over an unaligned length run 2-4x slower


def cache_len(prefix: int, new: int) -> int:
    """StaticCache length for prompts of up to ``prefix`` tokens and ``new`` generated tokens, aligned."""
    return -(-(prefix + new) // CACHE_ALIGN) * CACHE_ALIGN


def item_seed(seed: int, item_id: str, salt: str = "") -> int:
    """The RNG seed of ONE item: its sampled tokens depend on (seed, item id, salt) only -- never on the batch size, the
    slot it ran in or the other items of the job."""
    return int.from_bytes(hashlib.sha256(f"{seed}|{item_id}|{salt}".encode()).digest()[:8], "little") >> 1


def _uniforms(seed: int, n: int) -> list[float]:
    """The item's random stream: one uniform per generated token (token i is drawn with u[i])."""
    import torch

    return torch.rand(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).tolist()


def _pick(logits: Any, u: Any | None, sampling: dict | None = None) -> Any:
    """Next token per row [B, 1]: argmax when ``u`` is None, else the inverse CDF at ``u`` [B] of the temperature /
    top-k / top-p distribution (the same distribution as torch.multinomial on it, drawn from the row's own stream)."""
    import torch

    if u is None:
        return logits.float().argmax(-1, keepdim=True)
    sp = sampling or SAMPLING
    top = torch.topk(logits.float() / sp["temperature"], sp["top_k"], dim=-1)  # sorted, most likely first
    probs = torch.softmax(top.values, dim=-1)
    probs = probs * (torch.cumsum(probs, dim=-1) - probs < sp["top_p"])
    cdf = torch.cumsum(probs, dim=-1) / probs.sum(-1, keepdim=True)
    i = (cdf < u.to(cdf)[:, None]).sum(-1, keepdim=True).clamp(max=sp["top_k"] - 1)
    return top.indices.gather(-1, i)


_COMPILED: dict[int, Any] = {}
GQA_IMPL = "kvt_gqa_decode"


def _gqa_attention(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, scaling: float | None = None,
                   dropout: float = 0.0, **_: Any) -> tuple[Any, None]:
    """Masked grouped-query attention WITHOUT repeating the KV heads. HF's sdpa path repeats K/V to every query head
    whenever a mask is passed (4x copies of the whole cache per layer per step for Qwen3-8B) and falls back to the
    math kernel; here the query heads are grouped onto their KV head instead. query [B, Hq, Q, D], key/value
    [B, Hk, T, D], attention_mask bool [B, 1, Q, T] (True = attend). Returns [B, Q, Hq, D] like sdpa_attention_forward."""
    import torch

    b, hq, q, d = query.shape
    hk, t = key.shape[1], key.shape[2]
    g = hq // hk
    qg = query.reshape(b, hk, g * q, d)
    scores = torch.matmul(qg, key.transpose(-1, -2)).float() * (scaling if scaling is not None else d ** -0.5)
    scores = scores.reshape(b, hk, g, q, t)
    m = attention_mask[:, :, :, :t].unsqueeze(1)  # [B, 1, 1, Q, T]
    scores = scores.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else scores + m.float()
    probs = torch.softmax(scores, dim=-1).to(value.dtype).reshape(b, hk, g * q, t)
    out = torch.matmul(probs, value).reshape(b, hq, q, d)
    return out.transpose(1, 2).contiguous(), None


def _register_gqa() -> None:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if GQA_IMPL not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(GQA_IMPL, _gqa_attention)
        # always materialise the boolean mask: unwritten StaticCache slots must stay masked
        ALL_MASK_ATTENTION_FUNCTIONS.register(GQA_IMPL, lambda *a, **k: sdpa_mask(*a, **{**k, "allow_is_causal_skip": False}))


def _step_fn(model: Any, compiled: bool) -> Any:
    """The per-token forward; with ``compiled`` a CUDA-graph (torch.compile reduce-overhead) version, built once per
    model. Shapes are static (fixed slots, fixed cache length, full-length mask), so it compiles once per shape."""
    if not compiled:
        return model.forward
    if not getattr(model, "_can_compile_fullgraph", False):
        # MoE (e.g. ERNIE-4.5-21B-A3B): the expert loop is data-dependent (nonzero / where) -> no fullgraph CUDA graph;
        # decode eagerly (same tokens, slower). Qwen3 dense models compile as before.
        if id(model) not in _COMPILED:
            print(f"[reason] {type(model).__name__} cannot be compiled fullgraph (MoE routing): eager decode", flush=True)
            _COMPILED[id(model)] = model.forward
        return _COMPILED[id(model)]
    if id(model) not in _COMPILED:
        import torch
        import torch._dynamo

        # one graph per (model, slots, cache length); several arms / budgets in one process share the forward's code
        # object, so keep dynamo from falling back to eager after its default 8 recompiles
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
        _COMPILED[id(model)] = torch.compile(model.forward, mode="reduce-overhead", fullgraph=True)
    return _COMPILED[id(model)]


def _check_prefix_geometry(config: Any, c: Any, n_layers: int) -> None:
    """A prefix cache (native, or bridged from another model) must have the GENERATING model's geometry: one entry per
    layer, its KV heads and head dim (the StaticCache ring is sized from it; a bridge that kept the source's heads
    would otherwise fail deep inside attention, or silently misalign a layer count via zip)."""
    if hasattr(config, "get_text_config"):  # a composite (vision + text) config: the decoder's
        config = config.get_text_config(decoder=True)
    heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    got = (len(c), int(c[0][0].shape[1]), int(c[0][0].shape[3]))
    if got != (n_layers, heads, dim):
        raise ValueError(f"prefix cache geometry (layers, kv heads, head dim) = {got}, generating model expects "
                         f"{(n_layers, heads, dim)}")


@dataclass
class GenJob:
    """One generation: ``start()`` -> (next-token logits, legacy prefix cache of ``length`` positions); at most
    ``budget`` new tokens drawn from the stream ``seed`` (see :func:`item_seed`). ``key`` is the caller's handle."""

    key: Any
    seed: int
    length: int
    budget: int
    start: Callable[[], tuple[Any, Any]]


@dataclass
class _Row:
    job: GenJob
    u: list[float] | None  # the job's uniforms (None = greedy)
    out: list[int] = field(default_factory=list)
    finished: bool = False
    stop_loops: bool = True  # False: a looping row runs to its budget (fixed-length sampling)

    def push(self, t: int, stop_ids: set[int]) -> bool:
        """Append a token; True when the row ends: stop token (finished), budget, or a loop (checked every
        LOOP_CHECK_EVERY of the row's OWN tokens; flagged by the caller via is_looping)."""
        self.out.append(t)
        if t in stop_ids:
            self.finished = True
            return True
        n = len(self.out)
        return n >= self.job.budget or (self.stop_loops and n % LOOP_CHECK_EVERY == 0 and is_looping(self.out))


def generate(model: Any, jobs: Any, *, slots: int, cache_len: int, stop_ids: set[int],
             on_done: Callable[[GenJob, list[int], bool], None], greedy: bool = False, compiled: bool = False,
             sampling: dict | None = None, label: str = "", stop_loops: bool = True) -> dict[str, float]:
    """Continuous batching: ``slots`` rows decode together, and a row that ends is refilled at once with the next job.

    One StaticCache [slots, heads, cache_len, dim] used as a RING: every step writes slot ``step % cache_len`` of every
    row; a job placed at step s gets its prefix in slots [s - length, s) (mod cache_len) and its tokens after that.
    Keys carry their RoPE positions (each row has its own position ids), so where a key sits does not matter; a 4-D
    boolean mask shows each row exactly its own live window (other slots are masked: exact zeros in the softmax). Needs
    length + budget <= cache_len per job. Static shapes -> one CUDA graph per (model, slots, cache_len).
    ``on_done(job, tokens, finished)`` is called as each job ends (finished = stopped on a stop token).

    MULTI-GPU model (accelerate device_map, kvt.decode.is_multi_device; the mistral-128B receiver): the same ring, with
    layer i's cache allocated on layer i's device (kvt.decode.layer_device); inputs, positions and the mask are built on
    the input device and the device_map hooks move them to each layer, logits come back from the lm_head's device
    (_pick moves the row uniforms there). Decoded EAGERLY (no CUDA graph across devices), with a printed note."""
    import gc

    from .glm5 import is_glm5_model

    if is_glm5_model(model):  # GLM-5 pair (compressed MLA + DSA indexer cache): its own left-padded batching
        from .glm5 import generate as glm5_generate

        return glm5_generate(model, jobs, slots=slots, stop_ids=stop_ids, on_done=on_done, greedy=greedy,
                             sampling=sampling, label=label, stop_loops=stop_loops)
    from .qwen35 import is_qwen35_model

    if is_qwen35_model(model):
        from .qwen35 import generate as qwen35_generate

        return qwen35_generate(model, jobs, slots=slots, stop_ids=stop_ids, on_done=on_done, greedy=greedy,
                               sampling=sampling, label=label, stop_loops=stop_loops)
    import torch
    from transformers import StaticCache

    from . import decode as _decode

    gc.collect()  # the previous cache is only freed by the cyclic GC (else two caches -> OOM on long prompts)
    jobs = iter(jobs)
    cache = StaticCache(config=model.config, max_cache_len=cache_len)
    dev = next(model.parameters()).device
    rows: list[_Row | None] = [None] * slots
    feed, pos = [0] * slots, [0] * slots  # next input token / its position per row (idle rows: 0)
    mask = torch.ones(slots, 1, 1, cache_len, dtype=torch.bool, device=dev)  # idle rows see everything (finite)
    _register_gqa()
    prev_impl = model.config._attn_implementation
    devs = _decode.layer_devices(model)
    multi = len(set(devs)) > 1 and len(devs) == len(cache.layers)
    ldevs = devs if multi else [dev] * len(cache.layers)  # one device: everything on ``dev``, as always
    if multi and compiled:
        print(f"[reason] {type(model).__name__} spans {len(set(devs))} devices: eager decode (no CUDA graph across "
              f"devices)", flush=True)
    step_fn = _step_fn(model, compiled and not multi)
    stats = {"steps": 0, "live_row_steps": 0, "prefill_s": 0.0, "jobs": 0}

    def place(b: int, step: int) -> None:
        """Fill row ``b`` with the next job (refilling again if it ends on its first token); idle when none left."""
        rows[b], feed[b], pos[b] = None, 0, 0
        while (job := next(jobs, None)) is not None:
            if job.length + job.budget > cache_len:
                raise ValueError(f"job {job.key}: {job.length} + {job.budget} tokens exceed the cache ({cache_len})")
            t0 = time.time()
            model.config._attn_implementation = prev_impl  # prefill with the model's own attention
            try:
                lg, c = job.start()
            finally:
                model.config._attn_implementation = GQA_IMPL
            n = int(c[0][0].shape[2])
            if n != job.length:
                raise ValueError(f"job {job.key}: prefix cache has {n} positions, expected {job.length}")
            if not cache.layers[0].is_initialized:
                _check_prefix_geometry(model.config, c, len(cache.layers))
                for layer, ldev in zip(cache.layers, ldevs):
                    k0 = c[0][0]
                    layer.lazy_initialization(torch.empty((slots, k0.shape[1], 0, k0.shape[3]), dtype=k0.dtype,
                                                          device=ldev))
            idx = torch.arange(step - n, step, device=dev) % cache_len
            idx_on = {dev: idx}
            for layer, ldev, (k, v) in zip(cache.layers, ldevs, c):
                li = idx_on.get(ldev)
                if li is None:
                    li = idx_on[ldev] = idx.to(ldev)
                layer.keys[b].index_copy_(1, li, k[0].to(ldev))
                layer.values[b].index_copy_(1, li, v[0].to(ldev))
            mask[b] = False
            mask[b, 0, 0, idx] = True
            row = _Row(job, None if greedy else _uniforms(job.seed, job.budget), stop_loops=stop_loops)
            u = None if greedy else torch.tensor(row.u[:1], device=dev)
            t = int(_pick(lg.reshape(1, -1), u, sampling)[0, 0])
            del lg, c
            stats["prefill_s"] += time.time() - t0
            stats["jobs"] += 1
            if row.push(t, stop_ids):
                on_done(job, row.out, row.finished)
                continue
            rows[b], feed[b], pos[b] = row, t, n
            return

    model.config._attn_implementation = GQA_IMPL  # decode steps; prefills switch back (place)
    t_start, step = time.time(), 0
    try:
        for b in range(slots):
            place(b, 0)
        while any(rows):
            mask[:, 0, 0, step % cache_len] = True  # the slot this step writes (inside every live row's window)
            with torch.inference_mode():
                o = step_fn(input_ids=torch.tensor(feed, device=dev)[:, None], past_key_values=cache,
                            attention_mask=mask, position_ids=torch.tensor(pos, device=dev)[:, None],
                            cache_position=torch.tensor([step % cache_len], device=dev), use_cache=True)
            u = None if greedy else torch.tensor([r.u[len(r.out)] if r else 0.5 for r in rows], device=dev)
            nxt = _pick(o.logits[:, -1, :], u, sampling)[:, 0].tolist()
            del o
            step += 1
            live = sum(r is not None for r in rows)
            stats["steps"], stats["live_row_steps"] = step, stats["live_row_steps"] + live
            for b, r in enumerate(rows):
                if r is None:
                    continue
                if r.push(nxt[b], stop_ids):
                    on_done(r.job, r.out, r.finished)
                    place(b, step)
                else:
                    feed[b], pos[b] = nxt[b], pos[b] + 1
            if step % 1024 == 0:
                el = time.time() - t_start
                print(f"[reason] {label} step {step}: {live}/{slots} rows live, {stats['jobs']} started, "
                      f"{1000 * (el - stats['prefill_s']) / step:.1f} ms/step, cache {cache_len}", flush=True)
    finally:
        model.config._attn_implementation = prev_impl
        del cache
    stats["wall_s"] = time.time() - t_start
    stats["slots"], stats["cache_len"] = slots, cache_len
    return stats


# ---- arms / results ----

def _reason_root() -> Path:
    return Path(os.environ.get("KVT_REASON_ROOT", Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "reason"))


def _settings_hash(settings: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]


def results_path(bench: str, prefill: str, decode: str, arm: str, settings: dict[str, Any]) -> Path:
    """Pair-keyed result set (transfer arms, LoRA controls, and every arm before 2026-10-14)."""
    safe = re.sub(r"[^A-Za-z0-9@._+-]", "_", arm)
    return _reason_root() / bench / f"{prefill}-to-{decode}" / f"{safe}-{_settings_hash(settings)}.jsonl"


NATIVE_ARMS = {"B": "full", "A": "full", "Bq": "qonly", "Aq": "qonly"}
CONTEXT_CAP = 32768  # Qwen3 native context: a retry budget is min(max_new, CONTEXT_CAP - prompt tokens)


def native_settings(settings: dict[str, Any], *, model: str) -> dict[str, Any]:
    """Model-keyed settings of a native arm: the arm NAME (B/A/Bq/Aq is relative to a pair) is replaced by what the
    arm IS (``full`` / ``qonly`` prompt on ``model``), so e.g. 8B's native results are shared by 1.7B->8B (as B) and
    8B->32B (as A). The batch size is part of the key (it determined the static-batch sampler's tokens; the continuous
    sampler's tokens do not depend on it, but the key stays so existing result sets are extended, not duplicated)."""
    out = {k: v for k, v in settings.items() if k != "arm"}
    out["native"] = NATIVE_ARMS[settings["arm"]]
    out["model"] = model
    return out


def native_results_path(bench: str, model: str, nsettings: dict[str, Any]) -> Path:
    return _reason_root() / bench / "native" / model / f"{nsettings['native']}-{_settings_hash(nsettings)}.jsonl"


# bf16 weight bytes and KV bytes per token (2 x layers x kv_heads x head_dim x 2 B) of the registry models: the
# auto batch size (= the number of generation slots) is a deterministic function of (models, benchmark, budget, GPU
# size) -- never of the momentary free memory -- so a native arm's result key (which holds it) is identical for its
# n=100 and n=500 runs.
MODEL_BYTES = {"0.6B": 1.5e9, "1.7B": 4.1e9, "4B": 8.1e9, "8B": 16.4e9, "14B": 29.6e9, "32B": 65.6e9}
KV_BYTES_PER_TOKEN = {"0.6B": 114688, "1.7B": 114688, "4B": 147456, "8B": 147456, "14B": 163840, "32B": 262144}
# ERNIE 4.5 (pinned configs, 1018): 0.3B = 0.36e9 params (tied embeddings) x 2 B; 21B-A3B = every expert resident, MTP
# block not loaded (index total 43.9e9 incl. MTP); KV = 2 x layers x kv heads x head dim x 2 B: 18 x 2 x 128, 28 x 4 x 128
MODEL_BYTES.update({"ernie-0.3B": 0.72e9, "ernie-21B": 43.6e9})
KV_BYTES_PER_TOKEN.update({"ernie-0.3B": 18432, "ernie-21B": 57344})
# Mistral 3 (1018 primary pair): Ministral-3-3B text model, bf16, tied embeddings; Mistral-Medium-3.5-128B bf16 total.
# KV: 26 x 8 x 128 x 4 B and 88 x 8 x 128 x 4 B
MODEL_BYTES.update({"ministral-3B": 7.7e9, "mistral-128B": 250e9})
KV_BYTES_PER_TOKEN.update({"ministral-3B": 106496, "mistral-128B": 360448})
# GPUs a model's layers are split over (accelerate device_map); absent = 1. Static so auto_batch (and a native arm's
# key) never depend on the machine; KVT_MODEL_GPUS="mistral-128B=4" overrides (and the key records it).
MODEL_GPUS = {"mistral-128B": 3, "glm5.3": 7}  # glm5.3: GPUs 1-7 (KVT_RECEIVER_GPUS), the source on GPU 0
# GLM-5 pair (1018): GLM-4.7-Flash bf16 (31.2e9 params); GLM-5.3 as stored (FP8: 751e9 x 1 B + 2e9 BF16 x 2 B). KV =
# the compressed MLA cache, 2 B x layers x (512 + 64), + GLM-5.3's indexer keys (128 x 2 B on its full layers). NOT
# counted: the per-layer decode transient (expand_kv: [batch, 64 heads, T, 256 + 256] bf16) -- pass --batch explicitly.
MODEL_BYTES.update({"glm4.7-flash": 62.4e9, "glm5.3": 755e9})
KV_BYTES_PER_TOKEN.update({"glm4.7-flash": 47 * 576 * 2, "glm5.3": 78 * 576 * 2 + 21 * 128 * 2})
AUTO_BATCH_MAX = 32


def model_gpus(name: str) -> int:
    """Number of GPUs model ``name`` (suffixes "+lora:"/"+sft:" ignored) is split over: KVT_MODEL_GPUS, else MODEL_GPUS,
    else 1."""
    base = name.split("+")[0]
    for item in os.environ.get("KVT_MODEL_GPUS", "").split(","):
        n, _, g = item.partition("=")
        if n.strip() == base and g.strip():
            return int(g)
    return MODEL_GPUS.get(base, 1)
from .registry import DUAL as _DUAL  # noqa: E402

for _dual, (_big, _small) in _DUAL.items():  # kvt/fusion.py dual-prefill sources
    MODEL_BYTES[_dual] = MODEL_BYTES[_big] + MODEL_BYTES[_small]
    KV_BYTES_PER_TOKEN[_dual] = KV_BYTES_PER_TOKEN[_big] + KV_BYTES_PER_TOKEN[_small]


def auto_batch(gen: str, prefill: str | None, *, pad_to: int, max_new: int, gpu_bytes: float,
               gen_gpus: int = 1) -> int:
    """Largest batch (<= AUTO_BATCH_MAX) whose StaticCache [batch x (pad_to + max_new)] fits in 92% of the GPU beside
    the weights of the models the arm keeps loaded (``gen``, plus ``prefill`` for a transfer arm) and a reserve for
    ONE row's prefill/bridge: 8 GB + 3 x that row's prefix cache on ``gen`` (+ 1 x its source cache on ``prefill``).
    ``gen_gpus`` > 1 (a device_map model, :func:`model_gpus`): the budget is the SUM over its GPUs of (92% of a GPU
    - the 8 GB per-GPU reserve), the source model sharing those GPUs; ``gpu_bytes`` = ONE GPU."""
    base = lambda m: m.split("+")[0]  # noqa: E731  ("<model>+lora:<file>" -> model)
    kv = KV_BYTES_PER_TOKEN[base(gen)]
    weights = MODEL_BYTES[base(gen)] + (MODEL_BYTES[base(prefill)] if prefill else 0.0)
    if gen_gpus == 1:  # the historical expression (bitwise the same batch sizes)
        reserve = 8e9 + 3 * kv * pad_to + (KV_BYTES_PER_TOKEN[base(prefill)] * pad_to if prefill else 0)
        room = 0.92 * gpu_bytes - weights - reserve
    else:
        reserve = 3 * kv * pad_to + (KV_BYTES_PER_TOKEN[base(prefill)] * pad_to if prefill else 0)
        room = gen_gpus * (0.92 * gpu_bytes - 8e9) - weights - reserve
    return max(1, min(AUTO_BATCH_MAX, int(room // (kv * (pad_to + max_new)))))


OUTCOMES = ("correct", "wrong", "unparseable", "looped", "out_of_budget")


def outcome(row: dict) -> str:
    """Exactly one class per generation: ``looped`` (stopped early, the tail repeats one block >= 3x), ``out_of_budget``
    (hit ``max_new`` without a stop token), ``unparseable`` (finished but no answer extracted), else ``correct`` /
    ``wrong`` (answer parsed and checked). Only ``correct`` counts as correct."""
    if row.get("looped"):
        return "looped"
    if not row["finished"]:
        return "out_of_budget"
    if row["pred"] is None:
        return "unparseable"
    return "correct" if row["correct"] else "wrong"


def read_results(path: Path, bench: ReasonBench | None = None, items: dict[str, ReasonItem] | None = None
                 ) -> dict[str, dict]:
    """Stored rows by item id. With ``bench`` (+ ``items``) the answer is RE-EXTRACTED and re-checked from the stored
    text, so an extraction fix applies to every result without re-generating. Every row gets its ``outcome``."""
    if not path.exists():
        return {}
    out = {}
    chat = QWEN3
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "settings" in r and "id" not in r:  # the header: the chat format the rows were generated with
            chat = chat_of_settings(r["settings"])
        if "id" in r:
            if bench is not None and items is not None and r["id"] in items:
                pred = bench.extract(final_part(r["text"], chat)) if r["finished"] else None
                r = {**r, "pred": pred, "correct": bool(r["finished"] and bench.check(pred, items[r["id"]]))}
                if bench.score is not None:
                    r["score"] = float(bench.score(final_part(r["text"], chat), items[r["id"]]))
            r["outcome"] = outcome(r)
            r["correct"] = r["outcome"] == "correct"
            out[r["id"]] = r
    return out


def reason_mapper_path(name: str) -> Path:
    """Mappers trained for reasoning (kvt/reason_distill.py) live outside the campaign store, with a .json record."""
    root = Path(os.environ.get("KVT_REASON_MAPPER_ROOT",
                               Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "reason_mappers"))
    return root / f"{name}.safetensors"


def explicit_mapper_arm(path: str | Path) -> str:
    """Stable short arm label for an explicit mapper artifact path."""

    resolved = Path(path).expanduser().resolve()
    h = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    safe = re.sub(r"[^A-Za-z0-9._+-]", "_", resolved.stem)[:48] or "mapper"
    return f"A->B@artifact:{safe}-{h.hexdigest()[:12]}"


def resolve_cfg(cfg: str) -> tuple[str, str, Any]:
    """(map method, calibration preset name, CalibrationSpec) of a legacy id or rc-<hash> name."""
    from .calibration import CALIBRATIONS
    from .runconfig import from_legacy_id, load_registered

    rc = load_registered(cfg) if cfg.startswith("rc-") else from_legacy_id(cfg)
    if rc._preset:
        method, preset, _ = rc.learn_args()
        return method, preset, CALIBRATIONS[preset]
    return rc.method, cfg, rc.calibration_spec()


def merge_retry(first: dict[str, dict], retry: dict[str, dict]) -> dict[str, dict]:
    """Per item: the budget-retry row when the first attempt ran out of budget and a retry exists, else the first row
    (``retried`` / ``first_outcome`` record which)."""
    out = {}
    for i, r in first.items():
        if r["outcome"] == "out_of_budget" and i in retry:
            out[i] = {**retry[i], "retried": True, "first_outcome": r["outcome"]}
        else:
            out[i] = {**r, "retried": False, "first_outcome": r["outcome"]}
    return out


def _print_rows(bench: ReasonBench, bench_name: str, arm: str, rows: list[dict], label: str = "") -> float:
    acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
    if bench.score is not None:
        print(f"[reason] {bench_name} {arm}{label}: mean score {sum(r['score'] for r in rows) / max(len(rows), 1):.3f}",
              flush=True)
    fin = sum(r["finished"] for r in rows) / max(len(rows), 1)
    loop = sum(bool(r.get("looped")) for r in rows) / max(len(rows), 1)
    print(f"[reason] {bench_name} {arm}{label}: acc {acc:.3f} (n={len(rows)}), finished {fin:.2f}, looped {loop:.2f}, "
          f"mean gen {sum(r['gen_tokens'] for r in rows) / max(len(rows), 1):.0f} tok", flush=True)
    counts = {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES}
    print(f"[reason] {bench_name} {arm}{label}: outcomes " + ", ".join(f"{o} {n}" for o, n in counts.items()),
          flush=True)
    return acc


def _arm_rank(arm: str) -> int:
    """Arms run grouped by the models they keep resident (results do not depend on the order): natives of the decode
    model, transfer arms (decode + prefill model), natives of the prefill model, then LoRA controls."""
    return 0 if arm in ("B", "Bq") else 1 if arm.startswith("A->B@") else 2 if arm in ("A", "Aq") else 3


def _by_document(prepared: list[tuple]) -> list[tuple]:
    """Items of one document back to back (first-appearance order), so its prefix cache is computed once. The order
    does not change any row (per-item RNG); it only decides which items a crashed run has finished."""
    first: dict[tuple, int] = {}
    for _it, ids, split in prepared:
        first.setdefault(tuple(ids[:split]), len(first))
    return sorted(prepared, key=lambda x: first[tuple(x[1][:x[2]])])


def run_chat(names: list[str], toks: list[Any] = ()) -> ChatFormat:
    """The ONE chat format of a run: every model (registry name, "+lora:"/"+sft:" suffixes ignored) and every loaded
    tokenizer must agree (prefill and decode share the token ids, so they must share the markup). Names / stub
    tokenizers the chat registry does not know are skipped; nothing known -> Qwen3 (every run before 2026-10-18)."""
    fams: dict[str, str] = {}
    for n in names:
        try:
            fams[n] = for_name(n.split("+")[0]).family
        except (KeyError, ValueError):
            pass
    for i, t in enumerate(toks):
        if hasattr(getattr(t, "tokenizer", t), "get_vocab"):
            fams[f"tokenizer {i}"] = chat_format(t).family
    if len(set(fams.values())) > 1:
        raise SystemExit(f"models of one run must share a chat family: {fams}")
    return FORMATS[next(iter(fams.values()))] if fams else QWEN3


def _same_vocab(t1: Any, t2: Any) -> bool:
    """Two tokenizers map text to the same ids (stubs without a vocabulary: assumed)."""
    g1, g2 = (getattr(getattr(t, "tokenizer", t), "get_vocab", None) for t in (t1, t2))
    return g1 is None or g2 is None or t1 is t2 or g1() == g2()


def run(bench_name: str, prefill: str, decode: str, arms: list[str], *, examples: int, batch: int | str,
        max_new: int | None, seed: int, device: str = "cuda:0", dtype: str = "bfloat16",
        show: int = 2, compiled: bool = True, key_renorm: bool = False, retry_oob_from: int | None = None,
        alloc_new: int | None = None, gpu_gb: float | None = None,
        on_batch: Callable[[], None] | None = None, models_cache: dict | None = None,
        native_chat: str | None = None, native_sink: int = 0, native_window: int = 0,
        mapper_files: dict[str, str] | None = None, items_from: int = 0) -> dict[str, float]:
    """Generate every arm on the first ``examples`` items: only items WITHOUT a row in the arm's result file are
    generated and appended (existing rows are never rewritten). ``batch`` = the number of slots of :func:`generate`
    (``"auto"``: :func:`auto_batch` from the benchmark's FULL item set). ``retry_oob_from=N``: first the items still
    missing a first pass at ``max_new=N``, then ONLY the items whose first-pass outcome was ``out_of_budget`` are re-run
    at a per-item budget of ``min(max_new, CONTEXT_CAP - prompt tokens)``, stored as a separate result set (settings
    ``retry_of_max_new``); the reported result per item is :func:`merge_retry`. Native arms (B/A/Bq/Aq) are keyed by
    model, not pair. ``on_batch`` is called after every flush of new rows (e.g. to refresh a table).
    ``native_sink=S`` (1018 diagnostic, transfer arms only): the first S prefix positions of the bridged cache are the
    decode model's own K/V (:func:`kvt.arm.with_native_sink`); own result set (settings ``native_sink``).
    ``native_window=W``: A maps the context before its final W tokens, then B processes those W tokens natively before
    the question.  Explicit mapper paths are supplied through ``mapper_files`` and are keyed by artifact digest.
    ``items_from=N``: only items ``[N, examples)`` (same fixed order; not part of the result key)."""
    import torch

    from . import arm as arm_mod
    from . import store
    from .evaluate_benchmark import _LAMBDA, _STANDARDIZE
    from .mapper import load_mapper_artifact
    from .registry import CUSTOM_LOADERS, load_model, load_tokenizer
    from .modeling import QwenRotaryAdapter

    bench = REASON_BENCHES[bench_name]
    all_items = bench.load()
    items = all_items[items_from:examples]
    by_id = {it.id: it for it in items}
    max_new = max_new or bench.max_new
    if retry_oob_from is not None and retry_oob_from >= max_new:
        raise SystemExit(f"--retry-oob-from {retry_oob_from} must be below --max-new {max_new}")
    models: dict[str, Any] = models_cache if models_cache is not None else {}  # shared across seeds (main --seeds)
    flush_every = float(os.environ.get("KVT_FLUSH_EVERY_S", "60"))

    mapper_files = mapper_files or {}

    def model(name: str) -> tuple[Any, Any, Any]:
        """``name`` = a registry model, "<model>+lora:<file>" = that model with a kvt/reason_sft.py LoRA merged in, or
        "<model>+sft:<name>" = that model with the weights of a kvt/sft_small.py checkpoint."""
        if name not in models:
            base_name, _, lora = name.partition("+lora:")
            base_name, _, sft = base_name.partition("+sft:")
            model_device = device
            if base_name == prefill.split("+")[0]:
                model_device = os.environ.get("KVT_QWEN_SOURCE_DEVICE", model_device)
            if base_name == decode.split("+")[0]:
                model_device = os.environ.get("KVT_QWEN_TARGET_DEVICE", model_device)
            b = load_model(base_name, device=model_device, dtype=dtype)
            m = b.model.eval()
            if lora:
                from .reason_sft import merge_lora

                merge_lora(m, reason_mapper_path(lora).with_suffix(".lora.safetensors"))
            if sft:
                from .sft_small import load_into

                load_into(m, sft)
            from .qwen35 import is_qwen35_model

            models[name] = (m, b.tokenizer, None if is_qwen35_model(m) else QwenRotaryAdapter(m))
        return models[name]

    def peak_gb() -> float:
        return torch.cuda.max_memory_allocated(torch.device(device)) / 1e9 if torch.cuda.is_available() else 0.0

    gpu_bytes = gpu_gb * 1e9 if gpu_gb else float(torch.cuda.get_device_properties(torch.device(device)).total_memory)
    summary = {}
    for arm in sorted(arms, key=_arm_rank):
        cfg = arm.split("@", 1)[1] if arm.startswith("A->B@") else None
        gen_name = decode if arm in ("B", "Bq") or cfg else prefill
        if arm.startswith("A@lora:"):  # CONTROL: A itself fine-tuned (kvt/reason_sft.py), generating alone
            gen_name = f"{prefill}+lora:{arm[len('A@lora:'):]}"
        sft_digest = None
        if arm.startswith("A@sft:"):  # A fine-tuned by kvt/sft_small.py (1015), generating alone
            from .sft_small import read_record

            srec = read_record(arm[len("A@sft:"):])
            if srec["base"] != prefill:
                raise SystemExit(f"{arm}: fine-tuned from {srec['base']}, not --prefill {prefill}")
            gen_name, sft_digest = f"{prefill}+sft:{arm[len('A@sft:'):]}", srec["digest"]
        native = arm in NATIVE_ARMS
        tok_only = load_tokenizer(gen_name.split("+")[0])
        if cfg:  # the source prefills the generating model's token ids: one vocabulary, one markup
            src_tok = load_tokenizer(prefill.split("+")[0])
            if not _same_vocab(tok_only, src_tok):
                raise SystemExit(f"{arm}: {prefill} and {decode} tokenizers differ; kvt.reason needs one vocabulary")
            chat = run_chat([prefill, decode], [tok_only, src_tok])
        else:
            chat = run_chat([gen_name], [tok_only])
        run_fmt = chat  # the run's (receiver) markup; a native arm may be served its model's own template instead
        if native_chat and native:  # e.g. GLM-4.7-Flash natives in its own template (kvt.chat.NATIVE_OVERRIDES)
            from .chat import NATIVE_OVERRIDES

            if native_chat not in NATIVE_OVERRIDES.get(chat.family, ()):
                raise SystemExit(f"--native-chat {native_chat}: not an override of the {chat.family} format "
                                 f"(allowed: {NATIVE_OVERRIDES.get(chat.family, ())})")
            chat = FORMATS[native_chat]
        settings = {"bench": bench_name, "arm": arm, "version": REASON_VERSION, "sampling": SAMPLING, "seed": seed,
                    "max_new": max_new}
        if chat is not QWEN3:  # non-Qwen family (1018): its own key; Qwen3 keys unchanged
            settings["chat"] = chat.family
        gen_gpus = model_gpus(gen_name)
        if gen_gpus > 1:  # a device_map model (auto_batch budget over its GPUs): recorded in the key
            settings["gpus"] = gen_gpus
        if sft_digest is not None:  # results of a fine-tuned checkpoint are keyed by its weights' digest
            settings["sft_digest"] = sft_digest
        if not bench.thinking:
            settings["thinking"] = False
            settings["sampling"] = SAMPLING_NOTHINK
        if os.environ.get("KVT_SAMPLING_TEMPERATURE"):  # 1015 diagnostic: same seeds, another temperature (own result set)
            settings["sampling"] = {**settings["sampling"], "temperature": float(os.environ["KVT_SAMPLING_TEMPERATURE"])}
        # 1017 PROTOCOL B (KVT_REASON_TRANSFER_SPLIT=full): a transfer arm's source prefills the WHOLE prompt (question,
        # chat header and tail included) except its last token; B runs that token and generates. Own result set.
        full_split = bool(cfg) and os.environ.get("KVT_REASON_TRANSFER_SPLIT", "ctx") == "full"
        if full_split:
            settings["transfer_split"] = "full"
        if cfg and key_renorm:  # transfer arms only: re-impose B's key RMS-norm invariant on mapped keys
            settings["key_renorm"] = True
        if cfg and native_sink:  # 1018 diagnostic: B computes the first native_sink prefix positions itself
            if full_split:
                raise SystemExit("--native-sink: ctx split only (KVT_REASON_TRANSFER_SPLIT=full is not supported)")
            settings["native_sink"] = int(native_sink)
        if cfg and native_window:
            if full_split:
                raise SystemExit("--native-window: ctx split only (KVT_REASON_TRANSFER_SPLIT=full is not supported)")
            settings["native_window"] = int(native_window)
        if cfg and os.environ.get("KVT_MAP_FP32") == "1":  # diagnostic: map applied in fp32 (kvt.arm.bridge_cache)
            settings["map_fp32"] = True
        if cfg and os.environ.get("KVT_MAP_FUSED") == "1":  # fused map apply (kvt/map_fused.py): own result set
            settings["map_fused"] = True
        if cfg and CUSTOM_LOADERS.get(prefill.split("+")[0]) == "glm5":
            # the GLM-5 bridge (kvt/glm5_map.py) has none of these knobs (map_fp32 it does read): refuse them rather
            # than record them
            ignored = [k for k in ("key_renorm", "map_fused", "native_sink") if settings.get(k)]
            if ignored:
                raise SystemExit(f"{arm}: {ignored} have no effect on the GLM-5 bridge; unset them")
        artifact = None
        if cfg and cfg.startswith("artifact:"):
            if arm not in mapper_files:
                raise SystemExit(f"{arm}: explicit mapper path was not supplied")
            fpath = Path(mapper_files[arm]).expanduser().resolve()
            try:
                from .qwen35_map import load as load_qwen35_map

                artifact = load_qwen35_map(fpath, device="cpu")
            except ValueError:
                artifact = load_mapper_artifact(str(fpath), device=device)
            settings["mapper_path"] = str(fpath)
            settings["mapper_digest"] = artifact.digest()
        elif cfg and cfg.startswith("file:"):  # a mapper file from the reasoning store (kvt/reason_distill.py)
            fpath = reason_mapper_path(cfg[len("file:"):])
            artifact = load_mapper_artifact(str(fpath), device=device)
            settings["mapper_digest"] = artifact.digest()
            if artifact.metadata.get("key_renorm") == "1":  # trained with B's key norm re-imposed -> apply it here too
                settings["key_renorm"] = True
            if artifact.metadata.get("prefill_lora"):  # map trained jointly with a LoRA on A: A prefills with it
                settings["prefill_lora"] = artifact.metadata["prefill_lora"]
        elif cfg:
            method, _preset, spec = resolve_cfg(cfg)
            rec = store.find(prefill, decode, lam=_LAMBDA, stride=spec.capture_stride, standardize=_STANDARDIZE,
                             calib_key=store.slot_key(prefill, decode, spec), method=method, k=None)
            if rec is None:
                raise SystemExit(f"no stored mapper for {cfg} ({prefill}->{decode}); fit it first")
            settings["mapper_digest"] = rec.digest
            artifact = load_mapper_artifact(rec.path, device=device)
        prefill_name = (prefill + (f"+lora:{settings['prefill_lora']}" if settings.get("prefill_lora") else "")
                        if cfg else None)
        # only this arm's models stay resident (the auto batch size assumes exactly these)
        for name in [n for n in models if n not in {gen_name, prefill_name}]:
            _COMPILED.pop(id(models.pop(name)[0]), None)  # the compiled forward would keep the model alive
        torch.cuda.empty_cache()

        with_ctx = arm not in ("Bq", "Aq")
        pad_all = max(len(build_ids(tok_only, it, with_context=with_ctx, thinking=bench.thinking, chat=chat)[0])
                      for it in all_items)

        def batch_for(mx: int) -> int:
            if batch == "auto":
                return auto_batch(gen_name, prefill_name, pad_to=pad_all, max_new=mx, gpu_bytes=gpu_bytes,
                                  gen_gpus=gen_gpus)
            return int(batch)

        def path_for(st: dict[str, Any]) -> tuple[Path, dict[str, Any], int]:
            nb = batch_for(st["max_new"])
            if native:
                ns = {**native_settings(st, model=gen_name), "batch": nb}
                return native_results_path(bench_name, gen_name, ns), ns, nb
            return results_path(bench_name, prefill, decode, arm, st), st, nb

        first_settings = {**settings, "max_new": retry_oob_from} if retry_oob_from is not None else settings
        first_path, first_key, first_nb = path_for(first_settings)
        if native and not first_path.exists():  # keep the former pair-keyed native results readable
            legacy = results_path(bench_name, prefill, decode, arm, first_settings)
            if legacy.exists() and first_nb == 16:  # the former default batch (not recorded in the old settings)
                first_path.parent.mkdir(parents=True, exist_ok=True)
                rows = [ln for ln in legacy.read_text().splitlines() if ln and "id" in json.loads(ln)]
                first_path.write_text("\n".join([json.dumps({"settings": first_key, "migrated_from": str(legacy)})]
                                                 + rows) + "\n")
                print(f"[reason] migrated {len(rows)} native rows {legacy} -> {first_path}", flush=True)

        prefix: dict[str, Any] = {}  # ONE document's prefix cache at a time: {"ids": prefix token ids, "cache": ...}

        def start(ids: list[int], split: int) -> tuple[Any, Any]:
            """(next-token logits, legacy cache) of a prompt: the context prefix [:split] is prefilled (A + bridge for a
            transfer arm, the generating model for a native) once per document; the question tail runs on top of it."""
            gm, _, trope = model(gen_name)
            if prefix.get("ids") != ids[:split]:
                prefix.clear()  # free the previous document's cache before computing this one
                t = torch.tensor([ids[:split]], dtype=torch.long)
                if cfg:
                    pm, _, srope = model(prefill_name)
                    c = arm_mod.bridged_prefix_with_native_window(
                        pm, gm, artifact, t, window=int(settings.get("native_window", 0)), bridge="mapped",
                        source_rope=srope, target_rope=trope, key_renorm=bool(settings.get("key_renorm")),
                    )
                    if settings.get("native_sink"):
                        c = arm_mod.with_native_sink(gm, c, t, settings["native_sink"])
                else:
                    c = arm_mod.native_prefix_cache(gm, t)
                prefix.update(ids=ids[:split], cache=c)
            res = arm_mod.run_on_prefix(gm, torch.tensor([ids[split:]], dtype=torch.long), prefix["cache"])
            return res.logits[0], res.cache

        def phase(path: Path, key: dict[str, Any], nb: int, todo: list[ReasonItem], mx: int,
                  budget: Callable[[list[int]], int], salt: str) -> None:
            """Generate ``todo`` at budgets ``budget(prompt ids)`` (<= ``mx``) and append one row per item to ``path``."""
            # never more slots than items: every step reads every slot's whole cache (the key keeps ``nb``)
            slots = max(1, min(nb, len(todo)))
            print(f"[reason] {bench_name} {arm}: slots {slots} (batch {nb}), {len(todo)} to run -> {path}", flush=True)
            if not todo:
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text(json.dumps({"settings": key, "batch": nb, "sampler": SAMPLER}) + "\n")
            gm, tok, _ = model(gen_name)
            from .decode import layer_devices

            placed = len(set(layer_devices(gm))) or 1
            if placed != gen_gpus:  # the key / batch assume model_gpus(gen_name) GPUs
                raise SystemExit(f"{gen_name}: layers on {placed} devices, but model_gpus = {gen_gpus} "
                                 f"(set KVT_MODEL_GPUS or fix the device_map)")
            if run_chat([gen_name], [tok]) is not run_fmt:
                raise SystemExit(f"{gen_name}: loaded tokenizer is not the {chat.family} format of this run")
            stop = chat.stop_ids(tok)  # Qwen3: {<|im_end|>, <|endoftext|>} (its eos is <|im_end|>)
            prepared = _by_document([(it, *((lambda ids_, sp_: (ids_, len(ids_) - 1 if full_split else sp_))(
                *build_ids(tok, it, with_context=with_ctx, thinking=bench.thinking, chat=chat)))) for it in todo])
            pending: list[dict] = []
            last = [time.time()]

            def flush() -> None:
                if pending:
                    with path.open("a") as f:
                        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in pending)
                    pending.clear()
                    if on_batch is not None:
                        on_batch()
                last[0] = time.time()

            def done(job: GenJob, g: list[int], fin: bool) -> None:
                it, ids, split = job.key
                text = tok.decode(g, skip_special_tokens=False)
                pred = bench.extract(final_part(text, chat)) if fin else None
                think = text.find(chat.think_close) if chat.think_close else -1
                row = {"id": it.id, "arm": arm, "pred": pred, "gold": it.answer,
                       "correct": bool(fin and bench.check(pred, it)), "finished": fin,
                       "score": (float(bench.score(final_part(text, chat), it)) if bench.score is not None else None),
                       "looped": (not fin) and is_looping(g),
                       "gen_tokens": len(g), "think_closed": think >= 0,
                       "think_tokens": (len(tok.encode(text[:think], add_special_tokens=False)) if think >= 0
                                        else len(g) if chat.think_close else 0),
                       "prompt_tokens": len(ids), "context_tokens": split if with_ctx else 0,
                       "text": text, "sampler": SAMPLER}
                if "retry_of_max_new" in key:
                    row["max_new"] = job.budget
                if os.environ.get("KVT_REASON_SAVE_IDS") == "1":  # 1015 SFT targets: the generated token ids
                    row["gen_ids"] = [int(x) for x in g]  # (stop token included when finished); not in the key
                row["outcome"] = outcome(row)
                row["correct"] = row["outcome"] == "correct"
                pending.append(row)
                if time.time() - last[0] >= flush_every:
                    flush()

            jobs = (GenJob(key=(it, ids, split), seed=item_seed(seed, it.id, salt), length=len(ids),
                           budget=budget(ids), start=lambda ids=ids, split=split: start(ids, split))
                    for it, ids, split in prepared)
            try:
                st = generate(gm, jobs, slots=slots, cache_len=cache_len(pad_all, max(mx, alloc_new or 0)), stop_ids=stop,
                              on_done=done, compiled=compiled,
                              sampling=(settings["sampling"] if os.environ.get("KVT_SAMPLING_TEMPERATURE")
                                        else None if bench.thinking else SAMPLING_NOTHINK),
                              label=f"{bench_name} {arm}")
            finally:
                flush()
                prefix.clear()
            decode_s = st["wall_s"] - st["prefill_s"]
            print(f"[reason] {bench_name} {arm}: {st['jobs']} items in {st['wall_s']:.0f}s ({st['prefill_s']:.0f}s "
                  f"prefill), {st['steps']} steps, {1000 * decode_s / max(st['steps'], 1):.1f} ms/step, rows live "
                  f"{st['live_row_steps'] / max(st['steps'] * slots, 1):.2f}, {st['live_row_steps'] / max(decode_s, 1e-9):.0f}"
                  f" tok/s, cache {st['cache_len']}, peak {peak_gb():.1f} GB", flush=True)
            torch.cuda.empty_cache()

        have = read_results(first_path)
        first_mx = retry_oob_from if retry_oob_from is not None else max_new
        phase(first_path, first_key, first_nb, [it for it in items if it.id not in have], first_mx,
              lambda ids: first_mx, "")
        first = read_results(first_path, bench, by_id)
        if retry_oob_from is None:
            rows = [first[it.id] for it in items if it.id in first]
            summary[arm] = _print_rows(bench, bench_name, arm, rows)
        else:
            retry_settings = {**settings, "retry_of_max_new": retry_oob_from, "context_cap": CONTEXT_CAP}
            path, key, nb = path_for(retry_settings)
            have = read_results(path)
            todo = [it for it in items if first.get(it.id, {}).get("outcome") == "out_of_budget" and it.id not in have]
            # the retry draws from its own stream per item (salt): an independent sample at the larger budget
            phase(path, key, nb, todo, max_new, lambda ids: min(max_new, CONTEXT_CAP - len(ids)),
                  f"retry_of_max_new={retry_oob_from}")
            res = read_results(path, bench, by_id)
            _print_rows(bench, bench_name, arm, [first[it.id] for it in items if it.id in first],
                        f" [first pass, max_new {retry_oob_from}]")
            merged = merge_retry({i: r for i, r in first.items() if i in by_id}, res)
            rows = [merged[it.id] for it in items if it.id in merged]
            summary[arm] = _print_rows(bench, bench_name, arm, rows, f" [after retry, max_new {max_new}]")
        for r in rows[:show]:  # eyeball the outputs (sanity check)
            print(f"  --- {r['id']} gold={r['gold']!r} pred={r['pred']!r} correct={r['correct']} "
                  f"gen={r['gen_tokens']}\n  {final_part(r['text'], chat)[-400:]!r}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    import importlib

    importlib.import_module("kvt.reason_benches")  # registers into kvt.reason (NOT this __main__ copy)
    mod = importlib.import_module("kvt.reason")

    ap = argparse.ArgumentParser(prog="python -m kvt.reason")
    ap.add_argument("--bench", required=True, choices=sorted(mod.REASON_BENCHES))
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--arms", nargs="*", default=[], help="B A Bq Aq")
    ap.add_argument("--cfg", nargs="*", default=[], help="mapper configs (legacy id or rc-<hash>) -> A->B@<cfg> arms")
    ap.add_argument("--mapper-file", action="append", default=[],
                    help="explicit mapper artifact path; repeat for multiple mapped arms")
    ap.add_argument("--examples", type=int, required=True)
    ap.add_argument("--batch", default="16",
                    help="generation slots: int, or 'auto' (kvt.reason.auto_batch: per model + benchmark)")
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--retry-oob-from", type=int, default=None,
                    help="first pass at this max_new (items still missing one), then re-run only the items that were "
                         "out_of_budget at --max-new (capped by the 32k context); stored separately, merged per item")
    ap.add_argument("--alloc-new", type=int, default=None,
                    help="size the cache for this many new tokens (>= --max-new): same shapes as a run at that "
                         "budget, stopping at --max-new (training traces)")
    ap.add_argument("--gpu-gb", type=float, default=None, help="GPU size assumed by --batch auto (default: device)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="several sampling seeds in one process (models loaded once); each seed = its own result set")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-compile", action="store_true", help="eager per-token forward (no CUDA graphs)")
    ap.add_argument("--key-renorm", action="store_true", help="transfer arms: re-impose B's k_norm invariant (arm.renorm_keys)")
    ap.add_argument("--native-chat", default=None,
                    help="native arms in their model's OWN chat template (kvt.chat.NATIVE_OVERRIDES, e.g. glm4_flash "
                         "for GLM-4.7-Flash natives of the GLM-5 pair); own result key")
    ap.add_argument("--native-sink", type=int, default=0,
                    help="transfer arms: B computes the first S prefix positions natively (attention sink; 1018 "
                         "diagnostic); own result key")
    ap.add_argument("--native-window", type=int, default=0,
                    help="transfer arms: map the context before its final W tokens, then replay those W tokens "
                         "natively on B; own result key")
    ap.add_argument("--items-from", type=int, default=0,
                    help="run only items [N, --examples) of the fixed item order (not part of the result key)")
    a = ap.parse_args(argv)
    explicit = {mod.explicit_mapper_arm(path): str(Path(path).expanduser().resolve()) for path in a.mapper_file}
    arms = a.arms + [f"A->B@{c}" for c in a.cfg] + list(explicit)
    batch = a.batch if a.batch == "auto" else int(a.batch)
    cache: dict = {}
    for seed in (a.seeds or [a.seed]):
        print(json.dumps(mod.run(a.bench, a.prefill, a.decode, arms, examples=a.examples, batch=batch,
                                 max_new=a.max_new, seed=seed, device=a.device, compiled=not a.no_compile,
                                 key_renorm=a.key_renorm, retry_oob_from=a.retry_oob_from, alloc_new=a.alloc_new,
                                 gpu_gb=a.gpu_gb, models_cache=cache, native_chat=a.native_chat,
                                 native_sink=a.native_sink, native_window=a.native_window,
                                 mapper_files=explicit, items_from=a.items_from)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
