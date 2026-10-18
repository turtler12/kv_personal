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

HEAD = "<|im_start|>user\n"
TAIL = "<|im_end|>\n<|im_start|>assistant\n"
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

def final_part(text: str) -> str:
    """The text after the LAST </think> (the visible answer); the whole text if thinking never closed."""
    i = text.rfind("</think>")
    out = text[i + len("</think>"):] if i >= 0 else text
    for special in ("<|im_end|>", "<|endoftext|>"):  # stored text keeps the stop token; never part of the answer
        out = out.replace(special, "")
    return out


def think_answer(text: str) -> str | None:
    """Thinking-on generation -> the visible answer after the LAST </think> (:func:`final_part`); None when thinking
    never closed (no answer). The post-think scorers of ``deveval_think`` / ``bcb_think`` read code only from this."""
    return final_part(text) if "</think>" in text else None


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

NO_THINK = "<think>\n\n</think>\n\n"  # Qwen3 chat template with enable_thinking=False appends this to the prompt


def build_ids(tok: Any, item: ReasonItem, *, with_context: bool = True, thinking: bool = True) -> tuple[list[int], int]:
    """(token ids, split) -- split = number of leading tokens that belong to the context span (A prefills them)."""
    # no question (chat_arena: context = the whole user turn) -> the user turn VERBATIM = the exact Qwen3 chat template;
    # otherwise context and question are joined by a blank line
    ctx = (item.context.strip() + "\n\n" if item.question.strip() else item.context) if with_context else ""
    first = HEAD + ctx
    a = tok.encode(first, add_special_tokens=False)
    b = tok.encode(item.question.strip() + TAIL + ("" if thinking else NO_THINK), add_special_tokens=False)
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
    if id(model) not in _COMPILED:
        import torch
        import torch._dynamo

        # one graph per (model, slots, cache length); several arms / budgets in one process share the forward's code
        # object, so keep dynamo from falling back to eager after its default 8 recompiles
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
        _COMPILED[id(model)] = torch.compile(model.forward, mode="reduce-overhead", fullgraph=True)
    return _COMPILED[id(model)]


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
    ``on_done(job, tokens, finished)`` is called as each job ends (finished = stopped on a stop token)."""
    import gc

    import torch
    from transformers import StaticCache

    gc.collect()  # the previous cache is only freed by the cyclic GC (else two caches -> OOM on long prompts)
    jobs = iter(jobs)
    cache = StaticCache(config=model.config, max_cache_len=cache_len)
    dev = next(model.parameters()).device
    rows: list[_Row | None] = [None] * slots
    feed, pos = [0] * slots, [0] * slots  # next input token / its position per row (idle rows: 0)
    mask = torch.ones(slots, 1, 1, cache_len, dtype=torch.bool, device=dev)  # idle rows see everything (finite)
    _register_gqa()
    prev_impl = model.config._attn_implementation
    step_fn = _step_fn(model, compiled)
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
                for layer in cache.layers:
                    k0 = c[0][0]
                    layer.lazy_initialization(torch.empty((slots, k0.shape[1], 0, k0.shape[3]), dtype=k0.dtype,
                                                          device=dev))
            idx = torch.arange(step - n, step, device=dev) % cache_len
            for layer, (k, v) in zip(cache.layers, c):
                layer.keys[b].index_copy_(1, idx, k[0].to(dev))
                layer.values[b].index_copy_(1, idx, v[0].to(dev))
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
AUTO_BATCH_MAX = 32
from .registry import DUAL as _DUAL  # noqa: E402

for _dual, (_big, _small) in _DUAL.items():  # kvt/fusion.py dual-prefill sources
    MODEL_BYTES[_dual] = MODEL_BYTES[_big] + MODEL_BYTES[_small]
    KV_BYTES_PER_TOKEN[_dual] = KV_BYTES_PER_TOKEN[_big] + KV_BYTES_PER_TOKEN[_small]


def auto_batch(gen: str, prefill: str | None, *, pad_to: int, max_new: int, gpu_bytes: float) -> int:
    """Largest batch (<= AUTO_BATCH_MAX) whose StaticCache [batch x (pad_to + max_new)] fits in 92% of the GPU beside
    the weights of the models the arm keeps loaded (``gen``, plus ``prefill`` for a transfer arm) and a reserve for
    ONE row's prefill/bridge: 8 GB + 3 x that row's prefix cache on ``gen`` (+ 1 x its source cache on ``prefill``)."""
    base = lambda m: m.split("+")[0]  # noqa: E731  ("<model>+lora:<file>" -> model)
    kv = KV_BYTES_PER_TOKEN[base(gen)]
    weights = MODEL_BYTES[base(gen)] + (MODEL_BYTES[base(prefill)] if prefill else 0.0)
    reserve = 8e9 + 3 * kv * pad_to + (KV_BYTES_PER_TOKEN[base(prefill)] * pad_to if prefill else 0)
    room = 0.92 * gpu_bytes - weights - reserve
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
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "id" in r:
            if bench is not None and items is not None and r["id"] in items:
                pred = bench.extract(final_part(r["text"])) if r["finished"] else None
                r = {**r, "pred": pred, "correct": bool(r["finished"] and bench.check(pred, items[r["id"]]))}
                if bench.score is not None:
                    r["score"] = float(bench.score(final_part(r["text"]), items[r["id"]]))
            r["outcome"] = outcome(r)
            r["correct"] = r["outcome"] == "correct"
            out[r["id"]] = r
    return out


def reason_mapper_path(name: str) -> Path:
    """Mappers trained for reasoning (kvt/reason_distill.py) live outside the campaign store, with a .json record."""
    root = Path(os.environ.get("KVT_REASON_MAPPER_ROOT",
                               Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "reason_mappers"))
    return root / f"{name}.safetensors"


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


def run(bench_name: str, prefill: str, decode: str, arms: list[str], *, examples: int, batch: int | str,
        max_new: int | None, seed: int, device: str = "cuda:0", dtype: str = "bfloat16",
        show: int = 2, compiled: bool = True, key_renorm: bool = False, retry_oob_from: int | None = None,
        alloc_new: int | None = None, gpu_gb: float | None = None,
        on_batch: Callable[[], None] | None = None, models_cache: dict | None = None) -> dict[str, float]:
    """Generate every arm on the first ``examples`` items: only items WITHOUT a row in the arm's result file are
    generated and appended (existing rows are never rewritten). ``batch`` = the number of slots of :func:`generate`
    (``"auto"``: :func:`auto_batch` from the benchmark's FULL item set). ``retry_oob_from=N``: first the items still
    missing a first pass at ``max_new=N``, then ONLY the items whose first-pass outcome was ``out_of_budget`` are re-run
    at a per-item budget of ``min(max_new, CONTEXT_CAP - prompt tokens)``, stored as a separate result set (settings
    ``retry_of_max_new``); the reported result per item is :func:`merge_retry`. Native arms (B/A/Bq/Aq) are keyed by
    model, not pair. ``on_batch`` is called after every flush of new rows (e.g. to refresh a table)."""
    import torch

    from . import arm as arm_mod
    from . import store
    from .evaluate_benchmark import _LAMBDA, _STANDARDIZE
    from .mapper import load_mapper_artifact
    from .registry import load_model, load_tokenizer
    from .modeling import QwenRotaryAdapter

    bench = REASON_BENCHES[bench_name]
    all_items = bench.load()
    items = all_items[:examples]
    by_id = {it.id: it for it in items}
    max_new = max_new or bench.max_new
    if retry_oob_from is not None and retry_oob_from >= max_new:
        raise SystemExit(f"--retry-oob-from {retry_oob_from} must be below --max-new {max_new}")
    models: dict[str, Any] = models_cache if models_cache is not None else {}  # shared across seeds (main --seeds)
    flush_every = float(os.environ.get("KVT_FLUSH_EVERY_S", "60"))

    def model(name: str) -> tuple[Any, Any, Any]:
        """``name`` = a registry model, "<model>+lora:<file>" = that model with a kvt/reason_sft.py LoRA merged in, or
        "<model>+sft:<name>" = that model with the weights of a kvt/sft_small.py checkpoint."""
        if name not in models:
            base_name, _, lora = name.partition("+lora:")
            base_name, _, sft = base_name.partition("+sft:")
            b = load_model(base_name, device=device, dtype=dtype)
            m = b.model.eval()
            if lora:
                from .reason_sft import merge_lora

                merge_lora(m, reason_mapper_path(lora).with_suffix(".lora.safetensors"))
            if sft:
                from .sft_small import load_into

                load_into(m, sft)
            models[name] = (m, b.tokenizer, QwenRotaryAdapter(m))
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
        settings = {"bench": bench_name, "arm": arm, "version": REASON_VERSION, "sampling": SAMPLING, "seed": seed,
                    "max_new": max_new}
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
        if cfg and os.environ.get("KVT_MAP_FP32") == "1":  # diagnostic: map applied in fp32 (kvt.arm.bridge_cache)
            settings["map_fp32"] = True
        if cfg and os.environ.get("KVT_MAP_FUSED") == "1":  # fused map apply (kvt/map_fused.py): own result set
            settings["map_fused"] = True
        artifact = None
        if cfg and cfg.startswith("file:"):  # a mapper file from the reasoning store (kvt/reason_distill.py)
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
                             calib_key=spec.key(), method=method, k=None)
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

        tok_only = load_tokenizer(gen_name.split("+")[0])
        with_ctx = arm not in ("Bq", "Aq")
        pad_all = max(len(build_ids(tok_only, it, with_context=with_ctx, thinking=bench.thinking)[0])
                      for it in all_items)

        def batch_for(mx: int) -> int:
            if batch == "auto":
                return auto_batch(gen_name, prefill_name, pad_to=pad_all, max_new=mx, gpu_bytes=gpu_bytes)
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
                    c = arm_mod.bridged_prefix_cache(pm, gm, artifact, t, bridge="mapped", source_rope=srope,
                                                     target_rope=trope, key_renorm=bool(settings.get("key_renorm")))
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
            stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
            prepared = _by_document([(it, *((lambda ids_, sp_: (ids_, len(ids_) - 1 if full_split else sp_))(
                *build_ids(tok, it, with_context=with_ctx, thinking=bench.thinking)))) for it in todo])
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
                pred = bench.extract(final_part(text)) if fin else None
                think = text.find("</think>")
                row = {"id": it.id, "arm": arm, "pred": pred, "gold": it.answer,
                       "correct": bool(fin and bench.check(pred, it)), "finished": fin,
                       "score": (float(bench.score(final_part(text), it)) if bench.score is not None else None),
                       "looped": (not fin) and is_looping(g),
                       "gen_tokens": len(g), "think_closed": think >= 0,
                       "think_tokens": len(tok.encode(text[:think], add_special_tokens=False)) if think >= 0 else len(g),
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
                  f"gen={r['gen_tokens']}\n  {final_part(r['text'])[-400:]!r}", flush=True)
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
    a = ap.parse_args(argv)
    arms = a.arms + [f"A->B@{c}" for c in a.cfg]
    batch = a.batch if a.batch == "auto" else int(a.batch)
    cache: dict = {}
    for seed in (a.seeds or [a.seed]):
        print(json.dumps(mod.run(a.bench, a.prefill, a.decode, arms, examples=a.examples, batch=batch,
                                 max_new=a.max_new, seed=seed, device=a.device, compiled=not a.no_compile,
                                 key_renorm=a.key_renorm, retry_oob_from=a.retry_oob_from, alloc_new=a.alloc_new,
                                 gpu_gb=a.gpu_gb, models_cache=cache)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
