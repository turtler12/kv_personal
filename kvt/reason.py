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

Generation: sampled (Qwen3's recommended thinking settings: temperature 0.6, top-p 0.95, top-k 20; greedy decoding
loops in thinking mode), seeded, batched with per-row positions over left-padded caches in ONE preallocated
StaticCache (written once, one slot per step), the per-token forward CUDA-graph compiled (``--no-compile`` for eager;
greedy outputs match the eager decoder token for token, compiled up to bf16 kernel numerics). A row stops at <|im_end|> / <|endoftext|> or after ``max_new`` tokens (then ``finished`` = False), or early when it
LOOPS (``is_looping``: the tail is one 4-256-token block repeated >= 3x; checked every 256 tokens; ``looped`` = True,
scored wrong). Loops are a diagnostic of a damaged cache only -- never a training signal.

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



def _sample(logits: Any, gen: Any, sampling: dict | None = None) -> Any:
    import torch

    sp = sampling or SAMPLING
    x = logits.float() / sp["temperature"]
    top = torch.topk(x, sp["top_k"], dim=-1)
    probs = torch.softmax(top.values, dim=-1)
    sorted_p, order = torch.sort(probs, dim=-1, descending=True)
    keep = torch.cumsum(sorted_p, dim=-1) - sorted_p < sp["top_p"]
    sorted_p = sorted_p * keep
    pick = torch.multinomial(sorted_p / sorted_p.sum(-1, keepdim=True), 1, generator=gen)
    return top.indices.gather(-1, order.gather(-1, pick))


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
    model. Shapes are static (fixed batch, fixed cache length, full-length mask), so it compiles once per shape."""
    if not compiled:
        return model.forward
    if id(model) not in _COMPILED:
        import torch

        _COMPILED[id(model)] = torch.compile(model.forward, mode="reduce-overhead", fullgraph=True)
    return _COMPILED[id(model)]


def generate_batch(model: Any, starts: list[Any], *, max_new: int | list[int], stop_ids: set[int],
                   seed: int, greedy: bool = False, prefix_len: int | None = None,
                   compiled: bool = False, sampling: dict | None = None,
                   lengths: list[int] | None = None, alloc_new: int | None = None) -> list[tuple[list[int], bool]]:
    """Decode every (next-token logits, legacy cache) start in one batch -> [(generated ids, finished)].

    One preallocated StaticCache [batch, heads, max_prefix + max_new, dim]: each row's prefix cache is written once,
    left-padded (the unwritten slots stay zero and are masked), and every step writes one slot in place (a DynamicCache
    re-concatenates the whole cache each step -- tens of GB per step at these batch sizes). Rows keep their own
    positions; finished rows stay in the batch (static shapes) but their tokens are ignored; the loop stops when every
    row has finished.

    ``starts`` items are either (logits, legacy cache) tuples or zero-argument callables returning one; with callables
    (``lengths`` = each row's prefix length, required) every row is produced, copied into its StaticCache slots and
    freed before the next row is prefilled, so at most ONE row's prefix cache lives beside the StaticCache (the former
    construction held every row's prefix cache plus padded per-layer copies). Same cache contents, same tokens.
    ``max_new`` may be a per-row list (a row stops unfinished after its own budget; the cache holds the largest).
    ``alloc_new`` (>= every budget) sizes the StaticCache for that many new tokens instead: same cache/mask shapes
    (and so the same kernels and tokens) as a run with that budget, stopping earlier (e.g. 1,088-token training traces
    equal to the first tokens of a 4,096-token run)."""
    import gc

    import torch
    from transformers import StaticCache

    # The previous call's StaticCache is only freed by the cyclic GC (a reference cycle survives `del cache`): without
    # this collect, the next batch allocates its cache while the old one (38 GiB for 32B x 5 x 31.7k) is still alive
    # -> OOM on the SECOND batch (32B smokes on H200, 2026-10-14). Memory only; tokens unchanged.
    gc.collect()
    nb = len(starts)
    budgets = list(max_new) if isinstance(max_new, list | tuple) else [int(max_new)] * nb
    if len(budgets) != nb or min(budgets) < 1:
        raise ValueError("max_new must be a positive int or one positive budget per row")
    lazy = any(callable(s) for s in starts)
    if lazy and lengths is None:
        raise ValueError("lazily produced starts need their prefix lengths")
    lens = list(lengths) if lengths is not None else [int(c[0][0].shape[2]) for _, c in starts]
    L = max(max(lens), prefix_len or 0)  # prefix_len: one padded length for every batch
    span = max(max(budgets), alloc_new or 0)
    cache = StaticCache(config=model.config, max_cache_len=L + span)
    first: list[Any] = []
    dev = None
    for b in range(nb):
        lg, c = starts[b]() if callable(starts[b]) else starts[b]
        n = int(c[0][0].shape[2])
        if n != lens[b]:
            raise ValueError(f"row {b}: prefix cache has {n} positions, expected {lens[b]}")
        if dev is None:
            dev = lg.device
            for li, layer in enumerate(cache.layers):
                k0 = c[li][0]
                layer.lazy_initialization(torch.empty((nb, k0.shape[1], 0, k0.shape[3]), dtype=k0.dtype, device=dev))
        for li, (k, v) in enumerate(c):
            cache.layers[li].keys[b, :, L - n:L].copy_(k[0].to(dev))
            cache.layers[li].values[b, :, L - n:L].copy_(v[0].to(dev))
        first.append(lg.reshape(-1))
        del lg, c
        if lazy:
            starts[b] = None  # drop the caller's reference too
    mask = torch.zeros(nb, L + span, dtype=torch.long, device=dev)
    for b, n in enumerate(lens):
        mask[b, L - n:L] = 1
    pos = torch.tensor(lens, device=dev)
    _register_gqa()
    prev_impl = model.config._attn_implementation
    model.config._attn_implementation = GQA_IMPL  # decode steps only; prefill keeps the model's own attention
    try:
        return _decode(model, cache, mask, pos, first, L=L, budgets=budgets, stop_ids=stop_ids, seed=seed,
                       greedy=greedy, step_fn=_step_fn(model, compiled), sampling=sampling)
    finally:
        model.config._attn_implementation = prev_impl
        del cache


def _decode(model: Any, cache: Any, mask: Any, pos: Any, first: list, *, L: int, budgets: list[int],
            stop_ids: set[int], seed: int, greedy: bool, step_fn: Any,
            sampling: dict | None = None) -> list[tuple[list[int], bool]]:
    import torch

    dev, nb = mask.device, mask.shape[0]
    max_new = max(budgets)
    gen = torch.Generator(device=dev).manual_seed(seed)
    pick = (lambda lg: lg.float().argmax(-1, keepdim=True)) if greedy else (lambda lg: _sample(lg, gen, sampling))
    tok = pick(torch.stack(first))
    out: list[list[int]] = [[] for _ in range(nb)]
    done = [False] * nb
    live = [True] * nb
    for step in range(max_new):
        for b, t in enumerate(tok[:, 0].tolist()):
            if live[b]:
                out[b].append(t)
                if t in stop_ids:
                    done[b], live[b] = True, False
                elif len(out[b]) >= budgets[b]:
                    live[b] = False
        if (step + 1) % LOOP_CHECK_EVERY == 0:  # stop degenerate rows early (flagged by the caller via is_looping)
            for b in range(nb):
                if live[b] and is_looping(out[b]):
                    live[b] = False
        if not any(live) or step == max_new - 1:
            break
        mask[:, L + step] = 1
        with torch.inference_mode():
            o = step_fn(input_ids=tok, past_key_values=cache, attention_mask=mask,
                        position_ids=pos[:, None], cache_position=torch.tensor([L + step], device=dev), use_cache=True)
        pos = pos + 1
        tok = pick(o.logits[:, -1, :])
    return [(o_, d) for o_, d in zip(out, done)]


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
    8B->32B (as A). The batch size is part of the key (it determines the sampled tokens)."""
    out = {k: v for k, v in settings.items() if k != "arm"}
    out["native"] = NATIVE_ARMS[settings["arm"]]
    out["model"] = model
    return out


def native_results_path(bench: str, model: str, nsettings: dict[str, Any]) -> Path:
    return _reason_root() / bench / "native" / model / f"{nsettings['native']}-{_settings_hash(nsettings)}.jsonl"


# bf16 weight bytes and KV bytes per token (2 x layers x kv_heads x head_dim x 2 B) of the registry models: the
# auto batch size is a deterministic function of (models, benchmark, budget, GPU size) -- never of the momentary free
# memory -- so a benchmark's batch size (part of its sampling RNG stream) is identical for its n=100 and n=500 runs.
MODEL_BYTES = {"0.6B": 1.5e9, "1.7B": 4.1e9, "4B": 8.1e9, "8B": 16.4e9, "14B": 29.6e9, "32B": 65.6e9}
KV_BYTES_PER_TOKEN = {"0.6B": 114688, "1.7B": 114688, "4B": 147456, "8B": 147456, "14B": 163840, "32B": 262144}
AUTO_BATCH_MAX = 32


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


def run(bench_name: str, prefill: str, decode: str, arms: list[str], *, examples: int, batch: int | str,
        max_new: int | None, seed: int, device: str = "cuda:0", dtype: str = "bfloat16",
        show: int = 2, compiled: bool = True, key_renorm: bool = False, retry_oob_from: int | None = None,
        alloc_new: int | None = None, gpu_gb: float | None = None,
        on_batch: Callable[[], None] | None = None) -> dict[str, float]:
    """Generate every arm on the first ``examples`` items (resumable). ``batch="auto"``: :func:`auto_batch` from the
    benchmark's FULL item set (so n=100 and the extension use one batch size). ``retry_oob_from=N``: re-run ONLY the
    items whose outcome at ``max_new=N`` (that run's settings and batch) was ``out_of_budget``, at a per-item budget of
    ``min(max_new, CONTEXT_CAP - prompt tokens)``, stored as a separate result set (settings ``retry_of_max_new``);
    the reported result per item is :func:`merge_retry`. Native arms (B/A/Bq/Aq) are keyed by model, not pair.
    ``on_batch`` is called after every batch's rows are written (e.g. to refresh a table from the stored results)."""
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
    models: dict[str, Any] = {}

    def model(name: str) -> tuple[Any, Any, Any]:
        """``name`` = a registry model, or "<model>+lora:<file>" = that model with a kvt/reason_sft.py LoRA merged in."""
        if name not in models:
            base_name, _, lora = name.partition("+lora:")
            b = load_model(base_name, device=device, dtype=dtype)
            m = b.model.eval()
            if lora:
                from .reason_sft import merge_lora

                merge_lora(m, reason_mapper_path(lora).with_suffix(".lora.safetensors"))
            models[name] = (m, b.tokenizer, QwenRotaryAdapter(m))
        return models[name]

    gpu_bytes = gpu_gb * 1e9 if gpu_gb else float(torch.cuda.get_device_properties(torch.device(device)).total_memory)
    summary = {}
    for arm in arms:
        cfg = arm.split("@", 1)[1] if arm.startswith("A->B@") else None
        gen_name = decode if arm in ("B", "Bq") or cfg else prefill
        if arm.startswith("A@lora:"):  # CONTROL: A itself fine-tuned (kvt/reason_sft.py), generating alone
            gen_name = f"{prefill}+lora:{arm[len('A@lora:'):]}"
        native = arm in NATIVE_ARMS
        settings = {"bench": bench_name, "arm": arm, "version": REASON_VERSION, "sampling": SAMPLING, "seed": seed,
                    "max_new": max_new}
        if not bench.thinking:
            settings["thinking"] = False
            settings["sampling"] = SAMPLING_NOTHINK
        if cfg and key_renorm:  # transfer arms only: re-impose B's key RMS-norm invariant on mapped keys
            settings["key_renorm"] = True
        if cfg and os.environ.get("KVT_MAP_FP32") == "1":  # diagnostic: map applied in fp32 (kvt.arm.bridge_cache)
            settings["map_fp32"] = True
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
            del models[name]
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
        if retry_oob_from is None:
            path, key, nb, budget_cap = first_path, first_key, first_nb, None
            have = read_results(path)
            todo = [it for it in items if it.id not in have]
        else:
            first = read_results(first_path, bench, by_id)
            missing = [it.id for it in items if it.id not in first]
            if missing:
                print(f"[reason] WARNING {arm}: {len(missing)} items have no first-pass result at max_new="
                      f"{retry_oob_from} ({first_path}); they are not retried", flush=True)
            retry_settings = {**settings, "retry_of_max_new": retry_oob_from, "context_cap": CONTEXT_CAP}
            path, key, nb = path_for(retry_settings)
            budget_cap = max_new
            have = read_results(path)
            todo = [it for it in items if first.get(it.id, {}).get("outcome") == "out_of_budget" and it.id not in have]
        print(f"[reason] {bench_name} {arm}: batch {nb}, {len(items) - len(todo)} done/not needed, {len(todo)} to run "
              f"-> {path}", flush=True)
        if todo:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text(json.dumps({"settings": key, "batch": nb}) + "\n")
            else:
                head = json.loads(path.read_text().splitlines()[0])
                if "batch" in head and int(head["batch"]) != nb:
                    raise SystemExit(f"{path} was generated at batch {head['batch']}, this run would use {nb}: the "
                                     "batch size is part of the sampling stream -- rerun with --batch "
                                     f"{head['batch']}")
            gm, tok, trope = model(gen_name)
            stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
            prepared = []
            for it in todo:
                ids, split = build_ids(tok, it, with_context=with_ctx, thinking=bench.thinking)
                prepared.append((it, ids, split))
            # Keep the benchmark's (hashed) item order so a PARTIAL run is an unbiased sample; sort by length only
            # inside windows of 4 batches (less padding) -- a global length sort made partial runs = shortest items.
            win = 4 * nb
            prepared = [x for w in range(0, len(prepared), win) for x in sorted(prepared[w:w + win], key=lambda x: len(x[1]))]
            pad_to = max(len(x[1]) for x in prepared)  # one cache shape for every batch -> one compile
            for b0 in range(0, len(prepared), nb):
                chunk = prepared[b0:b0 + nb]
                t0 = time.time()

                def start(ids: list[int], split: int) -> tuple[Any, Any]:
                    t = torch.tensor([ids], dtype=torch.long)
                    if cfg:
                        pm, _, srope = model(prefill_name)
                        res = arm_mod.run_bridged(pm, gm, artifact, t, bridge="mapped", source_rope=srope,
                                                  target_rope=trope, prefix_len=split,
                                                  key_renorm=bool(settings.get("key_renorm")))
                    else:
                        res = arm_mod.run_native(gm, t)
                    return res.logits[0], res.cache

                starts = [(lambda ids=ids, split=split: start(ids, split)) for _it, ids, split in chunk]
                budgets = ([min(budget_cap, CONTEXT_CAP - len(ids)) for _it, ids, _s in chunk]
                           if budget_cap is not None else max_new)
                gens = generate_batch(gm, starts, max_new=budgets, stop_ids=stop, seed=seed + b0, prefix_len=pad_to,
                                      compiled=compiled, sampling=None if bench.thinking else SAMPLING_NOTHINK,
                                      lengths=[len(ids) for _it, ids, _s in chunk], alloc_new=alloc_new)
                del starts
                with path.open("a") as f:
                    for i, ((it, ids, split), (g, fin)) in enumerate(zip(chunk, gens)):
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
                               "text": text}
                        if budget_cap is not None:
                            row["max_new"] = budgets[i]
                        row["outcome"] = outcome(row)
                        row["correct"] = row["outcome"] == "correct"
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if on_batch is not None:
                    on_batch()
                print(f"[reason] {arm} batch {b0 // nb + 1}/{(len(prepared) + nb - 1) // nb}: "
                      f"{len(chunk)} items, max gen {max(len(g) for g, _ in gens)} tok, {time.time() - t0:.0f}s, "
                      f"peak {torch.cuda.max_memory_allocated(torch.device(device)) / 1e9:.1f} GB", flush=True)
                torch.cuda.empty_cache()
        res = read_results(path, bench, by_id)
        if retry_oob_from is None:
            rows = [res[it.id] for it in items if it.id in res]
            summary[arm] = _print_rows(bench, bench_name, arm, rows)
        else:
            first = read_results(first_path, bench, by_id)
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
    ap.add_argument("--batch", default="16", help="int, or 'auto' (kvt.reason.auto_batch: per model + benchmark)")
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--retry-oob-from", type=int, default=None,
                    help="re-run only the items that were out_of_budget at this max_new, at --max-new (capped by the "
                         "32k context); stored separately and merged per item")
    ap.add_argument("--alloc-new", type=int, default=None,
                    help="size the StaticCache for this many new tokens (>= --max-new): same shapes/tokens as a run "
                         "at that budget, stopping at --max-new (training traces)")
    ap.add_argument("--gpu-gb", type=float, default=None, help="GPU size assumed by --batch auto (default: device)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-compile", action="store_true", help="eager per-token forward (no CUDA graphs)")
    ap.add_argument("--key-renorm", action="store_true", help="transfer arms: re-impose B's k_norm invariant (arm.renorm_keys)")
    a = ap.parse_args(argv)
    arms = a.arms + [f"A->B@{c}" for c in a.cfg]
    batch = a.batch if a.batch == "auto" else int(a.batch)
    print(json.dumps(mod.run(a.bench, a.prefill, a.decode, arms, examples=a.examples, batch=batch,
                             max_new=a.max_new, seed=a.seed, device=a.device, compiled=not a.no_compile,
                             key_renorm=a.key_renorm, retry_oob_from=a.retry_oob_from, alloc_new=a.alloc_new,
                             gpu_gb=a.gpu_gb)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
