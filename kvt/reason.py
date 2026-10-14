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
    first = HEAD + (item.context.strip() + "\n\n" if with_context else "")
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


def generate_batch(model: Any, starts: list[tuple[Any, tuple]], *, max_new: int, stop_ids: set[int],
                   seed: int, greedy: bool = False, prefix_len: int | None = None,
                   compiled: bool = False, sampling: dict | None = None) -> list[tuple[list[int], bool]]:
    """Decode every (next-token logits, legacy cache) start in one batch -> [(generated ids, finished)].

    One preallocated StaticCache [batch, heads, max_prefix + max_new, dim]: the left-padded prefix caches are written
    once and every step writes one slot in place (a DynamicCache re-concatenates the whole cache each step -- tens of
    GB per step at these batch sizes). Rows keep their own positions (left padding is masked out); finished rows stay
    in the batch (static shapes) but their tokens are ignored; the loop stops when every row has finished."""
    import torch
    from transformers import StaticCache

    dev = starts[0][0].device
    lens = [int(c[0][0].shape[2]) for _, c in starts]
    L, nb = max(max(lens), prefix_len or 0), len(starts)  # prefix_len: one padded length for every batch
    cache = StaticCache(config=model.config, max_cache_len=L + max_new)
    prefix_pos = torch.arange(L, device=dev)
    for li in range(len(starts[0][1])):
        ks = torch.cat([torch.nn.functional.pad(c[li][0].to(dev), (0, 0, L - n, 0)) for (_, c), n in zip(starts, lens)])
        vs = torch.cat([torch.nn.functional.pad(c[li][1].to(dev), (0, 0, L - n, 0)) for (_, c), n in zip(starts, lens)])
        cache.update(ks, vs, li, {"cache_position": prefix_pos})
        del ks, vs
    mask = torch.zeros(nb, L + max_new, dtype=torch.long, device=dev)
    for b, n in enumerate(lens):
        mask[b, L - n:L] = 1
    pos = torch.tensor(lens, device=dev)
    _register_gqa()
    prev_impl = model.config._attn_implementation
    model.config._attn_implementation = GQA_IMPL  # decode steps only; prefill keeps the model's own attention
    try:
        return _decode(model, cache, mask, pos, starts, L=L, max_new=max_new, stop_ids=stop_ids, seed=seed,
                       greedy=greedy, step_fn=_step_fn(model, compiled), sampling=sampling)
    finally:
        model.config._attn_implementation = prev_impl
        del cache


def _decode(model: Any, cache: Any, mask: Any, pos: Any, starts: list, *, L: int, max_new: int, stop_ids: set[int],
            seed: int, greedy: bool, step_fn: Any, sampling: dict | None = None) -> list[tuple[list[int], bool]]:
    import torch

    dev, nb = mask.device, mask.shape[0]
    gen = torch.Generator(device=dev).manual_seed(seed)
    pick = (lambda lg: lg.float().argmax(-1, keepdim=True)) if greedy else (lambda lg: _sample(lg, gen, sampling))
    tok = pick(torch.stack([lg.reshape(-1) for lg, _ in starts]))
    out: list[list[int]] = [[] for _ in starts]
    done = [False] * nb
    live = [True] * nb
    for step in range(max_new):
        for b, t in enumerate(tok[:, 0].tolist()):
            if live[b]:
                out[b].append(t)
                if t in stop_ids:
                    done[b], live[b] = True, False
                elif len(out[b]) >= max_new:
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

def results_path(bench: str, prefill: str, decode: str, arm: str, settings: dict[str, Any]) -> Path:
    root = Path(os.environ.get("KVT_REASON_ROOT", Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "reason"))
    h = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    safe = re.sub(r"[^A-Za-z0-9@._+-]", "_", arm)
    return root / bench / f"{prefill}-to-{decode}" / f"{safe}-{h}.jsonl"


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


def run(bench_name: str, prefill: str, decode: str, arms: list[str], *, examples: int, batch: int,
        max_new: int | None, seed: int, device: str = "cuda:0", dtype: str = "bfloat16",
        show: int = 2, compiled: bool = True, key_renorm: bool = False) -> dict[str, float]:
    import torch

    from . import arm as arm_mod
    from . import store
    from .evaluate_benchmark import _LAMBDA, _STANDARDIZE
    from .mapper import load_mapper_artifact
    from .registry import load_model
    from .modeling import QwenRotaryAdapter

    bench = REASON_BENCHES[bench_name]
    items = bench.load()[:examples]
    max_new = max_new or bench.max_new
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

    summary = {}
    for arm in arms:
        cfg = arm.split("@", 1)[1] if arm.startswith("A->B@") else None
        gen_name = decode if arm in ("B", "Bq") or cfg else prefill
        if arm.startswith("A@lora:"):  # CONTROL: A itself fine-tuned (kvt/reason_sft.py), generating alone
            gen_name = f"{prefill}+lora:{arm[len('A@lora:'):]}"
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
        path = results_path(bench_name, prefill, decode, arm, settings)
        have = read_results(path)
        todo = [it for it in items if it.id not in have]
        print(f"[reason] {bench_name} {arm}: {len(items) - len(todo)} cached, {len(todo)} to run -> {path}", flush=True)
        if todo:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text(json.dumps({"settings": settings}) + "\n")
            gm, tok, trope = model(gen_name)
            stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
            prepared = []
            for it in todo:
                ids, split = build_ids(tok, it, with_context=arm not in ("Bq", "Aq"), thinking=bench.thinking)
                prepared.append((it, ids, split))
            # Keep the benchmark's (hashed) item order so a PARTIAL run is an unbiased sample; sort by length only
            # inside windows of 4 batches (less padding) -- a global length sort made partial runs = shortest items.
            win = 4 * batch
            prepared = [x for w in range(0, len(prepared), win) for x in sorted(prepared[w:w + win], key=lambda x: len(x[1]))]
            pad_to = max(len(x[1]) for x in prepared)  # one cache shape for every batch -> one compile
            for b0 in range(0, len(prepared), batch):
                chunk = prepared[b0:b0 + batch]
                t0 = time.time()
                starts = []
                for it, ids, split in chunk:
                    t = torch.tensor([ids], dtype=torch.long)
                    if cfg:
                        pm, _, srope = model(prefill + (f"+lora:{settings['prefill_lora']}"
                                                        if settings.get("prefill_lora") else ""))
                        res = arm_mod.run_bridged(pm, gm, artifact, t, bridge="mapped", source_rope=srope,
                                                  target_rope=trope, prefix_len=split,
                                                  key_renorm=bool(settings.get("key_renorm")))
                    else:
                        res = arm_mod.run_native(gm, t)
                    starts.append((res.logits[0], res.cache))
                gens = generate_batch(gm, starts, max_new=max_new, stop_ids=stop, seed=seed + b0, prefix_len=pad_to,
                                      compiled=compiled, sampling=None if bench.thinking else SAMPLING_NOTHINK)
                del starts
                with path.open("a") as f:
                    for (it, ids, split), (g, fin) in zip(chunk, gens):
                        text = tok.decode(g, skip_special_tokens=False)
                        pred = bench.extract(final_part(text)) if fin else None
                        think = text.find("</think>")
                        row = {"id": it.id, "arm": arm, "pred": pred, "gold": it.answer,
                               "correct": bool(fin and bench.check(pred, it)), "finished": fin,
                               "score": (float(bench.score(final_part(text), it)) if bench.score is not None else None),
                               "looped": (not fin) and is_looping(g),
                               "gen_tokens": len(g), "think_closed": think >= 0,
                               "think_tokens": len(tok.encode(text[:think], add_special_tokens=False)) if think >= 0 else len(g),
                               "prompt_tokens": len(ids), "context_tokens": split if arm not in ("Bq", "Aq") else 0,
                               "text": text}
                        row["outcome"] = outcome(row)
                        row["correct"] = row["outcome"] == "correct"
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[reason] {arm} batch {b0 // batch + 1}/{(len(prepared) + batch - 1) // batch}: "
                      f"{len(chunk)} items, max gen {max(len(g) for g, _ in gens)} tok, {time.time() - t0:.0f}s",
                      flush=True)
                torch.cuda.empty_cache()
        res = read_results(path, bench, {it.id: it for it in items})
        rows = [res[it.id] for it in items if it.id in res]
        acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
        if bench.score is not None:
            print(f"[reason] {bench_name} {arm}: mean score {sum(r['score'] for r in rows) / max(len(rows), 1):.3f}",
                  flush=True)
        fin = sum(r["finished"] for r in rows) / max(len(rows), 1)
        summary[arm] = acc
        loop = sum(bool(r.get("looped")) for r in rows) / max(len(rows), 1)
        print(f"[reason] {bench_name} {arm}: acc {acc:.3f} (n={len(rows)}), finished {fin:.2f}, looped {loop:.2f}, mean gen "
              f"{sum(r['gen_tokens'] for r in rows) / max(len(rows), 1):.0f} tok", flush=True)
        counts = {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES}
        print(f"[reason] {bench_name} {arm}: outcomes " + ", ".join(f"{o} {n}" for o, n in counts.items()), flush=True)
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
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-compile", action="store_true", help="eager per-token forward (no CUDA graphs)")
    ap.add_argument("--key-renorm", action="store_true", help="transfer arms: re-impose B's k_norm invariant (arm.renorm_keys)")
    a = ap.parse_args(argv)
    arms = a.arms + [f"A->B@{c}" for c in a.cfg]
    print(json.dumps(mod.run(a.bench, a.prefill, a.decode, arms, examples=a.examples, batch=a.batch,
                             max_new=a.max_new, seed=a.seed, device=a.device, compiled=not a.no_compile,
                             key_renorm=a.key_renorm)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
