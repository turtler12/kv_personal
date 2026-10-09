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
loops in thinking mode), seeded, batched with per-row positions over left-padded caches; finished rows leave the
batch. A row stops at <|im_end|> / <|endoftext|> or after ``max_new`` tokens (then ``finished`` = False).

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


REASON_BENCHES: dict[str, ReasonBench] = {}


def register(bench: ReasonBench) -> ReasonBench:
    REASON_BENCHES[bench.name] = bench
    return bench


# ---- answer extraction helpers ----

def final_part(text: str) -> str:
    """The text after the LAST </think> (the visible answer); the whole text if thinking never closed."""
    i = text.rfind("</think>")
    return text[i + len("</think>"):] if i >= 0 else text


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

def build_ids(tok: Any, item: ReasonItem, *, with_context: bool = True) -> tuple[list[int], int]:
    """(token ids, split) -- split = number of leading tokens that belong to the context span (A prefills them)."""
    first = HEAD + (item.context.strip() + "\n\n" if with_context else "")
    a = tok.encode(first, add_special_tokens=False)
    b = tok.encode(item.question.strip() + TAIL, add_special_tokens=False)
    return a + b, len(a)


# ---- generation ----

def _sample(logits: Any, gen: Any) -> Any:
    import torch

    x = logits.float() / SAMPLING["temperature"]
    top = torch.topk(x, SAMPLING["top_k"], dim=-1)
    probs = torch.softmax(top.values, dim=-1)
    sorted_p, order = torch.sort(probs, dim=-1, descending=True)
    keep = torch.cumsum(sorted_p, dim=-1) - sorted_p < SAMPLING["top_p"]
    sorted_p = sorted_p * keep
    pick = torch.multinomial(sorted_p / sorted_p.sum(-1, keepdim=True), 1, generator=gen)
    return top.indices.gather(-1, order.gather(-1, pick))


def generate_batch(model: Any, starts: list[tuple[Any, tuple]], *, max_new: int, stop_ids: set[int],
                   seed: int) -> list[tuple[list[int], bool]]:
    """Decode every (next-token logits, legacy cache) start in one batch -> [(generated ids, finished)]."""
    import torch

    from .cache_adapter import create_dynamic_cache

    dev = starts[0][0].device
    lens = [int(c[0][0].shape[2]) for _, c in starts]
    L = max(lens)
    layers = []
    for li in range(len(starts[0][1])):
        ks, vs = [], []
        for (_, c), n in zip(starts, lens):
            k, v = c[li]
            pad = L - n
            ks.append(torch.nn.functional.pad(k.to(dev), (0, 0, pad, 0)))
            vs.append(torch.nn.functional.pad(v.to(dev), (0, 0, pad, 0)))
        layers.append((torch.cat(ks), torch.cat(vs)))
    cache = create_dynamic_cache(layers)
    del layers
    mask = torch.zeros(len(starts), L, dtype=torch.long, device=dev)
    for i, n in enumerate(lens):
        mask[i, L - n:] = 1
    pos = torch.tensor(lens, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    tok = _sample(torch.cat([lg.reshape(1, -1) for lg, _ in starts]), gen)
    rows = list(range(len(starts)))  # original index of each live batch row
    out: list[list[int]] = [[] for _ in starts]
    done: list[bool] = [False] * len(starts)
    for _step in range(max_new):
        ids = tok[:, 0].tolist()
        keep = []
        for b, (r, t) in enumerate(zip(rows, ids)):
            out[r].append(t)
            if t in stop_ids:
                done[r] = True
            elif len(out[r]) < max_new:
                keep.append(b)
        if not keep:
            break
        if len(keep) < len(rows):
            idx = torch.tensor(keep, device=dev)
            cache.batch_select_indices(idx)
            mask, pos, tok = mask[idx], pos[idx], tok[idx]
            rows = [rows[b] for b in keep]
        mask = torch.cat([mask, torch.ones(len(rows), 1, dtype=mask.dtype, device=dev)], dim=1)
        with torch.inference_mode():
            o = model(input_ids=tok, past_key_values=cache, attention_mask=mask, position_ids=pos[:, None],
                      use_cache=True)
        cache = o.past_key_values
        pos = pos + 1
        tok = _sample(o.logits[:, -1, :], gen)
    return [(o_, d) for o_, d in zip(out, done)]


# ---- arms / results ----

def results_path(bench: str, prefill: str, decode: str, arm: str, settings: dict[str, Any]) -> Path:
    root = Path(os.environ.get("KVT_REASON_ROOT", Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "reason"))
    h = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    safe = re.sub(r"[^A-Za-z0-9@._+-]", "_", arm)
    return root / bench / f"{prefill}-to-{decode}" / f"{safe}-{h}.jsonl"


def read_results(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "id" in r:
            out[r["id"]] = r
    return out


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
        show: int = 2) -> dict[str, float]:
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
        if name not in models:
            b = load_model(name, device=device, dtype=dtype)
            m = b.model.eval()
            models[name] = (m, b.tokenizer, QwenRotaryAdapter(m))
        return models[name]

    summary = {}
    for arm in arms:
        cfg = arm.split("@", 1)[1] if arm.startswith("A->B@") else None
        gen_name = decode if arm in ("B", "Bq") or cfg else prefill
        settings = {"bench": bench_name, "arm": arm, "version": REASON_VERSION, "sampling": SAMPLING, "seed": seed,
                    "max_new": max_new}
        artifact = None
        if cfg:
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
                ids, split = build_ids(tok, it, with_context=arm not in ("Bq", "Aq"))
                prepared.append((it, ids, split))
            prepared.sort(key=lambda x: len(x[1]))  # similar lengths share a batch (less padding)
            for b0 in range(0, len(prepared), batch):
                chunk = prepared[b0:b0 + batch]
                t0 = time.time()
                starts = []
                for it, ids, split in chunk:
                    t = torch.tensor([ids], dtype=torch.long)
                    if cfg:
                        pm, _, srope = model(prefill)
                        res = arm_mod.run_bridged(pm, gm, artifact, t, bridge="mapped", source_rope=srope,
                                                  target_rope=trope, prefix_len=split)
                    else:
                        res = arm_mod.run_native(gm, t)
                    starts.append((res.logits[0], res.cache))
                gens = generate_batch(gm, starts, max_new=max_new, stop_ids=stop, seed=seed + b0)
                del starts
                with path.open("a") as f:
                    for (it, ids, split), (g, fin) in zip(chunk, gens):
                        text = tok.decode(g, skip_special_tokens=False)
                        pred = bench.extract(final_part(text)) if fin else None
                        think = text.find("</think>")
                        row = {"id": it.id, "arm": arm, "pred": pred, "gold": it.answer,
                               "correct": bool(fin and bench.check(pred, it)), "finished": fin,
                               "gen_tokens": len(g), "think_closed": think >= 0,
                               "think_tokens": len(tok.encode(text[:think], add_special_tokens=False)) if think >= 0 else len(g),
                               "prompt_tokens": len(ids), "context_tokens": split if arm not in ("Bq", "Aq") else 0,
                               "text": text}
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[reason] {arm} batch {b0 // batch + 1}/{(len(prepared) + batch - 1) // batch}: "
                      f"{len(chunk)} items, max gen {max(len(g) for g, _ in gens)} tok, {time.time() - t0:.0f}s",
                      flush=True)
                torch.cuda.empty_cache()
        res = read_results(path)
        rows = [res[it.id] for it in items if it.id in res]
        acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
        fin = sum(r["finished"] for r in rows) / max(len(rows), 1)
        summary[arm] = acc
        print(f"[reason] {bench_name} {arm}: acc {acc:.3f} (n={len(rows)}), finished {fin:.2f}, mean gen "
              f"{sum(r['gen_tokens'] for r in rows) / max(len(rows), 1):.0f} tok", flush=True)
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
    a = ap.parse_args(argv)
    arms = a.arms + [f"A->B@{c}" for c in a.cfg]
    print(json.dumps(mod.run(a.bench, a.prefill, a.decode, arms, examples=a.examples, batch=a.batch,
                             max_new=a.max_new, seed=a.seed, device=a.device)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
