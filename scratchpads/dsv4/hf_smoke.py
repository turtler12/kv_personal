"""DeepSeek-V4 HF GPU smoke on one model (default V4-Flash, one GPU): (1) kvt's pieced / gathered attention vs HF's
dense-masked eager attention on the same long prefill (logits KL, slot NRMSE, seconds); (2) E0: teacher-forced decode
of a continuation from the native cache vs from_slots(to_slots(native)) vs the same with masked compressor states.
Prints one JSON line per measurement; ``python scratchpads/dsv4/hf_smoke.py --model deepseek-v4-flash --out DIR``."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def _text_ids(tok, n: int) -> list[int]:
    """``n`` token ids of plain English (this repo's markdown docs, repeated if short)."""
    root = Path(__file__).resolve().parents[2]
    text = "\n\n".join(p.read_text() for p in sorted((root / "docs").glob("*.md")) + [root / "STARTUP.md"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    while len(ids) < n:
        ids = ids + ids
    return ids[:n]


def _kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> tuple[float, float]:
    """(mean, max) per-token KL(p || q) over the vocab, fp32."""
    p = torch.log_softmax(p_logits.float(), -1)
    q = torch.log_softmax(q_logits.float(), -1)
    kl = (p.exp() * (p - q)).sum(-1)
    return float(kl.mean()), float(kl.max())


def _nrmse(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-12))


def _prefill(a, ids: torch.Tensor, keep: int, chunk: int | None):
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = a.prefill(ids, logits_to_keep=keep, chunk=chunk)
    torch.cuda.synchronize()
    return out, time.time() - t0


def _slot_err(a, c_new, c_ref, stride: int) -> dict[str, list[float]]:
    """slot -> [median, max] over layers of the per-layer NRMSE."""
    s_new, s_ref = a.to_slots(c_new, stride=stride), a.to_slots(c_ref, stride=stride)
    out = {}
    for name, per in s_ref.items():
        errs = sorted(_nrmse(x, y) for x, y in zip(s_new[name], per) if x is not None and y is not None and y.numel())
        if errs:
            out[name] = [round(errs[len(errs) // 2], 4), round(errs[-1], 4)]
    return out


def noise_check(a, ids: list[int], T: int, chunks: tuple[int, int], say) -> None:
    """The same prefill at two chunk sizes, HF eager both times and kvt's attention both times: each path's own
    chunking noise, the floor for :func:`attn_check`."""
    from kvt.models import dsv4_attn

    x = torch.tensor([ids[:T]], device=a.input_device)
    for name in ("hf", "kvt"):
        ctx = dsv4_attn.hf_attention(a.model) if name == "hf" else _null()
        with ctx:
            p, _ = _prefill(a, x, 64, chunks[0])
            q, _ = _prefill(a, x, 64, chunks[1])
        kl = _kl(p.logits[0], q.logits[0])
        say({"check": "noise", "path": name, "T": T, "chunks": list(chunks), "kl_mean": kl[0], "kl_max": kl[1],
             "slot_nrmse": _slot_err(a, q.cache, p.cache, 16)})
        del p, q
        torch.cuda.empty_cache()


def _null():
    from contextlib import nullcontext

    return nullcontext()


def attn_check(a, ids: list[int], T: int, chunk: int | None, say) -> None:
    from kvt.models import dsv4_attn

    x = torch.tensor([ids[:T]], device=a.input_device)
    new, t_new = _prefill(a, x, 64, chunk)
    with dsv4_attn.hf_attention(a.model):
        ref, t_ref = _prefill(a, x, 64, chunk)
    kl = _kl(ref.logits[0], new.logits[0])
    top1 = float((ref.logits[0].argmax(-1) == new.logits[0].argmax(-1)).float().mean())
    say({"check": "attn", "T": T, "chunk": chunk or a.prefill_chunk, "s_kvt": round(t_new, 2), "s_hf": round(t_ref, 2),
         "kl_mean": kl[0], "kl_max": kl[1], "top1_agree": top1, "slot_nrmse_max": _slot_err(a, new.cache, ref.cache, 16),
         "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)})
    del new, ref
    torch.cuda.empty_cache()


def e0_check(a, ids: list[int], T: int, n_cont: int, say) -> None:
    dev = a.input_device
    x, cont = torch.tensor([ids[:T]], device=dev), torch.tensor([ids[T:T + n_cont]], device=dev)
    pos = torch.arange(T, T + n_cont, device=dev)[None]

    def decode(cache) -> torch.Tensor:
        with torch.no_grad():
            return a.forward(cont, cache, position_ids=pos, logits_to_keep=n_cont).logits[0]

    with torch.no_grad():
        native = a.prefill(x, logits_to_keep=1).cache
    slots = a.to_slots(native)
    ref = decode(native)
    states = set(getattr(a, "STATE_SLOTS", ()))
    arms = {"roundtrip": slots, "masked_states": {k: v for k, v in slots.items() if k not in states}}
    for arm, s in arms.items():
        cache = a.from_slots(s, positions=torch.arange(T), dtype=torch.bfloat16, frozen=False)
        got = decode(cache)
        kl = _kl(ref, got)
        top1 = float((ref.argmax(-1) == got.argmax(-1)).float().mean())
        say({"check": "e0", "T": T, "arm": arm, "n": n_cont, "kl_mean": kl[0], "kl_max": kl[1], "top1_agree": top1})
    del native, slots
    torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v4-flash")
    ap.add_argument("--attn-T", default="8192,32768")
    ap.add_argument("--chunks", default="1024,4096")
    ap.add_argument("--e0-T", default="1000,1003,8192")
    ap.add_argument("--cont", type=int, default=64)
    ap.add_argument("--only", default="e0,attn,noise")
    ap.add_argument("--devices", type=int, default=1, help="GPUs to layer-split the model over")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from kvt.config.load import load_models
    from kvt.config.schema import SpeedConfig
    from kvt.models import registry
    from kvt.models.base import Placement

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "hf_smoke.jsonl").open("a")

    def say(rec: dict) -> None:
        rec = {"model": args.model, **rec}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    spec = load_models()[args.model]
    t0 = time.time()
    a = registry.load(spec, Placement(devices=tuple(f"cuda:{i}" for i in range(args.devices))), speed=SpeedConfig())
    say({"check": "load", "s": round(time.time() - t0, 1)})
    ids = _text_ids(registry.load_tokenizer(spec), max(map(int, args.attn_T.split(","))) + args.cont + 8)
    only = set(args.only.split(","))
    chunks = tuple(map(int, args.chunks.split(",")))
    for T in map(int, args.e0_T.split(",")) if "e0" in only else ():
        e0_check(a, ids, T, args.cont, say)
    for T in map(int, args.attn_T.split(",")) if "noise" in only else ():
        noise_check(a, ids, T, chunks[:2], say)
    for T in map(int, args.attn_T.split(",")) if "attn" in only else ():
        for chunk in chunks:
            try:
                attn_check(a, ids, T, chunk, say)
            except torch.OutOfMemoryError as e:
                say({"check": "attn", "T": T, "chunk": chunk, "oom": str(e)[:200]})
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
