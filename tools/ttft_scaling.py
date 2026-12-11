#!/usr/bin/env python3
"""Quick TTFT vs context-length benchmark: native target prefill vs KV-cache transfer.

Transfer TTFT = source prefill + per-layer KV map (linear, random weights: same
FLOPs/bytes as a trained map) + one boundary token on the target with the mapped
cache injected. Not a quality eval: timing only.

Usage:
  python ttft_scaling.py --source Qwen/Qwen3-1.7B --target Qwen/Qwen3-8B \
      --contexts 8192 16384 32768 65536 --reps 2 --out out.json
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


def sync() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def timed(fn):
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    return out, (time.perf_counter() - t0) * 1000.0


def kv_geom(cfg):
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    n_kv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return cfg.num_hidden_layers, n_kv, head


def max_ctx(cfg) -> int:
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    return int(getattr(cfg, "max_position_embeddings", 32768))


def kv_layers(cache):
    """Full-attention (k, v) pairs across transformers 4/5 cache APIs,
    skipping linear-attention layers in hybrid models."""
    if hasattr(cache, "layers"):
        out = []
        for layer in cache.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is not None and v is not None:
                out.append((k, v))
        return out
    return [cache[i] for i in range(len(cache))]


def load(model_id: str, dtype=torch.bfloat16, device_map="auto"):
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    kwargs = dict(torch_dtype=dtype, device_map=device_map,
                  attn_implementation="sdpa", trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText
        wrapper = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        model = wrapper  # text-only forward works through the wrapper
    model.eval()
    return model, cfg


def make_ids(tok, n: int, device) -> torch.Tensor:
    text = ("The quick brown fox jumps over the lazy dog. " * 4096)
    ids = tok(text, return_tensors="pt").input_ids[0]
    reps = (n // ids.shape[0]) + 1
    ids = ids.repeat(reps)[:n]
    return ids.unsqueeze(0).to(device)


@torch.inference_mode()
def native_ttft(model, tok, n: int, reps: int) -> list[float]:
    device = model.get_input_embeddings().weight.device
    ids = make_ids(tok, n, device)
    times = []
    for rep in range(reps + 1):  # first is warmup
        _, ms = timed(lambda: model(input_ids=ids, use_cache=False).logits[:, -1:])
        if rep:
            times.append(ms)
    del ids
    gc.collect(); torch.cuda.empty_cache()
    return times


@torch.inference_mode()
def transfer_ttft(src, tgt, tok, n: int, reps: int) -> dict:
    s_layers, s_kv, s_hd = kv_geom(src.config)
    t_layers, t_kv, t_hd = kv_geom(tgt.config)
    device = src.get_input_embeddings().weight.device
    ids = make_ids(tok, n, device)

    def layer_device(ti: int):
        for attr in ("model.layers", "model.model.layers", "model.language_model.layers", "language_model.model.layers"):
            obj = tgt
            try:
                for part in attr.split("."):
                    obj = getattr(obj, part)
                return next(obj[ti].parameters()).device
            except (AttributeError, TypeError):
                continue
        return tgt.get_input_embeddings().weight.device

    # Random map with the same shape/cost as a trained per-layer linear KV map.
    w_k = torch.randn(s_kv * s_hd, t_kv * t_hd, dtype=torch.bfloat16, device=device) * 0.02
    w_v = torch.randn(s_kv * s_hd, t_kv * t_hd, dtype=torch.bfloat16, device=device) * 0.02

    rows = {"prefill_ms": [], "map_ms": [], "move_ms": [], "decode_ms": [], "total_ms": []}
    for rep in range(reps + 1):
        out, t_pre = timed(lambda: src(input_ids=ids, use_cache=True))
        cache = out.past_key_values
        pairs = kv_layers(cache)
        n_src = len(pairs)

        def do_map():
            # matmul only, on the source device
            mapped = []
            for ti in range(t_layers):
                si = min(int(ti * n_src / t_layers), n_src - 1)
                k, v = pairs[si]
                wk = w_k.to(k.device)
                wv = w_v.to(v.device)
                b, _, t, _ = k.shape
                k2 = (k.transpose(1, 2).reshape(b, t, -1) @ wk).view(b, t, t_kv, t_hd).transpose(1, 2)
                v2 = (v.transpose(1, 2).reshape(b, t, -1) @ wv).view(b, t, t_kv, t_hd).transpose(1, 2)
                mapped.append((k2, v2))
            return mapped

        mapped, t_map = timed(do_map)

        def do_move():
            # copy mapped KV onto each target layer's device
            return [(k.to(layer_device(i), non_blocking=True), v.to(layer_device(i), non_blocking=True))
                    for i, (k, v) in enumerate(mapped)]

        legacy, t_move = timed(do_move)

        def boundary():
            tgt_device = tgt.get_input_embeddings().weight.device
            try:
                kv = DynamicCache(config=tgt.config.get_text_config() if hasattr(tgt.config, "get_text_config") else tgt.config)
            except TypeError:
                kv = DynamicCache()
            li = 0
            layers = getattr(kv, "layers", None)
            for i, (k, v) in enumerate(legacy):
                if layers is not None:
                    # fill only full-attention layers in hybrid targets
                    while li < len(layers) and not hasattr(layers[li], "keys"):
                        li += 1
                    if li >= len(layers):
                        break
                    kv.update(k, v, li)
                    li += 1
                else:
                    kv.update(k, v, i)
            tok_ids = torch.tensor([[tok.eos_token_id or 1]], device=tgt_device)
            pos = torch.tensor([n], device=tgt_device)
            return tgt(input_ids=tok_ids, past_key_values=kv, cache_position=pos, use_cache=True).logits

        _, t_tok = timed(boundary)
        del legacy, mapped, cache, out
        gc.collect(); torch.cuda.empty_cache()
        if rep:
            rows["prefill_ms"].append(t_pre)
            rows["map_ms"].append(t_map)
            rows["move_ms"].append(t_move)
            rows["decode_ms"].append(t_tok)
            rows["total_ms"].append(t_pre + t_map + t_move + t_tok)
    del ids, w_k, w_v
    gc.collect(); torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--contexts", type=int, nargs="+", default=[8192, 16384, 32768, 65536])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-device", default="auto", help="device_map for target: auto or a GPU index")
    ap.add_argument("--native-only", action="store_true")
    args = ap.parse_args()

    result = {"source": args.source, "target": args.target, "reps": args.reps,
              "dtype": "bfloat16", "gpus": torch.cuda.device_count(),
              "gpu_name": torch.cuda.get_device_name(0), "contexts": {}}

    tok = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True)
    print("loading target", args.target, flush=True)
    dm = "auto" if args.target_device == "auto" else {"": int(args.target_device)}
    tgt, tgt_cfg = load(args.target, device_map=dm)
    print("loading source", args.source, flush=True)
    if args.native_only:
        src = None
        src_cfg = tgt_cfg
    else:
        src, src_cfg = load(args.source, device_map={"": 0 if args.target_device == "auto" else (int(args.target_device) + 1) % max(torch.cuda.device_count(), 1)})
    limit = min(max_ctx(tgt_cfg), max_ctx(src_cfg))

    for n in args.contexts:
        entry: dict = {}
        if n > limit:
            entry["skipped"] = f"exceeds max_position_embeddings {limit}"
            result["contexts"][str(n)] = entry
            print(n, "skipped (ctx limit)", flush=True)
            continue
        try:
            entry["native_ms"] = native_ttft(tgt, tok, n, args.reps)
        except torch.cuda.OutOfMemoryError:
            entry["native_ms"] = None
            gc.collect(); torch.cuda.empty_cache()
        if args.native_only:
            result["contexts"][str(n)] = entry
            print(n, "native", entry.get("native_ms"), flush=True)
            with open(args.out, "w") as fh:
                json.dump(result, fh, indent=1)
            continue
        try:
            entry["transfer"] = transfer_ttft(src, tgt, tok, n, args.reps)
        except torch.cuda.OutOfMemoryError:
            entry["transfer"] = None
            gc.collect(); torch.cuda.empty_cache()
        result["contexts"][str(n)] = entry
        print(n, "native", entry.get("native_ms"), "transfer",
              entry["transfer"]["total_ms"] if entry.get("transfer") else None, flush=True)
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=1)

    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
