#!/usr/bin/env python3
import argparse
import gc
import json
import statistics
import time
from pathlib import Path


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * (len(values) - 1)))]


def legacy(cache):
    if hasattr(cache, "to_legacy_cache"):
        return cache.to_legacy_cache()
    return tuple(cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--lengths", default="32,1024,8192,13350")
    args = ap.parse_args()

    import torch
    from kernels import get_kernel
    from transformers import AttentionInterface
    from transformers.integrations.flash_attention import flash_attention_forward
    from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
    from kvt.modeling import load_pinned_checkpoint
    from kvt.registry import resolve

    fa3_kernel = get_kernel("kernels-community/flash-attn3")
    lazy_import_flash_attention(fa3_kernel, force_import=True)
    AttentionInterface.register("kvt_fa3", flash_attention_forward)

    loaded = load_pinned_checkpoint(
        resolve("1.7B"),
        cache_dir="/dev/shm/hf-hub",
        torch_dtype="bfloat16",
        device_map={"": "cuda:0"},
        local_files_only=True,
    )
    model = loaded.model.eval()
    vocab = int(loaded.config.vocab_size)
    lengths = [int(x) for x in args.lengths.split(",")]
    rows = {}

    def run_once(ids, backend):
        model.set_attn_implementation(backend)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.inference_mode():
            out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        end.record()
        end.synchronize()
        return out, float(start.elapsed_time(end))

    for length in lengths:
        generator = torch.Generator(device="cpu").manual_seed(1708 + length)
        ids = torch.randint(0, vocab, (1, length), generator=generator, dtype=torch.long).cuda()
        repeats = 10 if length <= 1024 else 3
        timings = {}
        outputs = {}
        for backend in ("sdpa", "kvt_fa3"):
            for _ in range(2):
                out, _ = run_once(ids, backend)
                del out
            torch.cuda.empty_cache()
            samples = []
            kept = None
            for rep in range(repeats):
                out, elapsed = run_once(ids, backend)
                samples.append(elapsed)
                if rep == 0:
                    kept = out
                else:
                    del out
            timings[backend] = {
                "samples_ms": samples,
                "p50_ms": statistics.median(samples),
                "p95_ms": pct(samples, 0.95),
                "mean_ms": statistics.mean(samples),
            }
            outputs[backend] = kept

        ref, cand = outputs["sdpa"], outputs["kvt_fa3"]
        ref_cache, cand_cache = legacy(ref.past_key_values), legacy(cand.past_key_values)
        max_error = 0.0
        mean_errors = []
        exact = True
        for (rk, rv), (ck, cv) in zip(ref_cache, cand_cache):
            for a, b in ((rk, ck), (rv, cv)):
                exact = exact and torch.equal(a, b)
                diff = (a.float() - b.float()).abs()
                max_error = max(max_error, float(diff.max().item()))
                mean_errors.append(float(diff.mean().item()))
        logits_diff = (ref.logits.float() - cand.logits.float()).abs()
        rows[str(length)] = {
            "timing": timings,
            "speedup_p50": timings["sdpa"]["p50_ms"] / timings["kvt_fa3"]["p50_ms"],
            "cache": {
                "bitwise_equal": exact,
                "max_abs_error": max_error,
                "mean_abs_error": statistics.mean(mean_errors),
            },
            "logits": {
                "bitwise_equal": torch.equal(ref.logits, cand.logits),
                "max_abs_error": float(logits_diff.max().item()),
                "mean_abs_error": float(logits_diff.mean().item()),
                "top1_equal": int(ref.logits.argmax(-1).item()) == int(cand.logits.argmax(-1).item()),
                "sdpa_top1": int(ref.logits.argmax(-1).item()),
                "fa3_top1": int(cand.logits.argmax(-1).item()),
            },
        }
        del ref, cand, outputs, ids, ref_cache, cand_cache
        gc.collect()
        torch.cuda.empty_cache()

    payload = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": __import__("transformers").__version__,
            "source_revision": resolve("1.7B").revision,
        },
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
