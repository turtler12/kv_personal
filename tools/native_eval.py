"""Native (A->A / B->B) scores only -- no mapper needed -- for a new benchmark's sanity check (does the bigger model
beat the smaller one? does either beat the question-only floor?). Same rows, prompts, amortized context prefill,
scoring and NATIVE CACHE KEYS as ``kvt evaluate-benchmark``, so a later full evaluation reuses these rows.

    python tools/native_eval.py --models 1.7B 8B --benchmarks longbench2_28k longbench2_28k_qonly \\
        --option-format letters --examples 500

``--bos`` (Mistral 3 pair): the BOS variant, cached as ``<benchmark>[_abcd]_bos`` -- the native rows of
``kvt evaluate-benchmark --bos``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    import numpy as np

    from kvt import cache as cache_mod
    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_bos, with_letter_options
    from kvt.evaluate_benchmark import _AMORTIZED, _native_result, _PrefixCache
    from kvt.registry import load_model, resolve

    ap = argparse.ArgumentParser(prog="tools/native_eval.py")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--option-format", choices=["text", "letters"], required=True)
    ap.add_argument("--examples", type=int, required=True)
    ap.add_argument("--bos", action="store_true",
                    help="BOS variant (same as kvt evaluate-benchmark --bos): cached as <benchmark>[_abcd]_bos")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    specs = get_specs(a.benchmarks)
    if a.option_format == "letters":
        specs = [with_letter_options(s) for s in specs]
    if a.bos:  # after the letters variant, as evaluate-benchmark does
        specs = [with_bos(s) for s in specs]
    rows = {s.name: load_benchmark_rows(s, examples=a.examples) for s in specs}
    for name in a.models:
        pin = resolve(name)
        bundle = load_model(name, device=a.device, dtype="bfloat16")
        model, tok = bundle.model.eval(), bundle.tokenizer
        for spec in specs:
            store = cache_mod.native_cache(name, spec.name)
            prefixes = _PrefixCache(None)
            acc = []
            for row in rows[spec.name]:
                comp = {"benchmark": spec.name, "exact_id": row.exact_id, "dtype": "bfloat16", "arm": "native",
                        "model_id": pin.model_id, "model_rev": pin.revision}
                if row.context is not None:
                    comp["prefill"] = _AMORTIZED
                key = cache_mod.make_key(comp)
                val = store.get_fresh(key)  # another worker may have scored it meanwhile
                if val is None:
                    val = _native_result(model, tok, row, prefixes, "A")
                    store.put(key, comp, val)
                    store.maybe_flush(60)
                acc.append(float(val["correct"]))
            store.flush()
            prefixes.clear()
            print(f"[native_eval] {name} {spec.name}: acc {np.mean(acc):.3f} (n={len(acc)})", flush=True)
        del model, bundle
        import torch

        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
