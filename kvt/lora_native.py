"""CONTROL for the QA maps: the 1.7B + a LoRA (kvt/reason_sft.py, trained on the SAME docs / KL / steps as a map) scored
ALONE on the evaluate-benchmark QA specs -- exactly the A->A computation of ``kvt evaluate-benchmark`` (same rows,
letters / text options, amortized context prefill, same scoring), only with the LoRA merged into A's weights.

Results go to the native cache of the pseudo-model ``<model>+lora-<name>`` with the A->A components plus
``lora``/``lora_sha``, so ``kvt.analysis.qa_rows("A@lora:<name>", ...)`` pairs them row by row with every arm.

    python -m kvt.lora_native --model 1.7B --lora qa_sft_fwreal_r3 --benchmarks quality contractnli \\
        --option-format letters --examples 500
"""

from __future__ import annotations

import argparse
import hashlib
import json
from typing import Any


def lora_cache_model(model: str, lora: str) -> str:
    return f"{model}+lora-{lora}"


def main(argv: list[str] | None = None) -> int:
    import numpy as np

    from . import cache as cache_mod
    from .benchmarks import get_specs, load_benchmark_rows
    from .benchmarks.spec import with_letter_options
    from .evaluate_benchmark import _AMORTIZED, _native_result, _PrefixCache
    from .reason import reason_mapper_path
    from .reason_sft import merge_lora
    from .registry import load_model, resolve

    ap = argparse.ArgumentParser(prog="python -m kvt.lora_native")
    ap.add_argument("--model", default="1.7B")
    ap.add_argument("--lora", required=True, help="name in the reasoning store (<name>.lora.safetensors)")
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--option-format", choices=["text", "letters"], required=True)
    ap.add_argument("--examples", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    path = reason_mapper_path(a.lora).with_suffix(".lora.safetensors")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    pin = resolve(a.model)
    bundle = load_model(a.model, device=a.device, dtype="bfloat16")
    model, tok = bundle.model.eval(), bundle.tokenizer
    meta = merge_lora(model, path)
    print(f"[lora_native] merged {path.name} (rank {meta['args']['rank']}, sha {sha}) into {a.model}", flush=True)
    specs = get_specs(a.benchmarks)
    if a.option_format == "letters":
        specs = [with_letter_options(s) for s in specs]
    out = {}
    for spec in specs:
        rows = load_benchmark_rows(spec, examples=a.examples)
        store = cache_mod.native_cache(lora_cache_model(a.model, a.lora), spec.name)
        prefixes = _PrefixCache(None)
        acc = []
        for row in rows:
            comp = {"benchmark": spec.name, "exact_id": row.exact_id, "dtype": "bfloat16", "arm": "native",
                    "model_id": pin.model_id, "model_rev": pin.revision, "lora": a.lora, "lora_sha": sha}
            if row.context is not None:
                comp["prefill"] = _AMORTIZED
            key = cache_mod.make_key(comp)
            val = store.get(key)
            if val is None:
                val = _native_result(model, tok, row, prefixes, "A")
                store.put(key, comp, val)
                store.maybe_flush(60)
            acc.append(float(val["correct"]))
        store.flush()
        prefixes.clear()
        out[spec.name] = {"n": len(acc), "acc": float(np.mean(acc))}
        print(f"[lora_native] {spec.name} A@lora:{a.lora}: acc {np.mean(acc):.3f} (n={len(acc)})", flush=True)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
