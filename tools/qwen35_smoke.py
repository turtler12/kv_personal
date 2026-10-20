"""Native-load smoke skeleton for the Qwen3.5-9B -> Qwen3.8-27B campaign.

Run in a Transformers >= 5.8 environment with enough GPU memory and the official snapshots available::

    python tools/qwen35_smoke.py --models qwen35-9B --device cuda:0 --offline
    python tools/qwen35_smoke.py --models qwen38-27B --device cuda:0 --max-new-tokens 8

The smoke verifies the immutable registry pin, detailed hybrid text geometry, receiver-tokenizer routing, text-only
model class, tokenization, and an optional short greedy generation. It deliberately does not implement hybrid cache
mapping. That belongs to the later campaign work, not this registry/loading integration.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["qwen35-9B", "qwen38-27B"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--offline", action="store_true", help="require already-downloaded pinned snapshots")
    parser.add_argument("--load-only", action="store_true", help="skip the short greedy generation")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()

    import torch
    import transformers

    from kvt.qwen35_loader import TOKENIZER_MODEL_ID, TOKENIZER_REVISION, validate_geometry
    from kvt.registry import load_model

    failures: list[str] = []
    for name in args.models:
        started = time.time()
        try:
            bundle = load_model(
                name,
                device=args.device,
                dtype=args.dtype,
                local_files_only=args.offline,
            )
            geometry = validate_geometry(bundle.config, bundle.spec)
            row = {
                "model": name,
                "model_id": bundle.spec.model_id,
                "revision": bundle.spec.revision,
                "transformers": transformers.__version__,
                "class": type(bundle.model).__name__,
                "text_only": type(bundle.model).__name__ == "Qwen3_5ForCausalLM",
                "receiver_tokenizer": {
                    "model_id": TOKENIZER_MODEL_ID,
                    "revision": TOKENIZER_REVISION,
                    "loaded_name_or_path": getattr(bundle.tokenizer, "name_or_path", None),
                },
                "geometry": {
                    "layers": geometry.layers,
                    "full_attention_layers": geometry.full_attention_layers,
                    "linear_attention_layers": geometry.linear_attention_layers,
                    "kv_heads": geometry.kv_heads,
                    "head_dim": geometry.head_dim,
                    "rotary_dim": geometry.rotary_dim,
                    "linear_value_heads": geometry.linear_num_value_heads,
                },
                "load_seconds": round(time.time() - started, 2),
            }
            encoded = bundle.tokenizer(args.prompt, return_tensors="pt")
            row["prompt_tokens"] = int(encoded["input_ids"].shape[-1])
            if not args.load_only:
                input_device = bundle.model.get_input_embeddings().weight.device
                encoded = {key: value.to(input_device) for key, value in encoded.items()}
                with torch.inference_mode():
                    generated = bundle.model.generate(
                        **encoded,
                        do_sample=False,
                        max_new_tokens=args.max_new_tokens,
                    )
                row["generated"] = bundle.tokenizer.decode(generated[0], skip_special_tokens=True)
            print(json.dumps(row, sort_keys=True), flush=True)
            del bundle
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:  # smoke should continue to report both models
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            print(json.dumps({"model": name, "error": failures[-1]}), flush=True)

    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
