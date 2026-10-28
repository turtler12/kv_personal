"""Qwen3.5 / 3.8 gate phase A (kvt venv, real receiver weights, one GPU, before the server starts): stores the native
head rows, then for a few chat prompts made of repo docs writes kvt's NATIVE cache rows of the prompt minus its last
``--tail`` tokens as plugin files + ``requests.json``, and checks the layout-only receiver (fold weights only) packs
the same slots into the same rows as the full receiver on this GPU (``layout_equal``).
``CUDA_VISIBLE_DEVICES=0 python kvt_vllm/gates/gdn_prep.py --model qwen3.8-27b --dir /dev/shm/kvt_vllm/q38-gates``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt_vllm.gates.gqa_prep import ASK, DOCS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=3000, help="document tokens per prompt")
    ap.add_argument("--tail", type=int, default=8, help="prompt tokens vLLM prefills after the injected prefix")
    a = ap.parse_args()
    from kvt.config.load import load_model
    from kvt.config.schema import SpeedConfig
    from kvt.gen.vllm import store_heads
    from kvt.models import registry
    from kvt.models.base import Placement
    from kvt_vllm import arch

    spec = load_model(a.model)
    adapter = registry.load(spec, Placement(("cuda:0",)), speed=SpeedConfig())
    light = registry.layout_only(spec, "cuda:0")
    store_heads(adapter)
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    plugin = arch.for_kind(adapter.kind)
    root = Path(__file__).resolve().parents[2]
    reqs = []
    for i, doc in enumerate(DOCS[:a.n]):
        body = adapter.tok.decode(adapter.tok(Path(root / doc).read_text(), add_special_tokens=False)["input_ids"]
                                  [:a.tokens])
        ids = adapter.tok.apply_chat_template([{"role": "user", "content": body + ASK}], add_generation_prompt=True,
                                              tokenize=True, return_dict=False)
        ids = [int(x) for x in (ids["input_ids"] if hasattr(ids, "keys") else ids)]
        n_ctx = len(ids) - a.tail
        with torch.no_grad():
            cache = adapter.prefill(torch.tensor([ids[:n_ctx]]), logits_to_keep=1).cache
            rows = adapter.cache_rows(cache, n_ctx)
            slots = adapter.to_slots(cache)
            del cache
            pos = torch.arange(n_ctx)
            built = [m.cache_rows(m.from_slots({k: list(v) for k, v in slots.items()}, positions=pos,
                                               dtype=torch.bfloat16, frozen=False), n_ctx) for m in (adapter, light)]
            del slots
        equal = all(torch.equal(x, y) for name in built[0] for x, y in zip(built[0][name], built[1][name], strict=True)
                    if x is not None)
        path = out / f"kvt{i}.safetensors"
        plugin.save(path, rows, extra={"doc": doc})
        reqs.append({"i": i, "doc": doc, "prompt_ids": ids, "n_ctx": n_ctx, "kv": str(path), "layout_equal": equal})
        print(json.dumps({"i": i, "doc": doc, "prompt": len(ids), "n_ctx": n_ctx, "layout_equal": equal}), flush=True)
    (out / "requests.json").write_text(json.dumps(reqs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
