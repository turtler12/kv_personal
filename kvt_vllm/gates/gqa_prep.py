"""GQA gate phase A (kvt venv, real receiver weights, before the server starts): stores the receiver's native head rows
(``kvt.gen.vllm.store_heads``) and, for a few chat prompts made of repo docs, kvt's NATIVE cache rows of the prompt
minus its last ``--tail`` tokens as plugin files + ``requests.json``. Run under ``torchrun`` at the receiver's TP:
``torchrun --nproc-per-node 4 kvt_vllm/gates/gqa_prep.py --model hy3 --dir /dev/shm/kvt_vllm/hy3-gates``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DOCS = ("docs/CANONICAL_RECIPE.md", "docs/RUN.md", "docs/DATA.md", "STARTUP.md", "docs/TP.md")
ASK = "\n\nSummarise the document above in five numbered points."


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
    from kvt.dist import tp
    from kvt.gen.vllm import store_heads
    from kvt.models import registry
    from kvt.models.placement import step_layout
    from kvt.pipeline.tensor_parallel import join
    from kvt_vllm import arch

    join()
    spec = load_model(a.model)
    adapter = registry.load(spec, step_layout(None, spec, a.tokens, train=False).placement("receiver"),
                            speed=SpeedConfig())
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
            kv = adapter._kv(cache)
            rows = {"k": [], "v": []}
            for k, v in kv:   # [1, local heads, T, D] -> every rank's heads
                if adapter.tp is not None:
                    k, v = tp.all_gather(k.contiguous(), dim=1), tp.all_gather(v.contiguous(), dim=1)
                rows["k"].append(k[0].cpu())
                rows["v"].append(v[0].cpu())
            del cache, kv
        if tp.is_main:
            path = out / f"kvt{i}.safetensors"
            plugin.save(path, rows, extra={"doc": doc})
            reqs.append({"i": i, "doc": doc, "prompt_ids": ids, "n_ctx": n_ctx, "kv": str(path)})
            print(json.dumps({"i": i, "doc": doc, "prompt": len(ids), "n_ctx": n_ctx}), flush=True)
    if tp.is_main:
        (out / "requests.json").write_text(json.dumps(reqs))
    tp.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
