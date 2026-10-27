"""Gemma-4 gate phase B (any python with torch, the server up): per ``requests.json`` prompt of ``gemma4_prep.py``,
greedy decode of vLLM's own prefill (dumping its prefix rows) vs the prompt with kvt's native rows injected (dumped back
in the same request), plus the injection with the full layers' or the sliding layers' rows zeroed (each must change
the decode); injection counter, token agreement, injected rows read back bit-exact, kvt vs vLLM rows per layer type
-> ``<dir>/gate.json``. ``python kvt_vllm/gates/gemma4_server.py --dir D --port 8102 --model gemma-4-31b``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt_vllm.gates.gqa_server import complete, counter  # noqa: E402
from kvt_vllm.gemma4 import Gemma4File, save_gemma4  # noqa: E402


def layers_of(f: Gemma4File) -> list[int]:
    return [i for i, x in enumerate(f.meta.first) if x >= 0]


def rows(f: Gemma4File, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    return f.kv(layer, slice(None), f.meta.first[layer], f.meta.n_ctx)


def zeroed(src: Gemma4File, out: Path, which: str) -> Path:
    """``src`` with the rows of its full (``which = "full"``) or sliding layers set to zero."""
    full = max(f.shape(i)[1] for i in layers_of(src))
    k: list[torch.Tensor | None] = [None] * len(src.meta.first)
    v: list[torch.Tensor | None] = [None] * len(src.meta.first)
    for i in layers_of(src):
        a, b = rows(src, i)
        hit = (a.shape[1] == full) == (which == "full")
        k[i], v[i] = (torch.zeros_like(a), torch.zeros_like(b)) if hit else (a, b)
    save_gemma4(out, k, v, n_ctx=src.meta.n_ctx, extra={"zeroed": which})
    return out


def compare(ref: Gemma4File, got: Gemma4File) -> dict[str, Any]:
    """Per layer type (by row count: full layers hold n_ctx rows): worst ||got - ref|| / ||ref|| of k and v, and
    whether every row is bit-equal."""
    out: dict[str, Any] = {"bit_equal": True}
    for i in layers_of(ref):
        kind = "full" if ref.shape(i)[1] == ref.meta.n_ctx else "sliding"
        if got.meta.first[i] != ref.meta.first[i]:
            raise ValueError(f"layer {i}: rows from {got.meta.first[i]} vs {ref.meta.first[i]}")
        for name, a, b in zip(("k", "v"), rows(got, i), rows(ref, i), strict=True):
            err = float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))
            key = f"{kind}_{name}_worst"
            out[key] = max(out.get(key, 0.0), err)
            out["bit_equal"] &= bool(torch.equal(a, b))
    return out


def agree(a: dict[str, Any], b: dict[str, Any]) -> int:
    """Leading tokens of ``a`` and ``b`` that agree."""
    return next((j for j, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=False)) if x != y),
                min(len(a["ids"]), len(b["ids"])))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--tokens", type=int, default=128)
    a = ap.parse_args()
    d, base = Path(a.dir), f"http://127.0.0.1:{a.port}"
    out = []
    for r in json.loads((d / "requests.json").read_text()):
        i, n = r["i"], r["n_ctx"]
        kv = {"kvt_n_ctx": n, "kvt_row": f"gate/{i}"}
        nat = complete(base, a.model, r["prompt_ids"], a.tokens, {"kvt_dump": str(d / f"vllm{i}.safetensors"),
                                                                  "kvt_dump_n": n})
        c0 = counter(base)
        inj = complete(base, a.model, r["prompt_ids"], a.tokens,
                       {**kv, "kvt_kv": r["kv"], "kvt_dump": str(d / f"inj{i}.safetensors"), "kvt_dump_n": n})
        c1 = counter(base)
        kvt = Gemma4File(r["kv"])
        zero = {w: complete(base, a.model, r["prompt_ids"], a.tokens,
                            {**kv, "kvt_kv": str(zeroed(kvt, d / f"zero_{w}{i}.safetensors", w))})
                for w in ("full", "sliding")}
        same = agree(nat, inj)
        k = min(len(nat["lp"]), len(inj["lp"]), same)
        lp = [abs(x - y) for x, y in zip(nat["lp"][:k], inj["lp"][:k], strict=False)]
        rec = {"i": i, "doc": r["doc"], "prompt": len(r["prompt_ids"]), "n_ctx": n, "tokens": len(nat["ids"]),
               "identical_prefix": same, "identical": nat["ids"] == inj["ids"],
               "mean_abs_dlogprob": sum(lp) / max(1, len(lp)), "max_abs_dlogprob": max(lp, default=0.0),
               "counter_delta": c1 - c0, "zero_full_agree": agree(zero["full"], inj),
               "zero_sliding_agree": agree(zero["sliding"], inj), "native_s": round(nat["s"], 2),
               "injected_s": round(inj["s"], 2),
               "injected_readback": compare(kvt, Gemma4File(d / f"inj{i}.safetensors")),
               "vllm_vs_kvt": compare(kvt, Gemma4File(d / f"vllm{i}.safetensors"))}
        rec["pass"] = (rec["counter_delta"] == n and rec["injected_readback"]["bit_equal"]
                       and rec["zero_full_agree"] < same and rec["zero_sliding_agree"] < same)
        print(json.dumps(rec), flush=True)
        out.append(rec)
    (d / "gate.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
