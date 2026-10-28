"""Qwen3.5 / 3.8 gate phase B (any python, the server up): per ``requests.json`` prompt of ``gdn_prep.py``: (1) vLLM's
own prefill of the prefix alone, dumped after its step (k / v rows and the DeltaNet states as of n_ctx) vs kvt's
rows: relative error per slot; (2) the prefix injected, dumped right after the fill: must equal kvt's file bit for
bit; (3) greedy decode of the whole prompt, vLLM's prefill vs injected: token agreement, log-prob gap, injection
counter -> ``<dir>/gate.json``. ``python kvt_vllm/gates/gdn_server.py --dir D --port 8105 --model qwen3.8-27b``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt_vllm.gates.gqa_server import complete, counter  # noqa: E402
from kvt_vllm.gdn import GdnFile  # noqa: E402

SLOTS = ("k", "v", "conv", "ssm")


def _rows(f: GdnFile, name: str, layer: int, n: int):  # noqa: ANN202
    if name in ("k", "v"):
        return f.kv(layer, slice(None), 0, n)[name == "v"]
    return f.conv(layer) if name == "conv" else f.ssm(layer)


def compare(kvt: GdnFile, got: GdnFile, n: int) -> tuple[dict[str, float], bool]:
    """(relative error ||got - kvt|| / ||kvt|| per slot, mean and worst over layers; bit-equal everywhere)."""
    errs: dict[str, list[float]] = {s: [] for s in SLOTS}
    exact = True
    for name in SLOTS:
        for i in (kvt.geo.attn if name in ("k", "v") else kvt.geo.delta):
            a, b = _rows(got, name, i, n), _rows(kvt, name, i, n)
            exact = exact and a.dtype == b.dtype and a.shape == b.shape and bool((a == b).all())
            errs[name].append(float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)))
    out = {f"{k}_{s}": f(v) for k, v in errs.items() for s, f in (("mean", lambda x: sum(x) / len(x)), ("worst", max))}
    return out, exact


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
        n, ids = r["n_ctx"], r["prompt_ids"]
        kvt = GdnFile(r["kv"])
        own, inj_dump = d / f"vllm{r['i']}.safetensors", d / f"inj{r['i']}.safetensors"
        complete(base, a.model, ids[:n], 1, {"kvt_dump": str(own), "kvt_dump_n": n})
        nat = complete(base, a.model, ids, a.tokens, None)
        c0 = counter(base)
        inj = complete(base, a.model, ids, a.tokens, {"kvt_kv": r["kv"], "kvt_n_ctx": n, "kvt_row": f"gate/{r['i']}",
                                                      "kvt_dump": str(inj_dump), "kvt_dump_n": n,
                                                      "kvt_dump_at": "fill"})
        c1 = counter(base)
        same = next((j for j, (x, y) in enumerate(zip(nat["ids"], inj["ids"], strict=False)) if x != y),
                    min(len(nat["ids"]), len(inj["ids"])))
        k = min(len(nat["lp"]), len(inj["lp"]), same)
        lp = [abs(x - y) for x, y in zip(nat["lp"][:k], inj["lp"][:k], strict=False)]
        own_err, _ = compare(kvt, GdnFile(own), n)
        _, inj_exact = compare(kvt, GdnFile(inj_dump), n)
        rec = {"i": r["i"], "doc": r["doc"], "prompt": len(ids), "n_ctx": n, "layout_equal": r.get("layout_equal"),
               "injected_exact": inj_exact, "counter_delta": c1 - c0, "tokens": len(nat["ids"]),
               "identical_prefix": same, "identical": nat["ids"] == inj["ids"],
               "mean_abs_dlogprob": sum(lp) / max(1, len(lp)), "max_abs_dlogprob": max(lp, default=0.0),
               "native_s": round(nat["s"], 2), "injected_s": round(inj["s"], 2),
               **{f"vllm_vs_kvt_{k}": v for k, v in own_err.items()}}
        print(json.dumps(rec), flush=True)
        out.append(rec)
    (d / "gate.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
