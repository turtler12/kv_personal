"""GQA gate phase B (any python, the server up): per ``requests.json`` prompt of ``gqa_prep.py``, greedy decode of
vLLM's own prefill (dumping its prefix rows) vs the same prompt with kvt's native rows injected, next to vLLM's own
rows re-injected (the injection path's own noise: the tail runs over a cache); token agreement, chosen-token log-probs,
the injection counter, kvt vs vLLM rows per layer -> ``<dir>/gate.json``.
``python kvt_vllm/gates/gqa_server.py --dir D --port 8101 --model hy3``."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt_vllm.gqa import GqaFile, save_gqa  # noqa: E402

COUNTER = re.compile(r"^vllm:external_prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9.eE+]+)", re.M)


def post(url: str, body: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def counter(base: str) -> float:
    with urllib.request.urlopen(f"{base}/metrics", timeout=60) as r:
        return sum(float(x) for x in COUNTER.findall(r.read().decode()))


def complete(base: str, model: str, ids: list[int], n: int, params: dict[str, Any] | None) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "prompt": ids, "max_tokens": n, "temperature": 0.0, "logprobs": 1,
                            "return_token_ids": True, "ignore_eos": True}
    if params:
        body["kv_transfer_params"] = params
    t = time.time()
    ch = post(f"{base}/v1/completions", body)["choices"][0]
    return {"ids": ch.get("token_ids") or [], "lp": (ch.get("logprobs") or {}).get("token_logprobs") or [],
            "s": time.time() - t}


def rows_err(kvt: GqaFile, dumps: list[GqaFile], n: int) -> dict[str, float]:
    """Relative error ||vllm - kvt|| / ||kvt|| of k and v per layer (mean and worst over layers)."""
    import torch

    dumps = sorted(dumps, key=lambda f: f.meta.head0)
    out: dict[str, list[float]] = {"k": [], "v": []}
    for i in range(kvt.meta.layers):
        ref = kvt.kv(i, slice(None), 0, n)
        got = [torch.cat([f.kv(i, slice(None), 0, n)[j] for f in dumps]) for j in (0, 1)]
        for j, name in enumerate(("k", "v")):
            a, b = got[j].float(), ref[j].float()
            out[name].append(float((a - b).norm() / b.norm().clamp_min(1e-12)))
    return {f"{k}_{s}": f(v) for k, v in out.items() for s, f in (("mean", lambda x: sum(x) / len(x)),
                                                                   ("worst", max))}


def agree(a: dict[str, Any], b: dict[str, Any]) -> tuple[int, list[float]]:
    """(tokens before the first difference, |log-prob differences| of the chosen tokens before it)."""
    same = next((j for j, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=False)) if x != y),
                min(len(a["ids"]), len(b["ids"])))
    k = min(len(a["lp"]), len(b["lp"]), same)
    return same, [abs(x - y) for x, y in zip(a["lp"][:k], b["lp"][:k], strict=False)]


def merged(dumps: list[GqaFile], out: Path) -> Path:
    """One cache file of every rank's dumped heads (the plugin's own format), for re-injection."""
    import torch

    dumps = sorted(dumps, key=lambda f: f.meta.head0)
    m = dumps[0].meta
    kv = [[torch.cat([f.kv(i, slice(None), 0, m.n_ctx)[j] for f in dumps]) for i in range(m.layers)] for j in (0, 1)]
    save_gqa(out, kv[0], kv[1], extra={"dump": "vllm"})
    return out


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
        dump = d / f"vllm{r['i']}.safetensors"
        nat = complete(base, a.model, r["prompt_ids"], a.tokens, {"kvt_dump": str(dump), "kvt_dump_n": r["n_ctx"]})
        c0 = counter(base)
        inj = complete(base, a.model, r["prompt_ids"], a.tokens,
                       {"kvt_kv": r["kv"], "kvt_n_ctx": r["n_ctx"], "kvt_row": f"gate/{r['i']}"})
        c1 = counter(base)
        dumps = sorted(d.glob(f"vllm{r['i']}.safetensors*"))
        again = complete(base, a.model, r["prompt_ids"], a.tokens,   # vLLM's own rows back in: the baseline
                         {"kvt_kv": str(merged([GqaFile(p) for p in dumps], d / f"re{r['i']}.safetensors")),
                          "kvt_n_ctx": r["n_ctx"], "kvt_row": f"gate/re{r['i']}"})
        same, lp = agree(nat, inj)
        re_same, re_lp = agree(nat, again)
        rec = {"i": r["i"], "doc": r["doc"], "prompt": len(r["prompt_ids"]), "n_ctx": r["n_ctx"],
               "tokens": len(nat["ids"]), "identical_prefix": same, "identical": nat["ids"] == inj["ids"],
               "reinject_identical_prefix": re_same, "reinject_mean_abs_dlogprob": sum(re_lp) / max(1, len(re_lp)),
               "mean_abs_dlogprob": sum(lp) / max(1, len(lp)), "max_abs_dlogprob": max(lp, default=0.0),
               "counter_delta": c1 - c0, "native_s": round(nat["s"], 2), "injected_s": round(inj["s"], 2),
               **(rows_err(GqaFile(r["kv"]), [GqaFile(p) for p in dumps], r["n_ctx"]) if dumps else {})}
        print(json.dumps(rec), flush=True)
        out.append(rec)
    (d / "gate.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
