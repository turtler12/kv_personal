"""Held-out continuation KL of SAVED mappers at several context lengths (forward passes only, no training).

The learned stages pick checkpoints by held-out final-logit KL on 1k-token FineWeb docs (kvt/distill.py). This tool
measures the same quantity at ANY context length, on any doc set, through the evaluation path (kvt.arm.bridge_cache),
to test whether a long-context held-out KL ranks mappers the way the downstream evals (needle / long QA) do.

For each doc (token ids, longest length first) and each length L: A prefills doc[:L-cont]; the cache is bridged into
B; B runs doc[L-cont:L] on the mapped cache (student). Teacher = B's native logits at the same positions (B over
doc[:L]). KL(teacher || student) over the full vocab, averaged over the cont positions (kvt.distill.full_forward_kl).
Reference row "A alone": KL(B || A) with both models reading doc[:L] natively.

With --local-window W the tool also scores how much each continuation token DEPENDS ON DISTANT CONTEXT:
dep_i = KL(B on doc[:L] || B on only the W tokens before the continuation) per position, and writes per-position
arrays (dep, and the mapped KL per mapper) to <out>.npz, so far-context-weighted KLs can be computed offline
(e.g. the mapped KL averaged over the top-10% most context-dependent positions).

    python tools/heldout_kl.py --prefill 1.7B --decode 4B --docs longctx_heldout.json \\
        --lengths 1024 4096 16384 32768 --mapper kv_d200=/path/a.safetensors --mapper hf_d50=/path/b.safetensors \\
        --out kl_1.7B-4B.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    import torch

    from kvt import arm as arm_mod
    from kvt.decode import decode_boundary
    from kvt.distill import full_forward_kl
    from kvt.mapper import load_mapper_artifact
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model

    ap = argparse.ArgumentParser(prog="tools/heldout_kl.py")
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--docs", required=True, help='JSON {"docs": [{"ids": [...]}, ...]}')
    ap.add_argument("--n-docs", type=int, default=None)
    ap.add_argument("--lengths", type=int, nargs="+", required=True)
    ap.add_argument("--cont", type=int, default=128)
    ap.add_argument("--mapper", action="append", default=[], help="name=path (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--local-window", type=int, default=0, help="score far-context dependency (0 = off)")
    a = ap.parse_args(argv)
    import numpy as np

    def per_pos_kl(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        tp = torch.log_softmax(t.float(), -1)
        return (tp.exp() * (tp - torch.log_softmax(s.float(), -1))).sum(-1)

    pos: dict[str, np.ndarray] = {}

    docs = [d["ids"] for d in json.loads(Path(a.docs).read_text())["docs"]][: a.n_docs]
    short = [i for i, d in enumerate(docs) if len(d) < max(a.lengths)]
    if short:
        raise ValueError(f"docs {short} are shorter than {max(a.lengths)} tokens")
    src = load_model(a.prefill, device=a.device, dtype="bfloat16").model.eval()
    dst = load_model(a.decode, device=a.device, dtype="bfloat16").model.eval()
    srope, trope = QwenRotaryAdapter(src), QwenRotaryAdapter(dst)
    c = a.cont

    def ids(x: list[int]) -> torch.Tensor:
        return torch.tensor([x], dtype=torch.long, device=a.device)

    # teacher (B native) and the A-alone reference, once per (doc, length); teacher kept on the host in bf16
    t0 = time.time()
    teacher: dict[tuple[int, int], torch.Tensor] = {}
    out: dict[str, dict[str, list[float]]] = {"A alone": {str(L): [] for L in a.lengths}}
    with torch.inference_mode():
        for i, d in enumerate(docs):
            for L in a.lengths:
                t = dst(input_ids=ids(d[:L]), use_cache=False, logits_to_keep=c).logits[0]
                s = src(input_ids=ids(d[:L]), use_cache=False, logits_to_keep=c).logits[0]
                out["A alone"][str(L)].append(float(full_forward_kl(t, s.to(t.device))))
                teacher[(i, L)] = t.to("cpu", torch.bfloat16)
                if a.local_window:
                    loc = dst(input_ids=ids(d[L - c - a.local_window: L]), use_cache=False, logits_to_keep=c).logits[0]
                    pos[f"dep|{i}|{L}"] = per_pos_kl(t, loc).cpu().numpy()
                    pos[f"A alone|{i}|{L}"] = per_pos_kl(t, s.to(t.device)).cpu().numpy()
    print(f"[heldout_kl] teacher + A-alone for {len(docs)} docs x {a.lengths}: {time.time() - t0:.0f}s", flush=True)

    for spec in a.mapper:
        name, path = spec.split("=", 1)
        t0 = time.time()
        art = load_mapper_artifact(path, device=a.device)
        res = {str(L): [] for L in a.lengths}
        with torch.inference_mode():
            for i, d in enumerate(docs):
                for L in a.lengths:
                    cache = src(input_ids=ids(d[: L - c]), use_cache=True, logits_to_keep=1).past_key_values
                    bridged = arm_mod.bridge_cache(src, dst, art, cache, bridge="mapped", source_rope=srope,
                                                   target_rope=trope)
                    del cache
                    s = decode_boundary(dst, ids(d[L - c: L]), bridged).logits[0]
                    del bridged
                    kl = per_pos_kl(teacher[(i, L)].to(a.device), s)
                    res[str(L)].append(float(kl.mean()))
                    if a.local_window:
                        pos[f"{name}|{i}|{L}"] = kl.cpu().numpy()
        out[name] = res
        del art
        torch.cuda.empty_cache()
        means = "  ".join(f"{L}: {sum(v) / len(v):.4f}" for L, v in res.items())
        print(f"[heldout_kl] {name}: {means}  ({time.time() - t0:.0f}s)", flush=True)
        Path(a.out).write_text(json.dumps({"prefill": a.prefill, "decode": a.decode, "cont": c,
                                           "lengths": a.lengths, "n_docs": len(docs), "kl": out}, indent=1))
        if a.local_window:
            np.savez(Path(a.out).with_suffix(".npz"), **pos)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
