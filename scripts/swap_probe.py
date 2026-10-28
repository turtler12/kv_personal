"""Swap probes of a hybrid (attention + DeltaNet) map: receiver caches built per document from native and mapped slots.

Arms: A native | B mapped | C native DeltaNet + mapped attention | D mapped DeltaNet + native attention | F mapped with
native DeltaNet gates a / b | E no context. Teacher-forced: the stage-2 held-out rows (NLL, KL(native || arm), CBR) and
held-out doc continuations (last ``tail`` tokens' NLL) at several prefix lengths.

    python scripts/swap_probe.py --pair P --map RUN_KEY --out F [--rows 120] [--docs 16] [--bins 4096,16384,32768]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proxy_score as ps  # noqa: E402

ATTN = ("k", "v")
DELTA = ("q_pre", "k_pre", "v_pre", "a", "b")
GATES = ("a", "b")
ARMS = {"B": (), "C": DELTA, "D": ATTN, "F": GATES}
"""Arm -> the slots taken NATIVE (every other mapped slot from the map); A = all native, E = no context."""


def host(slots: dict[str, list]) -> dict[str, list]:
    return {k: [None if x is None else torch.empty(x.shape, dtype=x.dtype, pin_memory=True).copy_(x) for x in v]
            for k, v in slots.items()}


def native_slots(tgt: Any, prefix: Any, names: set[str]) -> dict[str, list]:
    with ps.recording(tgt):
        got = tgt.to_slots(tgt.prefill(ps._ids(prefix, tgt.input_device), logits_to_keep=1).cache)
    out = host({k: v for k, v in got.items() if k in names})
    del got
    torch.cuda.empty_cache()
    return out


def mapped_slots(src: Any, mapper: Any, ids: Any, names: set[str], chunk: int) -> dict[str, list]:
    from kvt.maps import bridge

    s = bridge.source_slots(src, ps._ids(ids, src.input_device))
    m = bridge.map_chunked(s, mapper, map_dtype=torch.bfloat16, chunk=chunk)
    del s
    out = host({k: v for k, v in m.items() if k in names})
    del m
    torch.cuda.empty_cache()
    return out


def arm_logits(tgt: Any, nat: dict, mp: dict, native_names: tuple[str, ...], n: int, cont: Any,
               heads: Any) -> torch.Tensor:
    from kvt.maps import bridge

    dev = tgt.input_device
    mixed = {k: (nat[k] if k in native_names else mp[k]) for k in mp}
    cache = bridge.mapped_cache(mixed, lambda s: {k: [None if x is None else x.to(dev, non_blocking=True) for x in v]
                                                  for k, v in s.items()},
                                tgt, positions=torch.arange(n, device=dev), map_dtype=None, frozen=False, head=heads)
    lg = ps.cont_logits(tgt, cache, n, cont)
    del cache
    return lg


def boot_mean(vals: np.ndarray, groups: list[str], n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    gs = sorted(set(groups))
    idx = [np.array([i for i, g in enumerate(groups) if g == x]) for x in gs]
    rng = np.random.default_rng(seed)
    bs = [vals[np.concatenate([idx[j] for j in rng.choice(len(gs), len(gs))])].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"mean": float(vals.mean()), "lo": float(lo), "hi": float(hi)}


def boot_cbr(noctx: np.ndarray, arm: np.ndarray, nat: np.ndarray, groups: list[str], n_boot: int = 2000,
             seed: int = 0) -> dict[str, float]:
    gs = sorted(set(groups))
    idx = [np.array([i for i, g in enumerate(groups) if g == x]) for x in gs]
    rng = np.random.default_rng(seed)

    def f(s: np.ndarray) -> float:
        return float((noctx[s] - arm[s]).mean() / (noctx[s] - nat[s]).mean())

    full = f(np.arange(len(groups)))
    bs = [f(np.concatenate([idx[j] for j in rng.choice(len(gs), len(gs))])) for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"mean": full, "lo": float(lo), "hi": float(hi)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--map", required=True, help="map run key")
    ap.add_argument("--rows", type=int, default=120)
    ap.add_argument("--docs", type=int, default=16)
    ap.add_argument("--bins", default="4096,16384,32768")
    ap.add_argument("--tail", type=int, default=512)
    ap.add_argument("--map-chunk", type=int, default=4096)
    ap.add_argument("--parts", default="rows,long")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from kvt import paths
    from kvt.fit import config_context, fit_inputs, stage2_data
    from kvt.maps import bridge
    from kvt.models.base import sdpa_no_cudnn
    from kvt.models.chat import seq_prefix_ids

    rec = json.loads(paths.hot(paths.map_record_rel(a.pair, a.map)).read_text())
    ctx = config_context((a.pair,))
    pair = ctx.pairs[a.pair]
    fi = ps.with_record_answers(fit_inputs(ctx, a.pair, ps.recorded_map(ctx, a.pair, rec)), rec, False)
    loaded = ps.load_pair_models(ctx, pair, a.map, rec["digest"], "bf16", (a.device,))
    src, tgt, mapper = loaded.source, loaded.decoder, loaded.slot_map
    names = {s.name for s in tgt.cache.mapped_slots}
    seq_prefix = tuple(seq_prefix_ids(ctx.models[pair.receiver], ctx.tokenizer(pair.receiver)))
    out: dict[str, Any] = {"pair": a.pair, "map": a.map, "digest": rec["digest"], "code": ps.git_sha(), "args": vars(a),
                           "arms": {"A": "native", "B": "mapped", "C": "native DeltaNet + mapped attention",
                                    "D": "mapped DeltaNet + native attention",
                                    "F": "mapped, native DeltaNet gates a/b", "E": "no context"}}
    outp = Path(a.out)
    parts = set(a.parts.split(","))
    t0 = time.time()

    if "rows" in parts:
        exs = list(stage2_data(fi).heldout)[:a.rows]
        rows = []
        for j, ex in enumerate(exs):
            r_idx = [i for i, m in enumerate(ex.mask) if m]
            n = len(ex.prefix)
            if len(ex.source_ids) != n:
                ps.log(f"row {ex.id}: source ids {len(ex.source_ids)} != prefix {n}; skipped")
                continue
            with torch.no_grad(), sdpa_no_cudnn():
                native = ps.native_logits(tgt, ex.prefix, ex.cont)
                nat = native_slots(tgt, ex.prefix, names)
                mp = mapped_slots(src, mapper, ex.source_ids, names, a.map_chunk)
                # the mapped prefix covers source_ids; positions beyond (a native chat head) come from head rows
                heads = bridge.HeadRows(slots=bridge.native_head_slots(tgt, ex.prefix[:ex.head]),
                                        length=ex.head) if ex.head else None
                row: dict[str, Any] = {"id": ex.id, "group": ex.group, "prefix": n, "nll": {}, "kl": {}}
                row["nll"]["A"] = ps.mean(ps.nll_rows(native, ex.cont, r_idx))
                base = ps.head_ids(ex.prefix, ex.head, seq_prefix)
                e = ps.native_logits(tgt, base, ex.cont)
                row["nll"]["E"] = ps.mean(ps.nll_rows(e, ex.cont, r_idx))
                row["kl"]["E"] = ps.kl_mean(native, e, r_idx)
                del e
                for arm, nn in ARMS.items():
                    lg = arm_logits(tgt, nat, mp, nn, n, ex.cont, heads)
                    row["nll"][arm] = ps.mean(ps.nll_rows(lg, ex.cont, r_idx))
                    row["kl"][arm] = ps.kl_mean(native, lg, r_idx)
                    del lg
                del native, nat, mp
            torch.cuda.empty_cache()
            rows.append(row)
            if j % 10 == 0 or j == len(exs) - 1:
                ps.log(f"rows {j + 1}/{len(exs)} ({time.time() - t0:.0f}s): kl " +
                       " ".join(f"{k}:{v:.4f}" for k, v in row["kl"].items()))
        g = [str(r["group"]) for r in rows]
        nat_v, nox = (np.array([r["nll"][k] for r in rows]) for k in ("A", "E"))
        summ = {}
        for arm in ("B", "C", "D", "F", "E"):
            v = np.array([r["nll"][arm] for r in rows])
            summ[arm] = {"nll": boot_mean(v, g), "kl": boot_mean(np.array([r["kl"][arm] for r in rows]), g),
                         "cbr": boot_cbr(nox, v, nat_v, g)}
        summ["A"] = {"nll": boot_mean(nat_v, g)}
        for x, y in (("C", "D"), ("B", "C"), ("B", "D"), ("B", "F")):
            summ[f"{x}-{y}"] = {"kl": boot_mean(np.array([r["kl"][x] - r["kl"][y] for r in rows]), g)}
        out["rows"] = {"n": len(rows), "summary": summ, "rows": rows}
        ps.write(outp, out)
        ps.log(json.dumps(summ, indent=1))

    if "long" in parts:
        bins = [int(b) for b in a.bins.split(",")]
        docs = list(fi.docs.select)[:a.docs]
        lrows = []
        for j, d in enumerate(docs):
            ids = tuple(d.ids)
            cont = ids[-(a.tail + 1):]
            r_idx = list(range(a.tail))
            with torch.no_grad(), sdpa_no_cudnn():
                e = ps.native_logits(tgt, seq_prefix, cont)
                nll_e = ps.mean(ps.nll_rows(e, cont, r_idx))
                del e
                for b, n, start in ps.long_windows(ids, seq_prefix, bins, a.tail):
                    prefix = (*seq_prefix, *ids[start:len(ids) - a.tail - 1])
                    native = ps.native_logits(tgt, prefix, cont)
                    nat = native_slots(tgt, prefix, names)
                    mp = mapped_slots(src, mapper, prefix, names, a.map_chunk)
                    row = {"doc": d.id, "bin": b, "prefix": n, "nll": {"A": ps.mean(ps.nll_rows(native, cont, r_idx)),
                                                                      "E": nll_e}, "kl": {}}
                    for arm, nn in ARMS.items():
                        lg = arm_logits(tgt, nat, mp, nn, n, cont, None)
                        row["nll"][arm] = ps.mean(ps.nll_rows(lg, cont, r_idx))
                        row["kl"][arm] = ps.kl_mean(native, lg, r_idx)
                        del lg
                    del native, nat, mp
                    torch.cuda.empty_cache()
                    lrows.append(row)
                    ps.log(f"doc {j + 1}/{len(docs)} bin {b} ({time.time() - t0:.0f}s): kl " +
                           " ".join(f"{k}:{v:.4f}" for k, v in row["kl"].items()))
        lsum: dict[str, Any] = {}
        for b in bins:
            rs = [r for r in lrows if r["bin"] == b]
            if not rs:
                continue
            g = [str(r["doc"]) for r in rs]
            nat_v, nox = (np.array([r["nll"][k] for r in rs]) for k in ("A", "E"))
            s: dict[str, Any] = {"n": len(rs), "prefix_mean": float(np.mean([r["prefix"] for r in rs])),
                                 "A": {"nll": boot_mean(nat_v, g)}, "E": {"nll": boot_mean(nox, g)}}
            for arm in ARMS:
                v = np.array([r["nll"][arm] for r in rs])
                s[arm] = {"nll": boot_mean(v, g), "kl": boot_mean(np.array([r["kl"][arm] for r in rs]), g),
                          "dnll": boot_mean(v - nat_v, g), "cbr": boot_cbr(nox, v, nat_v, g)}
            s["C-D"] = {"kl": boot_mean(np.array([r["kl"]["C"] - r["kl"]["D"] for r in rs]), g)}
            lsum[str(b)] = s
        out["long"] = {"summary": lsum, "rows": lrows}
        ps.write(outp, out)
        ps.log(json.dumps(lsum, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
