"""Stage-1 checks of qwen3.5-0.8b__qwen3.5-4b:sup1k with the h-feature slot scheme, on the held-out select docs, in ONE
process (same kernels for every arm), reading each nu's base map from the nu sweep's stage-1 resume units:

* scale: native 4B / native 0.8B boundary NLL (cache of [0, L-2) by the model's own prefill, decode token L-2, NLL
  of token L-1);
* ORACLE through the identical held-out NLL code path (kvt.methods.nrmse._run): B's own captured slots (stride 1)
  -> ``mapped_cache`` with an identity mapper -> from_slots (cache dtype bf16) -> decode L-2;
* zero-S floors: DeltaNet slots zeroed (S = 0, conv state 0) with true / mapped attention;
* the map: ALL of B's prefix cache from the map (attention K / V and every DeltaNet layer's q/k/v/a/b), via
  ``map_slots`` + ``from_slots`` and via ``mapped_cache`` (the sweep's path; must agree);
* per (slot, layer) held-out NRMSE (bf16-rounded features, fp32 map, as the canonical pass) and the in-sample NRMSE
  per (slot, layer) from each nu's stage-1 record (read off the moments), plus the solve fallbacks.

Writes <out>/diag.json and <out>/diag.md."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from kvt.config.keys import job_key
from kvt.config.schema import SpeedConfig
from kvt.fit import BASE_MAP, BASE_RECORD, Models, config_context, fit_inputs, stage1_key
from kvt.maps.artifact import SlotMap
from kvt.maps.bridge import map_slots, mapped_cache
from kvt.methods.nrmse import _predict
from kvt.stats.capture import doc_slots
from kvt.stats.moments import round_features
from kvt.store.checkpoint import Checkpoint

PAIR, MAP = "qwen3.5-0.8b__qwen3.5-4b", "sup1k"
DELTA = ("q_pre", "k_pre", "v_pre", "a", "b")
ATTN = ("k", "v")
COMBOS = {   # name -> (mapped slots, zeroed slots); every other slot = B's true slot. Reported map number: all_mapped
    "all_mapped": ((*ATTN, *DELTA), ()),
}


def unit(fi, nu: int) -> Checkpoint:
    key = stage1_key(fi.ctx, replace(fi.method.stage1, nu=nu), fi.src, fi.tgt, fi.schemes, fi.docs.sha, fi.stats_key)
    return Checkpoint(job_key("stage1", key, {}), {"docs": fi.docs.sha}, owner=key)


def mix(true, mapped, which, P: int, zero=()):
    """B's true slots of [0, P) with ``which`` taken from ``mapped`` and ``zero`` zeroed (mapped slots only)."""
    out = {}
    for s in (*ATTN, *DELTA):
        src = mapped if s in which else true
        out[s] = [None if t is None else (torch.zeros_like(t[:, :P]) if s in zero else src[s][i][:, :P])
                  for i, t in enumerate(true[s])]
    return out


def decode_nll(tgt, cache, ids: torch.Tensor, P: int) -> float:
    logits = tgt.forward(ids[:, P:P + 1], cache, position_ids=torch.tensor([[P]], device=tgt.input_device)).logits
    return float(F.cross_entropy(logits[:, -1, :].float(), ids[:, P + 1]).item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nus", default="1,2,3,4,5,6")
    ap.add_argument("--docs", type=int, default=32)
    ap.add_argument("--out", default="scratchpads/qwen35/results/s1fix_diag")
    a = ap.parse_args()
    nus = [int(x) for x in a.nus.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fi = fit_inputs(config_context((PAIR,)), PAIR, MAP)
    src, tgt = Models(fi, SpeedConfig().over(fi.pair.speed), train=False, devices=None)()
    dev = tgt.input_device
    recs = {nu: json.loads((unit(fi, nu).root / BASE_RECORD).read_text()) for nu in nus}
    maps = {nu: SlotMap.load(unit(fi, nu).root / BASE_MAP) for nu in nus}          # host; staged per doc
    nll: dict[str, list[float]] = {}
    sums: dict[str, torch.Tensor] = {}                                                 # f"{nu}|{slot}|{layer}" -> [sse, syy]
    docs = fi.docs.select[: a.docs]
    t0 = time.time()
    for di, d in enumerate(docs):
        ids = torch.tensor([list(d.ids)], dtype=torch.long)
        L = ids.shape[1]
        P = L - 2
        ids_t = ids.to(dev)
        pos = torch.arange(P, dtype=torch.long)
        with torch.no_grad():
            for name, m in (("native_4b", tgt), ("native_0.8b", src)):
                c = m.prefill(ids[:, :P].to(m.input_device), logits_to_keep=1).cache
                nll.setdefault(name, []).append(decode_nll(m, c, ids.to(m.input_device), P))
                del c
            s_full = {s: v for s, v in doc_slots(src, ids, stride=1).items() if s in ("h", *ATTN)}   # what maps read
            t_full = {s: v for s, v in doc_slots(tgt, ids, stride=1).items() if s != "h"}        # what maps write
            pre_t = {s: [None if t is None else t[:, :P] for t in per] for s, per in t_full.items()}
            c = mapped_cache(pre_t, lambda sl: sl, tgt, positions=pos, map_dtype=None, cache_dtype=src.dtype,
                             frozen=False)
            nll.setdefault("oracle_identity_map", []).append(decode_nll(tgt, c, ids_t, P))
            del c
            c = tgt.from_slots(mix(t_full, t_full, (), P, zero=DELTA), positions=pos.to(dev), dtype=src.dtype,
                               frozen=False)
            nll.setdefault("zeroS_trueattn", []).append(decode_nll(tgt, c, ids_t, P))
            del c
            s_r = {s: [None if t is None else round_features(t) for t in per] for s, per in s_full.items()}
            t_r = {s: [None if t is None else round_features(t) for t in per] for s, per in t_full.items()}
            pre_s = {s: [None if t is None else t[:, :P] for t in per] for s, per in s_full.items()}
            for nu in nus:
                m = maps[nu].to(dev)
                for lm in m.layers:                                   # held-out NRMSE per (slot, layer)
                    x = torch.cat([s_r[sl][layer].to(dev) for layer, sl in lm.inputs], dim=-1)
                    pred = _predict(lm, x.reshape(-1, x.shape[-1])).double()
                    y = t_r[lm.target_slot][lm.target_layer].to(dev).reshape(pred.shape).double()
                    k = f"{nu}|{lm.target_slot}|{lm.target_layer}"
                    part = torch.stack([((pred - y) ** 2).sum(), (y * y).sum()])
                    sums[k] = part if k not in sums else sums[k] + part
                    del x, pred, y
                mapped = map_slots(pre_s, m, map_dtype=src.dtype)      # == mapped_cache's mapping
                for cn, (which, zero) in COMBOS.items():
                    c = tgt.from_slots(mix(pre_t, mapped, which, P, zero=zero), positions=pos.to(dev),
                                       dtype=src.dtype, frozen=False)
                    nll.setdefault(f"nu{nu}.{cn}", []).append(decode_nll(tgt, c, ids_t, P))
                    del c
                c = mapped_cache(pre_s, m, tgt, positions=pos, map_dtype=src.dtype, cache_dtype=src.dtype,
                                 frozen=False)
                nll.setdefault(f"nu{nu}.all_mapped_via_mapped_cache", []).append(decode_nll(tgt, c, ids_t, P))
                del c, mapped, m
            del s_full, t_full, s_r, t_r, pre_s, pre_t
            torch.cuda.empty_cache()
        print(f"doc {di + 1}/{len(docs)} {time.time() - t0:.0f}s " +
              " ".join(f"{k}={v[-1]:.3f}" for k, v in nll.items() if not k.startswith("nu") or k.endswith(
                  ("all_mapped", "mappedDN_trueattn", "trueDN_mappedattn"))), flush=True)
    write(nll, sums, recs, nus, len(docs), tgt, fi, out)


def write(nll, sums, recs, nus, n_docs, tgt, fi, out: Path) -> None:
    tc = tgt.cache
    host = {k: v.cpu().tolist() for k, v in sums.items()}
    held = {nu: {s: {str(i): math.sqrt(host[f"{nu}|{s}|{i}"][0] / host[f"{nu}|{s}|{i}"][1]) for i in tc.slot(s).layers}
                 for s in (*ATTN, *DELTA)} for nu in nus}
    held_pooled = {nu: {s: math.sqrt(sum(host[f"{nu}|{s}|{i}"][0] for i in tc.slot(s).layers) /
                                     sum(host[f"{nu}|{s}|{i}"][1] for i in tc.slot(s).layers))
                        for s in (*ATTN, *DELTA)} for nu in nus}
    mean = {k: sum(v) / len(v) for k, v in nll.items()}
    res = {"pair": PAIR, "map": MAP, "nus": nus, "docs": n_docs, "doc_set": fi.docs.spec, "docs_sha": fi.docs.sha,
           "stats_key": fi.stats_key, "nll": {k: {"mean": mean[k], "per_doc": v} for k, v in nll.items()},
           "heldout_nrmse_layers": held, "heldout_nrmse": held_pooled,
           "train_nrmse": {nu: recs[nu]["nrmse_train"] for nu in nus},
           "train_nrmse_layers": {nu: recs[nu]["nrmse_train_layers"] for nu in nus},
           "solve_fallbacks": {nu: recs[nu]["solve_fallbacks"] for nu in nus},
           "record_heldout_nrmse": {nu: recs[nu].get("nrmse") for nu in nus}}
    md = [f"# Stage-1 checks {PAIR}:{MAP}, h-feature scheme ({n_docs} held-out select docs x 32768 tokens, one "
          "process)", "", "Boundary NLL = NLL of token L-1, cache of [0, L-2), decode token L-2 (mean over docs).", "",
          "| arm | mean NLL |", "|---|---|"]
    md += [f"| {k} | {mean[k]:.4f} |" for k in ("native_4b", "native_0.8b", "oracle_identity_map", "zeroS_trueattn")]
    md += ["", "| nu | " + " | ".join(COMBOS) + " | all mapped via mapped_cache |", "|---|" + "---|" * (len(COMBOS) + 1)]
    for nu in nus:
        md.append(f"| {nu} | " + " | ".join(f"{mean[f'nu{nu}.{c}']:.4f}" for c in COMBOS) +
                  f" | {mean[f'nu{nu}.all_mapped_via_mapped_cache']:.4f} |")
    md += ["", "## NRMSE per slot: in-sample (train, off the moments) / held-out (select docs)", "",
           "| nu | " + " | ".join(f"{s} train / held" for s in (*ATTN, *DELTA)) + " | fallbacks |",
           "|---|" + "---|" * (len(ATTN) + len(DELTA) + 1)]
    for nu in nus:
        tr = recs[nu]["nrmse_train"]
        md.append(f"| {nu} | " + " | ".join(f"{tr[s]:.4f} / {held_pooled[nu][s]:.4f}" for s in (*ATTN, *DELTA)) +
                  f" | {json.dumps(recs[nu]['solve_fallbacks'])} |")
    for nu in nus:
        trl = recs[nu]["nrmse_train_layers"]
        for kind, slots in (("attention", ATTN), ("DeltaNet", DELTA)):
            md += ["", f"### nu = {nu}, {kind} layers: train / held-out NRMSE", "",
                   "| layer | " + " | ".join(slots) + " |", "|---|" + "---|" * len(slots)]
            for i in tc.slot(slots[0]).layers:
                md.append(f"| {i} | " + " | ".join(f"{trl[s][str(i)]:.4f} / {held[nu][s][str(i)]:.4f}"
                                                    for s in slots) + " |")
    (out / "diag.json").write_text(json.dumps(res, indent=1))
    (out / "diag.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
