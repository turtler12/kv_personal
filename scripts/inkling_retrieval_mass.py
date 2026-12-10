"""Measure native and translated attention to known evidence on the synthetic fit panel."""

import argparse
import json
from pathlib import Path

import torch

from scripts.inkling_query_grounded_fit import attention, load_doc, query_data, read
from scripts.inkling_ridge_fit import atomic_save
from scripts.inkling_shared_global_fit import GLOBAL


def run(a):
    gold = {r["uid"]: r for r in (json.loads(s) for s in a.gold.read_text().splitlines())}
    docs = read(a.data / "manifest.json")["docs"]
    out = []
    for d in docs:
        kv, qs = load_doc(a, d, a.rank, verify=False)
        pred = torch.load(a.priors / d["file"], mmap=True, weights_only=True)["baseline"]
        end = kv["prefix_length"]
        lo, hi = gold[d["id"]]["gold_token_span"]
        assert gold[d["id"]]["in_translated_prefix"] and 0 <= lo < hi <= end
        cols = slice(a.rank * 128, (a.rank + 1) * 128)
        for g, visit in enumerate(GLOBAL):
            native = qs["visits"][visit]
            q, bias, sinks, _ = query_data(native, torch.arange(len(kv["y"])), slice(None))
            nk = kv["y"][:, 2 * g, cols].float()
            mk = nk.clone()
            head = kv["head_length"]
            mk[head:end] = pred[head:end, 2 * g, cols].float()
            basis = torch.zeros(len(nk), 1)
            lp, _ = attention(q, nk, basis, bias, sinks)
            mp, _ = attention(q, mk, basis, bias, sinks)
            # Include preceding reference identifier and following punctuation around the exact gold value.
            sl = slice(max(0, lo - 12), min(hi + 5, end))
            gold_mass = lp[..., sl].exp().sum(-1)
            mapped_mass = mp[..., sl].exp().sum(-1)
            hidx = gold_mass.argmax().item()
            out.append(
                dict(
                    uid=d["id"],
                    visit=visit,
                    rank=a.rank,
                    query_position=int(native["positions"][hidx // q.shape[1]]),
                    query_head=hidx % q.shape[1],
                    native_max=gold_mass.flatten()[hidx].item(),
                    mapped_at_native_max=mapped_mass.flatten()[hidx].item(),
                    native_mean=gold_mass.mean().item(),
                    mapped_mean=mapped_mass.mean().item(),
                    evidence_start=sl.start,
                    evidence_stop=sl.stop,
                )
            )
    a.output.mkdir(parents=True, exist_ok=True)
    atomic_save(a.output / f"rank{a.rank}.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "queries", "priors", "gold", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--rank", type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(6)
    run(a)
