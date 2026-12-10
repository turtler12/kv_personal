"""Measure actual Small query/readout error for matched first-token calibration controls."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import projected
from kvt_vllm.inkling_prefix_adapt import predict, prefix_budget
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_official_inventory import read
from scripts.inkling_prefix_adapt_fit import Base
from scripts.inkling_query_grounded_fit import attention, query_data


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    m = read(a.weights / "index.json")
    assert (
        m["complete"]
        and m["base_index"] == file_digest(a.base / "index.json")
        and m["data"] == file_digest(a.data / "manifest.json")
    )
    assert file_digest(a.weights / "weights.pt") == m["weights_sha256"]
    w = torch.load(a.weights / "weights.pt", weights_only=True, mmap=True)
    ref = Base(a.base)
    docs = [d for d in read(a.data / "manifest.json")["docs"] if d["split"] == "calibration"]
    assert len(docs) == 32
    checked = set()
    results = []
    for doc in docs:
        d = load(a.data, doc["dense"], checked)
        n = d["prefix_length"]
        b = prefix_budget(n, d["head_length"])
        ids = d["token_ids"][:n]
        x = d["x"][:n].bfloat16()
        initial = torch.cat([ref(t).bfloat16() for t in x.split(512)])
        z = torch.cat([projected(t, w["projection"]) for t in x.split(512)])
        oracle = d["y"][:n].reshape(n, -1)
        prior, ad = predict(ids, z, initial, oracle[:b], initial[:b], w, m["selection"])
        initial[:b] = oracle[:b]
        arrays = [t.view(n, 16, 8, 128) for t in (initial, prior, ad)]
        shared = d["y"].view(-1, 16, 8, 128)
        scores = {}
        for shard in doc["query_shards"]:
            info = load(a.data, shard, checked)
            rank = info["rank"]
            for bank in range(8):
                src = info["visits"][5 + 6 * bank]
                take = (
                    torch.linspace(0, len(src["positions"]) - 1, min(8, len(src["positions"]))).round().long().unique()
                )
                q, bias, sinks, truth = query_data(src, torch.arange(len(shared)), take)
                real = shared[:, 2 * bank : 2 * bank + 2, rank].float()
                lp, true = attention(q, real[:, 0], real[:, 1], bias, sinks)
                assert (true - truth).square().sum() / truth.square().sum().clamp_min(1e-6) < 0.006
                prob = lp.exp()
                valid = prob > 0
                for name, ki, vi in (
                    ("base", 0, 0),
                    ("prior", 1, 1),
                    ("adapt-key", 2, 1),
                    ("adapt-value", 1, 2),
                    ("adapt-joint", 2, 2),
                ):
                    k = torch.cat([arrays[ki][:, 2 * bank, rank], real[n:, 0]]).float()
                    v = torch.cat([arrays[vi][:, 2 * bank + 1, rank], real[n:, 1]]).float()
                    logp, r = attention(q, k, v, bias, sinks)
                    err = ((r - truth).square().sum(-1) / truth.square().sum(-1).clamp_min(0.0001)).mean()
                    kl = (prob[valid] * (lp[valid] - logp[valid])).sum() / (prob.shape[0] * prob.shape[1])
                    acc = (lp.argmax(-1) == logp.argmax(-1)).float().mean()
                    scores.setdefault(name, []).append([float(err), float(kl), float(acc)])
        row = {k: torch.tensor(vals).mean(0).tolist() for k, vals in scores.items()}
        results.append(dict(uid=doc["id"], n=n, b=b, metrics=row))
        report = {k: torch.tensor([d["metrics"][k] for d in results]).mean(0).tolist() for k in row}
        atomic_write(
            a.output,
            dict(
                complete=len(results) == 32,
                n=len(results),
                metric_order=["readout_nmse", "attention_kl", "top_position_agreement"],
                mean=report,
                rows=results,
                weights=file_digest(a.weights / "index.json"),
                scope="original positions, native prefix up to 256, same native tail features for all interventions",
            ),
        )
        print(len(results), row["adapt-joint"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "weights", "data", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=24)
    run(p.parse_args())
