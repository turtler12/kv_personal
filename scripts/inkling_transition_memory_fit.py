"""Fit a causal token-transition residual on independent text, with a shuffled-token control."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_sparse_calibration import subset
from kvt_vllm.inkling_transfer import atomic_write
from kvt_vllm.inkling_transition_memory import lookup, project, restore, table, transition, tweak
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_prefix_adapt_fit import Base
from scripts.inkling_query_grounded_fit import attention, query_data
from scripts.inkling_sparse_calibration_fit import error


def columns(dense, sel, base):
    n = dense["prefix_length"]
    ids = dense["token_ids"][:n].long()
    initial = torch.cat([base(dense["x"][ix].bfloat16()).bfloat16() for ix in sel.split(1024)])
    truth = dense["y"][sel].flatten(1)
    return ids[sel], transition(ids)[sel], initial, truth


def run(a):
    torch.set_num_threads(a.threads)
    docs = read(a.data / "manifest.json")["docs"]
    train = sorted((d for d in docs if d["split"] == "fit"), key=lambda d: d["context_sha256"])
    fit, tune = train[:96], train[96:]
    held = [d for d in docs if d["split"] == "calibration"]
    assert (len(fit), len(tune), len(held), len({d["context_sha256"] for d in docs})) == (96, 32, 32, 160)
    a.output.mkdir(parents=True, exist_ok=False)
    checked = set()
    base = Base(a.base)
    save(
        a.output / "contract.json",
        dict(
            fit=[d["id"] for d in fit],
            tune=[d["id"] for d in tune],
            held=[d["id"] for d in held],
            base=sha(a.base / "index.json"),
            data=sha(a.data / "manifest.json"),
            rank=24,
            minimum_unigram_occurrences=2,
            minimum_bigram_occurrences=3,
            uni_shrink=8,
            bi_shrink=6,
            source="true six-visit Mini original positions",
            selector=False,
        ),
    )
    cov = torch.zeros(16, 1024, 1024)
    for d in fit:
        row = load(a.data, d["dense"], checked)
        h, n = row["head_length"], row["prefix_length"]
        sel = h + subset(n - h, 128)
        _, _, s, y = columns(row, sel, base)
        diff = (y.float() - s.float()).reshape(len(sel), 16, 1024).transpose(0, 1)
        cov.baddbmm_(diff.transpose(1, 2), diff, alpha=1 / len(sel))
    # Fixed orientation is saved in the checkpoint. Reconstruction uses that same basis.
    es = [torch.linalg.eigh((m + m.T).double() * 0.5)[1][:, -24:].flip([1]).bfloat16() for m in cov]
    basis = torch.stack(es).contiguous()
    corpus = []
    for i, d in enumerate(fit):
        row = load(a.data, d["dense"], checked)
        h, n = row["head_length"], row["prefix_length"]
        sel = h + subset(n - h, 3072)
        ids, pairs, s, y = columns(row, sel, base)
        corpus.append((ids, pairs, project(y.float() - s.float(), basis).bfloat16()))
        if (i + 1) % 16 == 0:
            print("training documents", i + 1, flush=True)
    ids, pairs, coordinates = (torch.cat(items) for items in zip(*corpus, strict=True))
    del corpus
    unigrams = table(ids, coordinates, 8, 2)
    bigrams = table(pairs, coordinates.float() - lookup(ids, unigrams), 6, 3)
    strengths = (0.0, 0.25, 0.5, 1.0)
    tunes = []
    for d in tune:
        row = load(a.data, d["dense"], checked)
        h, n = row["head_length"], row["prefix_length"]
        sel = h + subset(n - h, 512)
        ids, pairs, s, y = columns(row, sel, base)
        u = lookup(ids, unigrams)
        b = lookup(pairs, bigrams)
        results = []
        du, db = restore(u, basis), restore(b, basis)
        for ug in strengths:
            single = tweak(s, du, torch.full((2,), ug))
            for bg in strengths:
                results.append(error(tweak(single, db, torch.full((2,), bg)), y))
        tunes.append(torch.stack(results))
    metrics = torch.stack(tunes).mean(0)
    choice = metrics.argmin(0).tolist()
    us = torch.tensor([strengths[x // len(strengths)] for x in choice])
    bs = torch.tensor([strengths[x % len(strengths)] for x in choice])
    w = dict(basis=basis, unigrams=unigrams, bigrams=bigrams, unigram_gain=us, bigram_gain=bs)
    atomic_write(a.output / "weights.pt", w, tensor=True)
    save(
        a.output / "selected.json",
        dict(
            unigram_gains=us.tolist(),
            bigram_gains=bs.tolist(),
            tune=metrics.tolist(),
            unigram_entries=len(unigrams["keys"]),
            bigram_entries=len(bigrams["keys"]),
        ),
    )
    print("gains", us, bs, flush=True)
    results = []
    for d in held:
        row = load(a.data, d["dense"], checked)
        h, n = row["head_length"], row["prefix_length"]
        ids, pairs, s, y = columns(row, torch.arange(n), base)
        s[:h] = y[:h]
        u, bi = lookup(ids, unigrams), lookup(pairs, bigrams)
        changes = [restore(t, basis) for t in (u, bi)]
        unigram = tweak(s, changes[0], us)
        both = tweak(unigram, changes[1], bs)
        # Same positions, same output distribution, circularly permuted dictionary corrections.
        shuffled = tweak(tweak(s, changes[0].roll(31, 0), us), changes[1].roll(31, 0), bs)
        for x in (unigram, both, shuffled):
            x[:h] = s[:h]
        variants = [s, unigram, both, shuffled]
        arrays = [v.reshape(n, 16, 8, 128) for v in variants]
        stats = {}
        for ref in d["query_shards"]:
            qs = load(a.data, ref, checked)
            rank = qs["rank"]
            for bank in range(8):
                src = qs["visits"][5 + 6 * bank]
                oracle = row["y"].reshape(-1, 16, 8, 128)[:, 2 * bank : 2 * bank + 2, rank].float()
                q, bias, sinks, target = query_data(src, torch.arange(len(oracle)), subset(len(src["positions"]), 4))
                lp, v = attention(q, oracle[:, 0], oracle[:, 1], bias, sinks)
                assert (v - target).square().sum() / target.square().sum().clamp_min(1e-6) < 0.006
                prob = lp.exp()
                ok = prob > 0
                for name, ki, vi in [
                    ("base", 0, 0),
                    ("unigram", 1, 1),
                    ("key", 2, 0),
                    ("value", 0, 2),
                    ("both", 2, 2),
                    ("shuffled", 3, 3),
                ]:
                    k = torch.cat([arrays[ki][:, 2 * bank, rank], oracle[n:, 0]]).float()
                    v = torch.cat([arrays[vi][:, 2 * bank + 1, rank], oracle[n:, 1]]).float()
                    out, att = attention(q, k, v, bias, sinks)
                    mse = ((att - target).square().sum(-1) / target.square().sum(-1).clamp_min(1e-4)).mean().item()
                    kl = (prob[ok] * (lp[ok] - out[ok])).sum().item() / (prob.shape[0] * prob.shape[1])
                    stats.setdefault(name, []).append([mse, kl])
        results.append(dict(uid=d["id"], n=n, mean={k: torch.tensor(v).mean(0).tolist() for k, v in stats.items()}))
        report = {k: torch.tensor([d["mean"][k] for d in results]).mean(0).tolist() for k in stats}
        save(
            a.output / "held.json",
            dict(
                complete=len(results) == 32,
                n=len(results),
                metric=["readout_nmse", "attention_kl"],
                results=results,
                mean=report,
            ),
        )
        print("held", len(results), report["both"], flush=True)
    save(
        a.output / "index.json",
        dict(
            complete=True,
            contract=sha(a.output / "contract.json"),
            weight_sha256=sha(a.output / "weights.pt"),
            selected=sha(a.output / "selected.json"),
            held=sha(a.output / "held.json"),
            means=report,
            bytes=(a.output / "weights.pt").stat().st_size,
            learned_parameters=basis.numel() + unigrams["means"].numel() + bigrams["means"].numel() + 4,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "data", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
