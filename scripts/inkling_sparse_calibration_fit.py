"""Fit on 96 documents, choose propagation strength on 32, and evaluate 32 untouched documents."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import projected
from kvt_vllm.inkling_sparse_calibration import cells, estimate, inputs, propagate, subset, update
from kvt_vllm.inkling_transfer import atomic_write
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_prefix_adapt_fit import Base
from scripts.inkling_query_grounded_fit import attention, query_data


def content(a, doc, checked):
    d = load(a.data, doc["dense"], checked)
    c = load(a.data, doc["periodic_auxiliary"], checked)
    n, h = d["prefix_length"], d["head_length"]
    assert d["uid"] == c["uid"] == doc["id"] and len(d["x"]) == n
    pos = c["positions"].long()
    assert pos[:h].tolist() == list(range(h)) and len(c["y"]) == len(pos)
    assert (d["token_ids"][pos] == torch.tensor(c["compressed_input_ids"])).all()
    body = torch.arange(n) >= h
    body[pos] = False
    return d, c, n, h, pos, torch.where(body)[0]


def error(y, target):
    target = target.reshape(len(y), -1)
    e = (y.float() - target.float()).reshape(len(y), 8, 2, 1024).square().sum((0, 3))
    energy = target.float().reshape(len(y), 8, 2, 1024).square().sum((0, 3)).clamp_min(1e-7)
    return (e / energy).mean(0)


def run(a):
    torch.set_num_threads(a.threads)
    docs = read(a.data / "manifest.json")["docs"]
    train = sorted((d for d in docs if d["split"] == "fit"), key=lambda x: x["context_sha256"])
    # Disjoint deterministic document folds; training never sees any answer labels.
    fit, tune = train[:96], train[96:]
    hold = [d for d in docs if d["split"] == "calibration"]
    assert (len(fit), len(tune), len(hold), len({d["context_sha256"] for d in docs})) == (96, 32, 32, 160)
    base = Base(a.base)
    old = read(a.prior / "index.json")
    assert old["weights_sha256"] == sha(a.prior / "weights.pt") and old["base_index"] == sha(a.base / "index.json")
    prior = torch.load(a.prior / "weights.pt", weights_only=True, mmap=True)
    projection, scale = prior["projection"], prior["scale"]
    a.output.mkdir(parents=True, exist_ok=False)
    frozen = dict(
        fit=[d["id"] for d in fit],
        tune=[d["id"] for d in tune],
        hold=[d["id"] for d in hold],
        data=sha(a.data / "manifest.json"),
        mini=sha(a.base / "index.json"),
        projection=sha(a.prior / "weights.pt"),
        anchor_limit=256,
        per_doc_ridge=0.3,
        gain_options=[0.0, 0.25, 0.5, 1.0],
        selector=False,
    )
    save(a.output / "contract.json", frozen)
    gram = torch.zeros(64, 513, 513)
    cross = torch.zeros(64, 513, 256)
    checked = set()
    for i, d in enumerate(fit):
        dense, coarse, n, h, pos, _ = content(a, d, checked)
        sel = h + subset(len(pos) - h, 256)
        source = base(dense["x"][pos[sel]].bfloat16()).bfloat16()
        x = inputs(coarse["y"][sel], source)
        y = cells(dense["y"][pos[sel]].flatten(1).float() - source.float())
        gram.baddbmm_(x.transpose(1, 2), x, alpha=1 / len(sel))
        cross.baddbmm_(x.transpose(1, 2), y, alpha=1 / len(sel))
        if i % 16 == 15:
            print("fit", i + 1, flush=True)
    gram.diagonal(dim1=1, dim2=2).add_(0.03 * gram.diagonal(dim1=1, dim2=2).clamp_min(1e-5))
    solved = []
    for g, c in zip(gram, cross, strict=True):
        sym = (g.double() + g.double().T) * 0.5
        sym.diagonal().add_(1e-7)
        solution = torch.cholesky_solve(c.double(), torch.linalg.cholesky(sym))
        residual = (sym @ solution - c.double()).norm() / c.double().norm().clamp_min(1e-10)
        assert torch.isfinite(solution).all() and residual < 1e-6
        solved.append(solution.float())
    w = torch.stack(solved)
    # Quantize once for both held-document scoring and deployment.
    w = w.bfloat16().float()
    assert torch.isfinite(w).all()
    options = frozen["gain_options"]
    tune_error = []
    for doc in tune:
        d, c, n, h, pos, omit = content(a, doc, checked)
        sel = h + subset(len(pos) - h, 256)
        t = omit[subset(len(omit), 256)]
        idx = torch.cat([pos[sel], t])
        values = base(d["x"][idx].bfloat16()).bfloat16()
        z = projected(d["x"], projection)
        delta = estimate(c["y"][sel], values[: len(sel)], w)
        adapt = propagate(d["token_ids"], z, pos[sel], delta, t, scale, 0.3)
        tune_error.append(
            torch.stack([error(update(values[len(sel) :], adapt, torch.tensor([g, g])), d["y"][t]) for g in options])
        )
    results = torch.stack(tune_error).mean(0)
    gains = torch.tensor([options[i] for i in results.argmin(0).tolist()])
    weights = dict(transport=w.bfloat16(), projection=projection, scale=scale, gains=gains)
    atomic_write(a.output / "weights.pt", weights, tensor=True)
    save(
        a.output / "selected.json",
        dict(gains=gains.tolist(), tune_error=results.tolist(), weights=sha(a.output / "weights.pt")),
    )
    print("selected", gains, flush=True)
    held = []
    for doc in hold:
        d, c, n, h, pos, omit = content(a, doc, checked)
        z = projected(d["x"], projection)
        initial = torch.cat([base(chunk.bfloat16()).bfloat16() for chunk in d["x"].split(2048)])
        initial[:h] = d["y"][:h].flatten(1)
        j = h + subset(len(pos) - h, 256)
        all_delta = estimate(c["y"][h:], initial[pos[h:]], w)
        selected_delta = all_delta[j - h]
        anchor = initial.clone()
        anchor[pos[h:]] = (anchor[pos[h:]].float() + all_delta).bfloat16()
        corrected = anchor.clone()
        for t in omit.split(1024):
            u = propagate(d["token_ids"], z, pos[j], selected_delta, t, scale, 0.3)
            corrected[t] = update(initial[t], u, gains)
        ar = [initial, anchor, corrected]
        metrics = {}
        for ref in doc["query_shards"]:
            query = load(a.data, ref, checked)
            rank = query["rank"]
            for bank in range(8):
                qobj = query["visits"][5 + 6 * bank]
                take = subset(len(qobj["positions"]), 4)
                full = d["y"][:, 2 * bank : 2 * bank + 2, rank * 128 : (rank + 1) * 128].float()
                q, bias, sinks, truth = query_data(qobj, torch.arange(len(full)), take)
                lp, refval = attention(q, full[:, 0], full[:, 1], bias, sinks)
                assert (refval - truth).square().sum() / truth.square().sum().clamp_min(1e-6) < 0.006
                prob = lp.exp()
                keep = prob > 0
                for name, ki, vi in [("base", 0, 0), ("anchor", 1, 1), ("key", 2, 1), ("value", 1, 2), ("joint", 2, 2)]:
                    arrays = [v.view(n, 16, 8, 128) for v in ar]
                    k = torch.cat([arrays[ki][:, 2 * bank, rank], full[n:, 0]]).float()
                    v = torch.cat([arrays[vi][:, 2 * bank + 1, rank], full[n:, 1]]).float()
                    pred, output = attention(q, k, v, bias, sinks)
                    mse = ((output - truth).square().sum(-1) / truth.square().sum(-1).clamp_min(1e-4)).mean().item()
                    kl = (prob[keep] * (lp[keep] - pred[keep])).sum().item() / (prob.shape[0] * prob.shape[1])
                    metrics.setdefault(name, []).append([mse, kl])
        held.append(dict(uid=doc["id"], n=n, metrics={k: torch.tensor(v).mean(0).tolist() for k, v in metrics.items()}))
        avg = {k: torch.tensor([r["metrics"][k] for r in held]).mean(0).tolist() for k in metrics}
        save(
            a.output / "held.json",
            dict(n=len(held), complete=len(held) == 32, metrics=["readout_nmse", "attention_kl"], mean=avg, rows=held),
        )
        print("held", len(held), avg["joint"], flush=True)
    save(
        a.output / "index.json",
        dict(
            complete=True,
            contract=sha(a.output / "contract.json"),
            weights=sha(a.output / "weights.pt"),
            calibration=sha(a.output / "held.json"),
            mean=avg,
            gains=gains.tolist(),
            parameters=w.numel(),
            geometry="Small reads final eight of each fixed 64 plus opening. Mini maps all original positions. No question used.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "data", "prior", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
