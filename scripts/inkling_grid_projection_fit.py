"""Fit a vocabulary-table approximation to the actual Mini5 K/V+embedding projection."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import projected
from kvt_vllm.inkling_grid_projection_student import WINDOWS, entries, from_entries, history
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_periodic_fit import fitted


def train(a):
    torch.set_num_threads(a.threads)
    meta = json.loads(a.manifest.read_text())
    assert meta["complete"] or a.pilot_count and len(meta["docs"]) == a.pilot_count
    docs = meta["docs"]
    fit = [d for d in docs if d["split"] == "fit"]
    cal = [d for d in docs if d["split"] == "calibration"]
    assert {d["context_sha256"] for d in fit}.isdisjoint(d["context_sha256"] for d in cal)
    if not a.pilot_count:
        assert len(fit) == 128 and len(cal) == 32
    a.output.mkdir(parents=True, exist_ok=False)
    full = (torch.randn(6656, 64, generator=torch.Generator().manual_seed(7207)) / 6656**0.5).bfloat16()
    probe = (torch.randn(2304, 64, generator=torch.Generator().manual_seed(7208)) / 2304**0.5).bfloat16()
    size = 4608 + 64 * len(WINDOWS)
    gram = torch.zeros(size, size, dtype=torch.double)
    cross = torch.zeros(size, 64, dtype=torch.double)
    mx = torch.zeros(size, dtype=torch.double)
    my = torch.zeros(64, dtype=torch.double)
    seen = set()
    for d in fit:
        dense = load(a.data, d["dense"], seen)
        x = dense["x"]
        assert dense["uid"] == d["id"]
        n = len(x)
        idx = torch.linspace(0, n - 1, min(512, n)).round().long().unique()
        emb = x[:, 4096:6400]
        previous = x[:, 6400:]
        assert torch.equal(emb[:-1], previous[1:]) and previous[0].count_nonzero() == 0
        hist = history(emb @ probe)
        inputs = torch.cat([emb[idx], previous[idx], hist[idx].bfloat16()], 1).double()
        # Fit the contextual part first. The exact native embedding projection is a linear skip.
        target = projected(x[idx], full).float() - (x[idx, 4096:].float() @ full[2048:].float())
        rate = 1 / (len(fit) * len(idx))
        y = target.double()
        gram.addmm_(inputs.T, inputs, alpha=rate)
        cross.addmm_(inputs.T, y, alpha=rate)
        mx.add_(inputs.sum(0), alpha=rate)
        my.add_(y.sum(0), alpha=rate)
    weight, bias = fitted(gram, cross, mx, my, a.ridge)
    w = dict(
        current=(weight[:2304].float() + full[2048:4352].float()).bfloat16(),
        previous=(weight[2304:4608].float() + full[4352:].float()).bfloat16(),
        history=weight[4608:],
        bias=bias,
        probe=probe,
    )
    rows = []
    for d in cal:
        dense = load(a.data, d["dense"], seen)
        x = dense["x"]
        truth = projected(x, full).float()
        actual = from_entries(entries(x[:, 4096:6400], w), w).float()
        lexical = (x[:, 4096:] @ full[2048:]).float()
        contextual = (truth - lexical).square().sum().clamp_min(1e-8)
        err = (actual - truth).square().sum()
        rows.append(
            dict(
                uid=d["id"],
                full_nmse=float(err / truth.square().sum().clamp_min(1e-8)),
                contextual_nmse=float(err / contextual),
                lexical_only_full_nmse=float(contextual / truth.square().sum().clamp_min(1e-8)),
            )
        )
    file = a.output / "weights.pt"
    atomic_write(file, w, tensor=True)
    report = dict(
        complete=True,
        format="inkling-grid-projection-student-v1",
        train_manifest_sha256=file_digest(a.manifest),
        weights_sha256=file_digest(file),
        fit=[d["id"] for d in fit],
        calibration=[d["id"] for d in cal],
        metrics=rows,
        means={
            k: sum(d[k] for d in rows) / len(rows) for k in ("full_nmse", "contextual_nmse", "lexical_only_full_nmse")
        },
        training="actual all-position Mini5 K/V and normalized token-embedding features projected to 64 dimensions",
        inference="three 64-dimensional Mini vocabulary table lookups; fixed earlier 4,16,64,256-token means; no live Mini transformer blocks",
        ridge=a.ridge,
        seed_projection=7207,
        seed_probe=7208,
        trained_parameters=weight.numel() + bias.numel(),
        fixed_probe_parameters=probe.numel(),
        inference_tensors=sum(x.numel() for x in w.values()),
        pilot_count=a.pilot_count,
    )
    atomic_write(a.output / "index.json", report)
    print(report["means"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("manifest", "data", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--pilot-count", type=int)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--ridge", type=float, default=0.10)
    train(p.parse_args())
