"""Fit late global convolution buffers from an already-native Small block."""

import argparse
import json
import os
from pathlib import Path

import torch

from scripts.inkling_early_full_fit import Captures
from scripts.inkling_ridge_fit import atomic_save, file_digest

FORMAT = "inkling-native-anchor-convolution-v1"


def target_global_visits(source_visit):
    if source_visit not in (4, 5, 11):
        raise ValueError("convolution source must be a supported completed Small block")
    return [visit for visit in range(5, 48, 6) if visit > source_visit]


def fit(args):
    os.nice(10)
    torch.set_num_threads(args.threads)
    train = Captures(args.train, args.rows, "train")
    held = Captures(args.heldout, args.eval_rows, "selection")
    assert {d["text_sha256"] for d in train.docs}.isdisjoint({d["text_sha256"] for d in held.docs})
    args.output.mkdir(parents=True, exist_ok=False)
    index = dict(
        format=FORMAT,
        complete=False,
        source_visit=args.source_visit,
        target_visits=target_global_visits(args.source_visit),
        maps={},
        train_manifest_sha256=file_digest(args.train),
        heldout_manifest_sha256=file_digest(args.heldout),
        train_documents=train.docs,
        calibration_documents=held.docs,
        feature_contract="same-state native Small source visit; all original positions; no Mini global output",
    )
    for state in ("conv_attn", "conv_mlp"):
        x = train.targets(args.source_visit, state)
        xe = held.targets(args.source_visit, state)
        assert x.shape[1] == xe.shape[1] == 4608
        loc = x.mean(0)
        scale = (x - loc).square().mean(0).sqrt().clamp_min(1e-4)
        z = ((x - loc) / scale).double()
        gram = z.T @ z / len(z)
        eigenvalues, vectors = torch.linalg.eigh(gram)
        for visit in index["target_visits"]:
            y = train.targets(visit, state)
            ye = held.targets(visit, state)
            yloc = y.mean(0)
            cross = z.T @ (y - yloc).double() / len(z)
            projected = vectors.T @ cross
            scores, best = {}, None
            for penalty in args.penalties:
                w = (vectors @ (projected / (eigenvalues[:, None] + penalty))).float() / scale[:, None]
                bias = yloc - loc @ w
                pred = (xe.bfloat16() @ w.bfloat16() + bias.bfloat16()).float()
                error = float((pred - ye).square().sum() / ye.square().sum())
                scores[str(penalty)] = error
                if best is None or error < best[0]:
                    best = (error, penalty, w, bias)
            error, penalty, w, bias = best
            path = args.output / f"{visit}.{state}.pt"
            atomic_save(
                path, dict(W=w, bias=bias, source_visit=args.source_visit, target_visit=visit, state=state), tensor=True
            )
            index["maps"][f"{visit}.{state}"] = dict(
                path=path.name,
                sha256=file_digest(path),
                penalty=penalty,
                heldout_relative_squared_error=error,
                penalty_scores=scores,
                identity_error=float((xe - ye).square().sum() / ye.square().sum()),
            )
            atomic_save(args.output / "index.json", index)
            print(json.dumps({"map": f"{visit}.{state}", **index["maps"][f"{visit}.{state}"]}), flush=True)
    index["complete"] = True
    atomic_save(args.output / "index.json", index)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "heldout", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--source-visit", type=int, choices=[4, 5, 11], default=11)
    p.add_argument("--rows", type=int, default=2048)
    p.add_argument("--eval-rows", type=int, default=256)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--penalties", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    fit(p.parse_args())
