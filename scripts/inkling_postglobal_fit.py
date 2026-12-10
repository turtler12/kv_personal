"""Predict later global banks from the first local K/V projections AFTER a native global readout.

The two feature banks at visit anchor+1 are raw projected K,V, before the
local convolution. Computing these costs one full global block plus its next
local input projections. No later Small layer is an input.
"""

import argparse
from pathlib import Path

import torch

from scripts.inkling_early_full_fit import Captures
from scripts.inkling_mixed_aux_fit import GLOBAL
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_small_aux_fit import evaluate

FORMAT = "inkling-postglobal-projection-v1"


def rows(c, anchor):
    inputs = [(v, s) for v in GLOBAL if v <= anchor for s in ("cached_k", "cached_v")]
    follow = [(anchor + 1, s) for s in ("conv_k", "conv_v")]
    targets = [(v, s) for v in GLOBAL if v > anchor for s in ("cached_k", "cached_v")]
    columns = {s: c.targets(*s).bfloat16() for s in inputs + follow + targets}
    emb = torch.cat([c.shared[d["id"]]["embeddings"][c.indices[d["id"]]].flatten(1) for d in c.docs])
    x = torch.cat([*(columns[k] for k in inputs), *(columns[k] for k in follow), emb], 1)
    y = torch.cat([columns[k] for k in targets], 1)
    return x, y, inputs + follow, targets


@torch.no_grad()
def fit(a):
    torch.set_num_threads(a.threads)
    captures = [Captures(a.train, 2048, "train"), Captures(a.heldout, 512, "selection")]
    assert [len(c.docs) for c in captures] == [24, 6]
    hashes = [{d["text_sha256"] for d in c.docs} for c in captures]
    assert not hashes[0] & hashes[1]
    a.output.mkdir(exist_ok=False, parents=True)
    for anchor in a.anchor:
        out = a.output / f"anchor{anchor}"
        out.mkdir()
        x, y, source, targets = rows(captures[0], anchor)
        cx, cy, cs, ct = rows(captures[1], anchor)
        assert (source, targets) == (cs, ct)
        loc, mu = x.double().mean(0), y.double().mean(0)
        gram = torch.zeros(x.shape[1], x.shape[1], dtype=torch.double)
        cross = torch.zeros(x.shape[1], y.shape[1], dtype=torch.double)
        for lo in range(0, len(x), 1024):
            z = x[lo : lo + 1024].double() - loc
            gram.addmm_(z.T, z, alpha=1 / len(x))
            cross.addmm_(z.T, y[lo : lo + 1024].double() - mu, alpha=1 / len(y))
        ref = dict(
            code_sha256=file_digest(Path(__file__)),
            train_manifest_sha256=file_digest(a.train),
            calibration_manifest_sha256=file_digest(a.heldout),
            fit_docs=sorted(hashes[0]),
            calibration_docs=sorted(hashes[1]),
            rows=len(x),
            calibration_rows=len(cx),
            dtype="bfloat16",
            anchor_visit=anchor,
            projection_visit=anchor + 1,
            inputs=source,
            targets=targets,
            feature_order=[f"{v}.{s}" for v, s in source] + ["mini_embedding_t", "mini_embedding_t_minus1"],
            output_order=[f"{v}.{s}" for v, s in targets],
            source_visit_limit=6,
        )
        vals = []
        for penalty in a.ridge:
            lhs = gram.clone()
            lhs.diagonal().add_(gram.diagonal().clamp_min(1e-10), alpha=penalty)
            w = torch.cholesky_solve(cross, torch.linalg.cholesky(lhs)).float()
            bias = (mu - loc @ w.double()).float()
            metrics = evaluate(cx, cy, w, bias)
            file = out / f"ridge-{penalty:g}.pt"
            atomic_save(
                file,
                dict(
                    format=FORMAT, W=w, bias=bias, feature_order=ref["feature_order"], output_order=ref["output_order"]
                ),
                tensor=True,
            )
            vals.append(dict(ridge=penalty, sha256=file_digest(file), path=file.name, metrics=metrics))
            print(anchor, penalty, metrics["keys"], metrics["values"], flush=True)
        atomic_save(
            out / "index.json",
            dict(
                complete=True,
                format=FORMAT,
                selected=min(vals, key=lambda r: r["metrics"]["mean"]),
                variants=vals,
                **ref,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "heldout", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--ridge", nargs="+", type=float, default=[0.01, 0.05, 0.15])
    p.add_argument("--anchor", nargs="+", type=int, default=[5, 11])
    fit(p.parse_args())
