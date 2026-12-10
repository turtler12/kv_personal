"""Fit later global KV from the exact native Small first global KV bank.

Uses disjoint synthetic fit/calibration documents. This is an auxiliary model
checkpoint, not evidence that auxiliary execution is faster or answers improve.
"""

import argparse
import json
from pathlib import Path

import torch

from scripts.inkling_ridge_fit import atomic_save, file_digest

FORMAT = "inkling-small-first-global-aux-v1"
ORDER = tuple(f"{v}.{s}" for v in range(11, 48, 6) for s in ("cached_k", "cached_v"))


def features(x, y, anchor_visit=5):
    assert x.ndim == 2 and x.shape[1] == 8704 and y.shape == (len(x), 16, 1024)
    assert anchor_visit in (5, 11, 17)
    count = 2 * ((anchor_visit + 1) // 6)
    return torch.cat([y[:, :count].flatten(1), x[:, -4608:]], 1)


def split_docs(docs):
    assert len(docs) == 48 and len({d["text_sha256"] for d in docs}) == 48
    assert all(d["id"].startswith("inkling-retrieval-fit/") for d in docs)
    fit = [d for d in docs if int(d["id"].rsplit("/", 1)[1]) < 12]
    calibration = [d for d in docs if int(d["id"].rsplit("/", 1)[1]) >= 12]
    assert len(fit) == 36 and len(calibration) == 12
    return fit, calibration


def load(folder, docs, anchor_visit):
    xs, ys = [], []
    for d in docs:
        p = folder / d["file"]
        assert file_digest(p) == d["sha256"]
        obj = torch.load(p, weights_only=True, map_location="cpu")
        assert obj["id"] == d["id"] and obj["text_sha256"] == d["text_sha256"]
        xs.append(features(obj["x"], obj["y"], anchor_visit))
        ys.append(obj["y"][:, 2 * ((anchor_visit + 1) // 6) :].flatten(1))
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def evaluate(x, y, w, bias):
    groups = y.shape[1] // 1024
    error = torch.zeros(groups, dtype=torch.float64)
    energy = torch.zeros_like(error)
    # Match deployed BF16 matrix multiplication and additive bias.
    for start in range(0, len(x), 256):
        target = y[start : start + 256].float().reshape(-1, groups, 1024)
        pred = (x[start : start + 256].bfloat16() @ w.bfloat16() + bias.bfloat16()).float().reshape_as(target)
        error += (pred - target).square().sum((0, 2)).double()
        energy += target.square().sum((0, 2)).double()
    relative = error / energy.clamp_min(1e-12)
    return dict(
        relative_squared_error=relative.tolist(),
        mean=relative.mean().item(),
        keys=relative[::2].mean().item(),
        values=relative[1::2].mean().item(),
        rows=len(x),
    )


def fit(a):
    torch.set_num_threads(a.threads)
    m = json.loads((a.data / "manifest.json").read_text())
    assert m["complete"] and m["design"]["dense_global"]
    fit_docs, calibration_docs = split_docs(m["docs"])
    x, y = load(a.data, fit_docs, a.anchor_visit)
    cx, cy = load(a.data, calibration_docs, a.anchor_visit)
    order = tuple(f"{v}.{state}" for v in range(a.anchor_visit + 6, 48, 6) for state in ("cached_k", "cached_v"))
    feature_order = [f"native_small{v}{state}" for v in range(5, a.anchor_visit + 1, 6) for state in ("K", "V")] + [
        "mini_embedding_t",
        "mini_embedding_t_minus1",
    ]
    a.output.mkdir(parents=True, exist_ok=False)
    print("loaded", len(x), len(cx), flush=True)
    loc = x.double().mean(0)
    scale = x.double().std(0).clamp_min(1e-5)
    mean_y = y.double().mean(0)
    gram = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64)
    cross = torch.zeros((x.shape[1], y.shape[1]), dtype=torch.float64)
    for start in range(0, len(x), 512):
        z = (x[start : start + 512].double() - loc) / scale
        target = y[start : start + 512].double() - mean_y
        gram.addmm_(z.T, z, alpha=1 / len(x))
        cross.addmm_(z.T, target, alpha=1 / len(x))
    print("moments_ready", flush=True)
    variants = []
    for ridge in a.ridges:
        lhs = gram.clone()
        lhs.diagonal().add_(ridge)
        chol = torch.linalg.cholesky(lhs)
        w = (torch.cholesky_solve(cross, chol) / scale[:, None]).float()
        bias = (mean_y - loc @ w.double()).float()
        score = evaluate(cx, cy, w, bias)
        name = f"ridge-{ridge:g}.pt"
        atomic_save(
            a.output / name,
            dict(
                W=w,
                bias=bias,
                format=FORMAT,
                output_order=order,
                feature_order=feature_order,
            ),
            tensor=True,
        )
        row = dict(path=name, sha256=file_digest(a.output / name), ridge=ridge, calibration=score)
        variants.append(row)
        atomic_save(a.output / "progress.json", dict(variants=variants))
        print(json.dumps(row), flush=True)
    best = min(variants, key=lambda r: r["calibration"]["mean"])
    atomic_save(
        a.output / "index.json",
        dict(
            complete=True,
            format=FORMAT,
            selected=best,
            variants=variants,
            source_manifest_sha256=file_digest(a.data / "manifest.json"),
            fit_docs=fit_docs,
            calibration_docs=calibration_docs,
            exact_global_visit=a.anchor_visit,
            exact_global_visits=list(range(5, a.anchor_visit + 1, 6)),
            predicted_global_visits=list(range(a.anchor_visit + 6, 48, 6)),
            source_visit_limit=6,
            base_policy="Mini6 full six-state ridge; replace eight global KV banks with Small auxiliary",
            inference_dtype="bfloat16",
            code_sha256=file_digest(Path(__file__)),
            parameters=x.shape[1] * y.shape[1] + y.shape[1],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--anchor-visit", type=int, choices=[5, 11, 17], default=5)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--ridges", type=float, nargs="+", default=[0.0001, 0.001, 0.01])
    fit(p.parse_args())
