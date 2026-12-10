"""Fit a positionwise nonlinear K/V correction with equal weight per corpus and document."""

import argparse
import json
import math
from pathlib import Path

import torch

from kvt_vllm.inkling_interaction_map import corrected, interactions
from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_fold_readout_calibration import layout
from scripts.inkling_small_aux_fit import features


def get_rows(domains, anchor, train):
    seen = set()
    selected = []
    for path in domains:
        m = json.loads((path / "manifest.json").read_text())
        assert m["complete"]
        split = layout(m["docs"])
        rows = []
        for d in m["docs"]:
            if split[d["id"]] != int(not train):
                continue
            ref = path / d["file"]
            assert d["id"] not in seen and file_digest(ref) == d["sha256"]
            seen.add(d["id"])
            o = torch.load(ref, weights_only=True, mmap=True)
            assert o["id"] == d["id"] and o["text_sha256"] == d["text_sha256"]
            x = features(o["x"], o["y"], anchor)
            y = o["y"][:, 2 * ((anchor + 1) // 6) :].flatten(1)
            rows.append((d, x, y))
        assert rows
        selected.append(rows)
    return selected


def project(selector, dims, width, seed):
    generator = torch.Generator().manual_seed(seed)
    # The standardization is fitted on train documents, with equal domain and document weight.
    first, second = [], []
    for group in selector:
        xmean = x2mean = 0
        for _, x, _ in group:
            flat = x.float()
            xmean += flat.mean(0) / len(group)
            x2mean += flat.square().mean(0) / len(group)
        first.append(xmean)
        second.append(x2mean)
    loc = torch.stack(first).mean(0)
    inv = (torch.stack(second).mean(0) - loc.square()).clamp_min(1e-5).rsqrt()
    state = {}
    for name, idx in [("small", slice(0, dims)), ("mini", slice(dims, None))]:
        d = len(loc[idx])
        proj = torch.randn(d, width, generator=generator) / math.sqrt(d)
        W = inv[idx, None] * proj
        state[name] = W.bfloat16()
        state[name + "_bias"] = (-loc[idx] @ W).bfloat16()
    return state


def rows(group, w, state):
    for doc, x, y in group:
        prior = x @ w.w + w.bias
        phi = interactions(x, state)
        yield doc, x, y, prior, phi


def score(groups, w, state):
    result = []
    for group in groups:
        estimates = []
        for _, x, y, prior, _ in rows(group, w, state):
            dest = corrected(x, prior, state) if "out" in state else prior
            error = (dest.float() - y.float()).square().view(len(y), -1, 1024).sum((0, 2))
            energy = y.float().square().view(len(y), -1, 1024).sum((0, 2)).clamp_min(1e-8)
            estimates.append(error / energy)
        avg = torch.stack(estimates).mean(0)
        result.append(dict(mean=avg.mean().item(), keys=avg[::2].mean().item(), values=avg[1::2].mean().item()))
    return result


def fit(a):
    torch.set_num_threads(a.threads)
    w = AuxWeights(a.base, "cpu")
    train = get_rows(a.data, w.anchor, True)
    cal = get_rows(a.data, w.anchor, False)

    def membership(groups):
        return [{k: d[k] for k in ("id", "text_sha256")} for g in groups for d, _, _ in g]

    td, cd = membership(train), membership(cal)
    assert {d["text_sha256"] for d in td}.isdisjoint({d["text_sha256"] for d in cd})
    state = project(train, 2048 * len(w.exact), a.width, a.seed)
    width = 2 * a.width
    gram = torch.zeros(width + 1, width + 1, dtype=torch.double)
    cross = torch.zeros(width + 1, w.w.shape[1], dtype=torch.double)
    for group in train:
        for _, x, y, prior, phi in rows(group, w, state):
            z = torch.cat([phi.double(), torch.ones(len(x), 1, dtype=torch.double)], 1)
            weight = 1 / (len(train) * len(group) * len(x))
            gram.addmm_(z.T, z, alpha=weight)
            cross.addmm_(z.T, y.double() - prior.double(), alpha=weight)
    base = score(cal, w, state)
    trials = []
    best = None
    for ridge in a.ridges:
        g = gram.clone()
        g.diagonal()[:-1].add_(g.diag()[:-1].clamp_min(1e-8), alpha=ridge)
        delta = torch.cholesky_solve(cross, torch.linalg.cholesky(g))
        for strength in (0.5, 1.0):
            s = {**state, "out": (strength * delta[:-1]).bfloat16(), "out_bias": (strength * delta[-1]).bfloat16()}
            scores = score(cal, w, s)
            criterion = max(d["mean"] / b["mean"] for d, b in zip(scores, base, strict=True))
            trials.append(dict(ridge=ridge, strength=strength, calibration=scores, worst_relative=criterion))
            if best is None or criterion < best[0]:
                best = (criterion, s, trials[-1])
    path = a.output / "weights.pt"
    a.output.mkdir(parents=True, exist_ok=False)
    atomic_write(path, best[1], tensor=True)
    report = dict(
        format="inkling-pointwise-interaction-v1",
        complete=True,
        anchor=w.anchor,
        base_sha256=w.sha256,
        sha256=file_digest(path),
        seed=a.seed,
        projection_width=a.width,
        output_features=width,
        parameters=sum(t.numel() for t in best[1].values()),
        input_manifest_sha256=[file_digest(p / "manifest.json") for p in a.data],
        train_docs=td,
        calibration_docs=cd,
        base_calibration=base,
        criterion="minimum worst-domain calibration state NMSE ratio to affine",
        selected=best[2],
        trials=trials,
        trainer_sha256=file_digest(Path(__file__)),
        selector=False,
    )
    atomic_write(a.output / "index.json", report)
    print(json.dumps({k: report[k] for k in ("parameters", "base_calibration", "selected")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--ridges", type=float, nargs="+", default=[0.03, 0.3])
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--seed", type=int, default=44061)
    fit(p.parse_args())
