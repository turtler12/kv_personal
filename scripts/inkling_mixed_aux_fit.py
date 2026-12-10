"""Fit the same native-anchor affine map on generic and retrieval context, without QA labels."""

import argparse
from pathlib import Path

import torch

from scripts.inkling_early_full_fit import Captures, read
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_small_aux_fit import FORMAT, evaluate, split_docs

GLOBAL = tuple(range(5, 48, 6))


def generic(path, split, rows):
    c = Captures(path, rows, split)
    y = torch.stack([c.targets(v, s).bfloat16() for v in GLOBAL for s in ("cached_k", "cached_v")], 1)
    emb = torch.cat([c.shared[d["id"]]["embeddings"][c.indices[d["id"]]].flatten(1) for d in c.docs]).bfloat16()
    assert emb.shape == (len(y), 4608)
    return (y, emb), c.docs


def retrieval(path, docs):
    ys, xs = [], []
    for doc in docs:
        file = path / doc["file"]
        assert file_digest(file) == doc["sha256"]
        obj = torch.load(file, weights_only=True, mmap=True)
        assert obj["text_sha256"] == doc["text_sha256"]
        ys.append(obj["y"])
        xs.append(obj["x"][:, -4608:])
    return torch.cat(ys), torch.cat(xs)


def design(data, anchor):
    y, emb = data
    i = 2 * ((anchor + 1) // 6)
    return torch.cat([y[:, :i].flatten(1), emb], 1), y[:, i:].flatten(1)


@torch.no_grad()
def fit(a, domains, hold, train_docs, cal_docs, anchor, manifest_pins):
    output = a.output / f"anchor{anchor}"
    output.mkdir(exist_ok=False)
    train = [design(d, anchor) for d in domains]
    cal = [design(d, anchor) for d in hold]
    source_width = train[0][0].shape[1]
    target_width = train[0][1].shape[1]
    w_domain = [a.generic_fraction, 1 - a.generic_fraction]
    # Accumulate raw population moments per domain. Equal domain weights prevent
    # duplicate synthetic sentence templates dominating the regression by row count.
    means = [sum(w * d[i].double().mean(0) for w, d in zip(w_domain, train, strict=True)) for i in (0, 1)]
    scale2 = torch.zeros(source_width, dtype=torch.double)
    gram = torch.zeros(source_width, source_width, dtype=torch.double)
    cross = torch.zeros(source_width, target_width, dtype=torch.double)
    for (x, y), weight in zip(train, w_domain, strict=True):
        factor = weight / len(x)
        for start in range(0, len(x), 1024):
            z = x[start : start + 1024].double() - means[0]
            target = y[start : start + 1024].double() - means[1]
            scale2.add_(z.square().sum(0), alpha=factor)
            gram.addmm_(z.T, z, alpha=factor)
            cross.addmm_(z.T, target, alpha=factor)
    order = [f"{v}.{s}" for v in GLOBAL if v > anchor for s in ("cached_k", "cached_v")]
    features = [f"native_small{v}{s}" for v in GLOBAL if v <= anchor for s in ("K", "V")] + [
        "mini_embedding_t",
        "mini_embedding_t_minus1",
    ]
    variants = []
    for lam in a.ridges:
        lhs = gram.clone()
        lhs.diagonal().add_(scale2.clamp_min(1e-10), alpha=lam)
        W = torch.cholesky_solve(cross, torch.linalg.cholesky(lhs)).float()
        bias = (means[1] - means[0] @ W.double()).float()
        metrics = [evaluate(x, y, W, bias) for x, y in cal]
        score = sum(w * m["mean"] for w, m in zip(w_domain, metrics, strict=True))
        path = output / f"ridge-{lam:g}.pt"
        atomic_save(path, dict(W=W, bias=bias, format=FORMAT, output_order=order, feature_order=features), tensor=True)
        variants.append(
            dict(
                path=path.name,
                sha256=file_digest(path),
                ridge=lam,
                calibration_by_domain=dict(zip(("generic", "retrieval"), metrics, strict=True)),
                selection_score=score,
            )
        )
        print(anchor, lam, score, [m["mean"] for m in metrics], flush=True)
    selected = min(variants, key=lambda r: r["selection_score"])
    atomic_save(
        output / "index.json",
        dict(
            complete=True,
            format=FORMAT,
            selected=selected,
            variants=variants,
            fit_docs=train_docs,
            calibration_docs=cal_docs,
            training_source_sha256=manifest_pins,
            domain_weights=w_domain,
            fit_rows=[len(x) for x, _ in train],
            selection_metric="domain weighted mean of per-bank relative squared error",
            parameters=source_width * target_width + target_width,
            exact_global_visit=anchor,
            predicted_global_visits=[v for v in GLOBAL if v > anchor],
            exact_global_visits=[v for v in GLOBAL if v <= anchor],
            source_visit_limit=6,
            inference_dtype="bfloat16",
            code_sha256=file_digest(Path(__file__)),
        ),
    )


def main(a):
    torch.set_num_threads(a.threads)
    docs = read(a.retrieval / "manifest.json")["docs"]
    rt, rc = split_docs(docs)
    gt_data, gt = generic(a.train, "train", a.rows)
    gc_data, gc = generic(a.heldout, "selection", a.eval_rows)
    assert len(gt) == 24 and len(gc) == 6
    pins = [file_digest(p) for p in (a.train, a.heldout, a.retrieval / "manifest.json")]
    train_docs, cal_docs = [[{k: d[k] for k in ("id", "text_sha256")} for d in ds] for ds in (gt + rt, gc + rc)]
    assert not {d["text_sha256"] for d in train_docs} & {d["text_sha256"] for d in cal_docs}
    domains = [gt_data, retrieval(a.retrieval, rt)]
    hold = [gc_data, retrieval(a.retrieval, rc)]
    for anchor in a.anchor:
        fit(a, domains, hold, train_docs, cal_docs, anchor, pins)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("train", "heldout", "retrieval", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--rows", type=int, default=2048)
    p.add_argument("--eval-rows", type=int, default=512)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--anchor", nargs="+", type=int, choices=[5, 11, 17], default=[11, 17, 5])
    p.add_argument("--generic-fraction", type=float, default=0.5)
    p.add_argument("--ridges", type=float, nargs="+", default=[0.03, 0.1])
    a = p.parse_args()
    assert 0 < a.generic_fraction < 1
    a.output.mkdir(exist_ok=False, parents=True)
    main(a)
