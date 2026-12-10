"""Train full-position K/V from a single compressed Small pass over deterministic token blocks."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_periodic_aux import match_previous, positions
from kvt_vllm.inkling_periodic_map import local_inputs, predict
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest


def samples(root, local_mini=False):
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["complete"] and manifest["expected_split_counts"] == {"fit": 128, "calibration": 32}
    out = {"fit": [], "calibration": []}
    for d in manifest["docs"]:
        sp, cp = d["sampled"], d["periodic_auxiliary"]
        assert file_digest(root / sp["file"]) == sp["sha256"] and file_digest(root / cp["file"]) == cp["sha256"]
        source = torch.load(root / sp["file"], mmap=True, weights_only=True)
        compact = torch.load(root / cp["file"], mmap=True, weights_only=True)
        ids = source["token_ids"].tolist()
        anchors = compact["positions"]
        assert compact["uid"] == source["id"] == d["id"]
        assert digest(ids) == compact["original_prefix_sha256"] == cp["original_prefix_sha256"]
        assert anchors.tolist() == positions(len(ids), compact["head_length"])
        assert [ids[i] for i in anchors.tolist()] == compact["compressed_input_ids"]
        assert digest(compact["compressed_input_ids"]) == compact["compressed_sha256"] == cp["compressed_sha256"]
        idx = source["positions"]
        use = idx >= compact["head_length"]
        idx = idx[use]
        prev = match_previous(anchors, idx)
        x = source["x"][use]
        assert x.shape[1] == 8704
        embedding = x[:, 4096:]
        if local_mini:
            embedding = local_inputs(embedding, x[:, :1024].split(128, 1), x[:, 2048:3072].split(128, 1))
        out[d["split"]].append(
            dict(
                uid=d["id"],
                source=d["context_sha256"],
                emb=embedding,
                y=source["y"][use].reshape(-1, 8, 2048),
                coarse=compact["y"][prev].reshape(-1, 8, 2048),
                retained=anchors[prev] == idx,
            )
        )
    assert {d["source"] for d in out["fit"]}.isdisjoint({d["source"] for d in out["calibration"]})
    assert all(len(rows) == manifest["expected_split_counts"][split] for split, rows in out.items())
    return out


def fitted(gram, cross, mean_x, mean_y, ridge):
    g = gram - torch.outer(mean_x, mean_x)
    c = cross - torch.outer(mean_x, mean_y)
    diag = g.diagonal().clamp_min(1e-8)
    g.diagonal().add_(diag, alpha=ridge)
    w = torch.cholesky_solve(c, torch.linalg.cholesky(g))
    return w.bfloat16(), (mean_y - mean_x @ w).bfloat16()


def fit_word(docs, ridge):
    width = docs[0]["emb"].shape[1]
    dest = 16384
    g = torch.zeros(width, width, dtype=torch.float64)
    c = torch.zeros(width, dest, dtype=torch.float64)
    mx = torch.zeros(width, dtype=torch.float64)
    my = torch.zeros(dest, dtype=torch.float64)
    for d in docs:
        x = d["emb"].double()
        y = d["y"].flatten(1).double()
        rate = 1 / (len(docs) * len(x))
        g.addmm_(x.T, x, alpha=rate)
        c.addmm_(x.T, y, alpha=rate)
        mx.add_(x.sum(0), alpha=rate)
        my.add_(y.sum(0), alpha=rate)
    return fitted(g, c, mx, my, ridge)


def fit_coarse(docs, word, bias, ridge):
    W = torch.empty(8, 2, 2048, 2048, dtype=torch.bfloat16)
    B = torch.empty(8, 2, 2048, dtype=torch.bfloat16)
    prior = [(d["emb"] @ word + bias).view(-1, 8, 2048) for d in docs]
    for g in range(8):
        for b in (0, 1):
            gram = torch.zeros(2048, 2048, dtype=torch.double)
            cross = torch.zeros_like(gram)
            mx = torch.zeros(2048, dtype=torch.double)
            my = torch.zeros_like(mx)
            n = 0
            for d, y0 in zip(docs, prior, strict=True):
                mask = d["retained"] == bool(b)
                if not mask.any():
                    continue
                x = d["coarse"][mask, g].double()
                y = d["y"][mask, g].double() - y0[mask, g].double()
                rate = 1 / len(x)
                gram.addmm_(x.T, x, alpha=rate)
                cross.addmm_(x.T, y, alpha=rate)
                mx.add_(x.sum(0), alpha=rate)
                my.add_(y.sum(0), alpha=rate)
                n += 1
            assert n > 0
            W[g, b], B[g, b] = fitted(gram / n, cross / n, mx / n, my / n, ridge)
        print("solved bank", g, flush=True)
    return W, B


def evaluate(docs, w):
    out = {k: [] for k in ("word", "scatter", "conditioned")}
    for d in docs:
        n = len(d["emb"])
        # Duplicate source observations are intentional. Synthetic indices here reproduce exactly the two branches of predict.
        anchors = torch.arange(0, 2 * n, 2)
        idx = anchors + (~d["retained"]).long()
        for k in out:
            pred = predict(d["emb"], idx, anchors, d["coarse"], w, k)
            truth = d["y"].view(n, 16, 1024).float()
            err = (pred.view_as(truth).float() - truth).square().sum((0, 2)) / truth.square().sum((0, 2)).clamp_min(
                1e-7
            )
            out[k].append(err)
    return {
        k: dict(
            keys=(v := torch.stack(values).mean(0))[::2].mean().item(),
            values=v[1::2].mean().item(),
            mean=v.mean().item(),
            by_bank=v.tolist(),
        )
        for k, values in out.items()
    }


def main(a):
    torch.set_num_threads(a.threads)
    corpus = samples(a.data, a.local_mini)
    a.output.mkdir(parents=True, exist_ok=False)
    word, bias = fit_word(corpus["fit"], a.ridge)
    atomic_write(a.output / "lexical.pt", dict(word=word, word_bias=bias), tensor=True)
    print("solved lexical base", flush=True)
    coarse, cb = fit_coarse(corpus["fit"], word, bias, a.ridge)
    state = dict(word=word, word_bias=bias, coarse=coarse, coarse_bias=cb)
    path = a.output / "weights.pt"
    atomic_write(path, state, tensor=True)
    report = dict(
        format="inkling-periodic-global-v1",
        complete=True,
        weights_sha256=file_digest(path),
        data_sha256=file_digest(a.data / "manifest.json"),
        trainer_sha256=file_digest(Path(__file__)),
        params=sum(t.numel() for t in state.values()),
        ridge=a.ridge,
        block=64,
        keep=8,
        selector=False,
        fit=[d["uid"] for d in corpus["fit"]],
        calibration=[d["uid"] for d in corpus["calibration"]],
        metrics=evaluate(corpus["calibration"], state),
        include_local_mini=a.local_mini,
        input_features=("Mini K5/V5, " if a.local_mini else "") + "Mini embeddings and causal compressed Small K/V",
    )
    atomic_write(a.output / "index.json", report)
    print(json.dumps(report["metrics"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--ridge", type=float, default=0.1)
    p.add_argument(
        "--local-mini",
        action="store_true",
        help="Include Mini global K/V projections before its first global attention.",
    )
    main(p.parse_args())
