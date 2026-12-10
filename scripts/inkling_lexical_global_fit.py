"""Fit global K/V residuals from fixed causal neighborhoods of Small checkpoint embeddings.

Every token keeps its original position. A precomputed vocabulary table can be
looked up without executing any Small transformer layer on the document.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from scripts.inkling_query_grounded_fit import read
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_shared_global_fit import ORDER, base_prediction
from scripts.inkling_small_aux_fit import split_docs


def lexical_features(table, ids, positions, lags):
    lagged = positions[:, None] - torch.tensor(lags, device=positions.device)[None]
    valid = lagged >= 0
    rows = table[ids[lagged.clamp_min(0)]]
    return (rows * valid[:, :, None]).flatten(1)


def build_table(a):
    torch.manual_seed(a.seed)
    name = "model.llm.embed.weight"
    model_index = read(a.small / "model.safetensors.index.json")
    path = a.small / model_index["weight_map"][name]
    with safe_open(str(path), framework="pt", device="cpu") as f:
        embed = f.get_tensor(name)
        assert list(embed.shape) == [201024, 4608] and embed.is_floating_point()
        choose = torch.randperm(len(embed))[:16384]

        def unit(x):
            x = x.float()
            return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()

        # This vocabulary-only basis reads no benchmark prompts or answers.
        sample = unit(embed[choose])
        center = sample.mean(0)
        _, _, basis = torch.pca_lowrank(sample - center, q=a.width, niter=2, center=False)
        table = torch.cat(
            [((unit(embed[i : i + 4096]) - center) @ basis).bfloat16() for i in range(0, len(embed), 4096)]
        )
        # Pin the actual tensor bytes used, independently of other tensors in the shard.
        import hashlib

        sha = hashlib.sha256()
        for i in range(0, len(embed), 4096):
            sha.update(embed[i : i + 4096].contiguous().view(torch.uint8).numpy())
    assert torch.isfinite(table).all()
    recipe = dict(
        source_tensor=name,
        sha256=sha.hexdigest(),
        model_index_sha256=file_digest(a.small / "model.safetensors.index.json"),
        model_config_sha256=file_digest(a.small / "config.json"),
        width=a.width,
        seed=a.seed,
        rows=len(table),
    )
    atomic_save(a.output / "vocabulary.pt", dict(table=table, recipe=recipe), tensor=True)
    return table, recipe


def gather(a, table, domain, split):
    if domain == "generic":
        root = a.generic_train if split == "fit" else a.generic_cal
        docs = read(root / "manifest.json")["docs"]
    else:
        root = a.retrieval
        groups = split_docs(read(root / "manifest.json")["docs"])
        docs = groups[0 if split == "fit" else 1]
        plan = {r["uid"]: r for r in read(a.plan)["items"]}
    parts = []
    xs = []
    truths = []
    bases = []
    for d in docs:
        path = root / d["file"]
        assert file_digest(path) == d["sha256"]
        obj = torch.load(path, weights_only=True, mmap=True)
        assert obj["id"] == d["id"] and obj["text_sha256"] == d["text_sha256"]
        if domain == "generic":
            positions = obj["positions"]
            ids = obj["token_ids"]
            xs.append(obj["x"])
        else:
            job = plan[d["id"]]
            ids = torch.tensor(job["boundary"]["input_ids"][: job["prefix_length"]])
            positions = torch.arange(len(ids))
            ref = read(root / (path.stem + ".receipts.json"))["dense"]
            dense = root / ref["file"]
            assert file_digest(dense) == ref["sha256"]
            obj = torch.load(dense, weights_only=True, mmap=True)
            assert (
                obj["uid"] == d["id"]
                and obj["prefix_length"] == len(ids)
                and torch.equal(torch.as_tensor(obj["token_ids"])[: len(ids)], ids)
            )
            b = torch.load(a.priors / d["file"], weights_only=True, mmap=True)
            assert b["uid"] == d["id"] and b["base_sha256"] == file_digest(a.base / "index.json")
            bases.append(b["baseline"][: len(ids)])
        truths.append(obj["y"][: len(positions)])
        parts.append(lexical_features(table, ids, positions, a.lags))
    y = torch.cat(truths)
    base = torch.cat(bases) if bases else base_prediction(torch.cat(xs), a.base, read(a.base / "index.json"))
    assert y.shape == base.shape and y.shape[1:] == (16, 1024)
    return dict(docs=docs, phi=torch.cat(parts), y=y, base=base)


def measure(data, w, b, alpha):
    err, eng = torch.zeros(16, dtype=torch.double), torch.zeros(16, dtype=torch.double)
    for i in range(0, len(data["phi"]), 512):
        sl = slice(i, i + 512)
        truth = data["y"][sl].float()
        # Includes both deployed BF16 roundings.
        delta = (data["phi"][sl] @ w + b).reshape_as(truth)
        y = (data["base"][sl].float() + alpha * delta.float()).bfloat16().float()
        err += (y - truth).square().sum((0, 2)).double()
        eng += truth.square().sum((0, 2)).double()
    v = err / eng.clamp_min(1e-10)
    return dict(mean=v.mean().item(), keys=v[::2].mean().item(), values=v[1::2].mean().item(), rows=len(data["phi"]))


@torch.no_grad()
def fit(a):
    torch.set_num_threads(a.threads)
    assert a.lags == sorted(set(a.lags)) and a.lags[0] == 0
    a.output.mkdir(parents=True, exist_ok=False)
    table, vocab = build_table(a)
    prior_index = read(a.priors / "manifest.json")
    assert (
        prior_index["complete"]
        and prior_index["base_sha256"] == file_digest(a.base / "index.json")
        and prior_index["donor_visits"] == 6
    )
    train = [gather(a, table, d, "fit") for d in ("generic", "retrieval")]
    cal = [gather(a, table, d, "cal") for d in ("generic", "retrieval")]
    print("loaded", [(len(d["phi"]), len(d["docs"])) for d in train + cal], flush=True)

    def hashes(groups):
        return {d["text_sha256"] for group in groups for d in group["docs"]}

    assert (len(hashes(train)), len(hashes(cal))) == (60, 18) and hashes(train).isdisjoint(hashes(cal))
    mean_x = sum(z["phi"].double().mean(0) * 0.5 for z in train)

    def residual(z, sl):
        return (z["y"][sl].float() - z["base"][sl].float()).flatten(1)

    mean_y = sum(residual(z, slice(None)).double().mean(0) * 0.5 for z in train)
    d = len(mean_x)
    gram = torch.zeros(d, d, dtype=torch.double)
    cross = torch.zeros(d, len(mean_y), dtype=torch.double)
    for z in train:
        weight = 0.5 / len(z["phi"])
        for i in range(0, len(z["phi"]), 1024):
            sl = slice(i, i + 1024)
            x = z["phi"][sl].double() - mean_x
            gram.addmm_(x.T, x, alpha=weight)
            cross.addmm_(x.T, residual(z, sl).double() - mean_y, alpha=weight)
    best = float("inf")
    results = []
    for ridge in a.ridges:
        g = gram.clone()
        g.diagonal().add_(ridge * gram.diagonal().clamp_min(1e-10))
        w = torch.cholesky_solve(cross, torch.linalg.cholesky(g))
        b = (mean_y - mean_x @ w).bfloat16()
        w = w.bfloat16()
        for alpha in (0.0, 0.5, 1.0):
            ms = [measure(z, w, b, alpha) for z in cal]
            score = sum(v["mean"] for v in ms) / 2
            row = dict(ridge=ridge, alpha=alpha, score=score, generic=ms[0], retrieval=ms[1])
            results.append(row)
            print(json.dumps(row), flush=True)
            if score < best:
                best = score
                selected = row
                atomic_save(a.output / "weights.pt", dict(W=w, bias=b, alpha=alpha), tensor=True)
    atomic_save(
        a.output / "index.json",
        dict(
            format="inkling-small-lexical-global-v1",
            complete=True,
            vocabulary=vocab,
            table_sha256=file_digest(a.output / "vocabulary.pt"),
            weights_sha256=file_digest(a.output / "weights.pt"),
            code_sha256=file_digest(Path(__file__)),
            base_sha256=file_digest(a.base / "index.json"),
            source_visit_limit=6,
            lags=a.lags,
            output_order=ORDER,
            selection="equal domain calibration mean relative squared error",
            selected=selected,
            fit_text_hashes=sorted(hashes(train)),
            calibration_text_hashes=sorted(hashes(cal)),
            results=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("generic-train", "generic-cal", "retrieval", "priors", "plan", "small", "base", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--seed", type=int, default=76491)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--lags", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--ridges", type=float, nargs="+", default=[0.03, 0.2, 1.0])
    fit(p.parse_args())
