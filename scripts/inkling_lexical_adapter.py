"""Fit an additive K/V correction using frozen Small embeddings at causal token offsets.

The baseline stays frozen. The lexical branch uses no contextual Small activations at
inference. Teacher states are read only by the fitting and validation functions.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from scripts.inkling_ridge_fit import aligned_rows, atomic_save, digest, file_digest, load_shard


def read(path):
    return json.loads(path.read_text())


def gather_features(table, ids, positions, width):
    # t uses all embedding coordinates. The three earlier tokens use their top
    # principal components, stored after the full embedding in each table row.
    features = [table[ids[positions], :width]]
    for lag in (1, 2, 3):
        values = table[ids[(positions - lag).clamp_min(0)], width:]
        features.append(values * (positions >= lag).unsqueeze(1))
    return torch.cat(features, dim=1).float()


def prepare(args):
    root, dest = args.manifest.parent, args.output
    dest.mkdir(parents=True, exist_ok=True)
    m = read(args.manifest)
    wm = read(args.model / "model.safetensors.index.json")["weight_map"]
    key = "model.llm.embed.weight"
    with safe_open(args.model / wm[key], framework="pt", device="cpu") as f:
        emb = f.get_tensor(key).cuda().float()
    emb = torch.nn.functional.normalize(emb, dim=1) * emb.shape[1] ** 0.5
    shared = {}
    for doc in m["documents"]:
        if doc["split"] == "train":
            shared[doc["id"]] = load_shard(root, doc["shared"], {})
    fit = [k for k in shared if not k.endswith("-03")]
    hold = [k for k in shared if k.endswith("-03")]
    assert len(fit) == 18 and len(hold) == 6
    counts = torch.bincount(torch.cat([shared[k]["small_input_ids"] for k in fit]), minlength=len(emb)).cuda().double()
    cov = emb.double().T @ (emb.double() * counts[:, None])
    _, basis = torch.linalg.eigh(cov)
    short = emb @ basis[:, -args.rank :].float()
    table = torch.cat((emb, short), dim=1).bfloat16().cpu()
    atomic_save(dest / "token-table.pt", table, tensor=True)
    for uid, doc in shared.items():
        x = gather_features(table, doc["small_input_ids"], doc["positions"], emb.shape[1]).bfloat16()
        atomic_save(dest / (uid + ".pt"), x, tensor=True)
    atomic_save(
        dest / "design.json",
        dict(
            format="inkling-lexical-kv-v1",
            manifest=m["manifest_sha256"],
            source_checkpoint=file_digest(args.checkpoint / "index.json"),
            target=m["provenance"]["small"],
            table_sha256=file_digest(dest / "token-table.pt"),
            width=emb.shape[1],
            rank=args.rank,
            fit=fit,
            hold=hold,
            offsets=[0, 1, 2, 3],
            relative_penalty=args.penalty,
        ),
    )


def fit(args):
    root, dest = args.manifest.parent, args.output
    manifest, index, design = read(args.manifest), read(args.checkpoint / "index.json"), read(dest / "design.json")
    assert (
        manifest["manifest_sha256"] == design["manifest"]
        and file_digest(args.checkpoint / "index.json") == design["source_checkpoint"]
    )
    docs = {d["id"]: d for d in manifest["documents"]}
    keys = design["fit"] + design["hold"]
    features = torch.cat([torch.load(dest / (u + ".pt"), weights_only=True) for u in keys]).cuda().double()
    shared = {u: load_shard(root, docs[u]["shared"], {}) for u in keys}
    split = sum(len(shared[u]["positions"]) for u in design["fit"])
    xtrain = features[:split]

    def solver(x):
        gram = x.T @ x
        gram.diagonal().add_(gram.diagonal().mean() * design["relative_penalty"])
        return torch.linalg.cholesky(gram)

    factor, factor_full = solver(xtrain), solver(features)
    maps = [m for m in manifest["maps"] if m["state"] in ("cached_k", "cached_v")]
    for spec in maps[args.worker :: args.workers]:
        key = spec["id"]
        if (dest / (key + ".json")).exists():
            continue
        refs = {r["document_id"]: r for r in spec["shards"]}
        base_ref = index["maps"][key]
        base = load_shard(args.checkpoint, base_ref, {})["W"].cuda()
        residual = []
        for uid in keys:
            pair = load_shard(root, refs[uid], {})
            v, y, e = aligned_rows(shared[uid], pair, docs[uid], spec)
            canonical = torch.cat((v.flatten(1), e.flatten(1)), dim=1).cuda().float()
            residual.append(y.cuda().float() - canonical @ base)
        error = torch.cat(residual).double()
        w = torch.cholesky_solve(xtrain.T @ error[:split], factor)
        baseline = error[split:].square().sum().item()
        held = (error[split:] - features[split:] @ w).square().sum().item()
        # Document holdout is for the correction; the original ridge used all 24.
        full = torch.cholesky_solve(features.T @ error, factor_full).float().cpu()
        assert torch.isfinite(full).all()
        atomic_save(dest / (key + ".weights.pt"), full, tensor=True)
        record = dict(
            map=key,
            source_sha256=base_ref["sha256"],
            sha256=file_digest(dest / (key + ".weights.pt")),
            hold_baseline_sse=baseline,
            hold_candidate_sse=held,
            rows=len(error),
        )
        atomic_save(dest / (key + ".json"), record)
        print(key, held / baseline, flush=True)


def fit_joint(args):
    root, dest = args.manifest.parent, args.output
    prior = args.design
    design = read(prior / "design.json")
    m = read(args.manifest)
    assert (
        design["manifest"] == m["manifest_sha256"]
        and file_digest(args.checkpoint / "index.json") == design["source_checkpoint"]
    )
    docs = {d["id"]: d for d in m["documents"]}
    keys = design["fit"] + design["hold"]
    shared = {u: load_shard(root, docs[u]["shared"], {}) for u in keys}
    lex = torch.cat([torch.load(prior / (u + ".pt"), weights_only=True) for u in keys]).cuda().double()
    split = sum(len(shared[u]["positions"]) for u in design["fit"])
    dest.mkdir(parents=True, exist_ok=True)
    specs = [s for s in m["maps"] if s["state"] in ("cached_k", "cached_v")]
    for spec in specs[args.worker :: args.workers]:
        key = spec["id"]
        if (dest / (key + ".json")).exists():
            continue
        refs = {r["document_id"]: r for r in spec["shards"]}
        source, target = [], []
        for uid in keys:
            pair = load_shard(root, refs[uid], {})
            v, y, e = aligned_rows(shared[uid], pair, docs[uid], spec)
            source.append(torch.cat((v.flatten(1), e.flatten(1)), dim=1))
            target.append(y)
        canonical = torch.cat(source).cuda().double()
        y = torch.cat(target).cuda().double()
        x = torch.cat((canonical, lex), dim=1)
        del source, target
        gram, cross = x[:split].T @ x[:split], x[:split].T @ y[:split]

        def solve(g, c, penalty):
            # Regularize by per-feature energy, preserving each feature's scale.
            reg = g.diagonal().clamp_min(1e-8) * penalty
            return torch.cholesky_solve(c, torch.linalg.cholesky(g + torch.diag(reg)))

        cw = canonical.shape[1]
        frozen = solve(gram[:cw, :cw], cross[:cw], 0.01)
        base_sse = (canonical[split:] @ frozen - y[split:]).square().sum().item()
        scores = {}
        for penalty in (0.005, 0.05, 0.5):
            w = solve(gram, cross, penalty)
            scores[penalty] = (x[split:] @ w - y[split:]).square().sum().item()
        best = min(scores, key=scores.get)
        gram.addmm_(x[split:].T, x[split:])
        cross.addmm_(x[split:].T, y[split:])
        weights = solve(gram, cross, best).float().cpu()
        assert torch.isfinite(weights).all()
        atomic_save(dest / (key + ".weights.pt"), weights, tensor=True)
        record = dict(
            map=key,
            sha256=file_digest(dest / (key + ".weights.pt")),
            hold_baseline_sse=base_sse,
            hold_candidate_sse=scores[best],
            hold_sse_by_penalty=scores,
            penalty=best,
            rows=len(y),
        )
        atomic_save(dest / (key + ".json"), record)
        print(key, scores[best] / base_sse, best, flush=True)


def finish(args):
    dest = args.output
    maps = [s["id"] for s in read(args.manifest)["maps"] if s["state"] in ("cached_k", "cached_v")]
    records = {k: read(dest / (k + ".json")) for k in maps}
    for k, r in records.items():
        assert r["sha256"] == file_digest(dest / (k + ".weights.pt")) and r["rows"] == 49152
    index = dict(
        design=read(dest / "design.json"),
        maps=records,
        complete=True,
        hold_sse_ratio=sum(r["hold_candidate_sse"] for r in records.values())
        / sum(r["hold_baseline_sse"] for r in records.values()),
    )
    index["adapter_sha256"] = digest(index)
    atomic_save(dest / "index.json", index)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "fit", "joint", "finish"])
    for name in ("manifest", "checkpoint", "output", "model"):
        p.add_argument("--" + name, type=Path, required=name != "model")
    p.add_argument("--design", type=Path)
    p.add_argument("--rank", type=int, default=512)
    p.add_argument("--penalty", type=float, default=0.05)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    {"prepare": prepare, "fit": fit, "joint": fit_joint, "finish": finish}[a.mode](a)
