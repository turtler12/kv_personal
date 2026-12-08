"""Fit late Small global KV maps using only the first 24 native Mini logical visits."""

import argparse
import json
from pathlib import Path

import torch

from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard, validate_manifest

LATE = (29, 35, 41, 47)
SOURCE = (23, 17)


def read(p):
    return json.loads(p.read_text())


def solve(gram, cross, penalty):
    g = gram.double()
    return torch.linalg.solve(g + torch.diag(g.diagonal().clamp_min(1e-7) * penalty), cross.double()).float()


def paired(root, table, document, shared, visit, state):
    spec = table[f"{visit}.{state}"]
    ref = next(r for r in spec["shards"] if r["document_id"] == document["id"])
    return aligned_rows(shared, load_shard(root, ref, {}), document, spec)


def batches(group, state):
    root, table, docs = group
    for document, shared in docs:
        source, _, embeddings = paired(root, table, document, shared, 23, state)
        assert table[f"23.{state}"]["source_visits"] == list(SOURCE)
        x = torch.cat((source.flatten(1), embeddings.flatten(1)), 1).float()
        targets = [paired(root, table, document, shared, v, state) for v in LATE]
        yield document["id"], x, torch.cat([q[1] for q in targets], dim=1).float(), targets


def fit(a):
    torch.set_num_threads(a.threads)
    train, test = read(a.train), read(a.test)
    validate_manifest(train)
    validate_manifest(test, shard_split="selection")
    base = read(a.base / "index.json")
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    documents = []
    for man, path in [(train, a.train), (test, a.test)]:
        table = {s["id"]: s for s in man["maps"]}
        rows = []
        for d in man["documents"]:
            if not d.get("shared"):
                continue
            shared = load_shard(path.parent, d["shared"], {})
            rows.append((d, shared))
        documents.append((path.parent, table, rows))
    tr = {v[0]["id"] for v in documents[0][-1]}
    te = {v[0]["id"] for v in documents[1][-1]}
    assert len(tr) == 24 and len(te) == 6 and tr.isdisjoint(te)
    weights = {}
    scope = {}
    for state in ("cached_k", "cached_v"):

        gram = cross = None
        for _, x, y, _ in batches(documents[0], state):
            if gram is None:
                gram = torch.zeros(x.shape[1], x.shape[1])
                cross = torch.zeros(x.shape[1], y.shape[1])
            gram.addmm_(x.T, x)
            cross.addmm_(x.T, y)
        w = solve(gram, cross, 0.05)
        for v, wv in zip(LATE, w.chunk(len(LATE), dim=1), strict=True):
            k = f"{v}.{state}"
            p = out / (k + ".pt")
            atomic_save(p, wv.contiguous(), tensor=True)
            weights[k] = dict(path=p.name, sha256=file_digest(p), source_visits=list(SOURCE))
        refs = []
        for v in LATE:
            r = base["maps"][f"{v}.{state}"]
            refs.append(load_shard(a.base, r, {})["W"])
        for uid, x, y, pairs in batches(documents[1], state):
            pred = (x @ w).bfloat16().float()
            normal = torch.cat(
                [
                    (torch.cat((s.flatten(1), e.flatten(1)), 1).float() @ wb).bfloat16()
                    for (s, _, e), wb in zip(pairs, refs, strict=True)
                ],
                dim=1,
            ).float()
            scope[f"{uid}.{state}"] = dict(
                native_depth_sse=(normal - y).square().sum(dtype=torch.float64).item(),
                early_sse=(pred - y).square().sum(dtype=torch.float64).item(),
            )
        print(state, flush=True)
    atomic_save(
        out / "index.json",
        dict(
            format="inkling-first-24-global-ridge-v1",
            complete=True,
            global_visits=[5, 11, 17, 23],
            pinned_base_sha256=file_digest(a.base / "index.json"),
            train_manifest=file_digest(a.train),
            heldout_manifest=file_digest(a.test),
            weights=weights,
            heldout=scope,
            train_docs=sorted(tr),
            heldout_docs=sorted(te),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("train", "test", "base", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--threads", type=int, default=14)
    fit(p.parse_args())
