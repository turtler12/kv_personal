"""Fit a complementary K→V/V→K projection on real Mini states without changing the joint base."""

import argparse
import json
from pathlib import Path

import torch

from scripts.inkling_lexical_adapter import gather_features
from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard


def cross_features(other, base=None):
    # Preserve per-token amplitude; the second view exposes directional information when head norms vary.
    other = other.flatten(1).float()
    directional = torch.nn.functional.normalize(other, dim=1) * other.shape[1] ** 0.5
    return torch.cat([other, directional] + ([base.float()] if base is not None else []), dim=1)


def fit_one(x, y, train, tune):
    xt = x[train].double()
    err = y[train].double()
    gram = xt.T @ xt
    xy = xt.T @ err
    scale = gram.diagonal().clamp_min(1e-8)
    best = (y[tune].square().sum().item(), None, 0.0)
    for penalty in (0.05, 0.5):
        w = torch.linalg.solve(gram + torch.diag(scale * penalty), xy).float()
        predicted = x[tune] @ w
        for gain in (0.25, 0.5, 1.0):
            ls = (y[tune] - gain * predicted).square().sum().item()
            if ls < best[0]:
                best = (ls, penalty, gain)
    if best[1] is None:
        return torch.zeros(x.shape[1], y.shape[1]), dict(gain=0, penalty=None)
    xt = x[train | tune].double()
    err = y[train | tune].double()
    gram = xt.T @ xt
    w = torch.linalg.solve(gram + torch.diag(gram.diagonal().clamp_min(1e-8) * best[1]), xt.T @ err)
    return (best[2] * w).float(), dict(gain=best[2], penalty=best[1])


def read(path):
    return json.loads(path.read_text())


def fit(a):
    torch.set_num_threads(a.threads)
    tm, hm = read(a.train), read(a.test)
    base = read(a.adapter / "index.json")
    design = base["design"]
    _check = design["fit"] + design["hold"]
    assert len(set(_check)) == 24 and set(design["fit"]).isdisjoint(design["hold"])
    hold = [d["id"] for d in hm["documents"] if d.get("shared")]
    assert len(hold) == 6 and set(hold).isdisjoint(_check)
    table = torch.load(a.adapter / "token-table.pt", mmap=True, weights_only=True)
    assert file_digest(a.adapter / "token-table.pt") == design["table_sha256"]
    specs = {}
    docs = {}
    shared = {}
    lex = {}
    for m, p, group in [(tm, a.train, _check), (hm, a.test, hold)]:
        for s in m["maps"]:
            specs[m["manifest_sha256"], s["id"]] = s
        for d in m["documents"]:
            u = d["id"]
            if u in group:
                docs[u] = (p.parent, m["manifest_sha256"], d)
                sh = load_shard(p.parent, d["shared"], {})
                shared[u] = sh
                lex[u] = gather_features(table, sh["small_input_ids"], sh["positions"][::4], design["width"])
    a.output.mkdir(parents=True, exist_ok=True)
    keys = sorted(base["maps"], key=lambda k: (int(k.split(".")[0]), k))
    for key in keys[a.part :: a.parts]:
        if (a.output / (key + ".json")).exists():
            continue
        wpath = a.adapter / (key + ".weights.pt")
        assert file_digest(wpath) == base["maps"][key]["sha256"]
        base_w = torch.load(wpath, mmap=True, weights_only=True)
        xs = []
        ys = []
        targets = []
        bases = []
        owner = []
        v, state = key.split(".")
        op = v + (".cached_v" if state == "cached_k" else ".cached_k")
        for u in _check + hold:
            root, mid, d = docs[u]
            outs = []
            for k in (key, op):
                spec = specs[mid, k]
                ref = next(r for r in spec["shards"] if r["document_id"] == u)
                source, target, emb = aligned_rows(shared[u], load_shard(root, ref, {}), d, spec)
                outs.append((source[::4].flatten(1), target[::4], emb[::4].flatten(1)))
            x, y, e = outs[0]
            pred = (torch.cat((x.float(), e.float(), lex[u]), 1) @ base_w).bfloat16().float()
            xs.append(cross_features(outs[1][0], pred if a.rotate else None))
            ys.append(y.float() - pred)
            targets.append(y)
            bases.append(pred)
            owner.extend([u] * len(y))
        x, y = torch.cat(xs), torch.cat(ys)
        tr = torch.tensor([u in design["fit"] for u in owner])
        tu = torch.tensor([u in design["hold"] for u in owner])
        te = ~(tr | tu)
        w, params = fit_one(x, y, tr, tu)
        estimated = (torch.cat(bases)[te] + x[te] @ w).bfloat16().float()
        mse0 = y[te].square().sum(dtype=torch.float64).item()
        mse1 = (estimated - torch.cat(targets)[te].float()).square().sum(dtype=torch.float64).item()
        out = a.output / (key + ".pt")
        atomic_save(out, w, tensor=True)
        record = dict(
            map=key,
            opposite=op,
            base_sha256=base["maps"][key]["sha256"],
            sha256=file_digest(out),
            **params,
            rotate_base=a.rotate,
            n_train=int(tr.sum()),
            n_tune=int(tu.sum()),
            n_test=int(te.sum()),
            baseline_sse=mse0,
            candidate_sse=mse1,
        )
        atomic_save(a.output / (key + ".json"), record)
        print(key, round(mse1 / mse0, 6), params, flush=True)


def finish(a):
    base = read(a.adapter / "index.json")
    refs = {k: read(a.output / (k + ".json")) for k in base["maps"]}
    assert len(refs) == 96 and all(file_digest(a.output / (k + ".pt")) == v["sha256"] for k, v in refs.items())
    result = dict(
        format="inkling-joint-cross-stream-v1",
        complete=True,
        weights=refs,
        rotate_base=a.rotate,
        base_adapter=file_digest(a.adapter / "index.json"),
        train_manifest=file_digest(a.train),
        untouched_test_manifest=file_digest(a.test),
        heldout_sse_ratio=sum(v["candidate_sse"] for v in refs.values())
        / sum(v["baseline_sse"] for v in refs.values()),
    )
    atomic_save(a.output / "index.json", result)
    print(result["heldout_sse_ratio"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "finish"])
    for n in ("train", "test", "adapter", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    a = p.parse_args()
    (fit if a.mode == "fit" else finish)(a)
