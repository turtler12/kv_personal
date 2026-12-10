"""Learn a shared nonlinear correction to early Mini → Small global keys and values.

All features are available causally from Mini's first two global visits. One
shared gate can use Mini values when predicting a key (and vice versa). The
frozen ridge remains the skip connection. Separate output bases bound inference
cost and allow the K-only and V-only corrections to be evaluated separately.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard, validate_manifest

GLOBAL = tuple(range(5, 48, 6))
STATES = ("cached_k", "cached_v")
ORDER = tuple(f"{visit}.{state}" for visit in GLOBAL for state in STATES)


def read(p):
    return json.loads(Path(p).read_text())


def pack(manifest_path, split, out):
    m = read(manifest_path)
    validate_manifest(m, shard_split=split)
    specs = {s["id"]: s for s in m["maps"]}
    docs = [d for d in m["documents"] if d.get("shared") and d["split"] == split]
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for d in docs:
        path = out / (d["id"] + ".pt")
        shared = load_shard(manifest_path.parent, d["shared"], {})
        components, labels = [], []
        for name in ORDER:
            spec = specs[name]
            ref = next(r for r in spec["shards"] if r["document_id"] == d["id"])
            paired = load_shard(manifest_path.parent, ref, {})
            src, tgt, emb = aligned_rows(shared, paired, d, spec)
            if name.startswith("5."):
                assert spec["source_visits"] == [5, 11] and src.shape[1:] == (2, 1024)
                components.extend([src[:, 0], src[:, 1]])
            assert tgt.shape == (len(src), 1024)
            labels.append(tgt)
        components.extend(emb.unbind(1))
        obj = dict(
            x=torch.cat(components, 1).bfloat16(),
            y=torch.stack(labels, 1).bfloat16(),
            positions=shared["positions"],
            token_ids=shared["small_input_ids"],
            id=d["id"],
            text_sha256=d["text_sha256"],
            component_widths=[c.shape[1] for c in components],
        )
        atomic_save(path, obj, tensor=True)
        rows.append(dict(id=d["id"], text_sha256=d["text_sha256"], file=path.name, sha256=file_digest(path)))
        print("packed", d["id"], len(obj["x"]), flush=True)
    atomic_save(
        out / "manifest.json",
        dict(
            docs=rows, split=split, source_sha256=file_digest(manifest_path), source=m["provenance"], output_order=ORDER
        ),
    )


def tensors(folder, docs):
    xs, ys = [], []
    for d in docs:
        p = folder / d["file"]
        assert file_digest(p) == d["sha256"]
        item = torch.load(p, map_location="cpu", weights_only=True)
        assert item["text_sha256"] == d["text_sha256"] and item["component_widths"] == [1024] * 4 + [2304] * 2
        xs.append(item["x"])
        ys.append(item["y"])
    return torch.cat(xs), torch.cat(ys)


class SharedCorrection(nn.Module):
    def __init__(self, dim, hidden, groups, rank):
        super().__init__()
        self.project = nn.Linear(dim, 2 * hidden)
        self.readout = nn.Linear(hidden, groups * rank)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        a, b = self.project(x).chunk(2, dim=-1)
        return self.readout(nn.functional.silu(a) * b)


def base_prediction(x, root, index):
    """Use the same feature order and BF16 weights as the served ridge."""
    sk0, sk1, sv0, sv1, e0, e1 = x.split((1024, 1024, 1024, 1024, 2304, 2304), 1)
    parts = {"cached_k": {5: sk0, 11: sk1}, "cached_v": {5: sv0, 11: sv1}}
    result = []
    for name in ORDER:
        ref = index["maps"][name]
        p = root / ref["path"]
        assert file_digest(p) == ref["sha256"]
        w = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
        state = w["metadata"]["map"]["state"]
        neighbors = w["metadata"]["map"]["source_visits"]
        assert len(neighbors) == 2 and set(neighbors) <= {5, 11}, (name, neighbors)
        data = torch.cat([*(parts[state][i] for i in neighbors), e0, e1], 1)
        result.append(data @ w["W"].bfloat16())
    return torch.stack(result, 1)


@torch.no_grad()
def metrics(model, x, target, prior, basis, loc, inv, scales, device):
    base, residual, gains, energies, n = [], [], [], [], 0
    for start in range(0, len(x), 256):
        stop = start + 256
        y = target[start:stop].float().to(device)
        b = prior[start:stop].float().to(device)
        z = model((x[start:stop].to(device).float() - loc) * inv)
        delta = torch.einsum("bgr,gdr->bgd", z.reshape(len(z), len(ORDER), -1), basis) * scales
        out = (b + delta).bfloat16().float()
        base.append((b - y).square().sum((0, 2)).cpu())
        residual.append((out - y).square().sum((0, 2)).cpu())
        energies.append(y.square().sum((0, 2)).cpu())
        gains.append(((out - b) * (y - b)).sum((0, 2)).cpu())
        n += len(y)
    e = torch.stack(energies).sum(0).clamp_min(1e-8)
    old, new = [torch.stack(q).sum(0) / e for q in (base, residual)]
    return dict(
        rows=n,
        base=old.tolist(),
        candidate=new.tolist(),
        mean_base=old.mean().item(),
        mean_candidate=new.mean().item(),
        mean_k=new[::2].mean().item(),
        mean_v=new[1::2].mean().item(),
    )


def fit(a):
    root, folder = a.base, a.output
    folder.mkdir(parents=True, exist_ok=True)
    idx, tr, te = read(root / "index.json"), read(a.train / "manifest.json"), read(a.heldout / "manifest.json")
    assert idx["complete"] and idx["source_visit_limit"] in (6, 12)
    assert tr["split"] == "train" and te["split"] == "selection"
    dev_docs = [d for d in tr["docs"] if d["id"].endswith("-03")]
    fit_docs = [d for d in tr["docs"] if not d["id"].endswith("-03")]
    assert len(fit_docs) == 18 and len(dev_docs) == 6 and len(te["docs"]) == 6
    assert not {d["text_sha256"] for d in tr["docs"]} & {d["text_sha256"] for d in te["docs"]}
    train = tensors(a.train, fit_docs)
    dev = tensors(a.train, dev_docs)
    test = tensors(a.heldout, te["docs"])
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    x, y = train
    fit_id = file_digest(root / "index.json")
    print("evaluating frozen BF16 baseline", len(x), fit_id, flush=True)
    priors = [base_prediction(xx, root, idx) for xx, _ in (train, dev, test)]
    # Depth six has one available global donor state. Never use the next visit.
    if idx["source_visit_limit"] == 6:
        keep = torch.cat([torch.arange(1024), torch.arange(2048, 3072), torch.arange(4096, x.shape[1])])
        train, dev, test = [(xx.index_select(1, keep), yy) for xx, yy in (train, dev, test)]
    x, y = train
    loc = x.float().mean(0).to(device)
    inv = x.float().std(0).clamp_min(1e-4).reciprocal().to(device)
    # Normalize losses per output group and retain leading native-residual directions.
    ys, bases, scales = [], [], []
    for g in range(len(ORDER)):
        err = y[:, g].float() - priors[0][:, g].float()
        scale = err.square().mean().sqrt().clamp_min(1e-6)
        err = err / scale
        cov = (err.T @ err) / len(err)
        _, vecs = torch.linalg.eigh(cov)
        basis = vecs[:, -a.rank :].contiguous()
        ys.append(err @ basis)
        bases.append(basis)
        scales.append(scale)
    target_z = torch.stack(ys, 1).flatten(1).to(device)
    basis = torch.stack(bases).to(device)
    scale = torch.stack(scales).view(1, -1, 1).to(device)
    x = x.to(device)
    model = SharedCorrection(x.shape[1], a.width, len(ORDER), a.rank).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
    design = dict(
        format="inkling-shared-global-residual-v1",
        depth=idx["source_visit_limit"],
        base_sha256=fit_id,
        train_sha256=file_digest(a.train / "manifest.json"),
        heldout_sha256=file_digest(a.heldout / "manifest.json"),
        seed=a.seed,
        rank=a.rank,
        width=a.width,
        lr=a.lr,
        order=ORDER,
        fit_docs=[v["id"] for v in fit_docs],
        tune_docs=[v["id"] for v in dev_docs],
        excluded_docs=[v["id"] for v in te["docs"]],
    )
    atomic_save(folder / "design.json", design)
    best = float("inf")
    trace = []
    for ep in range(a.epochs + 1):
        if ep:
            model.train()
            for ids in torch.randperm(len(x), device=device).split(a.batch):
                opt.zero_grad(set_to_none=True)
                z = model((x[ids].float() - loc) * inv)
                loss = nn.functional.mse_loss(z, target_z[ids])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
        if ep % 2 == 0 or ep == a.epochs:
            model.eval()
            val = metrics(model, *dev, priors[1], basis, loc, inv, scale, device)
            trace.append(dict(epoch=ep, tune=val))
            atomic_save(folder / "training.json", trace)
            print(ep, val["mean_base"], val["mean_candidate"], flush=True)
            if val["mean_candidate"] < best:
                best = val["mean_candidate"]
                atomic_save(
                    folder / "correction.pt",
                    dict(
                        model={k: v.cpu() for k, v in model.state_dict().items()},
                        loc=loc.cpu(),
                        inv=inv.cpu(),
                        basis=basis.cpu(),
                        scale=scale.cpu(),
                        design=design,
                        epoch=ep,
                    ),
                    tensor=True,
                )
    saved = torch.load(folder / "correction.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(saved["model"])
    val = metrics(model, *test, priors[2], basis, loc, inv, scale, device)
    atomic_save(
        folder / "excluded.json",
        dict(metrics=val, selected_epoch=saved["epoch"], sha256=file_digest(folder / "correction.pt")),
    )
    print("excluded", val["mean_base"], val["mean_candidate"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("pack", "fit"))
    p.add_argument("--threads", type=int, default=16)
    for name in ("manifest", "train", "heldout", "base", "output"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--split", choices=("train", "selection"))
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.0004)
    p.add_argument("--seed", type=int, default=773)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.action == "pack":
        pack(a.manifest, a.split, a.output)
    else:
        fit(a)


if __name__ == "__main__":
    main()
