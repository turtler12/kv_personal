"""Learn a query-calibrated Procrustes correction using measured prefix and full attention."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_key_geometry import apply, directions, moments, rotate
from kvt_vllm.inkling_prefix_distill import prefix_metrics
from kvt_vllm.inkling_sparse_calibration import subset
from kvt_vllm.inkling_transfer import atomic_write, digest
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_prefix_distill_fit import views
from scripts.inkling_query_grounded_fit import attention


def placement(a, train, checked):
    gram = torch.zeros(8, 8, 128, 128)
    kmean = torch.zeros(8, 8, 128)
    true_mean = torch.zeros_like(kmean)
    for d in train:
        row = load(a.data, d["dense"], checked)
        h, n = row["head_length"], row["prefix_length"]
        pos = h + subset(n - h, 512)
        saved = torch.load(a.output / "derived" / (digest(d["id"]) + ".pt"), mmap=True, weights_only=True)
        assert saved["uid"] == d["id"]
        src = saved["parent"][pos].reshape(-1, 8, 2, 8, 128)[:, :, 0].permute(1, 2, 0, 3).float()
        y = (
            row["y"][pos]
            .reshape_as(saved["parent"][pos].reshape(-1, 8, 2, 8, 128))[:, :, 0]
            .permute(1, 2, 0, 3)
            .float()
        )
        kmean += src.mean(2)
        true_mean += y.mean(2)
        gram += (src.transpose(-2, -1) @ y) / len(pos)
    kmean /= len(train)
    true_mean /= len(train)
    gram = gram / len(train) - kmean[..., None] * true_mean[..., None, :]
    matrices = torch.stack([rotate(m) for m in gram.flatten(0, 1)]).reshape(8, 8, 128, 128)
    return kmean, true_mean - kmean, matrices


def run(a):
    torch.set_num_threads(a.threads)
    docs = read(a.data / "manifest.json")["docs"]
    train = [d for d in docs if d["split"] == "fit"]
    cal = [d for d in docs if d["split"] == "calibration"]
    assert (len(train), len(cal), len({d["context_sha256"] for d in docs})) == (128, 32, 160)
    frozen = a.parent
    idx = read(frozen / "index.json")
    assert idx["weight"] == sha(frozen / "weights.pt") and idx["contract"] == sha(frozen / "contract.json")
    w = torch.load(frozen / "weights.pt", weights_only=True, mmap=True)
    a.output.mkdir(exist_ok=False, parents=True)
    (a.output / "derived").symlink_to(frozen / "derived", target_is_directory=True)
    save(
        a.output / "contract.json",
        dict(
            parent=sha(frozen / "index.json"),
            data=sha(a.data / "manifest.json"),
            fit=[d["id"] for d in train],
            held=[d["id"] for d in cal],
            features=[
                "mapped-centered-key",
                "orthogonal-alignment-minus-parent",
                "projected-key-proposal",
                "mean-native-key-shift",
            ],
            objective="equal-weight full attention and conditional translated-prefix KL; 0.03 diagonal ridge; six damped Newton steps; bounded +/-1.5 coefficients",
            selector=False,
        ),
    )
    checked = set()
    mean, shift, rot = placement(a, train, checked)
    # The fit stores only logits and four features, grouped by native global visit and KV head.
    cache = {}
    root = a.output / "logits"
    root.mkdir()
    for i, d in enumerate(train):
        record = []
        for b, r, z, _x, q, gold, old, _y, s, extra in views(a, d, checked, w["scale"]):
            h, n, _, _, _, _, oracle = extra
            ds = directions(s[h:, 0], z @ w["keys"][b, r].float(), mean[b, r], shift[b, r], rot[b, r])
            f = torch.stack([q @ dd.T / (128**0.5) for dd in ds], -1)
            lp = oracle.flatten(0, 1)
            log_prefix = lp[:, h:n].logsumexp(-1)
            log_outside = torch.cat([lp[:, :h], lp[:, n:]], -1).logsumexp(-1)
            outside = gold.logsumexp(-1) - log_prefix + log_outside
            assert torch.isfinite(outside).all()
            record.append((b, r, old.bfloat16(), gold.bfloat16(), f.bfloat16(), outside.float()))
        path = root / (digest(d["id"]) + ".pt")
        atomic_write(path, record, tensor=True)
        cache[d["id"]] = path
        if (i + 1) % 16 == 0:
            print("summaries", i + 1, flush=True)
    theta = torch.zeros(8, 8, 4)
    penalty = None
    for step in range(6):
        g = torch.zeros_like(theta)
        hess = torch.zeros(8, 8, 4, 4)
        for f in cache.values():
            for b, r, old, gold, x, outside in torch.load(f, mmap=True, weights_only=True):
                grad, H = moments(old.float(), gold.float(), x.float(), outside, theta[b, r])
                g[b, r] += grad
                hess[b, r] += H
        g /= len(train)
        hess /= len(train)
        if penalty is None:
            penalty = 0.03 * hess.diagonal(dim1=-2, dim2=-1).clamp_min(1e-3)
        hess.diagonal(dim1=-2, dim2=-1).add_(penalty)
        g += penalty * theta
        stepdir = torch.linalg.solve(hess.double(), g.double()[..., None]).squeeze(-1).float()
        theta = (theta - 0.7 * stepdir.clamp(-0.75, 0.75)).clamp(-1.5, 1.5)
        assert torch.isfinite(theta).all()
        print("Newton", step + 1, theta.mean((0, 1)), flush=True)
    atomic_write(
        a.output / "weights.pt", dict(mean=mean, shift=shift, rot=rot, theta=theta, scale=w["scale"]), tensor=True
    )
    rows = []
    for d in cal:
        results = {}
        for b, r, z, x, q, gold, old, y, s, extra in views(a, d, checked, w["scale"]):
            h, n, qq, bias, sink, teacher, oracle = extra
            base = s[h:, 0]
            v = s[h:, 1]
            ds = directions(base, z @ w["keys"][b, r].float(), mean[b, r], shift[b, r], rot[b, r])
            vk = (v + x @ w["values"][b, r].float()).bfloat16().float()
            kk = apply(base, ds, theta[b, r]).float()
            ortho = apply(base, ds, torch.tensor([0.0, 1.0, 0.0, 1.0])).float()
            for name, k, value in [
                ("parent", base, v),
                ("parent_plus_v", base, vk),
                ("orthogonal", ortho, v),
                ("calibrated_keys", kk, v),
                ("calibrated_joint", kk, vk),
            ]:
                trial = old + q @ (k - base).T / (128**0.5)
                cond = prefix_metrics(gold, trial, y[h:n, 1], value)
                lp, att = attention(
                    qq, torch.cat([s[:h, 0], k, y[n:, 0]]), torch.cat([s[:h, 1], value, y[n:, 1]]), bias, sink
                )
                p = oracle.exp()
                ok = p > 0
                kl = (p[ok] * (oracle[ok] - lp[ok])).sum() / p.shape[0] / p.shape[1]
                mse = ((att - teacher).square().sum(-1) / teacher.square().sum(-1).clamp_min(1e-4)).mean()
                results.setdefault(name, []).append([mse.item(), kl.item(), *cond])
        rows.append(dict(uid=d["id"], mean={k: torch.tensor(v).mean(0).tolist() for k, v in results.items()}))
        avg = {k: torch.tensor([r["mean"][k] for r in rows]).mean(0).tolist() for k in results}
        save(a.output / "held.json", dict(n=len(rows), results=rows, mean=avg))
        print("held", len(rows), avg["calibrated_joint"], flush=True)
    save(
        a.output / "index.json",
        dict(
            complete=True,
            weights=sha(a.output / "weights.pt"),
            contract=sha(a.output / "contract.json"),
            held=sha(a.output / "held.json"),
            mean=avg,
            metrics=idx["metrics"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "parent", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
