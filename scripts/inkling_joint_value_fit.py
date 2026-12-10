"""Fit matched value readouts under the final calibrated key geometry, layer by layer."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_joint_value import equations, extra_features
from kvt_vllm.inkling_key_geometry import apply, directions
from kvt_vllm.inkling_prefix_distill import prefix_metrics, solve
from kvt_vllm.inkling_sparse_calibration import subset
from kvt_vllm.inkling_transfer import atomic_write, digest
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_prefix_distill_fit import views
from scripts.inkling_query_grounded_fit import attention


def geometry(a, docs):
    mu = torch.zeros(8, 8, 256)
    cov = torch.zeros(8, 8, 256, 256)
    for d in docs:
        f = a.prefix / "derived" / (digest(d["id"]) + ".pt")
        obj = torch.load(f, weights_only=True, mmap=True)
        assert obj["uid"] == d["id"]
        state = obj["parent"].reshape(-1, 8, 2, 8, 128)
        ix = subset(len(state), 256)
        x = state[ix].permute(1, 3, 0, 2, 4).reshape(8, 8, len(ix), 256).float()
        mu += x.mean(2)
        cov += x.transpose(-2, -1) @ x / len(ix)
    mu /= len(docs)
    cov = cov / len(docs) - mu[..., None] * mu[..., None, :]
    basis = []
    scale = []
    for c in cov.flatten(0, 1):
        s, u = torch.linalg.eigh((c.double() + c.double().T) * 0.5)
        basis.append(u[:, -32:].float())
        scale.append(s[-32:].clamp_min(1e-5).sqrt().float())
    return mu, torch.stack(basis).reshape(8, 8, 256, 32), torch.stack(scale).reshape(8, 8, 32)


def run(a):
    torch.set_num_threads(a.threads)
    data = read(a.data / "manifest.json")["docs"]
    tr = [d for d in data if d["split"] == "fit"]
    cal = [d for d in data if d["split"] == "calibration"]
    assert (len(tr), len(cal), len({d["context_sha256"] for d in data})) == (128, 32, 160)
    parent = read(a.prefix / "index.json")
    geo = read(a.geometry / "index.json")
    assert parent["weight"] == sha(a.prefix / "weights.pt") and geo["weights"] == sha(a.geometry / "weights.pt")
    assert read(a.geometry / "contract.json")["parent"] == sha(a.prefix / "index.json")
    w = torch.load(a.prefix / "weights.pt", weights_only=True, mmap=True)
    kw = torch.load(a.geometry / "weights.pt", weights_only=True, mmap=True)
    a.output.mkdir(exist_ok=False, parents=True)
    (a.output / "derived").symlink_to(a.prefix / "derived", target_is_directory=True)
    save(
        a.output / "contract.json",
        dict(
            parent=parent["weight"],
            geometry=geo["weights"],
            fit=[d["id"] for d in tr],
            held=[d["id"] for d in cal],
            objective="equal relative squared errors, native full readout and conditional translated-prefix readout under the calibrated keys",
            nested_features=[65, 129],
            ridge=0.06,
            selector=False,
        ),
    )
    mean, basis, sc = geometry(a, tr)
    checked = set()
    g = torch.zeros(8, 8, 129, 129)
    c = torch.zeros(8, 8, 129, 128)
    linear = rich = None
    for phase, docs in [("fit", tr), ("held", cal)]:
        accumulated = []
        for i, d in enumerate(docs):
            stats = {}
            for b, r, z, x, q, gold, old, y, s, extra in views(a, d, checked, w["scale"]):
                h, n, qq, bias, sink, teacher, oracle = extra
                pk = s[h:, 0]
                pv = s[h:, 1]
                ds = directions(pk, z @ w["keys"][b, r].float(), kw["mean"][b, r], kw["shift"][b, r], kw["rot"][b, r])
                k = apply(pk, ds, kw["theta"][b, r]).float()
                student = old + q @ (k - pk).T / (128**0.5)
                whole_k = torch.cat([s[:h, 0], k, y[n:, 0]])
                whole_v = torch.cat([s[:h, 1], pv, y[n:, 1]])
                lp, raw = attention(qq, whole_k, whole_v, bias, sink)
                ex = extra_features(x, torch.cat([pk, pv], -1), mean[b, r], basis[b, r], sc[b, r])
                if phase == "fit":
                    gn, cn = equations(ex, gold, student, lp, teacher, raw, y[h:n, 1], pv, h, n)
                    g[b, r] += gn
                    c[b, r] += cn
                    continue
                pref = (pv + x @ w["values"][b, r].float()).bfloat16().float()
                for name, v in [
                    ("unchanged", pv),
                    ("previous", pref),
                    ("matched-linear", (pv + x @ linear[b, r].float()).bfloat16().float()),
                    ("matched-rich", (pv + ex @ rich[b, r].float()).bfloat16().float()),
                ]:
                    vv = torch.cat([s[:h, 1], v, y[n:, 1]])
                    out = torch.einsum("qht,td->qhd", lp[..., :-1].exp(), vv)
                    mse = ((out - teacher).square().sum(-1) / teacher.square().sum(-1).clamp_min(1e-4)).mean().item()
                    cm = prefix_metrics(gold, student, y[h:n, 1], v)[0]
                    energy = ((v - y[h:n, 1]).square().sum() / y[h:n, 1].square().sum().clamp_min(1e-5)).item()
                    stats.setdefault(name, []).append([mse, cm, energy])
            if phase == "held":
                accumulated.append(
                    dict(uid=d["id"], mean={k: torch.tensor(v).mean(0).tolist() for k, v in stats.items()})
                )
                avg = {k: torch.tensor([r["mean"][k] for r in accumulated]).mean(0).tolist() for k in stats}
                save(a.output / "held.json", dict(n=len(accumulated), rows=accumulated, mean=avg))
            if (i + 1) % 16 == 0:
                print(phase, i + 1, flush=True)
        if phase == "fit":
            linear = torch.stack(
                [
                    solve(gg[:65, :65], cc[:65], 0.06).bfloat16()
                    for gg, cc in zip(g.flatten(0, 1), c.flatten(0, 1), strict=True)
                ]
            ).reshape(8, 8, 65, 128)
            rich = torch.stack(
                [solve(gg, cc, 0.06).bfloat16() for gg, cc in zip(g.flatten(0, 1), c.flatten(0, 1), strict=True)]
            ).reshape(8, 8, 129, 128)
            atomic_write(
                a.output / "weights.pt", dict(linear=linear, rich=rich, mean=mean, basis=basis, scale=sc), tensor=True
            )
    save(
        a.output / "index.json",
        dict(
            complete=True,
            contract=sha(a.output / "contract.json"),
            weights=sha(a.output / "weights.pt"),
            held=sha(a.output / "held.json"),
            metrics=["full_readout_nmse", "prefix_readout_nmse", "value_state_nmse"],
            mean=avg,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "prefix", "geometry", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
