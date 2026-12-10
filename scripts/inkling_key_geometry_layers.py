"""Compare each global key bank and value bank on frozen native Small continuation queries."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_key_geometry import apply, directions
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_prefix_adapt_fit import Base
from scripts.inkling_prefix_distill_fit import views
from scripts.inkling_query_grounded_fit import attention


def run(a):
    torch.set_num_threads(a.threads)
    geom = read(a.geometry / "index.json")
    prior = read(a.prefix / "index.json")
    assert geom["weights"] == sha(a.geometry / "weights.pt") and prior["weight"] == sha(a.prefix / "weights.pt")
    w = torch.load(a.geometry / "weights.pt", weights_only=True, mmap=True)
    pv = torch.load(a.prefix / "weights.pt", weights_only=True, mmap=True)
    docs = [d for d in read(a.data / "manifest.json")["docs"] if d["split"] == "calibration"]
    assert len(docs) == 32
    original = Base(a.base)
    checked = set()
    results = []
    processed = a.output
    # views loads the already-frozen projected inputs and the transition parent's cache from derived/.
    a.output = a.prefix
    processed.mkdir(exist_ok=False, parents=True)
    for doc in docs:
        dense = load(a.data, doc["dense"], checked)
        ridge = torch.cat(
            [original(dense["x"][t].bfloat16()).bfloat16() for t in torch.arange(dense["prefix_length"]).split(512)]
        ).reshape(-1, 16, 8, 128)
        by = {}
        for b, r, z, x, q, gold, old, y, s, extra in views(a, doc, checked, pv["scale"]):
            h, n, qq, bias, sink, target, oracle = extra
            ds = directions(s[h:, 0], z @ pv["keys"][b, r].float(), w["mean"][b, r], w["shift"][b, r], w["rot"][b, r])
            ks = {
                "ridge": ridge[h:n, 2 * b, r].float(),
                "transition": s[h:, 0],
                "rotation": apply(s[h:, 0], ds, torch.tensor([0.0, 1.0, 0.0, 1.0])).float(),
                "calibrated": apply(s[h:, 0], ds, w["theta"][b, r]).float(),
            }
            vs = {
                "ridge": ridge[h:n, 2 * b + 1, r].float(),
                "transition": s[h:, 1],
                "readout": (s[h:, 1] + x @ pv["values"][b, r].float()).bfloat16().float(),
            }
            p = oracle.exp()
            ok = p > 0
            for name, k in ks.items():
                full = torch.cat([y[:h, 0], k, y[n:, 0]])
                loghat, _ = attention(qq, full, y[:, 1], bias, sink)
                kl = (p[ok] * (oracle[ok] - loghat[ok])).sum().item() / (p.shape[0] * p.shape[1])
                state = (k - y[h:n, 0]).square().sum() / y[h:n, 0].square().sum().clamp_min(1e-7)
                pc = gold.log_softmax(-1)
                candidate = (old + q @ (k - s[h:, 0]).T / (128**0.5)).log_softmax(-1)
                cond = (pc.exp() * (pc - candidate)).sum(-1).mean()
                by.setdefault((b, "keys", name), []).append([float(state), kl, float(cond)])
            for name, v in vs.items():
                full = torch.cat([y[:h, 1], v, y[n:, 1]])
                out = torch.einsum("qht,td->qhd", p[..., :-1], full)
                readout = ((out - target).square().sum(-1) / target.square().sum(-1).clamp_min(1e-4)).mean()
                state = (v - y[h:n, 1]).square().sum() / y[h:n, 1].square().sum().clamp_min(1e-7)
                weights = gold.softmax(-1)
                tr = weights @ y[h:n, 1]
                pr = weights @ v
                cond = ((pr - tr).square().sum(-1) / tr.square().sum(-1).clamp_min(1e-4)).mean()
                by.setdefault((b, "values", name), []).append([float(state), float(readout), float(cond)])
        assert len(by) == 8 * 7 and all(len(v) == 8 for v in by.values())
        results.append(
            dict(
                uid=doc["id"],
                layers={
                    f"{6 * (b + 1)}/{typ}/{name}": torch.tensor(v).mean(0).tolist() for (b, typ, name), v in by.items()
                },
            )
        )
        print("held", len(results), flush=True)
    avg = {key: torch.tensor([d["layers"][key] for d in results]).mean(0).tolist() for key in results[0]["layers"]}
    save(
        processed / "layers.json",
        dict(
            n=32,
            results=results,
            mean=avg,
            geometry=geom["weights"],
            value_weights=prior["weight"],
            ridge=sha(a.base / "index.json"),
            keys=["mapped state normalized squared error", "full attention KL", "translated-passage conditional KL"],
            values=[
                "mapped state normalized squared error",
                "full readout normalized squared error",
                "passage-conditional readout normalized squared error",
            ],
            aggregation="Equal documents; within each doc equal KV heads; real native Small continuation queries and causal masks. Key changes keep native values. Value errors use native keys.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("geometry", "prefix", "data", "base", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
