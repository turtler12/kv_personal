"""Learn how much of each fixed compact Small K/V to trust at its original position."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_key_geometry import apply, directions
from kvt_vllm.inkling_periodic_aux import positions
from kvt_vllm.inkling_transfer import atomic_write, digest
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_prefix_distill_fit import views
from scripts.inkling_query_grounded_fit import attention

GAINS = (0.0, 0.5, 1.0)


def scores(lp, output, oracle, target):
    kl = (oracle.exp() * (oracle - lp).nan_to_num()).sum(-1)
    error = (output - target).square().sum(-1) / target.square().sum(-1).clamp_min(1e-4)
    return torch.stack([error.mean(), kl.mean()])


def trials(q, bias, sink, k, v, pos, ck, cv, oracle, target):
    """Scatter only declared positions. Round K/V before the Small-query replay."""
    results = []
    for kg in GAINS:
        trial_k = k.clone()
        trial_k[pos] = torch.lerp(k[pos], ck, kg).bfloat16().float()
        lp, baseline = attention(q, trial_k, v, bias, sink)
        mass = lp[..., pos].exp()
        for vg in GAINS:
            new_v = torch.lerp(v[pos], cv, vg).bfloat16().float()
            # Attention is linear in V when K and the normalization are fixed.
            out = baseline + torch.einsum("qht,td->qhd", mass, new_v - v[pos])
            results.append(scores(lp, out, oracle, target))
    return torch.stack(results)


def anchor_inputs(a, doc, checked, p, g, w):
    coarse = load(a.data, doc["periodic_auxiliary"], checked)
    dense = load(a.data, doc["dense"], checked)
    n, h = dense["prefix_length"], dense["head_length"]
    assert doc["id"] == coarse["uid"] == dense["uid"]
    assert coarse["original_prefix_sha256"] == digest(dense["token_ids"][:n].tolist())
    all_pos = coarse["positions"]
    assert all_pos.tolist() == positions(n, h)
    pos = all_pos[all_pos >= h]
    keep = torch.zeros(n, dtype=torch.bool)
    keep[pos] = True
    gaps = torch.where(~keep & (torch.arange(n) >= h))[0]
    anchor_state = coarse["y"].reshape(len(all_pos), 8, 2, 8, 128)[len(all_pos) - len(pos) :]
    for b, r, z, x, _, _, _, y, s, extra in views(a, doc, checked, p["scale"]):
        _, _, q, bias, sink, target, oracle = extra
        pk = s[h:, 0]
        axes = directions(pk, z @ p["keys"][b, r].float(), g["mean"][b, r], g["shift"][b, r], g["rot"][b, r])
        k = torch.cat([s[:h, 0], apply(pk, axes, g["theta"][b, r]).float(), y[n:, 0]])
        v = torch.cat([s[:h, 1], (s[h:, 1] + x @ w["linear"][b, r].float()).bfloat16().float(), y[n:, 1]])
        ck, cv = anchor_state[:, b, 0, r].float(), anchor_state[:, b, 1, r].float()
        yield b, r, q, bias, sink, target, oracle, k, v, pos, ck, cv, y, gaps, n, h


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    assert not torch.cuda.is_available()
    manifest = read(a.data / "manifest.json")
    train, cal = ([d for d in manifest["docs"] if d["split"] == split] for split in ("fit", "calibration"))
    assert [len(train), len(cal), len({d["context_sha256"] for d in train + cal})] == [128, 32, 160]
    parent = read(a.prefix / "index.json")
    keys = read(a.geometry / "index.json")
    values = read(a.values / "index.json")
    assert parent["weight"] == sha(a.prefix / "weights.pt")
    assert keys["weights"] == sha(a.geometry / "weights.pt")
    assert values["weights"] == sha(a.values / "weights.pt")
    assert read(a.values / "contract.json")["geometry"] == keys["weights"]
    p, g, w = [
        torch.load(root / "weights.pt", map_location="cpu", weights_only=True, mmap=True)
        for root in (a.prefix, a.geometry, a.values)
    ]
    a.output.mkdir(exist_ok=False, parents=True)
    (a.output / "derived").symlink_to(a.prefix / "derived", target_is_directory=True)
    save(
        a.output / "contract.json",
        dict(
            source=sha(Path(__file__)),
            capture=sha(a.data / "manifest.json"),
            values=values["weights"],
            keys=keys["weights"],
            prefix=parent["weight"],
            fit=[d["id"] for d in train],
            held=[d["id"] for d in cal],
            gains=list(GAINS),
            objective="mean full readout NMSE + 0.05 mean attention KL",
            positions="last eight per 64 after the opening; preserve the original absolute row",
            oracles="full native K/V at fixed anchors or complement; CPU only, diagnostic",
        ),
    )
    checked = set()
    fit = torch.zeros(8, 8, 9, 2, dtype=torch.float64)
    best = None
    comparisons = []
    for phase, docs in (("fit", train), ("held", cal)):
        for i, doc in enumerate(docs):
            cells = {}
            seen = set()
            for b, r, q, bias, sink, target, oracle, k, v, pos, ck, cv, y, gaps, n, h in anchor_inputs(
                a, doc, checked, p, g, w
            ):
                assert len(k) >= n > h
                assert (b, r) not in seen
                seen.add((b, r))
                m = trials(q, bias, sink, k, v, pos, ck, cv, oracle, target)
                if phase == "fit":
                    fit[b, r] += m
                    continue
                stats = {
                    "parent": m[0],
                    "compact_keys": m[6],
                    "compact_values": m[2],
                    "compact_both": m[8],
                    "fitted": m[best[b, r]],
                }
                for name, ix in (("native_anchor_oracle", pos), ("native_gap_oracle", gaps)):
                    tk, tv = k.clone(), v.clone()
                    tk[ix], tv[ix] = y[ix, 0], y[ix, 1]
                    lp, out = attention(q, tk, tv, bias, sink)
                    stats[name] = scores(lp, out, oracle, target)
                for name, metric in stats.items():
                    cells.setdefault(name, []).append(metric)
            assert len(seen) == 64
            if phase == "held":
                comparisons.append(
                    dict(
                        uid=doc["id"],
                        prefix=n,
                        head=h,
                        anchors=len(pos),
                        scores={k: torch.stack(v).mean(0).tolist() for k, v in cells.items()},
                    )
                )
            if (i + 1) % 16 == 0:
                print(phase, i + 1, flush=True)
        if phase == "fit":
            best = (fit[..., 0] + 0.05 * fit[..., 1]).argmin(dim=-1)
            atomic_write(a.output / "weights.pt", dict(gains=torch.tensor(GAINS), choice=best), tensor=True)
    avg = {
        name: torch.tensor([row["scores"][name] for row in comparisons]).mean(0).tolist()
        for name in comparisons[0]["scores"]
    }
    assert abs(avg["parent"][0] - values["mean"]["matched-linear"][0]) < 1e-4
    save(a.output / "held.json", dict(n=len(cal), metrics=["readout_nmse", "attention_kl"], mean=avg, rows=comparisons))
    save(
        a.output / "index.json",
        dict(
            complete=True,
            contract=sha(a.output / "contract.json"),
            weights=sha(a.output / "weights.pt"),
            held=sha(a.output / "held.json"),
            choices=best.tolist(),
            mean=avg,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "prefix", "geometry", "values", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())
