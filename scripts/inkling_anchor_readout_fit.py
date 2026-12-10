"""Refit V at existing Small anchor positions with the actual receiver attention weights."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_joint_value import paired_normal
from kvt_vllm.inkling_prefix_distill import solve
from kvt_vllm.inkling_transfer import atomic_write
from scripts.inkling_anchor_refresh_fit import GAINS, anchor_inputs, scores
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_query_grounded_fit import attention


def weight(path):
    return torch.load(path / "weights.pt", map_location="cpu", weights_only=True, mmap=True)


def residual_features(k, v, ck, cv):
    return torch.cat((cv - v, torch.ones_like(v[:, :1]), ck - k), dim=1)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    assert not torch.cuda.is_available()
    prior = read(a.anchor / "index.json")
    contract = read(a.anchor / "contract.json")
    assert prior["weights"] == sha(a.anchor / "weights.pt") and prior["contract"] == sha(a.anchor / "contract.json")
    for k, path in (("keys", a.geometry), ("values", a.values), ("prefix", a.prefix)):
        assert contract[k] == sha(path / "weights.pt")
    manifest = a.data / "manifest.json"
    assert sha(manifest) == contract["capture"]
    all_docs = read(manifest)["docs"]
    tr, cal = ([r for r in all_docs if r["split"] == split] for split in ("fit", "calibration"))
    assert [d["id"] for d in tr] == contract["fit"] and [d["id"] for d in cal] == contract["held"]
    gains = weight(a.anchor)["choice"]
    p, g, w = (weight(root) for root in (a.prefix, a.geometry, a.values))
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "derived").symlink_to(a.prefix / "derived", target_is_directory=True)
    save(
        a.output / "contract.json",
        dict(
            parent=sha(a.anchor / "index.json"),
            source=sha(Path(__file__)),
            anchor_inputs=sha(Path(anchor_inputs.__code__.co_filename)),
            capture=contract["capture"],
            fit=contract["fit"],
            held=contract["held"],
            ridge=0.15,
            native_state_penalties=[0.25, 1.0],
            positions=contract["positions"],
            features="compact-minus-parent V, intercept, compact-minus-parent K",
            objective="equal document full readout error in native suffix queries, energy-weighted with a 5% floor",
        ),
    )
    gram = torch.zeros(8, 8, 257, 257, dtype=torch.float64)
    cross = torch.zeros(8, 8, 257, 128, dtype=torch.float64)
    native_gram = torch.zeros_like(gram)
    native_cross = torch.zeros_like(cross)
    checked = set()
    weights = {}
    rows = []
    for phase, docs in (("fit", tr), ("held", cal)):
        for i, d in enumerate(docs):
            per = {}
            for b, r, q, bias, sink, target, oracle, k, v, pos, ck, cv, native, *_ in anchor_inputs(
                a, d, checked, p, g, w
            ):
                x = residual_features(k[pos], v[pos], ck, cv)
                choice = gains[b, r].item()
                k[pos] = torch.lerp(k[pos], ck, GAINS[choice // 3]).bfloat16().float()
                v[pos] = torch.lerp(v[pos], cv, GAINS[choice % 3]).bfloat16().float()
                lp, out = attention(q, k, v, bias, sink)
                prob = lp.flatten(0, 1).exp()[:, pos]
                if phase == "fit":
                    gg, cc = paired_normal(prob @ x, (target - out).flatten(0, 1), target.flatten(0, 1))
                    gram[b, r] += gg
                    cross[b, r] += cc
                    nv = native[pos, 1]
                    gg, cc = paired_normal(x, nv - v[pos], nv)
                    native_gram[b, r] += gg
                    native_cross[b, r] += cc
                    continue
                desc = {"parent": (out, v[pos])}
                for name, ws in weights.items():
                    delta = x[:, : ws.shape[2]] @ ws[b, r].float()
                    cand_v = (v[pos] + delta).bfloat16().float()
                    result = out + (prob @ (cand_v - v[pos])).reshape_as(out)
                    desc[name] = (result, cand_v)
                for name, (result, vals) in desc.items():
                    # Compare magnitudes to detect gains driven by very large V at a few anchors.
                    ratio = vals.square().sum() / v[pos].square().sum().clamp_min(1e-5)
                    per.setdefault(name, []).append([scores(lp, result, oracle, target)[0].item(), ratio.item()])
            if phase == "held":
                assert all(len(z) == 64 for z in per.values())
                rows.append(dict(uid=d["id"], scores={k: torch.tensor(v).mean(0).tolist() for k, v in per.items()}))
            if (i + 1) % 16 == 0:
                print(phase, i + 1, flush=True)
        if phase == "fit":
            configurations = (
                ("value-only", 129, 1.0, 0.0),
                ("key-and-value", 257, 1.0, 0.0),
                ("joint-state025", 257, 1.0, 0.25),
                ("joint-state1", 257, 1.0, 1.0),
                ("state-only", 257, 0.0, 1.0),
            )
            for name, width, readout_weight, state_weight in configurations:
                gs = readout_weight * gram + state_weight * native_gram
                cs = readout_weight * cross + state_weight * native_cross
                solved = [
                    solve(gg[:width, :width], cc[:width], 0.15).bfloat16()
                    for gg, cc in zip(gs.flatten(0, 1), cs.flatten(0, 1), strict=True)
                ]
                weights[name] = torch.stack(solved).reshape(8, 8, width, 128)
            atomic_write(a.output / "weights.pt", weights, tensor=True)
    avg = {k: torch.tensor([v["scores"][k] for v in rows]).mean(0).tolist() for k in rows[0]["scores"]}
    assert abs(avg["parent"][0] - prior["mean"]["fitted"][0]) < 1e-4
    save(
        a.output / "held.json",
        dict(n=len(rows), metrics=["full_readout_nmse", "relative_anchor_value_energy"], mean=avg, rows=rows),
    )
    save(
        a.output / "index.json",
        dict(
            complete=True,
            source=sha(a.output / "contract.json"),
            weights=sha(a.output / "weights.pt"),
            held=sha(a.output / "held.json"),
            mean=avg,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "prefix", "geometry", "values", "anchor", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=8)
    run(cli.parse_args())
