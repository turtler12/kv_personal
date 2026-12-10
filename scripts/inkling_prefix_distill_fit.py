"""Distill retrieval inside the translated document separately from native suffix attention."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import projected
from kvt_vllm.inkling_prefix_distill import features, key_stats, logits, prefix_metrics, solve, value_stats
from kvt_vllm.inkling_sparse_calibration import subset
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_transition_memory import lookup, restore, transition, tweak
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_prefix_adapt_fit import Base
from scripts.inkling_query_grounded_fit import attention, query_data


def prepare(a, docs, checked, prior, transition_weight, base):
    covariance = torch.zeros(8, 8, 128, 128)
    for ix, doc in enumerate(docs):
        d = load(a.data, doc["dense"], checked)
        h, n = d["head_length"], d["prefix_length"]
        ids = d["token_ids"][:n].long()
        pairs = transition(ids)
        result = []
        w = transition_weight
        for t in torch.arange(n).split(512):
            initial = base(d["x"][t].bfloat16()).bfloat16()
            u = tweak(initial, restore(lookup(ids[t], w["unigrams"]), w["basis"]), w["unigram_gain"])
            result.append(tweak(u, restore(lookup(pairs[t], w["bigrams"]), w["basis"]), w["bigram_gain"]))
        parent = torch.cat(result)
        parent[:h] = d["y"][:h].flatten(1)
        z = projected(d["x"], prior["projection"])
        path = a.output / "derived" / (digest(doc["id"]) + ".pt")
        atomic_write(path, dict(uid=doc["id"], parent=parent, features=z), tensor=True)
        if doc["split"] == "fit":
            for ref in doc["query_shards"]:
                src = load(a.data, ref, checked)
                r = src["rank"]
                for bank in range(8):
                    v = src["visits"][6 * bank + 5]
                    qq = v["q"][subset(len(v["positions"]), 4)].float().reshape(-1, 128)
                    covariance[bank, r].addmm_(qq.T, qq, alpha=1 / len(qq))
        if (ix + 1) % 16 == 0:
            print("prepared", ix + 1, flush=True)
    bases = []
    for c in covariance.flatten(0, 1):
        bases.append(torch.linalg.eigh((c.double() + c.double().T) * 0.5)[1][:, -8:].contiguous().bfloat16())
    return torch.stack(bases).reshape(8, 8, 128, 8)


def views(a, doc, checked, scale):
    d = load(a.data, doc["dense"], checked)
    h, n = d["head_length"], d["prefix_length"]
    cached = torch.load(a.output / "derived" / (digest(doc["id"]) + ".pt"), weights_only=True, mmap=True)
    assert cached["uid"] == doc["id"]
    z, vfeatures = features(cached["features"][h:n], scale)
    target = d["y"].reshape(-1, 16, 8, 128)
    parent = cached["parent"].reshape(n, 16, 8, 128)
    for ref in doc["query_shards"]:
        src = load(a.data, ref, checked)
        r = src["rank"]
        for b in range(8):
            raw = src["visits"][6 * b + 5]
            q, bias, sink, teacher = query_data(raw, torch.arange(len(target)), subset(len(raw["positions"]), 4))
            assert raw["positions"].min() >= n
            shape = q.shape
            qf = q.flatten(0, 1)
            bf = bias.expand(*shape[:2], len(target)).flatten(0, 1)
            y = target[:, 2 * b : 2 * b + 2, r].float()
            s = parent[:, 2 * b : 2 * b + 2, r].float()
            oracle, replay = attention(q, y[:, 0], y[:, 1], bias, sink)
            error = (replay - teacher).square().sum() / teacher.square().sum().clamp_min(1e-6)
            assert error < 0.006
            gold = logits(qf, y[h:n, 0], bf[:, h:n])
            old = logits(qf, s[h:, 0], bf[:, h:n])
            assert torch.isfinite(gold).all() and torch.isfinite(old).all()
            yield b, r, z, vfeatures, qf, gold, old, y, s, (h, n, q, bias, sink, teacher, oracle)


def fit(a):
    torch.set_num_threads(a.threads)
    docs = read(a.data / "manifest.json")["docs"]
    fit = [d for d in docs if d["split"] == "fit"]
    held = [d for d in docs if d["split"] == "calibration"]
    assert (len(fit), len(held), len({d["context_sha256"] for d in docs})) == (128, 32, 160)
    idx = read(a.parent / "index.json")
    pidx = read(a.prior / "index.json")
    assert idx["complete"] and idx["weight_sha256"] == sha(a.parent / "weights.pt")
    assert pidx["weights_sha256"] == sha(a.prior / "weights.pt") and pidx["base_index"] == sha(a.base / "index.json")
    assert read(a.parent / "contract.json")["base"] == sha(a.base / "index.json")
    w = torch.load(a.parent / "weights.pt", weights_only=True, mmap=True)
    prior = torch.load(a.prior / "weights.pt", weights_only=True, mmap=True)
    a.output.mkdir(exist_ok=False, parents=True)
    (a.output / "derived").mkdir()
    save(
        a.output / "contract.json",
        dict(
            data=sha(a.data / "manifest.json"),
            parent=idx["weight_sha256"],
            base=sha(a.base / "index.json"),
            projection=sha(a.prior / "weights.pt"),
            train=[d["id"] for d in fit],
            held=[d["id"] for d in held],
            features="fixed 16 of 64 Mini features for K, all 64 for V, with intercept",
            q_basis="top eight native query second-moment axes, from fitting questions only",
            key_loss="teacher-prefix weighted centered logit error plus 15 percent absolute location",
            value_loss="prefix-conditional native value readout at actual corrected-key probabilities",
            key_ridge=0.10,
            value_ridge=0.15,
            selector=False,
        ),
    )
    checked = set()
    base = Base(a.base)
    bases = prepare(a, docs, checked, prior, w, base)
    gram = torch.zeros(8, 8, 136, 136)
    cross = torch.zeros(8, 8, 136)
    vg = torch.zeros(8, 8, 65, 65)
    vc = torch.zeros(8, 8, 65, 128)
    scale = prior["scale"]
    keys = torch.empty(8, 8, 17, 128, dtype=torch.bfloat16)
    for step in ("keys", "values"):
        for i, doc in enumerate(fit):
            for b, r, z, x, q, truth, old, y, s, (h, n, *_) in views(a, doc, checked, scale):
                if step == "keys":
                    g, c = key_stats(z, q, truth, old, bases[b, r].float())
                    gram[b, r] += g
                    cross[b, r] += c
                else:
                    k = (s[h:, 0] + z @ keys[b, r].float()).bfloat16().float()
                    student = old + (q @ (k - s[h:, 0]).T) / (128**0.5)
                    g, c = value_stats(x, truth, student, y[h:n, 1], s[h:, 1])
                    vg[b, r] += g
                    vc[b, r] += c
            if (i + 1) % 16 == 0:
                print(step, i + 1, flush=True)
        if step == "keys":
            for b in range(8):
                for r in range(8):
                    keys[b, r] = (
                        solve(gram[b, r], cross[b, r], 0.10).reshape(17, 8) @ bases[b, r].float().T
                    ).bfloat16()
    values = torch.stack(
        [solve(g, c, 0.15).bfloat16() for g, c in zip(vg.flatten(0, 1), vc.flatten(0, 1), strict=True)]
    ).reshape(8, 8, 65, 128)
    atomic_write(a.output / "weights.pt", dict(keys=keys, values=values, scale=scale), tensor=True)
    held_rows = []
    for doc in held:
        stats = {}
        for b, r, z, x, q, gold, old, y, s, extra in views(a, doc, checked, scale):
            h, n, qq, bias, sink, teacher, oracle = extra
            dk = z @ keys[b, r].float()
            dv = x @ values[b, r].float()
            for name, kg, vgain in (
                ("parent", 0, 0),
                ("keys", 1, 0),
                ("values", 0, 1),
                ("joint", 1, 1),
                ("half", 0.5, 0.5),
                ("shuffled", 1, 1),
            ):
                kdelta, vdelta = (dk.roll(31, 0), dv.roll(31, 0)) if name == "shuffled" else (dk, dv)
                k = (s[h:, 0] + kg * kdelta).bfloat16().float()
                v = (s[h:, 1] + vgain * vdelta).bfloat16().float()
                student = old + (q @ (k - s[h:, 0]).T) / (128**0.5)
                cond = prefix_metrics(gold, student, y[h:n, 1], v)
                logp, out = attention(
                    qq, torch.cat([s[:h, 0], k, y[n:, 0]]), torch.cat([s[:h, 1], v, y[n:, 1]]), bias, sink
                )
                p = oracle.exp()
                ok = p > 0
                kl = (p[ok] * (oracle[ok] - logp[ok])).sum() / p.shape[0] / p.shape[1]
                mse = ((out - teacher).square().sum(-1) / teacher.square().sum(-1).clamp_min(1e-4)).mean()
                stats.setdefault(name, []).append([mse.item(), kl.item(), *cond])
        held_rows.append(dict(uid=doc["id"], metrics={k: torch.tensor(v).mean(0).tolist() for k, v in stats.items()}))
        mean = {k: torch.tensor([r["metrics"][k] for r in held_rows]).mean(0).tolist() for k in stats}
        save(a.output / "held.json", dict(n=len(held_rows), rows=held_rows, mean=mean))
        print("held", len(held_rows), mean["joint"], flush=True)
    save(
        a.output / "index.json",
        dict(
            complete=True,
            held=sha(a.output / "held.json"),
            weight=sha(a.output / "weights.pt"),
            contract=sha(a.output / "contract.json"),
            mean=mean,
            metrics=[
                "full_readout_nmse",
                "full_kl",
                "prefix_readout_nmse",
                "prefix_kl",
                "fraction_of_oracle_top8_mass",
            ],
            extra_deployed_coefficients=keys.numel() + values.numel(),
            selector=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "base", "prior", "parent", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--threads", type=int, default=10)
    fit(p.parse_args())
