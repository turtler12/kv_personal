"""Causal, token-neighborhood Mini-to-Small global cache correction."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.inkling_query_grounded_fit import attention, load_doc, query_data, read
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_shared_global_fit import GLOBAL


class TemporalGlobal(nn.Module):
    def __init__(self, dims, width, loc, inv, scale):
        super().__init__()
        self.register_buffer("loc", loc)
        self.register_buffer("inv", inv)
        self.register_buffer("scale", scale)
        self.input = nn.Linear(dims, width)
        self.mixers = nn.ModuleList(nn.Linear(2 * width, width) for _ in (1, 4, 16))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in (1, 4, 16))
        self.output = nn.Parameter(torch.zeros(8, 8, 2, width, 128))

    def encode(self, x):
        h = F.silu(self.input((x.float() - self.loc) * self.inv))
        for lag, mix, norm in zip((1, 4, 16), self.mixers, self.norms, strict=True):
            earlier = F.pad(h, (0, 0, lag, 0))[: len(h)]
            h = norm(h + F.silu(mix(torch.cat((h, earlier), -1))))
        return h

    def correction(self, h, group, rank):
        return torch.einsum("tw,swd->tsd", h, self.output[group, rank]).float() * self.scale[group, rank][None, :, None]


def slice_features(x, depth):
    if depth == 12:
        return x
    assert depth == 6
    return torch.cat([x[:, :1024], x[:, 2048:3072], x[:, 4096:]], dim=1)


def normalized(data, docs, depth):
    rows = [torch.load(data / d["file"], weights_only=True, mmap=True) for d in docs]
    xs = slice_features(torch.cat([r["x"][::8] for r in rows]), depth).float()
    y = torch.cat([r["y"][::8] for r in rows]).float().reshape(-1, 8, 2, 8, 128)
    return (
        xs.mean(0),
        xs.std(0).clamp_min(1e-3).reciprocal(),
        y.square().mean((0, 4)).sqrt().clamp_min(0.01).permute(0, 2, 1),
    )


def batch_loss(net, corpus, uid, groups, ranks, device, amp, *, training):
    kv, qr, prior, span = corpus[uid]
    x = slice_features(kv["x"], corpus.depth).to(device)
    lo, end = kv["head_length"], kv["prefix_length"]
    full = len(kv["y"])
    cols = torch.arange(full)
    pick = torch.linspace(0, end - 1, min(512, end)).round().long()
    evidence = slice(max(lo, span[0] - 12), min(end, span[1] + 5))
    if evidence.start >= evidence.stop:
        raise ValueError("annotated evidence not in transferred prefix")
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        h = net.encode(x)
    total = []
    for group, rank in zip(groups, ranks, strict=True):
        idx = slice(rank * 128, (rank + 1) * 128)
        native = qr[rank]["visits"][GLOBAL[group]]
        step = max(1, len(native["positions"]) // 8)
        qidx = torch.arange(step - 1, len(native["positions"]), step)
        q, bias, sinks, target = [e.to(device) for e in query_data(native, cols, qidx)]
        truth = kv["y"][:, 2 * group : 2 * group + 2, idx].to(device).float()
        base = prior[:end, 2 * group : 2 * group + 2, idx].to(device).float()
        with torch.no_grad():
            lp, _ = attention(q, truth[:, 0], truth[:, 1], bias, sinks)
            teacher = lp.exp()
            mass = teacher[..., evidence].sum(-1)
            # Train on every original position, emphasizing questions/heads whose teacher
            # actually attends the answer neighborhood. The deployed model sees no gold.
            weight = (1 + 32 * mass).clamp(max=20)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            delta = net.correction(h, group, rank)
        adjusted = (base + delta).bfloat16().float()
        mapped = torch.cat([truth[:lo], adjusted[lo:end], truth[end:]], dim=0)
        logp, output = attention(q, mapped[:, 0], mapped[:, 1], bias, sinks)
        kl = (teacher * (lp - logp).masked_fill(~lp.isfinite(), 0)).sum(-1)
        err = (output - target).square().mean(-1) / target.square().mean(-1).clamp_min(1e-5)
        read = (weight * err).sum() / weight.sum()
        div = (weight * kl).sum() / weight.sum()
        p = logp[..., evidence].logsumexp(-1)
        match = (mass * (mass.clamp_min(1e-9).log() - p).clamp_min(0)).mean()
        ii = pick.to(device)
        state = (
            (adjusted[ii] - truth[ii]).square().mean((0, 2)) / truth[ii].square().mean((0, 2)).clamp_min(1e-5)
        ).mean()
        total.append(torch.stack((div, read, match, state)))
    values = torch.stack(total).mean(0)
    return values @ torch.tensor([0.6, 1.0, 1.5, 0.12], device=device), values.detach().cpu()


class Corpus(dict):
    def __init__(self, a, docs):
        super().__init__()
        prior = read(a.priors / "manifest.json")
        assert prior["complete"] and prior["base_sha256"] == file_digest(a.base / "index.json")
        self.depth = prior["donor_visits"]
        gold = {v["uid"]: v for v in (json.loads(x) for x in a.gold.read_text().splitlines())}
        for d in docs:
            kv, q0 = load_doc(a, d, 0, verify=False)
            queries = {0: q0}
            stem = Path(d["file"]).stem
            receipt = read(a.data / (stem + ".receipts.json"))["queries"]
            for r in receipt["ranks"]:
                if r["rank"]:
                    path = a.queries / Path(receipt["directory"]).name / r["file"]
                    queries[r["rank"]] = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            bp = torch.load(a.priors / d["file"], weights_only=True, mmap=True)
            assert prior["base_sha256"] == bp["base_sha256"] and bp["uid"] == d["id"]
            self[d["id"]] = (kv, queries, bp["baseline"], gold[d["id"]]["gold_token_span"])


def fit(a, corpus_type=Corpus, loss_fn=batch_loss, model_type=TemporalGlobal):
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    docs = read(a.data / "manifest.json")["docs"]
    fit = [d for d in docs if int(d["id"].rsplit("/", 1)[1]) < 12]
    cal = [d for d in docs if d not in fit]
    assert len(fit) == 36 and len(cal) == 12
    data = corpus_type(a, docs)
    loc, inv, scale = normalized(a.data, fit, data.depth)
    model = model_type(len(loc), a.width, loc, inv, scale).to(dev)
    initial = getattr(a, "initial", None)
    if initial:
        previous = torch.load(initial, weights_only=True, map_location=dev)
        assert previous["recipe"]["base_sha256"] == file_digest(a.base / "index.json")
        if hasattr(model, "load_initial"):
            model.load_initial(previous["state"])
        else:
            model.load_state_dict(previous["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.03)
    g = torch.Generator().manual_seed(a.seed)
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    recipe = dict(
        depth=data.depth,
        width=a.width,
        base_sha256=file_digest(a.base / "index.json"),
        training_manifest_sha256=file_digest(a.data / "manifest.json"),
        fit=[d["id"] for d in fit],
        calibration=[d["id"] for d in cal],
        lags=[1, 4, 16],
        seed=a.seed,
        steps=a.steps,
    )
    recipe.update(getattr(data, "training_pins", {}))
    recipe.update(getattr(model, "architecture", {}))
    if initial:
        recipe["initial_sha256"] = file_digest(initial)
    best = float("inf")
    trace = []
    for it in range(a.steps + 1):
        if it:
            model.train()
            # Cycle over all64 target KV heads in a permuted order each 32 steps.
            if (it - 1) % 32 == 0:
                perm = torch.randperm(64, generator=g)
            slots = perm[2 * ((it - 1) % 32) : 2 * ((it - 1) % 32) + 2].tolist()
            doc = fit[torch.randint(len(fit), (1,), generator=g).item()]
            if getattr(data, "focus", None) and it % 2 == 0:
                eligible = data.focus[doc["id"]]
                slots[0] = eligible[torch.randint(len(eligible), (1,), generator=g).item()]
            opt.zero_grad(set_to_none=True)
            loss, _ = loss_fn(
                model, data, doc["id"], [s // 8 for s in slots], [s % 8 for s in slots], dev, a.amp, training=True
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        if it % a.interval == 0 or it == a.steps:
            model.eval()
            ev = []
            with torch.no_grad():
                for i, d in enumerate(cal):
                    # Fixed paired calibration cells, touching each global visit and TP rank.
                    slots = [(i * 5 + j * 11) % 64 for j in range(4)]
                    _, m = loss_fn(
                        model,
                        data,
                        d["id"],
                        [s // 8 for s in slots],
                        [s % 8 for s in slots],
                        dev,
                        a.amp,
                        training=False,
                    )
                    ev.append(m)
            scores = torch.stack(ev).mean(0)
            phi = (scores @ torch.tensor([0.6, 1.0, 1.5, 0.12])).item()
            trace.append(dict(step=it, score=phi, kl_readout_mass_state=scores.tolist()))
            atomic_save(out / "trace.json", trace)
            print(it, phi, scores.tolist(), flush=True)
            if phi < best:
                best = phi
                atomic_save(
                    out / "weights.pt",
                    dict(state={k: v.cpu() for k, v in model.state_dict().items()}, recipe=recipe, selected_step=it),
                    tensor=True,
                )
    atomic_save(out / "complete.json", dict(recipe=recipe, selected_score=best, sha256=file_digest(out / "weights.pt")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "priors", "queries", "base", "gold", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--interval", type=int, default=32)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0008)
    p.add_argument("--seed", type=int, default=9311)
    p.add_argument("--amp", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    fit(a)
