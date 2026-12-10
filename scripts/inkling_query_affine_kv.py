"""Fit full per-head K/V affine adjustments through native suffix attention, then fold into the mapper."""

import argparse
import json
import math
from pathlib import Path

import torch

from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_fold_readout_calibration import layout, load_shard
from scripts.inkling_query_grounded_fit import attention, query_data, read
from scripts.inkling_small_aux_fit import features


def cell(native, truth, prior, head, end, queries):
    nq = len(native["positions"])
    idx = torch.linspace(0, nq - 1, min(nq, queries)).round().long().unique()
    q, bias, sinks, target = query_data(native, torch.arange(len(truth)), idx)
    logp, kernel = attention(q, truth[:, 0], truth[:, 1], bias, sinks)
    error = (kernel - target).square().sum() / target.square().sum().clamp_min(1e-7)
    assert error < 0.005
    k = truth[:, 0].clone()
    v = truth[:, 1].clone()
    k[head:end] = prior[head:end, 0]
    v[head:end] = prior[head:end, 1]
    qq = q.flatten(0, 1) / math.sqrt(128)
    logits = torch.cat([(qq @ k.T) + bias.flatten(0, 1), sinks.flatten()[:, None]], 1)
    z = prior[head:end].flatten(1)
    assert z.shape[1] == 256
    # Other positions are exact. One additional column is the native attention sink.
    return dict(
        q=qq,
        logits=logits,
        truth=logp.flatten(0, 1),
        v=v,
        z=torch.cat([z, torch.ones(len(z), 1)], 1),
        target=target.flatten(0, 1),
        head=head,
        end=end,
        teacher_error=error.item(),
    )


def loss(c, kmap, vmap):
    h, end = c["head"], c["end"]
    # Associativity avoids materializing a learned 128-vector for every document token.
    delta = (c["q"] @ kmap.T) @ c["z"].T
    logits = c["logits"]
    sp = torch.cat([logits[:, :h], logits[:, h:end] + delta, logits[:, end:]], 1).log_softmax(1)
    teacher = c["truth"]
    kl = (teacher.exp() * (teacher - sp).masked_fill(~teacher.isfinite(), 0)).sum(1).mean()
    prob = sp.exp()
    y = prob[:, :-1] @ c["v"] + (prob[:, h:end] @ c["z"]) @ vmap
    nmse = ((y - c["target"]).square().sum(1) / c["target"].square().sum(1).clamp_min(1e-4)).mean()
    return torch.stack([kl, nmse])


def load(a, rank):
    idx = read(a.base / "index.json")
    state = load_shard(a.base, dict(file=idx["selected"]["path"], sha256=idx["selected"]["sha256"]))
    anchor = idx["exact_global_visit"]
    w, b = state["W"].bfloat16(), state["bias"].bfloat16()
    first = (anchor + 1) // 6
    docs = []
    for domain, (folder, query) in enumerate(zip(a.data, a.queries, strict=True)):
        m = read(folder / "manifest.json")
        assert m["complete"]
        splits = layout(m["docs"])
        for d in m["docs"]:
            receipt_path = folder / (Path(d["file"]).stem + ".receipts.json")
            if "receipts" in d:
                assert file_digest(receipt_path) == d["receipts"]["sha256"]
            r = read(receipt_path)
            kv = load_shard(folder, d["dense"] if "dense" in d else r["dense"])
            assert kv["uid"] == r["uid"] == d["id"]
            meta = r["queries"]
            ref = next(x for x in meta["ranks"] if x["rank"] == rank)
            qs = load_shard(query / Path(meta["directory"]).name, ref)
            assert (
                qs["uid"] == meta["uid"] and qs["purpose"] == "train" and meta["prompt_sha256"] == kv["prompt_sha256"]
            )
            if "split" in d:
                assert qs["uid"].startswith(d["id"] + "/capture/") and meta["original_uid"] == d["id"]
                assert ref["sha256"] in {qr["sha256"] for qr in d["query_shards"]}
            else:
                assert meta["uid"] == d["id"]
            end, h = kv["prefix_length"], kv["head_length"]
            x = features(kv["x"], kv["y"][:end], anchor)
            sl = slice(rank * 128, (rank + 1) * 128)
            shaped = w.reshape(len(w), -1, 1024)[:, :, sl].flatten(1).contiguous()
            bias = b.view(-1, 1024)[:, sl].flatten()
            p = torch.cat([x[j : j + 512] @ shaped + bias for j in range(0, end, 512)]).view(end, -1, 128).float()
            cells = []
            for g in range(first, 8):
                col = 2 * (g - first)
                cells.append(
                    cell(
                        qs["visits"][6 * g + 5],
                        kv["y"][:, 2 * g : 2 * g + 2, sl].float(),
                        p[:, col : col + 2],
                        h,
                        end,
                        a.query_positions,
                    )
                )
            docs.append(dict(id=d["id"], text=d["text_sha256"], split=splits[d["id"]], domain=domain, cells=cells))
        print("loaded", domain, rank, flush=True)
    assert len({d["id"] for d in docs}) == len(docs)
    assert {d["text"] for d in docs if not d["split"]}.isdisjoint({d["text"] for d in docs if d["split"]})
    return docs, anchor


def validate(groups, km, vm):
    with torch.no_grad():
        return torch.stack(
            [
                torch.stack([loss(c, km[g], vm[g]) for d in group for g, c in enumerate(d["cells"])]).mean(0)
                for group in groups
            ]
        )


def fit(a):
    torch.set_num_threads(a.threads)
    rank = a.rank
    docs, anchor = load(a, rank)
    n = (47 - anchor) // 6
    km = torch.nn.Parameter(torch.zeros(n, 257, 128))
    vm = torch.nn.Parameter(torch.zeros_like(km))
    opt = torch.optim.AdamW([km, vm], lr=a.lr, weight_decay=0.01)
    train = [[d for d in docs if not d["split"] and d["domain"] == i] for i in range(len(a.data))]
    held = [[d for d in docs if d["split"] and d["domain"] == i] for i in range(len(a.data))]
    gen = torch.Generator().manual_seed(a.seed + rank)
    base = validate(held, km, vm)
    mix = torch.tensor([0.6, 1.0])
    selected = (1.0, km.detach().clone(), vm.detach().clone(), 0)
    history = []
    for i in range(1, a.steps + 1):
        domain = (i - 1) % len(train)
        d = train[domain][int(torch.randint(len(train[domain]), (1,), generator=gen))]
        choice = torch.randperm(n, generator=gen)[: min(n, 3)].tolist()
        metrics = torch.stack([loss(d["cells"][g], km[g], vm[g]) for g in choice]).mean(0)
        value = metrics @ mix + 0.01 * (km.square().mean() + vm.square().mean())
        opt.zero_grad()
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_([km, vm], 2.0)
        assert torch.isfinite(norm) and torch.isfinite(value)
        opt.step()
        if i % a.interval == 0 or i == a.steps:
            s = validate(held, km, vm)
            objective = float(((s @ mix) / (base @ mix)).max())
            history.append(dict(step=i, held=s.tolist(), worst_relative=objective))
            if objective < selected[0]:
                selected = (objective, km.detach().clone(), vm.detach().clone(), i)
            print(rank, i, objective, flush=True)
    path = a.output / f"rank{rank}.pt"
    a.output.mkdir(exist_ok=True, parents=True)
    atomic_write(path, dict(k=selected[1], v=selected[2]), tensor=True)
    atomic_write(
        a.output / f"rank{rank}.json",
        dict(
            rank=rank,
            anchor=anchor,
            base_sha256=file_digest(a.base / "index.json"),
            data_sha256=[file_digest(d / "manifest.json") for d in a.data],
            sha256=file_digest(path),
            base_kl_nmse=base.tolist(),
            selected_step=selected[3],
            selected_ratio=selected[0],
            history=history,
            queries=a.query_positions,
            steps=a.steps,
            lr=a.lr,
            seed=a.seed,
            train=[[d["id"] for d in g] for g in train],
            cal=[[d["id"] for d in g] for g in held],
            max_native_error=max(c["teacher_error"] for d in docs for c in d["cells"]),
        ),
    )


def fold_pair(W, b, K, V):
    # Both transformations use the original affine K and V, including their original biases.
    block = torch.cat([K, V], 1)
    return W + W @ block[:-1], b + b @ block[:-1] + block[-1]


def assemble(a):
    idx = read(a.base / "index.json")
    s = load_shard(a.base, dict(file=idx["selected"]["path"], sha256=idx["selected"]["sha256"]))
    W, b = s["W"].clone(), s["bias"].clone()
    ws = W.reshape(len(W), -1, 2, 1024)
    bs = b.reshape(-1, 2, 1024)
    pins = []
    for rank in range(8):
        meta = read(a.fits / f"rank{rank}.json")
        p = a.fits / f"rank{rank}.pt"
        assert (
            meta["base_sha256"] == file_digest(a.base / "index.json")
            and meta["rank"] == rank
            and meta["sha256"] == file_digest(p)
        )
        if pins:
            first = read(a.fits / "rank0.json")
            assert all(meta[k] == first[k] for k in ["anchor", "train", "cal", "steps", "lr", "queries"])
        pins.append(file_digest(a.fits / f"rank{rank}.json"))
        d = torch.load(p, weights_only=True, mmap=True)
        sl = slice(rank * 128, (rank + 1) * 128)
        for g in range(ws.shape[1]):
            K, V = d["k"][g], d["v"][g]
            if a.mode == "k":
                V = torch.zeros_like(V)
            if a.mode == "v":
                K = torch.zeros_like(K)
            ww, bb = fold_pair(ws[:, g, :, sl].reshape(len(W), 256), bs[g, :, sl].flatten(), K, V)
            ws[:, g, :, sl] = ww.reshape(len(W), 2, 128)
            bs[g, :, sl] = bb.view(2, 128)
    a.output.mkdir(parents=True, exist_ok=False)
    f = a.output / "folded.pt"
    atomic_write(f, {**s, "W": W, "bias": b}, tensor=True)
    spec = dict(
        format="inkling-head-query-affine-kv-v1",
        parent_index_sha256=file_digest(a.base / "index.json"),
        rank_fit_sha256=pins,
        mode=a.mode,
        extra_runtime_parameters=0,
        trainer_sha256=file_digest(Path(__file__)),
        objective="0.6 attention KL plus relative squared native readout error on full prefixes",
    )
    selected = dict(path=f.name, sha256=file_digest(f))
    atomic_write(a.output / "index.json", dict(idx, selected=selected, variants=[selected], readout_calibration=spec))
    print(json.dumps(spec), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["fit", "assemble"])
    for k in ["data", "queries"]:
        p.add_argument("--" + k, type=Path, nargs="+")
    for k in ["fits", "base", "output"]:
        p.add_argument("--" + k, type=Path, required=k != "fits")
    p.add_argument("--mode", choices=["k", "v", "kv"], default="kv")
    p.add_argument("--rank", type=int, choices=range(8))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--interval", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=3619)
    p.add_argument("--query-positions", type=int, default=4)
    a = p.parse_args()
    (fit if a.command == "fit" else assemble)(a)
