"""Train full-prefix causal softmax corrections from native Small anchors.

Retrieval training uses every original prefix position and genuine Small query
readouts. Generic captures contain strided rows: their separate reconstruction
loss explicitly uses that sampled sequence, never claims full-token replay.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.inkling_early_full_fit import Captures
from scripts.inkling_query_grounded_fit import load_doc, read
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_small_aux_fit import features, split_docs
from scripts.inkling_temporal_global import batch_loss


class GlobalAttentionAux(nn.Module):
    def __init__(self, dims, width, loc, inv, scale, heads=4):
        super().__init__()
        assert width % heads == 0
        self.width, self.heads = width, heads
        self.register_buffer("loc", loc)
        self.register_buffer("inv", inv)
        self.register_buffer("scale", scale)
        self.input = nn.Linear(dims, width)
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.SiLU(), nn.Linear(4 * width, width))
        self.output = nn.Parameter(torch.zeros(8, 8, 2, width, 128))

    def encode(self, x):
        h = F.silu(self.input((x.float() - self.loc) * self.inv))
        q, k, v = self.qkv(self.attn_norm(h)).reshape(len(h), 3, self.heads, -1).unbind(1)
        q, k, v = [value.transpose(0, 1).unsqueeze(0) for value in (q, k, v)]
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        h = h + self.attn_out(mixed.squeeze(0).transpose(0, 1).flatten(1))
        return h + self.ff(self.ff_norm(h))

    def correction(self, h, group, rank):
        return torch.einsum("tw,swd->tsd", h, self.output[group, rank]).float() * self.scale[group, rank][None, :, None]


class RetrievalCorpus(dict):
    depth = 12  # Existing shared loss: leave features intact; not the deployed Mini depth.

    def __init__(self, a, docs, weights):
        super().__init__()
        gold = {v["uid"]: v for v in map(json.loads, a.gold.read_text().splitlines())}
        w, b = weights["W"].bfloat16(), weights["bias"].bfloat16()
        for doc in docs:
            kv, q0 = load_doc(a, doc, 0)
            prefix = kv["prefix_length"]
            x = features(kv["x"], kv["y"][:prefix], 17)
            prior = kv["y"][:prefix].clone()
            for start in range(0, prefix, 512):
                stop = min(prefix, start + 512)
                prior[start:stop, 6:] = (x[start:stop] @ w + b).reshape(-1, 10, 1024)
            refs = read(a.data / (Path(doc["file"]).stem + ".receipts.json"))["queries"]
            queries = {0: q0}
            for ref in refs["ranks"]:
                if ref["rank"]:
                    path = a.queries / Path(refs["directory"]).name / ref["file"]
                    assert file_digest(path) == ref["sha256"]
                    queries[ref["rank"]] = torch.load(path, weights_only=True, mmap=True)
            self[doc["id"]] = (dict(kv, x=x), queries, prior, gold[doc["id"]]["gold_token_span"])
            print("retrieval", doc["id"], prefix, flush=True)


def generic_data(path, rows, split, weights):
    captures = Captures(path, rows, split)
    result = []
    w, bias = weights["W"].bfloat16(), weights["bias"].bfloat16()
    for doc in captures.docs:
        pick = captures.indices[doc["id"]]
        columns = []
        for visit in range(5, 48, 6):
            for state in ("cached_k", "cached_v"):
                _, target, embeddings = captures.paired(doc, f"{visit}.{state}")
                columns.append(target[pick].bfloat16())
        y = torch.stack(columns, dim=1)
        x = torch.cat([y[:, :6].flatten(1), embeddings[pick].flatten(1).bfloat16()], 1)
        prior = y.clone()
        for start in range(0, len(x), 512):
            prior[start : start + 512, 6:] = (x[start : start + 512] @ w + bias).reshape(-1, 10, 1024)
        result.append(dict(uid=doc["id"], text_sha256=doc["text_sha256"], x=x, y=y, prior=prior))
        print("generic", doc["id"], len(x), flush=True)
    return result


def state_loss(net, doc, slots, amp):
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        h = net.encode(doc["x"])
    errors = []
    for slot in slots:
        group, rank = divmod(slot, 8)
        c = slice(rank * 128, (rank + 1) * 128)
        truth = doc["y"][:, group * 2 : group * 2 + 2, c].float()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            delta = net.correction(h, group, rank)
        pred = (doc["prior"][:, group * 2 : group * 2 + 2, c].float() + delta).bfloat16().float()
        errors.append(((pred - truth).square().mean((0, 2)) / truth.square().mean((0, 2)).clamp_min(1e-5)).mean())
    return torch.stack(errors).mean()


def fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    idx = read(a.base / "index.json")
    assert idx["complete"] and idx["exact_global_visit"] == 17
    path = a.base / idx["selected"]["path"]
    assert file_digest(path) == idx["selected"]["sha256"]
    weights = torch.load(path, weights_only=True, mmap=True)
    docs = read(a.data / "manifest.json")["docs"]
    train, cal = split_docs(docs)
    corpus = RetrievalCorpus(a, docs, weights)
    generic_train = generic_data(a.generic_train, a.generic_rows, "train", weights)
    generic_cal = generic_data(a.generic_cal, a.generic_eval_rows, "selection", weights)
    assert {d["text_sha256"] for d in generic_train}.isdisjoint({d["text_sha256"] for d in generic_cal})
    x = torch.cat(
        [v[0]["x"][::16].float() for k, v in corpus.items() if k in {d["id"] for d in train}]
        + [d["x"][::16].float() for d in generic_train]
    )
    y = torch.cat(
        [v[0]["y"][: v[0]["prefix_length"] : 16].float() for k, v in corpus.items() if k in {d["id"] for d in train}]
        + [d["y"][::16].float() for d in generic_train]
    )
    loc, inv = x.mean(0), x.std(0).clamp_min(1e-3).reciprocal()
    scale = y.reshape(-1, 8, 2, 8, 128).square().mean((0, 4)).sqrt().clamp_min(0.01).permute(0, 2, 1)
    del x, y
    net = GlobalAttentionAux(len(loc), a.width, loc, inv, scale)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
    a.output.mkdir(parents=True, exist_ok=False)
    recipe = dict(
        format="inkling-native-aux17-full-attention-v1",
        source_visit_limit=6,
        small_aux_anchor=17,
        width=a.width,
        heads=4,
        blocks=1,
        causal=True,
        base_sha256=file_digest(a.base / "index.json"),
        training_manifest_sha256=file_digest(a.data / "manifest.json"),
        generic_train_sha256=file_digest(a.generic_train),
        generic_cal_sha256=file_digest(a.generic_cal),
        retrieval_fit=[d["id"] for d in train],
        retrieval_cal=[d["id"] for d in cal],
        generic_fit=[{k: v for k, v in d.items() if k in ("uid", "text_sha256")} for d in generic_train],
        generic_cal=[{k: v for k, v in d.items() if k in ("uid", "text_sha256")} for d in generic_cal],
        generic_sequence="stored strided rows, reconstruction loss only",
        retrieval_sequence="all original prefix rows",
        feature_order="native Small5K,5V,11K,11V,17K,17V,Mini embedding(t),embedding(t-1)",
        seed=a.seed,
        steps=a.steps,
        source_sha256=file_digest(Path(__file__)),
        shared_loss_source_sha256=file_digest(Path(batch_loss.__code__.co_filename)),
    )
    gen = torch.Generator().manual_seed(a.seed)
    best, trace = float("inf"), []
    for step in range(a.steps + 1):
        if step:
            slots = (torch.randperm(40, generator=gen)[: a.cells] + 24).tolist()
            opt.zero_grad(set_to_none=True)
            if step % 2:
                d = train[torch.randint(len(train), (1,), generator=gen).item()]
                loss, _ = batch_loss(
                    net,
                    corpus,
                    d["id"],
                    [v // 8 for v in slots],
                    [v % 8 for v in slots],
                    torch.device("cpu"),
                    a.amp,
                    training=True,
                )
            else:
                d = generic_train[torch.randint(len(generic_train), (1,), generator=gen).item()]
                loss = state_loss(net, d, slots, a.amp)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        if step % a.interval == 0 or step == a.steps:
            with torch.no_grad():
                metrics = []
                for i, d in enumerate(cal):
                    slots = [24 + (i * 5 + j * 11) % 40 for j in range(2)]
                    _, values = batch_loss(
                        net,
                        corpus,
                        d["id"],
                        [v // 8 for v in slots],
                        [v % 8 for v in slots],
                        torch.device("cpu"),
                        a.amp,
                        training=False,
                    )
                    metrics.append(values)
                retrieval = torch.stack(metrics).mean(0)
                generic = (
                    torch.stack(
                        [
                            state_loss(net, d, [24 + (i * 7 + j * 13) % 40 for j in range(4)], a.amp)
                            for i, d in enumerate(generic_cal)
                        ]
                    )
                    .mean()
                    .item()
                )
            objective = 0.5 * (retrieval @ torch.tensor([0.6, 1.0, 1.5, 0.12])).item() + 0.5 * generic
            trace.append(
                dict(
                    step=step,
                    objective=objective,
                    retrieval_kl_readout_mass_state=retrieval.tolist(),
                    generic_state=generic,
                )
            )
            atomic_save(a.output / "trace.json", trace)
            print(json.dumps(trace[-1]), flush=True)
            if objective < best:
                best = objective
                atomic_save(
                    a.output / "weights.pt",
                    dict(state=net.state_dict(), recipe=recipe, selected_step=step),
                    tensor=True,
                )
    atomic_save(
        a.output / "complete.json",
        dict(recipe=recipe, selected_score=best, sha256=file_digest(a.output / "weights.pt")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "queries", "gold", "base", "generic-train", "generic-cal", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--steps", type=int, default=384)
    p.add_argument("--interval", type=int, default=32)
    p.add_argument("--cells", type=int, default=4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--generic-rows", type=int, default=2048)
    p.add_argument("--generic-eval-rows", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--seed", type=int, default=39173)
    p.add_argument("--amp", action="store_true")
    fit(p.parse_args())
