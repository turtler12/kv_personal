"""Distill later Small global K/V into a causal linear-attention correction for cheaper native anchors."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.inkling_associative_global import AssociativeGlobal
from scripts.inkling_mixed_aux_fit import generic
from scripts.inkling_query_grounded_fit import load_doc, read
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_small_aux_fit import split_docs
from scripts.inkling_temporal_global import batch_loss


class AnchorMemory(AssociativeGlobal):
    def isolated(self, x):
        """Generic targets have no intervening tokens. Treat each row as a one-token sequence."""
        h = F.silu(self.input((x.float() - self.loc) * self.inv))
        for mix, norm in zip(self.mixers, self.norms, strict=True):
            h = norm(h + F.silu(mix(torch.cat([h, torch.zeros_like(h)], -1))))
        projected = self.assoc_proj(h).reshape(len(h), self.heads, -1)
        values = projected[:, :, 2 * self.key_dim : 2 * self.key_dim + self.val_dim]
        return h + self.assoc_out(values.flatten(1))


def inputs(y, emb, anchor):
    count = 2 * ((anchor + 1) // 6)
    return torch.cat([y[:, :count].flatten(1), emb], 1)


def prior(y, x, w, bias, anchor):
    count = 2 * ((anchor + 1) // 6)
    result = y.clone()
    for i in range(0, len(x), 512):
        pred = x[i : i + 512] @ w + bias
        result[i : i + 512, count:] = pred.reshape(-1, 16 - count, 1024)
    return result


class TrainingQueries(dict):
    # Shared loss's depth12 flag preserves all supplied columns.
    depth = 12

    def __init__(self, a, docs, w, b, anchor):
        super().__init__()
        gold = {r["uid"]: r["gold_token_span"] for r in map(json.loads, a.gold.read_text().splitlines())}
        for doc in docs:
            kv, q0 = load_doc(a, doc, 0)
            prefix = kv["prefix_length"]
            x = inputs(kv["y"][:prefix], kv["x"][:, -4608:], anchor)
            refs = read(a.data / (Path(doc["file"]).stem + ".receipts.json"))["queries"]
            qs = {0: q0}
            for r in refs["ranks"]:
                if r["rank"]:
                    p = a.queries / Path(refs["directory"]).name / r["file"]
                    assert file_digest(p) == r["sha256"]
                    qs[r["rank"]] = torch.load(p, mmap=True, weights_only=True)
            assert set(qs) == set(range(8))
            self[doc["id"]] = (dict(kv, x=x), qs, prior(kv["y"][:prefix], x, w, b, anchor), gold[doc["id"]])


def generic_rows(path, split, count, w, b, anchor):
    (y, emb), docs = generic(path, split, count)
    x = inputs(y, emb, anchor)
    return dict(x=x, y=y, prior=prior(y, x, w, b, anchor), docs=docs)


def generic_loss(net, data, rows, slots, amp):
    truths, preds = data["y"][rows], data["prior"][rows]
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        h = net.isolated(data["x"][rows])
    terms = []
    for slot in slots:
        group, rank = divmod(slot, 8)
        chan = slice(128 * rank, 128 * (rank + 1))
        yt = truths[:, 2 * group : 2 * group + 2, chan].float()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            delta = net.correction(h, group, rank)
        yp = (preds[:, 2 * group : 2 * group + 2, chan].float() + delta).bfloat16().float()
        terms.append(((yp - yt).square().mean((0, 2)) / yt.square().mean((0, 2)).clamp_min(1e-6)).mean())
    return torch.stack(terms).mean()


def fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    idx = read(a.base / "index.json")
    anchor = idx["exact_global_visit"]
    assert idx["complete"] and anchor in (5, 11) and idx["domain_weights"] == [0.5, 0.5]
    f = a.base / idx["selected"]["path"]
    assert file_digest(f) == idx["selected"]["sha256"]
    weights = torch.load(f, weights_only=True, mmap=True)
    w, b = weights["W"].bfloat16(), weights["bias"].bfloat16()
    docs = read(a.data / "manifest.json")["docs"]
    fit_docs, cal_docs = split_docs(docs)
    query = TrainingQueries(a, docs, w, b, anchor)
    train = generic_rows(a.generic_train, "train", a.generic_rows, w, b, anchor)
    cal = generic_rows(a.generic_cal, "selection", a.generic_eval_rows, w, b, anchor)
    train_ids = {d["text_sha256"] for d in train["docs"] + fit_docs}
    cal_ids = {d["text_sha256"] for d in cal["docs"] + cal_docs}
    assert train_ids.isdisjoint(cal_ids) and len(train_ids) == 60 and len(cal_ids) == 18
    xx = torch.cat([train["x"][::16]] + [query[d["id"]][0]["x"][::16] for d in fit_docs]).float()
    yy = torch.cat(
        [train["y"][::16]] + [query[d["id"]][0]["y"][: query[d["id"]][0]["prefix_length"] : 16] for d in fit_docs]
    ).float()
    scale = yy.view(-1, 8, 2, 8, 128).square().mean((0, 4)).sqrt().clamp_min(0.01).permute(0, 2, 1)
    net = AnchorMemory(xx.shape[1], a.width, xx.mean(0), xx.std(0).clamp_min(1e-3).reciprocal(), scale)
    del xx, yy
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
    rng = torch.Generator().manual_seed(a.seed)
    first = 8 * ((anchor + 1) // 6)
    size = 64 - first
    a.output.mkdir(parents=True, exist_ok=False)
    recipe = dict(
        format="inkling-associative-small-anchor-v1",
        anchor=anchor,
        width=a.width,
        base_sha256=file_digest(a.base / "index.json"),
        source_visit_limit=6,
        source_sha256=file_digest(Path(__file__)),
        memory_source_sha256=file_digest(Path(AssociativeGlobal.memory.__code__.co_filename)),
        retrieval_manifest_sha256=file_digest(a.data / "manifest.json"),
        generic_train_sha256=file_digest(a.generic_train),
        generic_cal_sha256=file_digest(a.generic_cal),
        fit_text_hashes=sorted(train_ids),
        calibration_text_hashes=sorted(cal_ids),
        sequence="dense causal retrieval; independent sampled generic rows",
        seed=a.seed,
        steps=a.steps,
        lr=a.lr,
        **net.architecture,
    )
    best = float("inf")
    trace = []

    def retrieval(doc, slots, training):
        return batch_loss(
            net,
            query,
            doc["id"],
            [j // 8 for j in slots],
            [j % 8 for j in slots],
            torch.device("cpu"),
            a.amp,
            training=training,
        )

    for step in range(a.steps + 1):
        if step:
            slots = (first + torch.randperm(size, generator=rng)[:4]).tolist()
            if step % 2:
                doc = fit_docs[torch.randint(len(fit_docs), (1,), generator=rng).item()]
                loss, _ = retrieval(doc, slots, True)
            else:
                rows = torch.randint(len(train["x"]), (512,), generator=rng)
                loss = generic_loss(net, train, rows, slots, a.amp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
        if step % a.interval and step != a.steps:
            continue
        with torch.no_grad():
            raw = []
            ge = []
            for i, doc in enumerate(cal_docs):
                slots = [first + (i * 5 + j * 11) % size for j in range(2)]
                _, metrics = retrieval(doc, slots, False)
                raw.append(metrics)
                rows = torch.arange(i, len(cal["x"]), len(cal_docs))
                ge.append(generic_loss(net, cal, rows, slots, a.amp))
            rr = torch.stack(raw).mean(0)
            gg = torch.stack(ge).mean().item()
            val = 0.5 * (rr @ torch.tensor([0.6, 1.0, 1.5, 0.12])).item() + 0.5 * gg
        trace.append(dict(step=step, objective=val, retrieval_kl_readout_mass_state=rr.tolist(), generic_state=gg))
        atomic_save(a.output / "trace.json", trace)
        print(json.dumps(trace[-1]), flush=True)
        if val < best:
            best = val
            atomic_save(
                a.output / "weights.pt", dict(state=net.state_dict(), recipe=recipe, selected_step=step), tensor=True
            )
    atomic_save(
        a.output / "complete.json",
        dict(recipe=recipe, selected_score=best, sha256=file_digest(a.output / "weights.pt")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "queries", "gold", "data", "generic-train", "generic-cal", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--interval", type=int, default=128)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0004)
    p.add_argument("--seed", type=int, default=64927)
    p.add_argument("--generic-rows", type=int, default=2048)
    p.add_argument("--generic-eval-rows", type=int, default=512)
    p.add_argument("--amp", action="store_true")
    fit(p.parse_args())
