"""Train causal joint KV corrections in the exact native Small auxiliary feature space."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from scripts.inkling_query_grounded_fit import load_doc, read
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_small_aux_fit import features, split_docs
from scripts.inkling_temporal_global import TemporalGlobal, batch_loss


class AuxCorpus(dict):
    # batch_loss's depth selects only feature layout:12 means two banks, no slicing.
    # The deployed donor is still Mini6; the two banks here are native Small5/11.
    depth = 12

    def __init__(self, a, docs, weights):
        super().__init__()
        gold = {v["uid"]: v for v in map(json.loads, a.gold.read_text().splitlines())}
        for doc in docs:
            kv, first = load_doc(a, doc, 0)
            prefix = kv["prefix_length"]
            assert len(kv["x"]) == prefix
            x = features(kv["x"], kv["y"][:prefix], 11)
            prior = kv["y"][:prefix].clone()
            for start in range(0, prefix, 512):
                stop = min(start + 512, prefix)
                prior[start:stop, 4:] = (x[start:stop] @ weights["W"].bfloat16() + weights["bias"].bfloat16()).reshape(
                    -1, 12, 1024
                )
            refs = read(a.data / (Path(doc["file"]).stem + ".receipts.json"))["queries"]
            queries = {0: first}
            for ref in refs["ranks"]:
                if ref["rank"]:
                    path = a.queries / Path(refs["directory"]).name / ref["file"]
                    assert file_digest(path) == ref["sha256"]
                    queries[ref["rank"]] = torch.load(path, weights_only=True, mmap=True)
            self[doc["id"]] = (dict(kv, x=x), queries, prior, gold[doc["id"]]["gold_token_span"])
            print("prepared", doc["id"], prefix, flush=True)


def fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    idx = read(a.base / "index.json")
    assert idx["complete"] and idx["exact_global_visit"] == 11
    path = a.base / idx["selected"]["path"]
    assert file_digest(path) == idx["selected"]["sha256"]
    weights = torch.load(path, weights_only=True, mmap=True)
    manifest = read(a.data / "manifest.json")
    train, cal = split_docs(manifest["docs"])
    corpus = AuxCorpus(a, manifest["docs"], weights)
    xs, ys = [], []
    for doc in train:
        row = torch.load(a.data / doc["file"], weights_only=True, mmap=True)
        xs.append(features(row["x"], row["y"], 11)[::8].float())
        ys.append(row["y"][::8].float())
    x, y = torch.cat(xs), torch.cat(ys).reshape(-1, 8, 2, 8, 128)
    loc = x.mean(0)
    inv = x.std(0).clamp_min(1e-3).reciprocal()
    scale = y.square().mean((0, 4)).sqrt().clamp_min(0.01).permute(0, 2, 1)
    net = TemporalGlobal(len(loc), a.width, loc, inv, scale).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.03)
    a.output.mkdir(parents=True, exist_ok=False)
    recipe = dict(
        format="inkling-native-aux11-temporal-v1",
        source_visit_limit=6,
        small_aux_anchor=11,
        feature_order=[
            "native_small5K",
            "native_small5V",
            "native_small11K",
            "native_small11V",
            "mini_embedding_t",
            "mini_embedding_t_minus1",
        ],
        width=a.width,
        lags=[1, 4, 16],
        base_sha256=file_digest(a.base / "index.json"),
        training_manifest_sha256=file_digest(a.data / "manifest.json"),
        fit=[d["id"] for d in train],
        calibration=[d["id"] for d in cal],
        seed=a.seed,
        steps=a.steps,
        loss="native full-context question KL, readout and evidence attention, plus state reconstruction",
        cells_per_step=a.cells,
        learning_rate=a.lr,
        source_sha256=file_digest(Path(__file__)),
        shared_loss_source_sha256=file_digest(Path(batch_loss.__code__.co_filename)),
    )
    gen = torch.Generator().manual_seed(a.seed)
    best, trace = float("inf"), []
    assert a.cells > 0 and 48 % a.cells == 0
    cycle = 48 // a.cells
    for step in range(a.steps + 1):
        if step:
            if (step - 1) % cycle == 0:
                perm = torch.randperm(48, generator=gen) + 16
            slots = perm[a.cells * ((step - 1) % cycle) : a.cells * ((step - 1) % cycle) + a.cells].tolist()
            doc = train[torch.randint(len(train), (1,), generator=gen).item()]
            opt.zero_grad(set_to_none=True)
            loss, _ = batch_loss(
                net, corpus, doc["id"], [s // 8 for s in slots], [s % 8 for s in slots], device, a.amp, training=True
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        if step % a.interval == 0 or step == a.steps:
            values = []
            with torch.no_grad():
                for i, doc in enumerate(cal):
                    slots = [16 + (i * 5 + j * 11) % 48 for j in range(4)]
                    _, val = batch_loss(
                        net,
                        corpus,
                        doc["id"],
                        [s // 8 for s in slots],
                        [s % 8 for s in slots],
                        device,
                        a.amp,
                        training=False,
                    )
                    values.append(val)
            metrics = torch.stack(values).mean(0)
            score = (metrics @ torch.tensor([0.6, 1.0, 1.5, 0.12])).item()
            trace.append(dict(step=step, score=score, kl_readout_mass_state=metrics.tolist()))
            atomic_save(a.output / "trace.json", trace)
            print(step, score, metrics.tolist(), flush=True)
            if score < best:
                best = score
                atomic_save(
                    a.output / "weights.pt",
                    dict(state={k: v.cpu() for k, v in net.state_dict().items()}, recipe=recipe, selected_step=step),
                    tensor=True,
                )
    atomic_save(
        a.output / "complete.json",
        dict(recipe=recipe, selected_score=best, sha256=file_digest(a.output / "weights.pt")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "queries", "gold", "base", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--cells", type=int, default=2)
    p.add_argument("--interval", type=int, default=32)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--lr", type=float, default=0.0008)
    p.add_argument("--seed", type=int, default=9371)
    p.add_argument("--amp", action="store_true")
    fit(p.parse_args())
