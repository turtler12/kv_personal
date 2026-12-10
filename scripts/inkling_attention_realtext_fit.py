"""Fine-tune full-prefix softmax cache residuals on disjoint real-text readouts."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from kvt_vllm.inkling_transfer import file_digest
from scripts.inkling_attention_aux_fit import GlobalAttentionAux
from scripts.inkling_realtext_data import load_doc, split_docs
from scripts.inkling_ridge_fit import atomic_save
from scripts.inkling_small_aux_fit import features
from scripts.inkling_temporal_global import batch_loss


class Corpus(dict):
    depth = 12

    def __init__(self, a, docs, anchor, weights):
        super().__init__()
        gold = {r["uid"]: r for r in map(json.loads, a.gold.read_text().splitlines())}
        w, bias = weights["W"].bfloat16(), weights["bias"].bfloat16()
        exact = 2 * ((anchor + 1) // 6)
        for doc in docs:
            kv, q0 = load_doc(a, doc, 0)
            receipt = json.loads((a.data / doc["receipts"]["file"]).read_text())["queries"]
            queries = {0: q0}
            for rank in range(1, 8):
                ref = next(r for r in receipt["ranks"] if r["rank"] == rank)
                assert file_digest(a.queries / Path(receipt["directory"]).name / ref["file"]) == ref["sha256"]
                _, queries[rank] = load_doc(a, doc, rank, verify=False)
            end = kv["prefix_length"]
            x = features(kv["x"], kv["y"][:end], anchor)
            prior = kv["y"][:end].clone()
            for start in range(0, end, 512):
                stop = min(end, start + 512)
                prior[start:stop, exact:] = (x[start:stop] @ w + bias).reshape(-1, 16 - exact, 1024)
            row = gold[doc["id"]]
            assert row["split"] == doc["split"] and row["input_ids_sha256"] == doc["input_ids_sha256"]
            self[doc["id"]] = (dict(kv, x=x), queries, prior, row["gold_token_span"])
            print("loaded", doc["id"], end, flush=True)


def fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    index = json.loads((a.data / "manifest.json").read_text())
    assert index["complete"]
    train, cal = split_docs(index["docs"])
    base = json.loads((a.base / "index.json").read_text())
    assert base["complete"]
    anchor = base["exact_global_visit"]
    assert anchor in (5, 11, 17)
    selected = a.base / base["selected"]["path"]
    assert file_digest(selected) == base["selected"]["sha256"]
    affine = torch.load(selected, weights_only=True, mmap=True)
    complete = json.loads((a.warm / "complete.json").read_text())
    assert file_digest(a.warm / "weights.pt") == complete["sha256"]
    warm = torch.load(a.warm / "weights.pt", weights_only=True, map_location="cpu")
    assert (
        warm["recipe"]["base_sha256"] == file_digest(a.base / "index.json")
        and warm["recipe"]["small_aux_anchor"] == anchor
    )
    state = warm["state"]
    model = GlobalAttentionAux(
        len(state["loc"]),
        warm["recipe"]["width"],
        state["loc"],
        state["inv"],
        state["scale"],
        heads=warm["recipe"]["heads"],
    )
    model.load_state_dict(state)
    corpus = Corpus(a, index["docs"], anchor, affine)
    del affine, state, warm
    recipe = {
        **{
            key: complete["recipe"][key]
            for key in (
                "format",
                "source_visit_limit",
                "small_aux_anchor",
                "width",
                "heads",
                "blocks",
                "causal",
                "base_sha256",
                "feature_order",
            )
        },
        "warm_training_recipe": complete["recipe"],
        "training_family": "real-text-native-query-readout-finetune-v1",
        "warm_weights_sha256": complete["sha256"],
        "training_manifest_sha256": file_digest(a.data / "manifest.json"),
        "training_gold_sha256": file_digest(a.gold),
        "fit_docs": [d["id"] for d in train],
        "calibration_docs": [d["id"] for d in cal],
        "source_sha256": file_digest(Path(__file__)),
        "reader_sha256": file_digest(Path(load_doc.__code__.co_filename)),
        "shared_loss_source_sha256": file_digest(Path(batch_loss.__code__.co_filename)),
        "steps": a.steps,
        "seed": a.seed,
        "lr": a.lr,
        "real_text_sequence": "every original prefix position; native12-token head and64-token tail",
        "official_or_development_examples_used": False,
    }
    a.output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
    generator = torch.Generator().manual_seed(a.seed)
    first = 8 * ((anchor + 1) // 6)
    count = 64 - first
    best = float("inf")
    trace = []
    for step in range(a.steps + 1):
        if step:
            doc = train[int(torch.randint(len(train), (1,), generator=generator))]
            slots = (torch.randperm(count, generator=generator)[: a.cells] + first).tolist()
            optimizer.zero_grad(set_to_none=True)
            loss, _ = batch_loss(
                model,
                corpus,
                doc["id"],
                [s // 8 for s in slots],
                [s % 8 for s in slots],
                torch.device("cpu"),
                True,
                training=True,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
        if step % a.interval == 0 or step == a.steps:
            values = []
            with torch.no_grad():
                for i, doc in enumerate(cal):
                    slots = [first + (i * 7 + j * 13) % count for j in range(4)]
                    _, metrics = batch_loss(
                        model,
                        corpus,
                        doc["id"],
                        [s // 8 for s in slots],
                        [s % 8 for s in slots],
                        torch.device("cpu"),
                        True,
                        training=False,
                    )
                    values.append(metrics)
            metrics = torch.stack(values).mean(0)
            objective = float(metrics @ torch.tensor([0.6, 1, 1.5, 0.12]))
            trace.append(dict(step=step, objective=objective, kl_readout_mass_state=metrics.tolist()))
            atomic_save(a.output / "trace.json", trace)
            print(json.dumps(trace[-1]), flush=True)
            if objective < best:
                best = objective
                atomic_save(
                    a.output / "weights.pt",
                    dict(state=model.state_dict(), recipe=recipe, selected_step=step),
                    tensor=True,
                )
    atomic_save(
        a.output / "complete.json",
        dict(recipe=recipe, selected_score=best, sha256=file_digest(a.output / "weights.pt")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "queries", "gold", "base", "warm", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--steps", type=int, default=384)
    p.add_argument("--interval", type=int, default=32)
    p.add_argument("--cells", type=int, default=4)
    p.add_argument("--seed", type=int, default=49817)
    p.add_argument("--lr", type=float, default=0.0001)
    fit(p.parse_args())
