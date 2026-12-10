"""Compare hybrid and shallow-anchor caches on identical native query readouts."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_transfer import file_digest
from scripts.inkling_hybrid_anchor_fit import features, split_docs
from scripts.inkling_realtext_data import load_doc
from scripts.inkling_ridge_fit import atomic_save
from scripts.inkling_small_aux_fit import features as anchor_features
from scripts.inkling_temporal_global import batch_loss


class Identity:
    def encode(self, x):
        return x

    def correction(self, h, group, rank):
        return torch.zeros(len(h), 2, 128, device=h.device)


class Corpus(dict):
    depth = 12


def run(a):
    torch.set_num_threads(a.threads)
    manifest = json.loads((a.data / "manifest.json").read_text())
    _, cal = split_docs(manifest["docs"])
    gold = {r["uid"]: r for r in map(json.loads, a.gold.read_text().splitlines())}
    variants = {}
    for name, folder, feature in (("hybrid", a.hybrid, features), ("small5_anchor", a.base, anchor_features)):
        index = json.loads((folder / "index.json").read_text())
        path = folder / index["selected"]["path"]
        assert file_digest(path) == index["selected"]["sha256"]
        obj = torch.load(path, weights_only=True, mmap=True)
        variants[name] = dict(
            w=obj["W"].bfloat16(),
            b=obj["bias"].bfloat16(),
            feature=feature,
            index_sha256=file_digest(folder / "index.json"),
            rows=[],
        )
    for i, doc in enumerate(cal):
        kv, q0 = load_doc(a, doc, 0)
        queries = {0: q0}
        slots = [8 + (i * 7 + j * 13) % 56 for j in range(4)]
        for rank in set(s % 8 for s in slots) - {0}:
            _, queries[rank] = load_doc(a, doc, rank)
        end = kv["prefix_length"]
        for name, variant in variants.items():
            x = variant["feature"](kv["x"], kv["y"][:end])
            prior = kv["y"][:end].clone()
            for start in range(0, end, 512):
                prior[start : start + 512, 2:] = (x[start : start + 512] @ variant["w"] + variant["b"]).reshape(
                    -1, 14, 1024
                )
            corpus = Corpus({doc["id"]: (dict(kv, x=x), queries, prior, gold[doc["id"]]["gold_token_span"])})
            with torch.no_grad():
                _, metrics = batch_loss(
                    Identity(),
                    corpus,
                    doc["id"],
                    [s // 8 for s in slots],
                    [s % 8 for s in slots],
                    torch.device("cpu"),
                    True,
                    training=False,
                )
            row = dict(uid=doc["id"], prompt_sha256=doc["input_ids_sha256"], slots=slots, metrics=metrics.tolist())
            variant["rows"].append(row)
            print(name, json.dumps(row), flush=True)
    report = dict(
        manifest_sha256=file_digest(a.data / "manifest.json"),
        native_queries=True,
        actual_answer_quality=False,
        metric_order=["attention_kl", "relative_readout_error", "evidence_mass_loss", "state_error"],
        variants={},
    )
    for name, variant in variants.items():
        mean = torch.tensor([r["metrics"] for r in variant["rows"]]).mean(0)
        report["variants"][name] = dict(
            index_sha256=variant["index_sha256"],
            rows=variant["rows"],
            mean=mean.tolist(),
            objective=float(mean @ torch.tensor([0.6, 1, 1.5, 0.12])),
        )
    atomic_save(a.output, report)
    print(json.dumps({k: v["objective"] for k, v in report["variants"].items()}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "queries", "gold", "hybrid", "base", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threads", type=int, default=32)
    run(p.parse_args())
