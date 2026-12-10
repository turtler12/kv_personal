"""Fit folded global K/V corrections against actual native Small retrieval queries.

The donor never reads the question for these corrections. Query and native kernel
measurements are training labels only. Positions between the fixed native head
and the original prefix boundary are the only rows changed in replay.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from kvt_vllm.inkling_tail_queries import compact_bias
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_shared_global_fit import GLOBAL, base_prediction


def read(path):
    return json.loads(path.read_text())


def load_doc(args, doc, rank, *, verify=True):
    row = read(args.data / (Path(doc["file"]).stem + ".receipts.json"))
    full = args.data / row["dense"]["file"]
    qroot = args.queries / Path(row["queries"]["directory"]).name
    qv = next(v for v in row["queries"]["ranks"] if v["rank"] == rank)
    qp = qroot / qv["file"]
    if verify:
        assert file_digest(full) == row["dense"]["sha256"] and file_digest(qp) == qv["sha256"]
    kv = torch.load(full, weights_only=True, map_location="cpu", mmap=True)
    q = torch.load(qp, weights_only=True, map_location="cpu", mmap=True)
    assert kv["uid"] == q["uid"] == row["uid"] and kv["prompt_sha256"] == row["queries"]["prompt_sha256"]
    assert q["purpose"] == "train" and q["input_ids_sha256"] in (None, kv["prompt_sha256"])
    return kv, q


def attention(q, k, v, bias, sinks):
    logits = torch.einsum("qhd,td->qht", q, k) * (k.shape[-1] ** -0.5) + bias
    logp = torch.cat([logits, sinks[..., None]], -1).log_softmax(-1)
    return logp, torch.einsum("qht,td->qhd", logp[..., :-1].exp(), v)


def query_data(capture, keys, idx):
    pos = capture["positions"][idx]
    bias = compact_bias(capture["bias_rows"][idx], capture["bias_key_origins"][idx], pos, keys)
    return capture["q"][idx].float(), bias, capture["sinks"][idx].float(), capture["target"][idx].float()


def replay(args):
    index = read(args.data / "manifest.json")
    result = []
    for doc in index["docs"][: args.limit]:
        for rank in args.ranks:
            kv, qt = load_doc(args, doc, rank)
            cols = slice(rank * 128, (rank + 1) * 128)
            keys = torch.arange(len(kv["y"]))
            for group, visit in enumerate(GLOBAL):
                native = qt["visits"][visit]
                rq, bias, sinks, target = query_data(native, keys, slice(None))
                y = kv["y"][:, 2 * group : 2 * group + 2, cols].float()
                _, pred = attention(rq, y[:, 0], y[:, 1], bias, sinks)
                error = (pred - target).square().sum() / target.square().sum().clamp_min(1e-7)
                result.append(dict(uid=doc["id"], rank=rank, visit=visit, kernel_nmse=error.item()))
    args.output.mkdir(exist_ok=True, parents=True)
    atomic_save(args.output / "replay.json", result)
    largest = max(r["kernel_nmse"] for r in result)
    print("replayed", len(result), "native global groups, maximum relative squared error", largest, flush=True)
    assert math.isfinite(largest) and largest < 0.0025, "native full-context replay failed calibration"


def predictions(args):
    index = read(args.base / "index.json")
    doc_index = read(args.data / "manifest.json")
    assert index["complete"] and doc_index["complete"] and len(doc_index["docs"]) == 48
    args.output.mkdir(exist_ok=True, parents=True)
    meta = dict(
        donor_visits=index["source_visit_limit"],
        base_sha256=file_digest(args.base / "index.json"),
        data_sha256=file_digest(args.data / "manifest.json"),
        docs=[],
    )
    for doc in doc_index["docs"]:
        kv, _ = load_doc(args, doc, 0)
        path = args.output / doc["file"]
        if not path.exists():
            with torch.no_grad():
                baseline = base_prediction(kv["x"], args.base, index)
            atomic_save(path, dict(uid=doc["id"], baseline=baseline, base_sha256=meta["base_sha256"]), tensor=True)
        else:
            loaded = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            assert loaded["uid"] == doc["id"] and loaded["base_sha256"] == meta["base_sha256"]
        meta["docs"].append(dict(id=doc["id"], file=path.name, sha256=file_digest(path)))
        atomic_save(args.output / "manifest.json", meta)
        print("prepared", doc["id"], flush=True)
    meta["complete"] = True
    atomic_save(args.output / "manifest.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("replay", "predict"))
    for arg in ("data", "queries", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--limit", type=int, default=2)
    p.add_argument("--ranks", nargs="+", type=int, default=[0])
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    (predictions if a.action == "predict" else replay)(a)
