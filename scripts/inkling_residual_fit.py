"""Train a normalized low-rank SiLU residual on existing paired state shards.

Baseline ridge is frozen. By default train -00..-02, validate -03 independently
in each family; original -04 selection documents are never fitted. Validation
is held out of residual optimization ONLY: the frozen ridge saw these documents.
Use original selection NLL separately before claiming held-out model quality.
Workers write separate directories; merge validates all declared adapted maps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from kvt_vllm.inkling_residual import FORMAT, ResidentResidual
from scripts import inkling_ridge_fit as ridge
from scripts.inkling_ridge_apply import _load_map


def split_documents(docs):
    training = sorted(k for k, d in docs.items() if d["split"] == "train" and k.endswith(("-00", "-01", "-02")))
    validation = sorted(k for k, d in docs.items() if d["split"] == "train" and k.endswith("-03"))
    ridge.require(len(training) == 18 and len(validation) == 6, "require frozen eighteen/six document split")
    ridge.require({u.rsplit("-", 1)[0] for u in training} == {u.rsplit("-", 1)[0] for u in validation}, "document families differ")
    return training, validation


def paired_data(root, docs, spec, verified, device):
    xs, ys, ranges = [], [], {}
    offset = 0
    for ref in spec["shards"]:
        doc = docs[ref["document_id"]]
        shared = ridge.load_shard(root, doc["shared"], verified)
        paired = ridge.load_shard(root, ref, verified)
        mini, small, embeddings = ridge.aligned_rows(shared, paired, doc, spec)
        x = torch.cat((mini.flatten(1), embeddings.flatten(1)), dim=1).to(device=device, dtype=torch.float32)
        y = small.to(device=device, dtype=torch.float32)
        xs.append(x)
        ys.append(y)
        ranges[doc["id"]] = (offset, offset + len(x))
        offset += len(x)
    return torch.cat(xs), torch.cat(ys), ranges


def rows_for(ranges, names, device):
    return torch.cat([torch.arange(*ranges[k], device=device) for k in names])


@torch.no_grad()
def squared_errors(y, base, normalized_x, weights, gate, batch):
    total_base, total_new, energy = 0.0, 0.0, 0.0
    for start in range(0, len(y), batch):
        stop = start + batch
        z = normalized_x[start:stop]
        delta = (F.silu(z @ weights["down"] + weights["bias"]) @ weights["up"] + weights["out_bias"]) * weights["scale"] * gate
        total_base += (base[start:stop].bfloat16().float() - y[start:stop]).square().double().sum()
        total_new += ((base[start:stop] + delta).bfloat16().float() - y[start:stop]).square().double().sum()
        energy += y[start:stop].square().double().sum()
    count = y.numel()
    return {"baseline_mse": float(total_base / count), "residual_mse": float(total_new / count),
            "target_mean_square": float(energy / count), "values": count, "rows": len(y)}


def train_tensors(x, y, baseline, ranges, train_ids, validation_ids, *, rank=64, epochs=8, batch=512, lr=0.001, seed=42):
    """All tensors for ONE map only. FP32 training; BF16-rounded state metrics."""
    ridge.require(x.dtype == y.dtype == baseline.dtype == torch.float32 and rank > 0 and epochs > 0 and batch > 0 and lr > 0,
                  "invalid FP32 residual training settings")
    ridge.require(set(train_ids).isdisjoint(validation_ids) and set(train_ids + validation_ids) == set(ranges), "train/validation overlap or omission")
    torch.manual_seed(seed)
    device = x.device
    train_rows, val_rows = rows_for(ranges, train_ids, device), rows_for(ranges, validation_ids, device)
    with torch.no_grad():
        base = torch.cat([x[i:i + batch] @ baseline for i in range(0, len(x), batch)])
        mean = x[train_rows].mean(0)
        invstd = x[train_rows].var(0, unbiased=False).sqrt().clamp_min(1e-3).reciprocal()
        residual = y - base
        scale = residual[train_rows].square().mean(0).sqrt().clamp_min(1e-4)
        z = (x - mean) * invstd
        target = residual / scale
    del x, residual
    params = {"down": torch.nn.Parameter(torch.randn(z.shape[1], rank, device=device) / z.shape[1] ** 0.5),
              "bias": torch.nn.Parameter(torch.zeros(rank, device=device)),
              "up": torch.nn.Parameter(torch.zeros(rank, y.shape[1], device=device)),
              "out_bias": torch.nn.Parameter(torch.zeros(y.shape[1], device=device))}
    optimizer = torch.optim.AdamW(params.values(), lr=lr, weight_decay=1e-4)
    best = {k: v.detach().clone() for k, v in params.items()}
    best_loss = float(target[val_rows].square().mean())
    best_gate, best_epoch = 0.0, 0
    history = [{"epoch": 0, "validation_normalized_mse": best_loss, "gate": 0.0}]
    for epoch in range(1, epochs + 1):
        shuffled = train_rows[torch.randperm(len(train_rows), device=device)]
        loss_sum = torch.zeros((), device=device)
        for start in range(0, len(shuffled), batch):
            ix = shuffled[start:start + batch]
            prediction = F.silu(z[ix] @ params["down"] + params["bias"]) @ params["up"] + params["out_bias"]
            loss = (prediction - target[ix]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
            optimizer.step()
            loss_sum += loss.detach() * len(ix)
        with torch.no_grad():
            numerator, denominator = torch.zeros((), device=device), torch.zeros((), device=device)
            predictions = []
            for start in range(0, len(val_rows), batch):
                ix = val_rows[start:start + batch]
                value = F.silu(z[ix] @ params["down"] + params["bias"]) @ params["up"] + params["out_bias"]
                predictions.append(value)
                numerator += (value * target[ix]).sum()
                denominator += value.square().sum()
            gate = float((numerator / denominator.clamp_min(1e-12)).clamp(0, 1))
            val_loss = float((torch.cat(predictions) * gate - target[val_rows]).square().mean())
            ridge.require(torch.isfinite(loss_sum).item() and torch.isfinite(torch.tensor(val_loss)).item(), "nonfinite residual loss")
            history.append({"epoch": epoch, "training_normalized_mse": float(loss_sum / len(train_rows)),
                            "validation_normalized_mse": val_loss, "gate": gate})
            if val_loss < best_loss:
                best_loss, best_gate, best_epoch = val_loss, gate, epoch
                best = {k: v.detach().clone() for k, v in params.items()}
    best.update(mean=mean, invstd=invstd, scale=scale, gate=best_gate)
    metrics = {uid: squared_errors(y[a:b], base[a:b], z[a:b], best, best_gate, batch) for uid, (a, b) in ranges.items()}
    return {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in best.items()}, {
        "best_epoch": best_epoch, "gate": best_gate, "history": history, "documents": metrics,
        "training_document_ids": train_ids, "validation_document_ids": validation_ids,
        "validation_scope": "held out of residual optimization; frozen ridge was trained on these six documents",
        "inference_inputs": "canonical Mini features only; no native target context"}


def fit(args):
    manifest = json.loads(args.manifest.read_text())
    docs = ridge.validate_manifest(manifest)
    train_ids, validation_ids = split_documents(docs)
    baseline_index = json.loads((args.baseline / "index.json").read_text())
    ridge.require(baseline_index["complete"] and baseline_index["run"]["manifest_sha256"] == manifest["manifest_sha256"], "baseline training lineage differs")
    specs = [s for s in manifest["maps"] if s["state"] in ("cached_k", "cached_v")]
    run = {"format": FORMAT, "baseline_index_sha256": ridge.file_digest(args.baseline / "index.json"),
           "manifest_sha256": manifest["manifest_sha256"], "provenance": manifest["provenance"],
           "adapted_map_ids": [s["id"] for s in specs], "rank": args.rank, "epochs": args.epochs,
           "batch_rows": args.batch_rows, "learning_rate": args.lr, "seed": args.seed,
           "training_document_ids": train_ids, "validation_document_ids": validation_ids,
           "heldout_document_text_sha256": {k: d["text_sha256"] for k, d in docs.items() if d["split"] == "selection"},
           "input_order": baseline_index["run"]["input_order"], "nonlinearity": "silu", "dtype": "float32", "tf32": False,
           "implementation_sha256": ridge.file_digest(Path(__file__)),
           "inference_implementation_sha256": ridge.file_digest(Path(__file__).resolve().parents[1] / "kvt_vllm/inkling_residual.py")}
    device = ridge.training_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    with ridge.output_lock(args.output):
        path = args.output / "index.json"
        index = json.loads(path.read_text()) if path.exists() else {"run": run, "maps": {}, "complete": False}
        ridge.require(index["run"] == run, "resume settings differ")
        verified = {}
        for i, spec in enumerate(specs):
            if i % args.parts != args.part:
                continue
            map_id = spec["id"]
            if map_id in index["maps"]:
                ridge.require(ridge.file_digest(args.output / index["maps"][map_id]["path"]) == index["maps"][map_id]["sha256"], "resume residual hash differs")
                continue
            began = time.perf_counter()
            baseline = _load_map(args.baseline, baseline_index, map_id, baseline_index["maps"][map_id])["W"].to(device)
            x, y, ranges = paired_data(args.manifest.parent, docs, spec, verified, device)
            seed = args.seed + int(hashlib.sha256(map_id.encode()).hexdigest()[:8], 16)
            weights, stats = train_tensors(x, y, baseline, ranges, train_ids, validation_ids, rank=args.rank,
                                          epochs=args.epochs, batch=args.batch_rows, lr=args.lr, seed=seed)
            del x, y, baseline
            stats["wall_seconds"] = time.perf_counter() - began
            target = args.output / (map_id + ".pt")
            ridge.atomic_save(target, {"run": run, "map_id": map_id, "weights": weights, "metrics": stats,
                                      "baseline_map_sha256": baseline_index["maps"][map_id]["sha256"]}, tensor=True)
            index["maps"][map_id] = {"path": target.name, "sha256": ridge.file_digest(target), "metrics": stats}
            index["complete"] = set(index["maps"]) == set(run["adapted_map_ids"])
            ridge.atomic_save(path, index)
            print(json.dumps({"map": map_id, "gate": stats["gate"], "best_epoch": stats["best_epoch"], "wall_seconds": stats["wall_seconds"],
                              "validation_baseline_mse": sum(stats["documents"][k]["baseline_mse"] for k in validation_ids) / 6,
                              "validation_residual_mse": sum(stats["documents"][k]["residual_mse"] for k in validation_ids) / 6}), flush=True)


def merge(parts, output):
    output.mkdir(parents=True, exist_ok=True)
    with ridge.output_lock(output):
        index = None
        for root in parts:
            part = json.loads((root / "index.json").read_text())
            if index is None:
                index = {"run": part["run"], "maps": {}, "complete": False}
            ridge.require(index["run"] == part["run"] and not set(index["maps"]).intersection(part["maps"]), "incompatible/duplicate residual workers")
            for map_id, ref in part["maps"].items():
                source = root / ref["path"]
                ridge.require(ridge.file_digest(source) == ref["sha256"], "worker residual hash differs")
                target = output / (map_id + ".pt")
                shutil.copyfile(source, target)
                index["maps"][map_id] = {**ref, "path": target.name}
        ridge.require(index is not None and set(index["maps"]) == set(index["run"]["adapted_map_ids"]), "incomplete residual workers")
        index["complete"] = True
        ridge.atomic_save(output / "index.json", index)
        print(json.dumps({"complete": True, "maps": len(index["maps"]), "index_sha256": ridge.file_digest(output / "index.json")}))


def evaluate(args):
    """Untouched original selection documents; never update weights or gates."""
    manifest = json.loads(args.manifest.read_text())
    docs = {uid: doc for uid, doc in ridge.validate_manifest(manifest, shard_split="selection").items() if doc.get("shared")}
    original = json.loads((args.baseline / "index.json").read_text())
    device = ridge.training_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    adapter = ResidentResidual(args.adapter, args.baseline, original["run"]["provenance"], device=device)
    expected = adapter.index["run"]["heldout_document_text_sha256"]
    ridge.require({k: d["text_sha256"] for k, d in docs.items()} == expected,
                  "evaluation must use exactly untouched selection IDs and text hashes")
    for key in ("mini", "small", "tokenizer"):
        ridge.require(manifest["provenance"][key] == original["run"]["provenance"][key], "heldout model/tokenizer differs")
    records, verified = {}, {}
    began = time.perf_counter()
    with torch.no_grad():
        for spec in manifest["maps"]:
            map_id = spec["id"]
            if map_id not in adapter.weights:
                continue
            trained = _load_map(args.baseline, original, map_id, original["maps"][map_id])
            ridge.require(all(trained["metadata"]["map"][k] == spec[k] for k in ("state", "source_visits", "target_visit")),
                          "heldout canonical map differs")
            baseline = trained["W"].to(device)
            x, y, ranges = paired_data(args.manifest.parent, docs, spec, verified, device)
            by_doc = {}
            for uid, (a, b) in ranges.items():
                old_error, new_error, energy = [torch.zeros((), device=device, dtype=torch.float64) for _ in range(3)]
                for start in range(a, b, args.batch_rows):
                    stop = min(start + args.batch_rows, b)
                    base = x[start:stop] @ baseline
                    prediction = adapter.predict(map_id, x[start:stop], base)
                    old_error += (base.bfloat16().float() - y[start:stop]).square().double().sum()
                    new_error += (prediction.bfloat16().float() - y[start:stop]).square().double().sum()
                    energy += y[start:stop].square().double().sum()
                count = (b - a) * y.shape[1]
                by_doc[uid] = {"baseline_sse": float(old_error), "residual_sse": float(new_error),
                               "target_energy": float(energy), "values": count, "rows": b - a}
            records[map_id] = {"state": spec["state"], "target_visit": spec["target_visit"], "documents": by_doc}
            del x, y, baseline, trained
    ridge.require(set(records) == set(adapter.index["maps"]), "missing heldout state maps")
    result = {"format": "inkling-residual-heldout-state-evaluation-v1", "adapter_index_sha256": ridge.file_digest(args.adapter / "index.json"),
              "baseline_index_sha256": adapter.index["run"]["baseline_index_sha256"], "manifest_sha256": manifest["manifest_sha256"],
              "documents": expected, "maps": records, "wall_seconds": time.perf_counter() - began,
              "scope": "BF16-rounded state regression on six original selection documents, unused for training or gating; not next-token NLL"}
    result["totals"] = {key: sum(v[key] for r in records.values() for v in r["documents"].values())
                        for key in ("baseline_sse", "residual_sse", "target_energy", "values", "rows")}
    result["relative_sse"] = result["totals"]["residual_sse"] / result["totals"]["baseline_sse"]
    ridge.atomic_save(args.output, result)
    adapter.close()
    print(json.dumps({"relative_sse": result["relative_sse"], "maps": len(records), "wall_seconds": result["wall_seconds"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    for key in ("manifest", "baseline", "output"):
        train.add_argument("--" + key, type=Path, required=True)
    train.add_argument("--device", default="cpu")
    train.add_argument("--rank", type=int, default=64)
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--batch-rows", type=int, default=512)
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--parts", type=int, default=1)
    train.add_argument("--part", type=int, default=0)
    combine = sub.add_parser("merge")
    combine.add_argument("--parts", type=Path, nargs="+", required=True)
    combine.add_argument("--output", type=Path, required=True)
    heldout = sub.add_parser("evaluate")
    for key in ("manifest", "baseline", "adapter", "output"):
        heldout.add_argument("--" + key, type=Path, required=True)
    heldout.add_argument("--device", default="cpu")
    heldout.add_argument("--batch-rows", type=int, default=512)
    args = parser.parse_args()
    if args.command == "fit":
        ridge.require(0 <= args.part < args.parts, "invalid worker partition")
        fit(args)
    elif args.command == "merge":
        merge(args.parts, args.output)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
