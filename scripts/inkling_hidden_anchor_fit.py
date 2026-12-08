"""Fit genuine hidden-anchor to Small global K/V maps; score untouched selection.

Uses the original 24 training and six selection documents. Hyperparameter is
fixed before looking at selection. The baseline and candidate are evaluated
on identical positions/targets; CPU dual ridge avoids a large feature Gram.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from kvt_vllm.inkling_hidden_anchor import FORMAT, anchor_positions, features
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard, require, validate_manifest

ADAPTER_FORMAT = "inkling-hidden-anchor-global-kv-v1"
LOCAL_FORMAT = "inkling-hidden-anchor-local-kv-v1"


def read(path):
    return json.loads(path.read_text())


def dual_fit(x, y, penalty=0.01):
    """Standardize with TRAIN-only statistics, fixed relative ridge, no intercept."""
    require(x.ndim == y.ndim == 2 and len(x) == len(y) and len(x) > 1 and penalty > 0,
            "invalid hidden anchor design")
    require(bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all()), "nonfinite anchor design")
    x, y = x.double(), y.double()
    scale = x.square().mean(0).sqrt().clamp_min(1e-4)
    normalized = x / scale
    gram = normalized @ normalized.T
    regularization = penalty * gram.diagonal().mean()
    gram.diagonal().add_(regularization)
    solved = torch.cholesky_solve(y, torch.linalg.cholesky(gram))
    weights = ((normalized.T @ solved) / scale[:, None]).float()
    require(bool(torch.isfinite(weights).all()), "nonfinite hidden anchor map")
    return weights, {"penalty": penalty, "regularization": float(regularization),
                     "training_rows": len(x), "feature_width": x.shape[1], "target_width": y.shape[1]}


def selected_indices(shared, record):
    anchors, expected = anchor_positions(record["length"], record["stride"], record["lags"])
    require(torch.equal(record["positions"], expected), "hidden anchor sample positions differ")
    ids = shared["mini_input_ids"][:record["length"]]
    require(len(ids) == record["length"] and digest(ids.tolist()) == record["input_ids_sha256"],
            "hidden anchors belong to different token prefix")
    indices = torch.searchsorted(shared["positions"], anchors)
    require(bool((indices < len(shared["positions"])).all()) and torch.equal(shared["positions"][indices], anchors),
            "Small targets lack exact anchor positions")
    return anchors, indices


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    training, selection = read(args.training), read(args.selection)
    validate_manifest(training)
    validate_manifest(selection, shard_split="selection")
    capture, baseline = read(args.anchors / "index.json"), read(args.baseline / "index.json")
    require(capture["format"] == FORMAT and capture["complete"] is True, "incomplete/non-hidden anchor capture")
    require(capture["revision"] == training["provenance"]["mini"]["revision"] == selection["provenance"]["mini"]["revision"],
            "hidden source revision mismatch")
    require(training["provenance"]["small"] == selection["provenance"]["small"]
            == baseline["run"]["provenance"]["small"]
            and training["provenance"]["mini"] == baseline["run"]["provenance"]["mini"],
            "baseline/target model provenance mismatch")
    docs = {"train": {d["id"]: d for d in training["documents"] if d.get("shared")},
            "select": {d["id"]: d for d in selection["documents"] if d.get("shared")}}
    require(len(docs["train"]) == 24 and len(docs["select"]) == 6 and set(docs["train"]).isdisjoint(docs["select"]),
            "require original disjoint 24/6 document groups")
    records = {r["uid"]: r for r in capture["records"]}
    require(set(records) == set(docs["train"]) | set(docs["select"]), "anchor corpus coverage mismatch")
    require(all(records[uid]["split"] == split for split, group in docs.items() for uid in group), "anchor train/selection leak")
    verified, hidden, shared = {}, {}, {}
    for split, manifest_path in (("train", args.training), ("select", args.selection)):
        for uid, doc in docs[split].items():
            hidden[uid] = load_shard(args.anchors, records[uid], verified)
            require(hidden[uid]["format"] == FORMAT and hidden[uid]["uid"] == uid
                    and hidden[uid]["identity"]["model_revision"] == capture["revision"], "foreign hidden tensor")
            shared[uid] = load_shard(manifest_path.parent, doc["shared"], verified)
            selected_indices(shared[uid], hidden[uid])
    layout = training["provenance"]["capture"]["settings"]["visits"]
    local = bool(getattr(args, "target_visits", None))
    kind = "sliding_attention" if local else "full_attention"
    available_targets = [i for i, visit in enumerate(layout["small"]) if visit["type"] == kind]
    targets = sorted(set(args.target_visits)) if local else available_targets
    require(set(targets) <= set(available_targets), "requested target attention family mismatch")
    source_visits = [i for i, visit in enumerate(layout["mini"]) if visit["type"] == kind]
    require(all(h.get("captured_visits", h["global_visits"]) == source_visits for h in hidden.values()),
            "hidden logical visit layout mismatch")
    joint = joint_table = joint_features = None
    if local:
        from scripts.inkling_lexical_adapter import gather_features

        require(getattr(args, "joint", None) is not None, "local experiment requires matched joint lexical comparison")
        joint = read(args.joint / "index.json")
        jd = joint["design"]
        require(jd["format"] == "inkling-joint-lexical-kv-v1" and joint["complete"] is True
                and jd["source_checkpoint"] == file_digest(args.baseline / "index.json")
                and jd["target"] == training["provenance"]["small"], "foreign joint lexical comparator")
        require(file_digest(args.joint / "token-table.pt") == jd["table_sha256"], "joint lexical table changed")
        joint_table = torch.load(args.joint / "token-table.pt", weights_only=True, mmap=True, map_location="cpu")
        joint_features = {uid: gather_features(joint_table, shared[uid]["small_input_ids"],
                                               selected_indices(shared[uid], hidden[uid])[0], jd["width"])
                          for uid in docs["select"]}
    args.output.mkdir(parents=True, exist_ok=True)
    design = dict(format=LOCAL_FORMAT if local else ADAPTER_FORMAT, source_format=FORMAT, training_manifest_sha256=file_digest(args.training),
                  selection_manifest_sha256=file_digest(args.selection), anchor_index_sha256=file_digest(args.anchors / "index.json"),
                  baseline_index_sha256=file_digest(args.baseline / "index.json"), train_ids=list(docs["train"]),
                  selection_ids=list(docs["select"]), length=capture["length"], stride=capture["stride"], lags=4,
                  penalty=args.penalty, source=training["provenance"]["mini"], target=training["provenance"]["small"],
                  inference="genuine normalized Mini K/V AttnRes inputs; four causal rows; "
                            + ("selected LOCAL cache rows" if local else "sparse GLOBAL cache anchors"),
                  adapted_target_visits=targets, untested_target_visits=sorted(set(available_targets)-set(targets)),
                  available_source_visits=source_visits,
                  validation="six entire documents unseen by this adapter and the baseline; no selection tuning")
    if local:
        design["joint_index_sha256"] = file_digest(args.joint / "index.json")
    if (args.output / "design.json").exists():
        require(read(args.output / "design.json") == design, "adapter resume design changed")
    else:
        atomic_save(args.output / "design.json", design)
    selection_maps = {s["id"]: s for s in selection["maps"]}
    report = {"format": design["format"], "design": design, "maps": {}, "complete": False}
    specs = [s for s in training["maps"] if s["target_visit"] in targets and s["state"] in {"cached_k", "cached_v"}]
    for spec in specs:
        key = spec["id"]
        finished_path = args.output / (key + ".json")
        if finished_path.exists():
            prior = read(finished_path)
            require(file_digest(args.output / prior["path"]) == prior["sha256"], "resume anchor map changed")
            report["maps"][key] = prior
            continue
        started = time.perf_counter()
        source_visit = min(source_visits, key=lambda i: (abs(i / (len(layout["mini"])-1)
                                                             - spec["target_visit"] / (len(layout["small"])-1)), i))
        stream = "k" if spec["state"] == "cached_k" else "v"
        arrays = {}
        for split, manifest_path, current_spec in (("train", args.training, spec),
                                                    ("select", args.selection, selection_maps[key])):
            rows = {}
            for ref in current_spec["shards"]:
                uid = ref["document_id"]
                pair = load_shard(manifest_path.parent, ref, verified)
                states, target, embedding = aligned_rows(shared[uid], pair, docs[split][uid], current_spec)
                anchors, indices = selected_indices(shared[uid], hidden[uid])
                canonical = torch.cat((states[indices].flatten(1), embedding[indices].flatten(1)), 1).float()
                x = features(hidden[uid], source_visit, stream, anchors)
                rows[uid] = (x, target[indices].float(), canonical)
            arrays[split] = rows
        x = torch.cat([row[0] for row in arrays["train"].values()])
        y = torch.cat([row[1] for row in arrays["train"].values()])
        weights, fit = dual_fit(x, y, args.penalty)
        base = load_shard(args.baseline, baseline["maps"][key], verified)["W"]
        joint_weights = load_shard(args.joint, {"path": key + ".weights.pt", "sha256": joint["maps"][key]["sha256"]},
                                   verified) if local else None
        scores = {}
        for uid, (hx, target, canonical) in arrays["select"].items():
            scores[uid] = {"baseline_sse": float((canonical @ base - target).square().sum(dtype=torch.double)),
                           "anchor_sse": float((hx @ weights - target).square().sum(dtype=torch.double)),
                           "zero_sse": float(target.square().sum(dtype=torch.double)), "values": target.numel(),
                           "rows": len(target)}
            if local:
                joint_prediction = torch.cat((canonical, joint_features[uid]), dim=1) @ joint_weights
                scores[uid]["joint_sse"] = float((joint_prediction-target).square().sum(dtype=torch.double))
        weights_path = args.output / (key + ".pt")
        atomic_save(weights_path, {"W": weights, "source_visit": source_visit, "stream": stream, "lags": 4,
                                  "target_visit": spec["target_visit"], "state": spec["state"]}, tensor=True)
        record = {"path": weights_path.name, "sha256": file_digest(weights_path), "fit": fit, "selection": scores,
                  "source_visit": source_visit, "target_visit": spec["target_visit"], "stream": stream,
                  "wall_seconds": time.perf_counter() - started}
        atomic_save(finished_path, record)
        report["maps"][key] = record
        atomic_save(args.output / "index.json", report)
        print(json.dumps({"map": key, "selection_ratio_to_ridge": sum(s["anchor_sse"] for s in scores.values())
                         / sum(s["baseline_sse"] for s in scores.values()),
                          **({"selection_ratio_to_joint": sum(s["anchor_sse"] for s in scores.values())
                             / sum(s["joint_sse"] for s in scores.values())} if local else {}),
                          "wall_seconds": record["wall_seconds"]}), flush=True)
    report["complete"] = len(report["maps"]) == len(specs)
    report["totals"] = {key: sum(s[key] for m in report["maps"].values() for s in m["selection"].values())
                        for key in ("baseline_sse", "anchor_sse", "zero_sse", "values", "rows")}
    report["selection_ratio_to_ridge"] = report["totals"]["anchor_sse"] / report["totals"]["baseline_sse"]
    if local:
        report["totals"]["joint_sse"] = sum(s["joint_sse"] for m in report["maps"].values() for s in m["selection"].values())
        report["selection_ratio_to_joint"] = report["totals"]["anchor_sse"] / report["totals"]["joint_sse"]
    atomic_save(args.output / "index.json", report)
    print(json.dumps({"complete": report["complete"], "selection_ratio_to_ridge": report["selection_ratio_to_ridge"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "selection", "anchors", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--penalty", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--target-visits", type=int, nargs="+")
    parser.add_argument("--joint", type=Path)
    run(parser.parse_args())
