"""Fit global key maps on paired Inkling captures and score independent documents.

New fits use the lexical design's 18 fit documents. Its six hold documents are
reported as calibration; the existing joint adapter previously fitted those
six too. Only the separate holdout manifest supplies unseen evaluation.
Run as ``python -m scripts.inkling_plato_keys --help``. This script loads no LLM.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.inkling_lexical_adapter import gather_features, read
from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard, require, validate_manifest


def compatible_provenance(left, right):
    """Capture runs may have different revision receipts and train/eval split tags."""
    normalized = []
    for provenance in (left, right):
        value = deepcopy(provenance)
        capture = value.get("capture", {})
        capture.pop("revision", None)
        for model in ("mini", "small"):
            settings = capture.get("settings", {}).get(model, {})
            settings.pop("split", None)
            settings.pop("capture_revision", None)
        normalized.append(value)
    return normalized[0] == normalized[1]


def predict(candidate, source, joint_prediction, baseline_prediction=None):
    """Apply one saved candidate; move its tensors to the input device on load."""
    kind = candidate["kind"]
    if kind == "joint":
        return joint_prediction
    if kind == "baseline":
        require(baseline_prediction is not None, "baseline prediction is required")
        return baseline_prediction
    if kind == "joint_scaled":
        return (joint_prediction - candidate["input_mean"]) * candidate["scale"] + candidate["output_mean"]
    return source[:, candidate["source_index"]].float() @ candidate["W"] + candidate["b"]


def fit_maps(source, target, joint_prediction, source_index, penalty=0.01):
    """Fit a square centered ridge and centered, spread-matched Procrustes."""
    x, y = source[:, source_index].double(), target.double()
    require(x.shape == y.shape, "Procrustes requires equal source and target key widths")
    require(len(x) > x.shape[1], "insufficient fitting rows")
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    gram, cross = x.T @ x, x.T @ y
    reg = gram.diagonal().clamp_min(1e-8) * penalty
    ridge = torch.linalg.solve(gram + torch.diag(reg), cross)
    u, _, vh = torch.linalg.svd(cross, full_matrices=False)
    rotation = u @ vh  # Row-vector convention: X @ R approximates Y.
    scale = (y.square().sum() / x.square().sum().clamp_min(1e-30)).sqrt()
    projection = rotation * scale
    orthogonal_error = (rotation.T @ rotation - torch.eye(x.shape[1], device=x.device)).abs().max().item()
    jm = joint_prediction.double().mean(0)
    joint_energy = (joint_prediction.double() - jm).square().sum()
    joint_scale = (y.square().sum() / joint_energy.clamp_min(1e-30)).sqrt()
    result = {}
    for name, w in [("ridge", ridge), ("procrustes", projection)]:
        result[name] = dict(kind="linear", source_index=source_index, W=w.float(), b=(my - mx @ w).float())
    result["joint"] = dict(kind="joint")
    result["joint_scaled"] = dict(
        kind="joint_scaled", scale=float(joint_scale), input_mean=jm.float(), output_mean=my.float()
    )
    return result, dict(
        rotation_scale=float(scale), joint_scale=float(joint_scale), orthogonality_max_error=orthogonal_error
    )


def state_metrics(prediction, target):
    require(bool(torch.isfinite(prediction).all() and torch.isfinite(target).all()), "nonfinite state")
    p, y = prediction.double(), target.double()
    sse = float((p - y).square().sum())
    energy = float(y.square().sum())
    centered_energy = float((y - y.mean(0)).square().sum())
    return dict(
        rows=len(y),
        coordinates=y.numel(),
        sse=sse,
        target_energy=energy,
        relative_mse=sse / max(energy, 1e-30),
        mse=sse / y.numel(),
        centered_relative_mse=sse / max(centered_energy, 1e-30),
        mean_cosine=float(F.cosine_similarity(p, y, dim=-1).mean()),
        rms_norm_ratio=float((p.square().sum() / y.square().sum().clamp_min(1e-30)).sqrt()),
    )


def cpu_tree(candidates):
    return {
        name: {k: v.cpu() if torch.is_tensor(v) else v for k, v in entry.items()} for name, entry in candidates.items()
    }


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    train, holdout, adapter = read(args.manifest), read(args.holdout), read(args.adapter / "index.json")
    validate_manifest(train)
    validate_manifest(holdout, shard_split="selection")
    design = adapter["design"]
    require(design["format"] == "inkling-joint-lexical-kv-v1", "expected joint lexical adapter")
    require(design["manifest"] == train["manifest_sha256"], "training manifest differs from joint adapter")
    require(compatible_provenance(train["provenance"], holdout["provenance"]), "capture/model provenance differs")
    fit, calibration = design["fit"], design["hold"]
    train_docs = {d["id"]: d for d in train["documents"]}
    unseen = [d["id"] for d in holdout["documents"] if d.get("shared")]
    hold_docs = {d["id"]: d for d in holdout["documents"]}
    require(set(fit).isdisjoint(calibration) and set(fit + calibration).isdisjoint(unseen), "document overlap")
    require(
        set(train_docs[u]["text_sha256"] for u in fit + calibration).isdisjoint(
            hold_docs[u]["text_sha256"] for u in unseen
        ),
        "training/holdout text overlap",
    )
    require(file_digest(args.adapter / "token-table.pt") == design["table_sha256"], "token table digest mismatch")
    table = torch.load(args.adapter / "token-table.pt", weights_only=True, mmap=True).to(args.device)
    baseline = read(args.baseline / "index.json") if args.baseline else None
    if baseline:
        require(file_digest(args.baseline / "index.json") == design["source_checkpoint"], "baseline digest mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    specs = {s["target_visit"]: s for s in train["maps"] if s["state"] == "cached_k"}
    hold_specs = {s["target_visit"]: s for s in holdout["maps"] if s["state"] == "cached_k"}
    verified, reports = {}, []
    for visit in args.visits:
        spec, hs = specs[visit], hold_specs[visit]
        require(spec["source_visits"] == hs["source_visits"], "fit/evaluation source visits differ")
        require(all(v % 6 == 5 for v in spec["source_visits"]), "expected compatible global donor visits")
        si = min(range(len(spec["source_visits"])), key=lambda i: abs(spec["source_visits"][i] - visit))
        path = args.adapter / (spec["id"] + ".weights.pt")
        require(file_digest(path) == adapter["maps"][spec["id"]]["sha256"], "joint weight digest mismatch")
        jw = torch.load(path, weights_only=True, mmap=True).to(args.device)
        bw = (
            load_shard(args.baseline, baseline["maps"][spec["id"]], verified)["W"].to(args.device) if baseline else None
        )

        def load_rows(uid, evaluation=False, spec=spec, hs=hs, jw=jw, bw=bw):
            manifest_root = args.holdout.parent if evaluation else args.manifest.parent
            doc = hold_docs[uid] if evaluation else train_docs[uid]
            entry = hs if evaluation else spec
            shared = load_shard(manifest_root, doc["shared"], verified)
            ref = next(r for r in entry["shards"] if r["document_id"] == uid)
            paired = load_shard(manifest_root, ref, verified)
            src, y, emb = aligned_rows(shared, paired, doc, entry)
            src, y = src.to(args.device).float(), y.to(args.device).float()
            canonical = torch.cat((src.flatten(1), emb.to(args.device).flatten(1)), 1).float()
            lex = gather_features(
                table, shared["small_input_ids"].to(args.device), shared["positions"].to(args.device), design["width"]
            )
            joint = torch.cat((canonical, lex), 1) @ jw
            old = canonical @ bw if bw is not None else None
            return src, y, joint, old

        fitting = [load_rows(uid)[:3] for uid in fit]
        src, y, joint = (torch.cat([r[i] for r in fitting]) for i in range(3))
        candidates, fit_info = fit_maps(src, y, joint, si, args.penalty)
        del fitting, src, y, joint
        if baseline:
            candidates["baseline"] = dict(kind="baseline")
        artifact = dict(
            format="inkling-plato-keys-v1",
            target_visit=visit,
            source_index=si,
            source_visits=spec["source_visits"],
            candidates=cpu_tree(candidates),
        )
        atomic_save(args.output / f"visit{visit}.pt", artifact, tensor=True)
        metrics = {}
        for split, uids in [("calibration", calibration), ("unseen", unseen)]:
            metrics[split] = {}
            for uid in uids:
                src, y, joint, old = load_rows(uid, split == "unseen")
                metrics[split][uid] = {
                    name: state_metrics(predict(c, src, joint, old), y) for name, c in candidates.items()
                }
        record = dict(
            visit=visit,
            source_visit=spec["source_visits"][si],
            fit_info=fit_info,
            metrics=metrics,
            checkpoint_sha256=file_digest(args.output / f"visit{visit}.pt"),
        )
        atomic_save(args.output / f"visit{visit}.json", record)
        reports.append(record)
        print(visit, fit_info, flush=True)
    atomic_save(
        args.output / "index.json",
        dict(
            format="inkling-plato-keys-v1",
            visits=reports,
            fit_documents=fit,
            calibration_documents=calibration,
            unseen_documents=unseen,
            existing_joint_fit_documents=fit + calibration,
            penalty=args.penalty,
            training_manifest_sha256=train["manifest_sha256"],
            holdout_manifest_sha256=holdout["manifest_sha256"],
            adapter_index_sha256=file_digest(args.adapter / "index.json"),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "holdout", "adapter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--penalty", type=float, default=0.01)
    parser.add_argument("--visits", type=int, nargs="+", default=list(range(5, 48, 6)))
    args = parser.parse_args()
    require(args.penalty > 0, "penalty must be positive")
    require(
        len(set(args.visits)) == len(args.visits) and all(v in range(5, 48, 6) for v in args.visits),
        "expected unique global visits",
    )
    run(args)


if __name__ == "__main__":
    main()
