"""Fit and compress native Small5 projection-input maps on disjoint captures."""

import argparse
import json
import time
from pathlib import Path

import torch

from kvt_vllm.inkling_hidden5_service import COLUMNS, tensor_digest
from kvt_vllm.inkling_hidden5_service import FORMAT as HIDDEN_FORMAT
from kvt_vllm.inkling_layer_stitch import MODEL_SHA
from kvt_vllm.inkling_transfer import file_digest
from kvt_vllm.inkling_worker import SOURCE_HASHES
from scripts.inkling_hybrid_anchor_fit import ORDER, split_docs
from scripts.inkling_realtext_data import load_doc
from scripts.inkling_ridge_fit import atomic_save
from scripts.inkling_small_aux_fit import evaluate
from scripts.inkling_small_aux_fit import features as kv_features

FORMAT = "inkling-native-small5-hidden-reduced-rank-v1"
FEATURES = ("qkv", "qkv-embedding", "kv-qkv-embedding", "kv-embedding")


def assemble_features(kind, native_kv, hidden, embeddings):
    assert kind in FEATURES
    if kind == "qkv":
        return hidden
    if kind == "kv-embedding":
        return torch.cat((native_kv, embeddings), 1)
    if kind == "qkv-embedding":
        return torch.cat((hidden, embeddings), 1)
    return torch.cat((native_kv, hidden, embeddings), 1)


def load_hidden(args, doc, kv):
    ref = doc["local_hidden"]
    absolute = Path(ref["path"])
    assert absolute.is_absolute() and absolute.is_relative_to("/result/local-hidden5") and ".." not in absolute.parts
    path = args.artifact_root / absolute.relative_to("/result")
    assert file_digest(path) == ref["sha256"]
    obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    assert obj["format"] == HIDDEN_FORMAT and obj["rank"] == 0 and obj["world"] == 8
    assert obj["input_ids_sha256"] == ref["input_ids_sha256"] == doc["input_ids_sha256"] == kv["prompt_sha256"]
    assert obj["tokens"] == len(kv["token_ids"]) and tuple(obj["columns"]) == COLUMNS
    assert obj["source_pins"]["model_sha256"] == MODEL_SHA
    assert obj["source_pins"]["attention_sha256"] == SOURCE_HASHES["models/inkling2/nvidia/attention.py"]
    hidden, positions = obj["hidden"], obj["positions"]
    assert hidden.dtype == torch.bfloat16 and hidden.shape == (obj["tokens"], 3, obj["width"])
    assert list(hidden.shape) == ref["shape"] and torch.equal(positions, torch.arange(obj["tokens"]))
    assert tensor_digest(hidden) == obj["tensor_sha256"] == ref["tensor_sha256"]
    assert tensor_digest(positions) == obj["positions_sha256"] == ref["positions_sha256"]
    # The teacher saw the full question; only original prefix rows can be mapper inputs.
    return hidden[: kv["prefix_length"]]


def load(args, docs, rows):
    xs, ys = [], []
    for doc in docs:
        kv, _ = load_doc(args, doc, 0)
        end = kv["prefix_length"]
        pick = torch.linspace(0, end - 1, min(rows, end)).long().unique()
        if args.features == "kv-embedding":
            x = kv_features(kv["x"][pick], kv["y"][pick], 5)
        else:
            hidden = load_hidden(args, doc, kv)[pick].flatten(1)
            x = assemble_features(args.features, kv["y"][pick, :2].flatten(1), hidden, kv["x"][pick, 4096:])
        xs.append(x)
        ys.append(kv["y"][pick, 2:].flatten(1))
        print("loaded", doc["id"], len(pick), x.shape[1], flush=True)
    return torch.cat(xs), torch.cat(ys)


def reduced_factors(chol, cross, rank, *, seed=12005, oversample=16, iterations=2):
    """Rank-constrained ridge optimum from the whitened target cross covariance."""
    whitened = torch.linalg.solve_triangular(chol, cross, upper=False)
    q = min(rank + oversample, min(whitened.shape))
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        u, singular, v = torch.svd_lowrank(whitened, q=q, niter=iterations)
    # L^-T U S V^T, with X already centered/scaled outside these factors.
    a = torch.linalg.solve_triangular(chol.T, u[:, :rank] * singular[:rank], upper=True)
    return a.float(), v[:, :rank].T.contiguous().float()


def predict_reduced(x, obj):
    z = ((x.float() - obj["loc"]) * obj["inv"]).bfloat16()
    return (z @ obj["A"].bfloat16()) @ obj["B"].bfloat16() + obj["mean_y"].bfloat16()


@torch.no_grad()
def evaluate_reduced(x, y, obj):
    error = torch.zeros(14, dtype=torch.float64)
    energy = torch.zeros_like(error)
    for start in range(0, len(x), 256):
        truth = y[start : start + 256].float().reshape(-1, 14, 1024)
        predicted = predict_reduced(x[start : start + 256], obj).float().reshape_as(truth)
        error += (predicted - truth).square().sum((0, 2)).double()
        energy += truth.square().sum((0, 2)).double()
    relative = error / energy.clamp_min(1e-12)
    return dict(
        relative_squared_error=relative.tolist(),
        mean=float(relative.mean()),
        keys=float(relative[::2].mean()),
        values=float(relative[1::2].mean()),
        rows=len(x),
    )


def fit(args):
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.data / "manifest.json").read_text())
    assert manifest["complete"]
    train, cal = split_docs(manifest["docs"])
    x, y = load(args, train, args.rows)
    cx, cy = load(args, cal, args.calibration_rows)
    args.output.mkdir(parents=True, exist_ok=False)
    loc, scale, mean_y = x.double().mean(0), x.double().std(0).clamp_min(1e-5), y.double().mean(0)
    gram = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64)
    cross = torch.zeros((x.shape[1], y.shape[1]), dtype=torch.float64)
    for start in range(0, len(x), 512):
        z = (x[start : start + 512].double() - loc) / scale
        target = y[start : start + 512].double() - mean_y
        gram.addmm_(z.T, z, alpha=1 / len(x))
        cross.addmm_(z.T, target, alpha=1 / len(x))
    print("moments_ready", time.monotonic() - started, flush=True)
    recipe = dict(
        format=FORMAT,
        feature_source=args.features,
        source_visit_limit=6,
        small_aux_anchor=5,
        input_width=x.shape[1],
        output_order=ORDER,
        fit_docs=train,
        calibration_docs=cal,
        source_manifest_sha256=file_digest(args.data / "manifest.json"),
        source_sha256=file_digest(Path(__file__)),
        rows_per_fit_document=args.rows,
        rows_per_calibration_document=args.calibration_rows,
        threads=args.threads,
        inference_dtype="bfloat16",
        original_prefix_only=True,
        sampled_rows_during_fit=True,
        all_original_positions_at_inference=True,
        actual_answer_validation="pending",
        inference_latency="pending",
    )
    variants, best_chol = [], None
    best = float("inf")
    for ridge in args.ridges:
        lhs = gram.clone()
        lhs.diagonal().add_(ridge)
        chol = torch.linalg.cholesky(lhs)
        raw = (torch.cholesky_solve(cross, chol) / scale[:, None]).float()
        bias = (mean_y - loc @ raw.double()).float()
        score = evaluate(cx, cy, raw, bias)
        path = args.output / f"affine-ridge-{ridge:g}.pt"
        atomic_save(path, dict(W=raw, bias=bias, recipe=recipe, output_order=ORDER), tensor=True)
        row = dict(
            kind="affine",
            ridge=ridge,
            path=path.name,
            sha256=file_digest(path),
            calibration=score,
            parameters=raw.numel() + bias.numel(),
        )
        variants.append(row)
        if score["mean"] < best:
            best, best_chol, selected_affine = score["mean"], chol, row
        atomic_save(args.output / "progress.json", dict(variants=variants, elapsed_seconds=time.monotonic() - started))
        print(json.dumps(row), flush=True)
    if args.features != "kv-embedding" or args.reduce_kv:
        assert max(args.ranks) <= min(cross.shape)
        # One randomized decomposition supplies nested factors for all nominated ranks.
        aa, bb = reduced_factors(best_chol, cross, max(args.ranks), seed=args.seed)
        for rank in args.ranks:
            obj = dict(
                format=FORMAT,
                loc=loc.float(),
                inv=scale.reciprocal().float(),
                mean_y=mean_y.float(),
                A=aa[:, :rank].contiguous(),
                B=bb[:rank].contiguous(),
                rank=rank,
                recipe=recipe,
            )
            score = evaluate_reduced(cx, cy, obj)
            path = args.output / f"rank-{rank}.pt"
            atomic_save(path, obj, tensor=True)
            row = dict(
                kind="reduced_rank",
                rank=rank,
                ridge=selected_affine["ridge"],
                path=path.name,
                sha256=file_digest(path),
                calibration=score,
                parameters=obj["A"].numel() + obj["B"].numel(),
                normalization_scalars=2 * loc.numel() + mean_y.numel(),
            )
            variants.append(row)
            atomic_save(
                args.output / "progress.json", dict(variants=variants, elapsed_seconds=time.monotonic() - started)
            )
            print(json.dumps(row), flush=True)
    atomic_save(
        args.output / "index.json",
        dict(
            complete=True,
            recipe=recipe,
            variants=variants,
            selected_affine=selected_affine,
            selected=min(variants, key=lambda r: r["calibration"]["mean"]),
            elapsed_seconds=time.monotonic() - started,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "queries", "artifact-root", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--features", choices=FEATURES, default="qkv")
    p.add_argument("--reduce-kv", action="store_true")
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--calibration-rows", type=int, default=256)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--ridges", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    p.add_argument("--ranks", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--seed", type=int, default=12005)
    fit(p.parse_args())
