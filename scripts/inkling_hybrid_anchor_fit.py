"""Fit native Small5 + contextual Mini11 features to all later global K/V banks."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_transfer import file_digest
from scripts.inkling_realtext_data import load_doc
from scripts.inkling_ridge_fit import atomic_save
from scripts.inkling_small_aux_fit import evaluate

FORMAT = "inkling-small5-mini11-global-v1"
ORDER = tuple(f"{v}.{s}" for v in range(11, 48, 6) for s in ("cached_k", "cached_v"))
FEATURE_ORDER = (
    "native_small5K",
    "native_small5V",
    "mini11K",
    "mini11V",
    "mini_embedding_t",
    "mini_embedding_t_minus1",
)


def features(x, y, *, contextual_mini=True):
    assert x.ndim == 2 and x.shape[1] == 8704 and y.shape == (len(x), 16, 1024)
    if not contextual_mini:
        return torch.cat((y[:, :2].flatten(1), x[:, 4096:]), 1)
    return torch.cat((y[:, :2].flatten(1), x[:, 1024:2048], x[:, 3072:4096], x[:, 4096:]), 1)


def split_docs(docs):
    assert len({d["id"] for d in docs}) == len(docs)
    assert all(d["split"] in ("fit", "calibration") for d in docs)
    fit = [d for d in docs if d["split"] == "fit"]
    cal = [d for d in docs if d["split"] == "calibration"]
    assert fit and cal
    for key in ("source_prompt_sha256", "context_sha256", "text_sha256", "input_ids_sha256"):
        assert {d[key] for d in fit}.isdisjoint({d[key] for d in cal}), key
    return fit, cal


def load(a, docs, rows):
    xs, ys = [], []
    for doc in docs:
        kv, _ = load_doc(a, doc, 0)
        end = kv["prefix_length"]
        pick = torch.linspace(0, end - 1, min(rows, end)).long().unique()
        xs.append(features(kv["x"][pick], kv["y"][pick], contextual_mini=not a.without_contextual_mini))
        ys.append(kv["y"][pick, 2:].flatten(1))
        print("loaded", doc["id"], len(pick), flush=True)
    return torch.cat(xs), torch.cat(ys)


def fit(a):
    torch.set_num_threads(a.threads)
    manifest = json.loads((a.data / "manifest.json").read_text())
    assert manifest["complete"]
    train, cal = split_docs(manifest["docs"])
    x, y = load(a, train, a.rows)
    cx, cy = load(a, cal, a.calibration_rows)
    a.output.mkdir(parents=True, exist_ok=False)
    loc = x.double().mean(0)
    scale = x.double().std(0).clamp_min(1e-5)
    mean_y = y.double().mean(0)
    gram = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64)
    cross = torch.zeros((x.shape[1], y.shape[1]), dtype=torch.float64)
    for start in range(0, len(x), 512):
        z = (x[start : start + 512].double() - loc) / scale
        target = y[start : start + 512].double() - mean_y
        gram.addmm_(z.T, z, alpha=1 / len(x))
        cross.addmm_(z.T, target, alpha=1 / len(x))
    print("moments_ready", flush=True)
    variant_format = "inkling-small5-embedding-ablation-v1" if a.without_contextual_mini else FORMAT
    feature_order = FEATURE_ORDER[:2] + FEATURE_ORDER[4:] if a.without_contextual_mini else FEATURE_ORDER
    variants = []
    for ridge in a.ridges:
        lhs = gram.clone()
        lhs.diagonal().add_(ridge)
        w = (torch.cholesky_solve(cross, torch.linalg.cholesky(lhs)) / scale[:, None]).float()
        bias = (mean_y - loc @ w.double()).float()
        score = evaluate(cx, cy, w, bias)
        path = a.output / f"ridge-{ridge:g}.pt"
        atomic_save(
            path,
            dict(W=w, bias=bias, format=variant_format, output_order=ORDER, feature_order=feature_order),
            tensor=True,
        )
        row = dict(path=path.name, sha256=file_digest(path), ridge=ridge, calibration=score)
        variants.append(row)
        atomic_save(a.output / "progress.json", variants)
        print(json.dumps(row), flush=True)
    atomic_save(
        a.output / "index.json",
        dict(
            complete=True,
            format=variant_format,
            selected=min(variants, key=lambda r: r["calibration"]["mean"]),
            variants=variants,
            source_manifest_sha256=file_digest(a.data / "manifest.json"),
            fit_docs=train,
            calibration_docs=cal,
            exact_global_visit=5,
            exact_global_visits=[5],
            predicted_global_visits=list(range(11, 48, 6)),
            source_visit_limit=6 if a.without_contextual_mini else 12,
            feature_order=feature_order,
            contextual_mini_feature_ablation=a.without_contextual_mini,
            output_order=ORDER,
            inference_dtype="bfloat16",
            rows_per_fit_document=a.rows,
            rows_per_calibration_document=a.calibration_rows,
            code_sha256=file_digest(Path(__file__)),
            reader_sha256=file_digest(Path(load_doc.__code__.co_filename)),
            parameters=x.shape[1] * y.shape[1] + y.shape[1],
            actual_answer_validation="pending",
            deployment_policy=(
                "CPU-only matched feature ablation; no serving runtime"
                if a.without_contextual_mini
                else "true Mini12 base; exact native Small5 K/V and optional early0..4; fixed head/tail"
            ),
            all_prefix_positions_at_inference=True,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "queries", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--without-contextual-mini", action="store_true", help="Matched CPU-only Small5+embedding feature ablation"
    )
    p.add_argument("--rows", type=int, default=1024)
    p.add_argument("--calibration-rows", type=int, default=512)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--ridges", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    fit(p.parse_args())
