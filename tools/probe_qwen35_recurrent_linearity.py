#!/usr/bin/env python3
"""Small real-weight probe of recurrent-state linear comparability.

The experiment captures paired Qwen3.5-9B and Qwen3.8-27B recurrent states
for disjoint FineWeb documents, then compares three cellwise translators on
representative early/middle/late DeltaNet layers:

* a constant target-mean baseline;
* an affine ridge map from compatible source-layer/head values;
* a small two-layer GELU MLP over the exact same inputs.

Documents, rather than recurrent-cell rows, define the train/selection/test
split.  The MLP is only a diagnostic comparator.  It is not written into a
production mapper artifact.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCE = "qwen35-9B"
TARGET = "qwen38-27B"
SCHEMA = "qwen35-recurrent-linearity-probe-v1"


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--capture", type=Path, required=True)
    value.add_argument("--train-documents", type=int, default=6)
    value.add_argument("--selection-documents", type=int, default=2)
    value.add_argument("--test-documents", type=int, default=4)
    value.add_argument("--sequence-length", type=int, default=512)
    value.add_argument("--scan-limit", type=int, default=10_000)
    value.add_argument("--band-width", type=int, default=8)
    value.add_argument("--chunk", type=int, default=256)
    value.add_argument("--device", default="cuda:0")
    value.add_argument("--dtype", default="bfloat16")
    value.add_argument("--offline", action="store_true")
    value.add_argument("--mlp-hidden", type=int, default=128)
    value.add_argument("--mlp-steps", type=int, default=300)
    value.add_argument("--mlp-batch", type=int, default=8192)
    value.add_argument("--seed", type=int, default=0)
    return value


def log(event: str, **values: Any) -> None:
    print(json.dumps({"event": event, **values}, sort_keys=True), flush=True)


def layer_types(count: int) -> tuple[str, ...]:
    from kvt.qwen35_map import ATTENTION, LINEAR

    return tuple(ATTENTION if (index + 1) % 4 == 0 else LINEAR for index in range(count))


def token_digest(rows: Iterable[Iterable[int]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        encoded = json.dumps([int(value) for value in row], separators=(",", ":")).encode()
        h.update(len(encoded).to_bytes(8, "big"))
        h.update(encoded)
    return h.hexdigest()


def representative_linear_layers(types: tuple[str, ...]) -> tuple[int, int, int]:
    from kvt.qwen35_map import LINEAR

    indices = [index for index, kind in enumerate(types) if kind == LINEAR]
    return indices[0], indices[len(indices) // 2], indices[-1]


def select_documents(args: argparse.Namespace, tokenizer: Any) -> list[list[int]]:
    from kvt.calibration import CalibrationSpec, select_calibration_tokens

    total = args.train_documents + args.selection_documents + args.test_documents
    spec = CalibrationSpec(
        train_sequences=total,
        selection_prompts=0,
        sequence_length=args.sequence_length,
        capture_stride=1,
        scan_limit=args.scan_limit,
        namespace="qwen35-recurrent-linearity-probe-v1",
    )
    train, selection = select_calibration_tokens(spec, tokenizer)
    if selection or len(train) != total:
        raise RuntimeError("calibration selector returned an unexpected split")
    return train


def cleanup() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def capture_states(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from kvt.qwen35 import LinearAttentionState, prefill
    from kvt.qwen35_loader import expected_geometry
    from kvt.qwen35_map import same_type_proportional_bands
    from kvt.registry import load_model, load_tokenizer, resolve

    tokenizer = load_tokenizer(TARGET)
    documents = select_documents(args, tokenizer)
    source_geometry = expected_geometry(resolve(SOURCE))
    target_geometry = expected_geometry(resolve(TARGET))
    source_types = layer_types(source_geometry.layers)
    target_types = layer_types(target_geometry.layers)
    bands = same_type_proportional_bands(source_types, target_types, width=args.band_width)
    selected_targets = representative_linear_layers(target_types)
    selected_sources = sorted({index for target in selected_targets for index in bands[target]})
    rows: list[dict[str, Any]] = [
        {"source": {}, "target": {}} for _ in documents
    ]

    log("load_source", model=SOURCE, documents=len(documents))
    source = load_model(SOURCE, device=args.device, dtype=args.dtype, local_files_only=args.offline)
    for document, ids in enumerate(documents):
        started = time.time()
        _, cache = prefill(source.model, ids, chunk=args.chunk)
        for index in selected_sources:
            state = cache.layers[index]
            if not isinstance(state, LinearAttentionState) or state.recurrent_state is None:
                raise RuntimeError(f"source layer {index} lacks recurrent state")
            rows[document]["source"][index] = state.recurrent_state.detach().to("cpu")
        log("source_captured", document=document, seconds=round(time.time() - started, 3))
    del source
    cleanup()

    log("load_target", model=TARGET, documents=len(documents))
    target = load_model(TARGET, device=args.device, dtype=args.dtype, local_files_only=args.offline)
    for document, ids in enumerate(documents):
        started = time.time()
        _, cache = prefill(target.model, ids, chunk=args.chunk)
        for index in selected_targets:
            state = cache.layers[index]
            if not isinstance(state, LinearAttentionState) or state.recurrent_state is None:
                raise RuntimeError(f"target layer {index} lacks recurrent state")
            rows[document]["target"][index] = state.recurrent_state.detach().to("cpu")
        log("target_captured", document=document, seconds=round(time.time() - started, 3))
    del target
    cleanup()

    payload = {
        "schema": SCHEMA,
        "documents": documents,
        "token_ids_sha256": token_digest(documents),
        "source_layer_types": source_types,
        "target_layer_types": target_types,
        "source_layers": {target: tuple(bands[target]) for target in selected_targets},
        "selected_targets": selected_targets,
        "rows": rows,
        "settings": {
            "sequence_length": args.sequence_length,
            "band_width": args.band_width,
            "train_documents": args.train_documents,
            "selection_documents": args.selection_documents,
            "test_documents": args.test_documents,
            "dtype": args.dtype,
        },
    }
    args.capture.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.capture.with_name(f".{args.capture.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(args.capture)
    log("capture_complete", path=str(args.capture), selected_targets=list(selected_targets))
    return payload


def rows_for(payload: dict[str, Any], target_layer: int, documents: range, device: Any) -> tuple[Any, Any]:
    import torch

    band = payload["source_layers"][target_layer]
    xs, ys = [], []
    for document in documents:
        row = payload["rows"][document]
        sources = [row["source"][index].float() for index in band]
        target = row["target"][target_layer].float()
        stacked = torch.stack(sources, dim=1)
        trailing = list(range(3, stacked.ndim))
        x = stacked.permute(0, *trailing, 1, 2).reshape(-1, len(sources) * sources[0].shape[1])
        target_trailing = list(range(2, target.ndim))
        y = target.permute(0, *target_trailing, 1).reshape(-1, target.shape[1])
        xs.append(x)
        ys.append(y)
    return torch.cat(xs).to(device), torch.cat(ys).to(device)


def metric_sums(predict: Any, x: Any, y: Any, *, chunk: int = 32768) -> dict[str, float]:
    import torch

    error = reference = centered = dot = candidate = 0.0
    mean = y.double().mean(dim=0, keepdim=True)
    with torch.inference_mode():
        for start in range(0, x.shape[0], chunk):
            stop = min(start + chunk, x.shape[0])
            pred = predict(x[start:stop]).double()
            truth = y[start:stop].double()
            delta = pred - truth
            error += float((delta * delta).sum().item())
            reference += float((truth * truth).sum().item())
            centered += float(((truth - mean) ** 2).sum().item())
            dot += float((pred * truth).sum().item())
            candidate += float((pred * pred).sum().item())
    denominator = math.sqrt(reference * candidate)
    return {
        "nrmse": math.sqrt(error / max(reference, 1e-30)),
        "r2": 1.0 - error / max(centered, 1e-30),
        "cosine": dot / max(denominator, 1e-30),
        "squared_error": error,
        "rows": int(x.shape[0]),
    }


def fit_affine_ridge(x: Any, y: Any, alpha: float) -> tuple[Any, Any, Any]:
    import torch

    x64, y64 = x.double(), y.double()
    x_mean = x64.mean(dim=0, keepdim=True)
    y_mean = y64.mean(dim=0, keepdim=True)
    xc, yc = x64 - x_mean, y64 - y_mean
    xx = xc.T @ xc
    xy = xc.T @ yc
    scale = float(torch.trace(xx).item()) / int(xx.shape[0])
    system = xx.clone()
    system.diagonal().add_(alpha * max(scale, torch.finfo(torch.float64).tiny))
    weight = torch.linalg.solve(system, xy).float()
    return x_mean.float(), y_mean.float(), weight


def fit_layer(args: argparse.Namespace, payload: dict[str, Any], target_layer: int) -> dict[str, Any]:
    import torch

    device = torch.device(args.device)
    train_end = args.train_documents
    select_end = train_end + args.selection_documents
    test_end = select_end + args.test_documents
    x_train, y_train = rows_for(payload, target_layer, range(0, train_end), device)
    x_select, y_select = rows_for(payload, target_layer, range(train_end, select_end), device)
    x_test, y_test = rows_for(payload, target_layer, range(select_end, test_end), device)

    target_mean = y_train.mean(dim=0, keepdim=True)

    def mean_predict(values: Any) -> Any:
        return target_mean.expand(values.shape[0], -1)
    result: dict[str, Any] = {
        "target_layer": target_layer,
        "source_layers": list(payload["source_layers"][target_layer]),
        "input_features": int(x_train.shape[1]),
        "output_features": int(y_train.shape[1]),
        "baseline": {
            "selection": metric_sums(mean_predict, x_select, y_select),
            "test": metric_sums(mean_predict, x_test, y_test),
        },
    }

    ridge_candidates = []
    for alpha in (1e-6, 1e-4, 1e-2, 1.0):
        x_mean, y_mean, weight = fit_affine_ridge(x_train, y_train, alpha)

        def ridge_predict(
            values: Any,
            xm: Any = x_mean,
            ym: Any = y_mean,
            fitted_weight: Any = weight,
        ) -> Any:
            return (values - xm) @ fitted_weight + ym

        ridge_candidates.append(
            {
                "alpha": alpha,
                "selection": metric_sums(ridge_predict, x_select, y_select),
                "test": metric_sums(ridge_predict, x_test, y_test),
                "train": metric_sums(ridge_predict, x_train, y_train),
            }
        )
    chosen = min(ridge_candidates, key=lambda row: row["selection"]["nrmse"])
    result["ridge"] = {"chosen_alpha": chosen["alpha"], "candidates": ridge_candidates, "chosen": chosen}

    generator = torch.Generator(device="cpu").manual_seed(args.seed + target_layer)
    x_mean = x_train.mean(dim=0, keepdim=True)
    x_std = x_train.std(dim=0, keepdim=True).clamp_min(1e-5)
    y_mean = y_train.mean(dim=0, keepdim=True)
    y_std = y_train.std(dim=0, keepdim=True).clamp_min(1e-5)
    model = torch.nn.Sequential(
        torch.nn.Linear(x_train.shape[1], args.mlp_hidden),
        torch.nn.GELU(),
        torch.nn.Linear(args.mlp_hidden, y_train.shape[1]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    best_state = None
    best_selection = float("inf")
    best_step = 0
    trace = []
    for step in range(1, args.mlp_steps + 1):
        indices = torch.randint(0, x_train.shape[0], (args.mlp_batch,), generator=generator).to(device)
        xb = (x_train[indices] - x_mean) / x_std
        yb = (y_train[indices] - y_mean) / y_std
        prediction = model(xb)
        loss = torch.nn.functional.mse_loss(prediction, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == args.mlp_steps:
            model.eval()

            def current_mlp_predict(values: Any) -> Any:
                return model((values - x_mean) / x_std) * y_std + y_mean

            selection = metric_sums(current_mlp_predict, x_select, y_select)
            trace.append(
                {
                    "step": step,
                    "train_standardized_mse": float(loss.item()),
                    "selection_nrmse": selection["nrmse"],
                }
            )
            if selection["nrmse"] < best_selection:
                best_selection = selection["nrmse"]
                best_step = step
                best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            model.train()
    if best_state is None:
        raise RuntimeError("MLP training produced no checkpoint")
    model.load_state_dict({name: tensor.to(device) for name, tensor in best_state.items()})
    model.eval()

    def final_mlp_predict(values: Any) -> Any:
        return model((values - x_mean) / x_std) * y_std + y_mean

    result["mlp"] = {
        "hidden": args.mlp_hidden,
        "best_step": best_step,
        "selection": metric_sums(final_mlp_predict, x_select, y_select),
        "test": metric_sums(final_mlp_predict, x_test, y_test),
        "train": metric_sums(final_mlp_predict, x_train, y_train),
        "trace": trace,
    }
    result["test_nrmse_improvement_over_mean"] = {
        "ridge": result["baseline"]["test"]["nrmse"] - chosen["test"]["nrmse"],
        "mlp": result["baseline"]["test"]["nrmse"] - result["mlp"]["test"]["nrmse"],
        "mlp_over_ridge": chosen["test"]["nrmse"] - result["mlp"]["test"]["nrmse"],
    }
    del x_train, y_train, x_select, y_select, x_test, y_test
    cleanup()
    return result


def main() -> int:
    args = parser().parse_args()
    if min(args.train_documents, args.selection_documents, args.test_documents) < 1:
        raise ValueError("all document splits must be non-empty")
    if args.band_width < 1 or args.sequence_length < 2 or args.chunk < 1:
        raise ValueError("band width, sequence length, and chunk must be positive")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    random.seed(args.seed)
    import torch

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.capture.exists():
        payload = torch.load(args.capture, map_location="cpu", weights_only=False)
        if payload.get("schema") != SCHEMA:
            raise ValueError(f"unsupported capture schema in {args.capture}")
        log("capture_reused", path=str(args.capture))
    else:
        payload = capture_states(args)

    layers = []
    for target_layer in payload["selected_targets"]:
        started = time.time()
        result = fit_layer(args, payload, int(target_layer))
        layers.append(result)
        log(
            "layer_complete",
            target_layer=int(target_layer),
            ridge_test_nrmse=round(result["ridge"]["chosen"]["test"]["nrmse"], 6),
            mlp_test_nrmse=round(result["mlp"]["test"]["nrmse"], 6),
            seconds=round(time.time() - started, 3),
        )

    summary = {
        "schema": SCHEMA,
        "settings": vars(args) | {"output": str(args.output), "capture": str(args.capture)},
        "token_ids_sha256": payload["token_ids_sha256"],
        "selected_targets": list(payload["selected_targets"]),
        "layers": layers,
        "mean_test_nrmse": {
            "baseline": sum(row["baseline"]["test"]["nrmse"] for row in layers) / len(layers),
            "ridge": sum(row["ridge"]["chosen"]["test"]["nrmse"] for row in layers) / len(layers),
            "mlp": sum(row["mlp"]["test"]["nrmse"] for row in layers) / len(layers),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    log("complete", output=str(args.output), mean_test_nrmse=summary["mean_test_nrmse"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
