#!/usr/bin/env python3
"""Probe cross-model linearity of Qwen3.5 DeltaNet recurrence components.

The diagnostic loads Qwen3.5-9B and Qwen3.8-27B sequentially, captures the
same FineWeb documents, and compares target-mean, affine ridge, and optionally
a small MLP on representative early/middle/late DeltaNet layers. Splits are
whole-document disjoint. The output is JSON only and is not a mapper artifact.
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
from typing import Any, Callable, Iterable

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCE = "qwen35-9B"
TARGET = "qwen38-27B"
SCHEMA = "qwen35-deltanet-components-probe-v1"
RECURRENCE_VARIABLES = ("q", "k", "v", "a", "b", "beta", "g")
OUTPUT_GATE = "z"


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--train-documents", type=int, default=6)
    value.add_argument("--selection-documents", type=int, default=2)
    value.add_argument("--test-documents", type=int, default=4)
    value.add_argument("--sequence-length", type=int, default=512)
    value.add_argument("--scan-limit", type=int, default=10_000)
    value.add_argument("--band-width", type=int, default=8)
    value.add_argument("--device", default="cuda:0")
    value.add_argument("--dtype", default="bfloat16")
    value.add_argument("--offline", action="store_true")
    value.add_argument("--include-output-gate", action="store_true")
    value.add_argument("--mlp", action="store_true")
    value.add_argument("--mlp-hidden", type=int, default=128)
    value.add_argument("--mlp-steps", type=int, default=300)
    value.add_argument("--mlp-batch", type=int, default=8192)
    value.add_argument("--metric-chunk", type=int, default=32768)
    value.add_argument("--seed", type=int, default=0)
    return value


def log(event: str, **values: Any) -> None:
    print(json.dumps({"event": event, **values}, sort_keys=True), flush=True)


def layer_types(count: int) -> tuple[str, ...]:
    from kvt.qwen35_map import ATTENTION, LINEAR

    return tuple(
        ATTENTION if (index + 1) % 4 == 0 else LINEAR for index in range(count)
    )


def representative_linear_layers(types: tuple[str, ...]) -> tuple[int, int, int]:
    from kvt.qwen35_map import LINEAR

    indices = [index for index, kind in enumerate(types) if kind == LINEAR]
    if len(indices) < 3:
        raise ValueError("at least three DeltaNet layers are required")
    return indices[0], indices[len(indices) // 2], indices[-1]


def token_digest(rows: Iterable[Iterable[int]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        encoded = json.dumps(
            [int(value) for value in row], separators=(",", ":")
        ).encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def document_ranges(train: int, selection: int, test: int) -> dict[str, range]:
    if min(train, selection, test) < 1:
        raise ValueError("all document splits must be non-empty")
    train_end = train
    selection_end = train_end + selection
    return {
        "train": range(0, train_end),
        "selection": range(train_end, selection_end),
        "test": range(selection_end, selection_end + test),
    }


def select_documents(args: argparse.Namespace, tokenizer: Any) -> list[list[int]]:
    from kvt.calibration import CalibrationSpec, select_calibration_tokens

    total = args.train_documents + args.selection_documents + args.test_documents
    spec = CalibrationSpec(
        train_sequences=total,
        selection_prompts=0,
        sequence_length=args.sequence_length,
        capture_stride=1,
        scan_limit=args.scan_limit,
        namespace=SCHEMA,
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


def causal_depthwise_conv1d(
    projected: Any,
    weight: Any,
    bias: Any | None,
    activation: Callable[[Any], Any],
) -> Any:
    """Reconstruct full-prefill causal depthwise Conv1d, cropped to input length."""
    import torch.nn.functional as F

    if projected.ndim != 3:
        raise ValueError(
            f"expected [batch, sequence, channels], got {tuple(projected.shape)}"
        )
    if weight.ndim == 2:
        weight = weight.unsqueeze(1)
    if (
        weight.ndim != 3
        or weight.shape[1] != 1
        or weight.shape[0] != projected.shape[-1]
    ):
        raise ValueError(
            "depthwise convolution weight is incompatible with projected channels"
        )
    length = projected.shape[1]
    convolved = F.conv1d(
        projected.transpose(1, 2),
        weight,
        bias,
        padding=weight.shape[-1] - 1,
        groups=projected.shape[-1],
    )[..., :length]
    return activation(convolved).transpose(1, 2).contiguous()


def reconstruct_components(
    module: Any,
    qkv: Any,
    raw_a: Any,
    raw_b: Any,
    raw_z: Any | None = None,
) -> dict[str, Any]:
    """Apply the official Qwen3_5GatedDeltaNet component equations."""
    import torch
    import torch.nn.functional as F

    activation = (
        getattr(F, module.activation) if hasattr(F, module.activation) else None
    )
    if activation is None:
        from transformers.activations import ACT2FN

        activation = ACT2FN[module.activation]
    mixed = causal_depthwise_conv1d(
        qkv,
        module.conv1d.weight,
        module.conv1d.bias,
        activation,
    )
    query, key, value = torch.split(
        mixed, [module.key_dim, module.key_dim, module.value_dim], dim=-1
    )
    batch, sequence = query.shape[:2]
    query = query.reshape(batch, sequence, module.num_k_heads, module.head_k_dim)
    key = key.reshape(batch, sequence, module.num_k_heads, module.head_k_dim)
    value = value.reshape(batch, sequence, module.num_v_heads, module.head_v_dim)
    repeats = module.num_v_heads // module.num_k_heads
    if repeats > 1:
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)
    a = raw_a.reshape(batch, sequence, module.num_v_heads)
    b = raw_b.reshape(batch, sequence, module.num_v_heads)
    result = {
        "q": query,
        "k": key,
        "v": value,
        "a": a,
        "b": b,
        "beta": b.sigmoid(),
        "g": -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias),
    }
    if raw_z is not None:
        result[OUTPUT_GATE] = raw_z.reshape(
            batch, sequence, module.num_v_heads, module.head_v_dim
        )
    return result


def _text_layers(model: Any) -> Any:
    roots = [model, getattr(model, "model", None)]
    for root in roots:
        if root is None:
            continue
        for candidate in (
            getattr(root, "layers", None),
            getattr(getattr(root, "model", None), "layers", None),
            getattr(getattr(root, "text_model", None), "layers", None),
        ):
            if candidate is not None:
                return candidate
    raise AttributeError("could not locate text decoder layers")


def capture_document(
    model: Any, ids: list[int], layer_indices: Iterable[int], include_z: bool
) -> dict[int, dict[str, Any]]:
    import torch

    captured: dict[int, dict[str, Any]] = {}
    handles = []
    layers = _text_layers(model)
    for index in layer_indices:
        delta = layers[index].linear_attn
        projections: dict[str, Any] = {}
        captured[index] = projections

        def save(name: str, store: dict[str, Any] = projections) -> Callable[..., None]:
            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                store[name] = output.detach()

            return hook

        handles.extend(
            [
                delta.in_proj_qkv.register_forward_hook(save("qkv")),
                delta.in_proj_a.register_forward_hook(save("a")),
                delta.in_proj_b.register_forward_hook(save("b")),
            ]
        )
        if include_z:
            handles.append(delta.in_proj_z.register_forward_hook(save("z")))
    try:
        device = next(model.parameters()).device
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            model(input_ids=input_ids, use_cache=False)
        result = {}
        for index in layer_indices:
            delta = layers[index].linear_attn
            raw = captured[index]
            required = {"qkv", "a", "b"}
            if not required.issubset(raw):
                raise RuntimeError(f"layer {index} projection hooks did not all fire")
            with torch.inference_mode():
                values = reconstruct_components(
                    delta, raw["qkv"], raw["a"], raw["b"], raw.get("z")
                )
            result[index] = {
                name: tensor.detach().to("cpu") for name, tensor in values.items()
            }
        return result
    finally:
        for handle in handles:
            handle.remove()


def capture_all(args: argparse.Namespace) -> dict[str, Any]:
    from kvt.qwen35_loader import expected_geometry
    from kvt.qwen35_map import same_type_proportional_bands
    from kvt.registry import load_model, load_tokenizer, resolve

    tokenizer = load_tokenizer(TARGET)
    documents = select_documents(args, tokenizer)
    source_types = layer_types(expected_geometry(resolve(SOURCE)).layers)
    target_types = layer_types(expected_geometry(resolve(TARGET)).layers)
    bands = same_type_proportional_bands(
        source_types, target_types, width=args.band_width
    )
    selected_targets = representative_linear_layers(target_types)
    selected_sources = sorted(
        {source for target in selected_targets for source in bands[target]}
    )
    rows = [{"source": {}, "target": {}} for _ in documents]

    for side, model_name, indices in (
        ("source", SOURCE, selected_sources),
        ("target", TARGET, selected_targets),
    ):
        log(f"load_{side}", model=model_name, documents=len(documents))
        loaded = load_model(
            model_name,
            device=args.device,
            dtype=args.dtype,
            local_files_only=args.offline,
        )
        model = loaded.model
        model.eval()
        for document, ids in enumerate(documents):
            started = time.time()
            rows[document][side] = capture_document(
                model, ids, indices, args.include_output_gate
            )
            log(
                f"{side}_captured",
                document=document,
                seconds=round(time.time() - started, 3),
            )
        del model, loaded
        cleanup()

    return {
        "documents": documents,
        "token_ids_sha256": token_digest(documents),
        "selected_targets": selected_targets,
        "source_layers": {target: tuple(bands[target]) for target in selected_targets},
        "rows": rows,
    }


def component_rows(
    payload: dict[str, Any],
    target_layer: int,
    variable: str,
    documents: range,
    device: Any,
) -> tuple[Any, Any]:
    import torch

    band = payload["source_layers"][target_layer]
    xs, ys = [], []
    for document in documents:
        row = payload["rows"][document]
        sources = [row["source"][index][variable].float() for index in band]
        target = row["target"][target_layer][variable].float()
        if target.ndim not in (3, 4) or any(
            source.ndim != target.ndim for source in sources
        ):
            raise ValueError(f"unexpected {variable} tensor rank")
        stacked = torch.stack(sources, dim=2)
        if target.ndim == 4:
            # [batch, token, band, head, channel] -> one row per token/channel.
            x = stacked.permute(0, 1, 4, 2, 3).reshape(
                -1, len(band) * sources[0].shape[2]
            )
            y = target.permute(0, 1, 3, 2).reshape(-1, target.shape[2])
        else:
            # [batch, token, band, head] -> one row per token.
            x = stacked.reshape(-1, len(band) * sources[0].shape[2])
            y = target.reshape(-1, target.shape[2])
        xs.append(x)
        ys.append(y)
    return torch.cat(xs).to(device), torch.cat(ys).to(device)


def metric_sums(
    predict: Callable[[Any], Any], x: Any, y: Any, *, chunk: int = 32768
) -> dict[str, float]:
    error = reference = centered = dot = candidate = 0.0
    mean = y.double().mean(dim=0, keepdim=True)
    with __import__("torch").inference_mode():
        for start in range(0, x.shape[0], chunk):
            stop = min(start + chunk, x.shape[0])
            prediction = predict(x[start:stop]).double()
            truth = y[start:stop].double()
            delta = prediction - truth
            error += float((delta * delta).sum().item())
            reference += float((truth * truth).sum().item())
            centered += float(((truth - mean) ** 2).sum().item())
            dot += float((prediction * truth).sum().item())
            candidate += float((prediction * prediction).sum().item())
    return {
        "nrmse": math.sqrt(error / max(reference, 1e-30)),
        "r2": 1.0 - error / max(centered, 1e-30),
        "cosine": dot / max(math.sqrt(reference * candidate), 1e-30),
        "squared_error": error,
        "rows": int(x.shape[0]),
    }


def fit_affine_ridge(x: Any, y: Any, alpha: float) -> tuple[Any, Any, Any]:
    import torch

    x64, y64 = x.double(), y.double()
    x_mean, y_mean = x64.mean(0, keepdim=True), y64.mean(0, keepdim=True)
    xc, yc = x64 - x_mean, y64 - y_mean
    xx, xy = xc.T @ xc, xc.T @ yc
    scale = float(torch.trace(xx).item()) / int(xx.shape[0])
    system = xx.clone()
    system.diagonal().add_(alpha * max(scale, torch.finfo(torch.float64).tiny))
    return x_mean.float(), y_mean.float(), torch.linalg.solve(system, xy).float()


def fit_component(
    args: argparse.Namespace, payload: dict[str, Any], target_layer: int, variable: str
) -> dict[str, Any]:
    import torch

    device = torch.device(args.device)
    splits = document_ranges(
        args.train_documents, args.selection_documents, args.test_documents
    )
    data = {
        name: component_rows(payload, target_layer, variable, docs, device)
        for name, docs in splits.items()
    }
    x_train, y_train = data["train"]
    target_mean = y_train.mean(0, keepdim=True)

    def mean_predict(values: Any) -> Any:
        return target_mean.expand(values.shape[0], -1)

    result: dict[str, Any] = {
        "variable": variable,
        "role": "output_gate" if variable == OUTPUT_GATE else "recurrence_update",
        "input_features": int(x_train.shape[1]),
        "output_features": int(y_train.shape[1]),
        "baseline": {
            name: metric_sums(mean_predict, *data[name], chunk=args.metric_chunk)
            for name in ("selection", "test")
        },
    }
    candidates = []
    for alpha in (1e-6, 1e-4, 1e-2, 1.0):
        x_mean, y_mean, weight = fit_affine_ridge(x_train, y_train, alpha)

        def predict(
            values: Any,
            xm: Any = x_mean,
            ym: Any = y_mean,
            fitted_weight: Any = weight,
        ) -> Any:
            return (values - xm) @ fitted_weight + ym

        candidates.append(
            {
                "alpha": alpha,
                **{
                    name: metric_sums(predict, *data[name], chunk=args.metric_chunk)
                    for name in ("train", "selection", "test")
                },
            }
        )
    chosen = min(candidates, key=lambda row: row["selection"]["nrmse"])
    result["ridge"] = {
        "chosen_alpha": chosen["alpha"],
        "chosen": chosen,
        "candidates": candidates,
    }

    if args.mlp:
        generator = torch.Generator(device="cpu").manual_seed(
            args.seed + target_layer * 31 + sum(map(ord, variable))
        )
        x_mean, x_std = (
            x_train.mean(0, keepdim=True),
            x_train.std(0, keepdim=True).clamp_min(1e-5),
        )
        y_mean, y_std = (
            y_train.mean(0, keepdim=True),
            y_train.std(0, keepdim=True).clamp_min(1e-5),
        )
        model = torch.nn.Sequential(
            torch.nn.Linear(x_train.shape[1], args.mlp_hidden),
            torch.nn.GELU(),
            torch.nn.Linear(args.mlp_hidden, y_train.shape[1]),
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        best_state, best_selection, best_step, trace = None, float("inf"), 0, []
        for step in range(1, args.mlp_steps + 1):
            indices = torch.randint(
                0, x_train.shape[0], (args.mlp_batch,), generator=generator
            ).to(device)
            loss = torch.nn.functional.mse_loss(
                model((x_train[indices] - x_mean) / x_std),
                (y_train[indices] - y_mean) / y_std,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step == 1 or step % 20 == 0 or step == args.mlp_steps:
                model.eval()

                def current_mlp_predict(values: Any) -> Any:
                    return model((values - x_mean) / x_std) * y_std + y_mean

                selection = metric_sums(
                    current_mlp_predict,
                    *data["selection"],
                    chunk=args.metric_chunk,
                )
                trace.append(
                    {
                        "step": step,
                        "train_standardized_mse": float(loss.item()),
                        "selection_nrmse": selection["nrmse"],
                    }
                )
                if selection["nrmse"] < best_selection:
                    best_selection, best_step = selection["nrmse"], step
                    best_state = {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.state_dict().items()
                    }
                model.train()
        if best_state is None:
            raise RuntimeError("MLP training produced no checkpoint")
        model.load_state_dict(
            {name: tensor.to(device) for name, tensor in best_state.items()}
        )
        model.eval()

        def final_mlp_predict(values: Any) -> Any:
            return model((values - x_mean) / x_std) * y_std + y_mean

        result["mlp"] = {
            "hidden": args.mlp_hidden,
            "best_step": best_step,
            "trace": trace,
            **{
                name: metric_sums(
                    final_mlp_predict,
                    *data[name],
                    chunk=args.metric_chunk,
                )
                for name in ("train", "selection", "test")
            },
        }
    return result


def main() -> int:
    args = parser().parse_args()
    document_ranges(args.train_documents, args.selection_documents, args.test_documents)
    if min(args.band_width, args.sequence_length, args.metric_chunk) < 1:
        raise ValueError(
            "band width, sequence length, and metric chunk must be positive"
        )
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    random.seed(args.seed)
    import torch

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    payload = capture_all(args)
    variables = list(RECURRENCE_VARIABLES) + (
        [OUTPUT_GATE] if args.include_output_gate else []
    )
    layers = []
    for target_layer in payload["selected_targets"]:
        layer = {
            "target_layer": int(target_layer),
            "source_layers": list(payload["source_layers"][target_layer]),
            "variables": {},
        }
        for variable in variables:
            started = time.time()
            result = fit_component(args, payload, int(target_layer), variable)
            layer["variables"][variable] = result
            log(
                "component_complete",
                target_layer=int(target_layer),
                variable=variable,
                ridge_test_nrmse=round(result["ridge"]["chosen"]["test"]["nrmse"], 6),
                seconds=round(time.time() - started, 3),
            )
        layers.append(layer)
    summary = {
        "schema": SCHEMA,
        "models": {"source": SOURCE, "target": TARGET},
        "settings": vars(args) | {"output": str(args.output)},
        "split": {
            name: list(values)
            for name, values in document_ranges(
                args.train_documents, args.selection_documents, args.test_documents
            ).items()
        },
        "token_ids_sha256": payload["token_ids_sha256"],
        "selected_targets": list(payload["selected_targets"]),
        "variable_roles": {
            name: ("output_gate" if name == OUTPUT_GATE else "recurrence_update")
            for name in variables
        },
        "layers": layers,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    log("complete", output=str(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
