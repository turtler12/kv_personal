#!/usr/bin/env python3
"""Fit component maps and measure end-to-end Qwen DeltaNet replay error.

This diagnostic uses whole-document-disjoint train/selection/test splits. It fits
q/k/v/beta/g independently with affine ridge, replays the exact target recurrence,
and compares the resulting final state and per-token DeltaNet output to native
Qwen3.8 components. It is a diagnostic, not yet a serving mapper artifact.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvt.qwen35_component_replay import (  # noqa: E402
    apply_component_affine,
    replay_gated_delta_rule,
)
from tools.probe_qwen35_deltanet_components import (  # noqa: E402
    capture_all,
    component_rows,
    document_ranges,
    fit_affine_ridge,
    log,
    metric_sums,
    parser as component_parser,
)

VARIABLES = ("q", "k", "v", "beta", "g")
SCHEMA = "qwen35-deltanet-component-replay-v1"


def _fit_maps(args: Any, payload: dict[str, Any], target_layer: int) -> dict[str, Any]:
    import torch

    device = torch.device(args.device)
    splits = document_ranges(
        args.train_documents, args.selection_documents, args.test_documents
    )
    fitted = {}
    for variable in VARIABLES:
        train_x, train_y = component_rows(
            payload, target_layer, variable, splits["train"], device
        )
        selection_x, selection_y = component_rows(
            payload, target_layer, variable, splits["selection"], device
        )
        candidates = []
        for alpha in (1e-6, 1e-4, 1e-2, 1.0):
            x_mean, y_mean, weight = fit_affine_ridge(train_x, train_y, alpha)

            def predict(
                values: Any,
                xm: Any = x_mean,
                ym: Any = y_mean,
                matrix: Any = weight,
            ) -> Any:
                return (values - xm) @ matrix + ym

            selection = metric_sums(
                predict, selection_x, selection_y, chunk=args.metric_chunk
            )
            candidates.append((selection["nrmse"], alpha, x_mean, y_mean, weight))
        _, alpha, x_mean, y_mean, weight = min(candidates, key=lambda row: row[0])
        fitted[variable] = {
            "alpha": alpha,
            "x_mean": x_mean,
            "y_mean": y_mean,
            "weight": weight,
        }
    return fitted


def _mapped_document(
    payload: dict[str, Any],
    document: int,
    target_layer: int,
    maps: dict[str, Any],
    device: Any,
) -> dict[str, Any]:
    row = payload["rows"][document]
    band = payload["source_layers"][target_layer]
    result = {}
    for variable, fitted in maps.items():
        sources = [row["source"][index][variable].to(device) for index in band]
        result[variable] = apply_component_affine(
            sources,
            fitted["weight"],
            x_mean=fitted["x_mean"],
            y_mean=fitted["y_mean"],
            compute_dtype=fitted["weight"].dtype,
        )
    return result


def _metric_accumulator() -> dict[str, float]:
    return {"error": 0.0, "reference": 0.0, "dot": 0.0, "candidate": 0.0}


def _update_metric(accumulator: dict[str, float], prediction: Any, target: Any) -> None:
    prediction = prediction.double()
    target = target.double()
    delta = prediction - target
    accumulator["error"] += float(delta.square().sum().item())
    accumulator["reference"] += float(target.square().sum().item())
    accumulator["dot"] += float((prediction * target).sum().item())
    accumulator["candidate"] += float(prediction.square().sum().item())


def _finish_metric(accumulator: dict[str, float]) -> dict[str, float]:
    import math

    return {
        "nrmse": math.sqrt(
            accumulator["error"] / max(accumulator["reference"], 1e-30)
        ),
        "cosine": accumulator["dot"]
        / max(
            math.sqrt(accumulator["reference"] * accumulator["candidate"]),
            1e-30,
        ),
        "squared_error": accumulator["error"],
        "reference_energy": accumulator["reference"],
    }


def evaluate_layer(
    args: Any, payload: dict[str, Any], target_layer: int
) -> dict[str, Any]:
    import torch

    device = torch.device(args.device)
    maps = _fit_maps(args, payload, target_layer)
    split = document_ranges(
        args.train_documents, args.selection_documents, args.test_documents
    )["test"]
    state_metric = _metric_accumulator()
    output_metric = _metric_accumulator()
    component_metrics = {name: _metric_accumulator() for name in VARIABLES}
    with torch.inference_mode():
        for document in split:
            mapped = _mapped_document(payload, document, target_layer, maps, device)
            native = {
                name: payload["rows"][document]["target"][target_layer][name].to(device)
                for name in VARIABLES
            }
            mapped_output, mapped_state = replay_gated_delta_rule(
                mapped["q"],
                mapped["k"],
                mapped["v"],
                mapped["g"],
                mapped["beta"],
            )
            native_output, native_state = replay_gated_delta_rule(
                native["q"],
                native["k"],
                native["v"],
                native["g"],
                native["beta"],
            )
            _update_metric(state_metric, mapped_state, native_state)
            _update_metric(output_metric, mapped_output, native_output)
            for variable in VARIABLES:
                _update_metric(component_metrics[variable], mapped[variable], native[variable])
    return {
        "target_layer": target_layer,
        "source_layers": list(payload["source_layers"][target_layer]),
        "chosen_alpha": {name: fitted["alpha"] for name, fitted in maps.items()},
        "components": {
            name: _finish_metric(metric) for name, metric in component_metrics.items()
        },
        "replayed_state": _finish_metric(state_metric),
        "replayed_output": _finish_metric(output_metric),
    }


def main() -> int:
    args = component_parser().parse_args()
    if args.mlp or args.include_output_gate:
        raise ValueError("replay diagnostic supports affine recurrence variables only")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    payload = capture_all(args)
    layers = []
    for target_layer in payload["selected_targets"]:
        result = evaluate_layer(args, payload, int(target_layer))
        layers.append(result)
        log(
            "replay_complete",
            target_layer=int(target_layer),
            state_nrmse=round(result["replayed_state"]["nrmse"], 6),
            output_nrmse=round(result["replayed_output"]["nrmse"], 6),
        )
    summary = {
        "schema": SCHEMA,
        "models": {"source": "qwen35-9B", "target": "qwen38-27B"},
        "settings": vars(args) | {"output": str(args.output)},
        "token_ids_sha256": payload["token_ids_sha256"],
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
