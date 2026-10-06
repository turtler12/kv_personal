"""Plot an accepted direct Qwen-to-Granite layer diagnostic result.

The input directory must contain ``result.json`` and its sibling
``FROZEN-MAPPINGS.json``.  This script visualizes metadata only; it does not
read source captures, model weights, or any tensor artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Never

RESULT_SCHEMA = "qwen-granite-layer-correspondence-result/v1"
EDGE = "qwen3_to_granite"
PRIMARY = "primary_monotone"
BASELINE = [round(target * 35 / 39) for target in range(40)]


class PlotContractError(ValueError):
    """The supplied metadata does not match the frozen plotting contract."""


def fail(message: str) -> Never:
    raise PlotContractError(message)


def load_object(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PlotContractError(f"cannot decode metadata: {path}") from exc
    if not isinstance(value, dict):
        fail(f"metadata must be a JSON object: {path}")
    return value, raw


def finite_series(value: Any, label: str) -> list[float | None]:
    if not isinstance(value, list) or len(value) != 40:
        fail(f"{label} must contain 40 target-layer values")
    result: list[float | None] = []
    for item in value:
        if item is None:
            result.append(None)
        elif isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            fail(f"{label} contains a nonfinite or nonnumeric value")
        else:
            result.append(float(item))
    return result


def layer_map(value: Any, label: str) -> list[int]:
    if (not isinstance(value, dict) or value.get("source_layers") != 36
            or value.get("target_layers") != 40):
        fail(f"{label} geometry changed")
    mapping = value.get("source_by_target")
    if (not isinstance(mapping, list) or len(mapping) != 40
            or any(isinstance(item, bool) or not isinstance(item, int)
                   or not 0 <= item < 36 for item in mapping)):
        fail(f"{label} source-layer map changed")
    return mapping


def validate(result_path: Path) -> dict[str, Any]:
    result, _ = load_object(result_path)
    frozen_path = result_path.with_name("FROZEN-MAPPINGS.json")
    frozen, frozen_raw = load_object(frozen_path)
    if (result.get("schema") != RESULT_SCHEMA or result.get("edge") != EDGE
            or result.get("primary") != PRIMARY
            or result.get("frozen_mappings_sha256") != hashlib.sha256(frozen_raw).hexdigest()
            or frozen.get("depth_baseline") != BASELINE
            or frozen.get("validation_not_read") is not True):
        fail("result/frozen-map identity binding changed")
    frozen_maps = frozen.get("mappings")
    comparisons = result.get("comparisons")
    if (not isinstance(frozen_maps, dict) or not isinstance(comparisons, dict)
            or PRIMARY not in frozen_maps or PRIMARY not in comparisons):
        fail("primary monotone mapping is missing")
    comparison = comparisons[PRIMARY]
    if not isinstance(comparison, dict) or comparison.get("mapping") != frozen_maps[PRIMARY]:
        fail("result primary mapping differs from frozen mapping")
    selected_map = layer_map(frozen_maps[PRIMARY], "primary monotone")
    depth_map = layer_map(result.get("baseline"), "normalized-depth baseline")
    if depth_map != BASELINE:
        fail("normalized-depth baseline changed")

    channels: dict[str, dict[str, Any]] = {}
    for channel in ("k", "v"):
        section = comparison.get(channel)
        if not isinstance(section, dict):
            fail(f"primary {channel.upper()} comparison is missing")
        selected = finite_series(section.get("mapped_per_layer_r2"), f"{channel} selected R²")
        depth = finite_series(section.get("depth_per_layer_r2"), f"{channel} depth R²")
        informative = section.get("informative_target_layers")
        undefined = section.get("undefined_target_layers")
        if (not isinstance(informative, list) or not isinstance(undefined, list)
                or sorted(informative + undefined) != list(range(40))
                or set(informative) & set(undefined)):
            fail(f"{channel} support-mask summary changed")
        for target in range(40):
            supported = target in informative
            if supported != (selected[target] is not None and depth[target] is not None):
                fail(f"{channel} R² values disagree with the support mask")
        channels[channel] = {"selected": selected, "depth": depth,
                             "informative": informative, "undefined": undefined}
    return {"result": result, "frozen": frozen, "selected_map": selected_map,
            "depth_map": depth_map, "channels": channels}


def render(validated: dict[str, Any], output_prefix: Path) -> tuple[Path, Path]:
    import matplotlib.pyplot as plt

    targets = list(range(40))
    figure, axes = plt.subplots(3, 1, figsize=(9.0, 10.5), sharex=True,
                                gridspec_kw={"height_ratios": (0.9, 1.0, 1.0)})
    map_axis, key_axis, value_axis = axes
    map_axis.step(targets, validated["selected_map"], where="mid", linewidth=2.0,
                  color="#1f77b4", label="Primary monotone selected map")
    map_axis.step(targets, validated["depth_map"], where="mid", linewidth=1.6,
                  color="#555555", linestyle="--", label="Normalized-depth baseline")
    map_axis.set_ylabel("Qwen source layer")
    map_axis.set_ylim(-0.75, 35.75)
    map_axis.legend(loc="upper left", frameon=False, ncols=2)
    map_axis.grid(alpha=0.22)

    for axis, channel, title in ((key_axis, "k", "Held-out key representation R²"),
                                 (value_axis, "v", "Held-out value representation R²")):
        evidence = validated["channels"][channel]
        axis.plot(targets, evidence["selected"], marker="o", markersize=3.2,
                  linewidth=1.7, color="#1f77b4", label="Selected source layer")
        axis.plot(targets, evidence["depth"], marker=".", markersize=3.0,
                  linewidth=1.4, color="#555555", linestyle="--",
                  label="Normalized-depth source layer")
        for target in evidence["undefined"]:
            axis.axvspan(target - 0.45, target + 0.45, color="#bbbbbb", alpha=0.18,
                         linewidth=0)
        axis.set_ylabel("Centered kernel-ridge R²")
        axis.set_title(title, loc="left", fontsize=10.5)
        axis.grid(alpha=0.22)
        axis.axhline(0.0, color="#888888", linewidth=0.8)
    key_axis.legend(loc="best", frameon=False, ncols=2)
    value_axis.set_xlabel("Granite target layer")
    value_axis.set_xlim(-0.5, 39.5)
    value_axis.set_xticks(range(0, 40, 4))

    figure.suptitle("Direct Qwen→Granite layer-correspondence diagnostic", fontsize=14)
    figure.text(0.5, 0.962,
                "64 outer cases from previously exposed TRAIN; representation diagnostic only",
                ha="center", va="top", fontsize=9.5)
    figure.text(0.5, 0.012,
                "No answer-quality, global-optimality, route-qualification, or promotion claim.",
                ha="center", va="bottom", fontsize=8.5, color="#444444")
    figure.tight_layout(rect=(0.04, 0.035, 0.99, 0.945))

    png = output_prefix.with_suffix(".png")
    pdf = output_prefix.with_suffix(".pdf")
    png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png, dpi=240, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return png, pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path,
                        help="accepted metadata result.json (FROZEN-MAPPINGS.json must be adjacent)")
    parser.add_argument("--output-prefix", type=Path,
                        help="output path without extension; defaults beside result.json")
    parser.add_argument("--check-only", action="store_true",
                        help="validate schema and bindings without importing matplotlib or rendering")
    args = parser.parse_args()
    validated = validate(args.result)
    if args.check_only:
        print(json.dumps({"validated": True, "schema": RESULT_SCHEMA, "edge": EDGE,
                          "target_layers": 40, "source_layers": 36}, sort_keys=True))
        return
    prefix = args.output_prefix or args.result.with_name("layer-correspondence-diagnostic")
    png, pdf = render(validated, prefix)
    print(json.dumps({"validated": True, "png": str(png), "pdf": str(pdf)}, sort_keys=True))


if __name__ == "__main__":
    main()
