"""Combine the three cache-semantics endpoint contrasts in one shared token space.

This module consumes independent ``cache_semantics_probe`` JSON documents for
``native-identity``, ``identity-final``, and ``native-final``.  It validates the
factorial endpoints, intersects target token IDs separately for every shared
item, and decomposes the full native-to-final logit change into its two stages.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_EPS = 1e-12
_ENDPOINTS = {
    "native-identity": ("receiver-native", "identity-stage-1"),
    "identity-final": ("identity-stage-1", "final-learned-stage-2"),
    "native-final": ("receiver-native", "final-learned-stage-2"),
}


def _condition(item: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    matches = [row for row in item["conditions"] if row.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"item {item.get('item_id')!r} must have exactly one {name!r} condition")
    return matches[0]


def _logits(condition: Mapping[str, Any]) -> dict[int, float]:
    ids = [int(value) for value in condition["target_token_ids"]]
    values = [float(value) for value in condition["target_logits"]]
    if len(ids) != len(values) or len(ids) != len(set(ids)):
        raise ValueError(f"condition {condition.get('name')!r} has malformed target logits")
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"condition {condition.get('name')!r} has non-finite target logits")
    return dict(zip(ids, values, strict=True))


def _texts(condition: Mapping[str, Any]) -> dict[int, str]:
    ids = [int(value) for value in condition["target_token_ids"]]
    texts = [str(value) for value in condition.get("target_token_texts", [])]
    return dict(zip(ids, texts, strict=True)) if len(ids) == len(texts) else {}


def _items(scan: Mapping[str, Any], selection: str) -> dict[str, Mapping[str, Any]]:
    expected = _ENDPOINTS[selection]
    actual = (scan.get("native_endpoint"), scan.get("mapped_endpoint"))
    if scan.get("endpoint_selection") != selection or actual != expected:
        raise ValueError(
            f"{selection} scan has endpoint_selection={scan.get('endpoint_selection')!r} and labels {actual!r}; "
            f"expected {selection!r} and {expected!r}"
        )
    rows = {str(item["item_id"]): item for item in scan["items"]}
    if len(rows) != len(scan["items"]):
        raise ValueError(f"{selection} scan has duplicate item IDs")
    return rows


def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > _EPS else None


def _projection(vector: np.ndarray, full: np.ndarray) -> float | None:
    denominator = float(np.dot(full, full))
    return float(np.dot(vector, full) / denominator) if denominator > _EPS else None


def _assert_agree(label: str, left: np.ndarray, right: np.ndarray, *, atol: float) -> None:
    if not np.allclose(left, right, rtol=0.0, atol=atol):
        difference = float(np.max(np.abs(left - right)))
        raise ValueError(f"{label} endpoints disagree (maximum absolute difference {difference:.17g}, atol {atol:g})")


def analyze_stage_factorial(
    scans: Mapping[str, Mapping[str, Any]],
    *,
    margins: Mapping[str, tuple[int, Sequence[int]]] | None = None,
    agreement_atol: float = 0.0,
) -> dict[str, Any]:
    """Analyze all shared items in three endpoint-contrast scan documents.

    A semantic margin is ``positive_logit - max(negative_logits)``.  Every
    referenced margin token must occur in the exact per-item shared token set.
    """
    if set(scans) != set(_ENDPOINTS):
        raise ValueError(f"scans must contain exactly {sorted(_ENDPOINTS)}")
    if not math.isfinite(agreement_atol) or agreement_atol < 0:
        raise ValueError("agreement_atol must be finite and non-negative")
    margin_specs = dict(margins or {})
    for name, (positive, negatives) in margin_specs.items():
        if not name or not negatives or int(positive) in {int(value) for value in negatives}:
            raise ValueError(f"invalid semantic margin {name!r}")

    indexed = {selection: _items(scans[selection], selection) for selection in _ENDPOINTS}
    shared_items = sorted(set.intersection(*(set(rows) for rows in indexed.values())))
    if not shared_items:
        raise ValueError("the three scans have no shared item IDs")

    item_rows: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    margin_rows: list[dict[str, Any]] = []
    for item_id in shared_items:
        ni = indexed["native-identity"][item_id]
        identity_final = indexed["identity-final"][item_id]
        nf = indexed["native-final"][item_id]
        endpoints = {
            "ni_native": _condition(ni, "native"),
            "ni_identity": _condition(ni, "mapped"),
            "if_identity": _condition(identity_final, "native"),
            "if_final": _condition(identity_final, "mapped"),
            "nf_native": _condition(nf, "native"),
            "nf_final": _condition(nf, "mapped"),
        }
        logit_maps = {name: _logits(row) for name, row in endpoints.items()}
        target_ids = sorted(set.intersection(*(set(values) for values in logit_maps.values())))
        if not target_ids:
            raise ValueError(f"item {item_id!r} has no target token IDs shared by all three scans")
        vectors = {
            name: np.asarray([values[token_id] for token_id in target_ids], dtype=np.float64)
            for name, values in logit_maps.items()
        }
        _assert_agree(f"item {item_id!r} identity", vectors["ni_identity"], vectors["if_identity"], atol=agreement_atol)
        _assert_agree(f"item {item_id!r} native", vectors["ni_native"], vectors["nf_native"], atol=agreement_atol)
        _assert_agree(f"item {item_id!r} final", vectors["if_final"], vectors["nf_final"], atol=agreement_atol)

        native = vectors["nf_native"]
        identity = vectors["if_identity"]
        final = vectors["nf_final"]
        stage1, stage2, full = identity - native, final - identity, final - native
        full_sq = float(np.dot(full, full))
        stage1_projection = _projection(stage1, full)
        stage2_projection = _projection(stage2, full)
        item_rows.append({
            "item_id": item_id,
            "shared_target_token_count": len(target_ids),
            "shared_target_token_ids": target_ids,
            "stage1_norm": float(np.linalg.norm(stage1)),
            "stage2_norm": float(np.linalg.norm(stage2)),
            "full_norm": float(np.linalg.norm(full)),
            "stage1_projection_fraction_on_full": stage1_projection,
            "stage2_projection_fraction_on_full": stage2_projection,
            "stage1_cosine_with_full": _cosine(stage1, full),
            "stage2_cosine_with_full": _cosine(stage2, full),
            "stage1_stage2_cosine": _cosine(stage1, stage2),
            "projection_fraction_sum": (
                stage1_projection + stage2_projection
                if stage1_projection is not None and stage2_projection is not None
                else None
            ),
            "degenerate_full_change": full_sq <= _EPS,
        })

        text_maps = [_texts(row) for row in endpoints.values()]
        for index, token_id in enumerate(target_ids):
            labels = {values[token_id] for values in text_maps if token_id in values}
            if len(labels) > 1:
                raise ValueError(f"item {item_id!r} token {token_id} has conflicting target token texts: {sorted(labels)!r}")
            token_rows.append({
                "item_id": item_id,
                "token_id": token_id,
                "token_text": next(iter(labels), None),
                "native_logit": float(native[index]),
                "identity_stage1_logit": float(identity[index]),
                "final_stage2_logit": float(final[index]),
                "stage1_delta": float(stage1[index]),
                "stage2_delta": float(stage2[index]),
                "full_delta": float(full[index]),
                "stage1_projection_contribution": float(stage1[index] * full[index] / full_sq) if full_sq > _EPS else None,
                "stage2_projection_contribution": float(stage2[index] * full[index] / full_sq) if full_sq > _EPS else None,
                "full_squared_norm_fraction": float(full[index] ** 2 / full_sq) if full_sq > _EPS else None,
            })

        positions = {token_id: index for index, token_id in enumerate(target_ids)}
        for margin_name, (positive_id, negative_ids_raw) in sorted(margin_specs.items()):
            positive_id = int(positive_id)
            negative_ids = [int(value) for value in negative_ids_raw]
            missing = sorted({positive_id, *negative_ids} - positions.keys())
            if missing:
                raise ValueError(f"item {item_id!r} margin {margin_name!r} uses non-shared target token IDs {missing}")
            values = {}
            for endpoint_name, vector in (("native", native), ("identity_stage1", identity), ("final_stage2", final)):
                values[endpoint_name] = float(
                    vector[positions[positive_id]] - max(vector[positions[token_id]] for token_id in negative_ids)
                )
            margin_rows.append({
                "item_id": item_id,
                "margin": margin_name,
                "positive_token_id": positive_id,
                "negative_token_ids": negative_ids,
                **values,
                "stage1_change": values["identity_stage1"] - values["native"],
                "stage2_change": values["final_stage2"] - values["identity_stage1"],
                "full_change": values["final_stage2"] - values["native"],
            })

    return {
        "schema_version": "1.0",
        "shared_item_ids": shared_items,
        "agreement_atol": agreement_atol,
        "items": item_rows,
        "token_contributions": token_rows,
        "semantic_margins": margin_rows,
    }


def _format(value: Any) -> str:
    return "n/a" if value is None else f"{value:.6g}"


def render_markdown(analysis: Mapping[str, Any]) -> str:
    """Render a concise human-readable stage decomposition."""
    lines = ["# Stage-factorial cache semantics", ""]
    for row in analysis["items"]:
        lines.extend([
            f"## `{row['item_id']}`",
            "",
            f"Shared target tokens: **{row['shared_target_token_count']}**.",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Stage 1 norm | {_format(row['stage1_norm'])} |",
            f"| Stage 2 norm | {_format(row['stage2_norm'])} |",
            f"| Full norm | {_format(row['full_norm'])} |",
            f"| Stage 1 projection on full | {_format(row['stage1_projection_fraction_on_full'])} |",
            f"| Stage 2 projection on full | {_format(row['stage2_projection_fraction_on_full'])} |",
            f"| Stage 1 cosine with full | {_format(row['stage1_cosine_with_full'])} |",
            f"| Stage 2 cosine with full | {_format(row['stage2_cosine_with_full'])} |",
            f"| Stage 1-stage 2 cosine | {_format(row['stage1_stage2_cosine'])} |",
            "",
        ])
        margins = [margin for margin in analysis["semantic_margins"] if margin["item_id"] == row["item_id"]]
        if margins:
            lines.extend(["| Semantic margin | Native | Identity stage 1 | Final stage 2 |", "|---|---:|---:|---:|"])
            lines.extend(
                f"| {margin['margin']} | {_format(margin['native'])} | {_format(margin['identity_stage1'])} | "
                f"{_format(margin['final_stage2'])} |"
                for margin in margins
            )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})


def write_analysis(analysis: Mapping[str, Any], output_dir: Path) -> None:
    """Write the JSON, CSV tables, and concise Markdown artifact set."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / "items.csv", analysis["items"])
    _write_csv(output_dir / "token_contributions.csv", analysis["token_contributions"])
    _write_csv(output_dir / "semantic_margins.csv", analysis["semantic_margins"])
    (output_dir / "findings.md").write_text(render_markdown(analysis), encoding="utf-8")


def _parse_margin(value: str) -> tuple[str, tuple[int, list[int]]]:
    try:
        name, token_spec = value.split("=", 1)
        positive_raw, negatives_raw = token_spec.split(":", 1)
        negatives = [int(token_id) for token_id in negatives_raw.split(",") if token_id]
        if not name or not negatives:
            raise ValueError
        return name, (int(positive_raw), negatives)
    except ValueError:
        raise argparse.ArgumentTypeError("margin must be NAME=POSITIVE_ID:NEGATIVE_ID[,NEGATIVE_ID...]") from None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-identity", type=Path, required=True, help="native-identity probe JSON")
    parser.add_argument("--identity-final", type=Path, required=True, help="identity-final probe JSON")
    parser.add_argument("--native-final", type=Path, required=True, help="native-final probe JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--margin", action="append", default=[], type=_parse_margin, metavar="NAME=POS:NEG[,NEG...]",
        help="semantic logit margin; may be repeated",
    )
    parser.add_argument("--agreement-atol", type=float, default=0.0, help="absolute tolerance for repeated endpoints")
    args = parser.parse_args(argv)
    try:
        margins = dict(args.margin)
        if len(margins) != len(args.margin):
            raise ValueError("semantic margin names must be unique")
        paths = {
            "native-identity": args.native_identity,
            "identity-final": args.identity_final,
            "native-final": args.native_final,
        }
        scans = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
        write_analysis(
            analyze_stage_factorial(scans, margins=margins, agreement_atol=args.agreement_atol), args.output_dir
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
