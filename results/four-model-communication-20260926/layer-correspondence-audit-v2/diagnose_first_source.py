"""CPU-only scalar diagnostic for the frozen v1 first H100 source capture."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _scalar(value: Any) -> float:
    return float(value.detach().cpu().item())


def layer_statistics(value: Any, torch: Any) -> list[dict[str, Any]]:
    """Return scalar per-layer variation and centered-Gram diagnostics."""

    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 3
        or min(value.shape) <= 0
        or not value.is_floating_point()
    ):
        raise ValueError("diagnostic value must be a nonempty rank-3 floating tensor")
    rows: list[dict[str, Any]] = []
    for index in range(value.shape[0]):
        layer = value[index]
        finite = bool(torch.isfinite(layer).all())
        row: dict[str, Any] = {"layer": index, "finite": finite}
        if not finite:
            row.update({"minimum": None, "maximum": None, "centered_energy_float64": None,
                        "centered_gram_norm_float32_path": None,
                        "centered_gram_norm_float64_reference": None})
            rows.append(row)
            continue
        layer64 = layer.to(dtype=torch.float64)
        centered64 = layer64 - layer64.mean(dim=0, keepdim=True)
        gram64 = centered64 @ centered64.T
        gram32 = layer.to(dtype=torch.float32)
        gram32 = gram32 - gram32.mean(dim=0, keepdim=True)
        gram32 = (gram32 @ gram32.T).to(dtype=torch.float64)
        gram32 = (gram32 - gram32.mean(dim=0, keepdim=True)
                  - gram32.mean(dim=1, keepdim=True) + gram32.mean())
        row.update({
            "minimum": _scalar(layer64.min()),
            "maximum": _scalar(layer64.max()),
            "centered_energy_float64": _scalar(centered64.square().sum()),
            "centered_gram_norm_float32_path": _scalar(torch.linalg.vector_norm(gram32)),
            "centered_gram_norm_float64_reference": _scalar(torch.linalg.vector_norm(gram64)),
        })
        rows.append(row)
    return rows


def alignment_statistics(weights: Any, torch: Any) -> dict[str, Any]:
    if not isinstance(weights, torch.Tensor) or weights.ndim != 2:
        raise ValueError("alignment weights must be a matrix")
    weights64 = weights.to(dtype=torch.float64)
    mass = weights64.sum(dim=1)
    absolute_mass = weights64.abs().sum(dim=1)
    nonzero = torch.count_nonzero(weights64, dim=1)
    return {
        "shape": list(weights.shape),
        "finite": bool(torch.isfinite(weights64).all()),
        "row_mass_minimum": _scalar(mass.min()),
        "row_mass_maximum": _scalar(mass.max()),
        "row_absolute_mass_minimum": _scalar(absolute_mass.min()),
        "row_absolute_mass_maximum": _scalar(absolute_mass.max()),
        "row_nonzero_minimum": int(nonzero.min().item()),
        "row_nonzero_maximum": int(nonzero.max().item()),
        "zero_mass_rows": int(torch.count_nonzero(mass == 0).item()),
    }


def geometry_summary(value: dict[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema_version": value.get("schema_version"),
        "token_count": value.get("token_count"),
        "character_count": value.get("character_count"),
        "region_count": value.get("region_count"),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def diagnose(cases_path: Path, v1_code: Path, torch: Any) -> dict[str, Any]:
    payload = json.loads(cases_path.read_text())
    edge = payload["edges"]["phi3_to_granite"]
    case = edge["cases"][0]
    capture_binding = case["capture"]["file"]
    capture_path = Path(capture_binding["path"])
    if capture_path.is_symlink() or not capture_path.is_file():
        raise ValueError("bound source capture is not a regular file")
    if capture_path.stat().st_size != capture_binding["bytes"]:
        raise ValueError("source capture byte count changed")
    actual_sha = digest(capture_path)
    if actual_sha != capture_binding["sha256"]:
        raise ValueError("source capture hash changed")

    sys.path.insert(0, str(v1_code))
    try:
        import mesh_rendering  # type: ignore[import-not-found]
    finally:
        sys.path.pop(0)
    saved = torch.load(capture_path, map_location="cpu", weights_only=True)
    if (
        saved.get("case_id") != case["case_id"]
        or saved.get("article_sha256") != case["article_sha256"]
        or saved.get("source_geometry") != case["source_render"]["geometry"]
    ):
        raise ValueError("source capture identity changed")
    source = saved.get("source")
    if not isinstance(source, torch.Tensor) or list(source.shape) != case["capture"]["shape"]:
        raise ValueError("source capture tensor geometry changed")
    if source.shape[-1] % 2:
        raise ValueError("source K/V width is not even")
    plan = mesh_rendering.alignment_plan(
        saved["source_geometry"], case["target_render"]["geometry"]
    )
    weights = plan.to_dense()[case["cka_positions"]].to(dtype=torch.float32)
    source32 = source.to(dtype=torch.float32)
    aligned = torch.matmul(weights.unsqueeze(0), source32)
    raw_key, _raw_value = source32.chunk(2, dim=-1)
    aligned_key, _aligned_value = aligned.chunk(2, dim=-1)
    result = {
        "schema": "layer-correspondence-source-numerics-diagnostic/v1",
        "case_id": case["case_id"],
        "article_sha256": case["article_sha256"],
        "audit_split": case["audit_split"],
        "capture": {"path": str(capture_path), "bytes": capture_path.stat().st_size,
                    "sha256": actual_sha},
        "source_geometry": geometry_summary(saved["source_geometry"]),
        "target_geometry": geometry_summary(case["target_render"]["geometry"]),
        "cka_positions": case["cka_positions"],
        "alignment": alignment_statistics(weights, torch),
        "raw_key": layer_statistics(raw_key, torch),
        "aligned_key": layer_statistics(aligned_key, torch),
        **FLAGS,
    }
    del aligned, source32, source, saved
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--v1-code", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("diagnostic output already exists")
    import torch

    result = diagnose(args.cases, args.v1_code, torch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": digest(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
