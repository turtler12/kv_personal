#!/usr/bin/env python3
"""Materialize one checksum-pinned, complete exact arm per frozen benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from campaigns.qwen38_flagship_hillclimb_20261122.competitor_gap_gate import (
    DEFAULT_TARGETS,
    GateError,
    compare,
)

MANIFEST_FORMAT = "qwen38-benchmark-routing-manifest-v1"
PROVENANCE_FORMAT = "qwen38-benchmark-routing-provenance-v1"
SCORECARD_FORMAT = "qwen38-source-scorecard-v1"
DEFAULT_MANIFEST = Path(__file__).with_name("BENCHMARK_ROUTING_MANIFEST_20261124.json")
_ALLOWED_TOP = {"format", "envelope", "routes"}
_ALLOWED_ROUTE = {
    "eval_id", "source_kind", "arm", "root", "path", "sha256", "score",
    "total", "physical_eval_id", "result_key", "score_rowlog", "artifacts",
    "row_count", "item_population_sha256", "item_schema_sha256",
}


class RoutingError(ValueError):
    """The routing manifest or a pinned source is unsafe or inconsistent."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise RoutingError(f"{label} must be a regular non-symlink file: {path}")


def _load(path: Path, label: str) -> Mapping[str, Any]:
    _regular(path, label)
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RoutingError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise RoutingError(f"{label} must be a JSON object")
    return value


def _safe_relative(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise RoutingError(f"{where} must be a non-empty relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value:
        raise RoutingError(f"{where} is unsafe: {value!r}")
    return value


def _digest(value: Any, where: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise RoutingError(f"{where} must be a lowercase SHA-256")
    return value


def _canonical(data: Any) -> bytes:
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


def _target_ids() -> tuple[str, ...]:
    targets = _load(DEFAULT_TARGETS, "frozen targets").get("targets")
    if not isinstance(targets, Mapping):
        raise RoutingError("frozen targets.targets must be an object")
    return tuple(targets)


def _validate_jsonl(path: Path, route: Mapping[str, Any]) -> tuple[int, str, str]:
    ids: list[str] = []
    schema: tuple[str, ...] | None = None
    header: Mapping[str, Any] | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RoutingError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, Mapping):
                raise RoutingError(f"JSONL row must be an object at {path}:{line_number}")
            if line_number == 1:
                if set(row) != {"header"} or not isinstance(row["header"], Mapping):
                    raise RoutingError(f"first JSONL row must contain only header: {path}")
                header = row["header"]
                continue
            if "id" not in row or not isinstance(row["id"], str) or not row["id"]:
                raise RoutingError(f"item row lacks a string id at {path}:{line_number}")
            row_schema = tuple(row.keys())
            if schema is None:
                schema = row_schema
            elif row_schema != schema:
                raise RoutingError(f"item schema drift at {path}:{line_number}")
            ids.append(row["id"])
    if header is None or schema is None:
        raise RoutingError(f"result JSONL has no items: {path}")
    if header.get("result_key") != route["result_key"]:
        raise RoutingError(f"result_key mismatch in header: {path}")
    if header.get("eval_id") != route["physical_eval_id"]:
        raise RoutingError(f"physical eval_id mismatch in header: {path}")
    if header.get("arm_label") != route["arm"]:
        raise RoutingError(f"arm mismatch in header: {path}")
    if not ids:
        raise RoutingError(f"result JSONL has no item rows for {route['eval_id']}")
    population = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    schema_digest = hashlib.sha256(("\n".join(schema) + "\n").encode()).hexdigest()
    return len(ids), population, schema_digest


def validate_manifest(manifest_path: Path) -> tuple[Mapping[str, Any], list[dict[str, Any]]]:
    manifest = _load(manifest_path, "routing manifest")
    if set(manifest) != _ALLOWED_TOP or manifest.get("format") != MANIFEST_FORMAT:
        raise RoutingError(f"manifest must use {MANIFEST_FORMAT} with exactly {sorted(_ALLOWED_TOP)}")
    # Item-level selectors are forbidden everywhere, including forward-looking extensions.
    forbidden = {"item_routes", "items", "selector", "oracle", "per_item", "item_ids"}
    if forbidden.intersection(manifest):
        raise RoutingError("item-level oracle routing is forbidden")
    envelope = manifest.get("envelope")
    if not isinstance(envelope, Mapping) or set(envelope) != {"path", "sha256"}:
        raise RoutingError("manifest.envelope must contain exactly path and sha256")
    envelope_path = manifest_path.parent / _safe_relative(envelope["path"], "envelope.path")
    _regular(envelope_path, "envelope")
    expected_envelope_sha = _digest(envelope["sha256"], "envelope.sha256")
    if _sha256(envelope_path) != expected_envelope_sha:
        raise RoutingError("source envelope checksum mismatch")
    envelope_doc = _load(envelope_path, "source envelope")

    routes = manifest.get("routes")
    if not isinstance(routes, list):
        raise RoutingError("manifest.routes must be an array")
    target_ids = _target_ids()
    route_ids = tuple(route.get("eval_id") for route in routes if isinstance(route, Mapping))
    if route_ids != target_ids or len(set(route_ids)) != len(route_ids):
        raise RoutingError("routes must select exactly one route for each frozen benchmark in target order")

    candidates = envelope_doc.get("candidates")
    if not isinstance(candidates, list):
        raise RoutingError("source envelope candidates must be an array")
    verified: list[dict[str, Any]] = []
    for index, raw in enumerate(routes):
        where = f"routes[{index}]"
        if not isinstance(raw, Mapping) or set(raw) != _ALLOWED_ROUTE:
            raise RoutingError(f"{where} has unsupported or missing fields")
        route = dict(raw)
        if route["source_kind"] not in {"envelope_candidate", "explicit_substitution"}:
            raise RoutingError(f"{where}.source_kind is unsupported")
        for key in ("eval_id", "arm", "root", "result_key", "physical_eval_id"):
            if not isinstance(route[key], str) or not route[key]:
                raise RoutingError(f"{where}.{key} must be a non-empty string")
        relpath = _safe_relative(route["path"], f"{where}.path")
        expected_sha = _digest(route["sha256"], f"{where}.sha256")
        if not isinstance(route["total"], int) or route["total"] <= 0:
            raise RoutingError(f"{where}.total must be a positive integer")
        if not isinstance(route["row_count"], int) or route["row_count"] <= 0:
            raise RoutingError(f"{where}.row_count must be a positive integer")
        _digest(route["item_population_sha256"], f"{where}.item_population_sha256")
        _digest(route["item_schema_sha256"], f"{where}.item_schema_sha256")
        if not isinstance(route["score"], str) or not route["score"]:
            raise RoutingError(f"{where}.score must be an exact decimal string")
        artifacts = route["artifacts"]
        if not isinstance(artifacts, list) or not artifacts:
            raise RoutingError(f"{where}.artifacts must be non-empty")
        artifact_map: dict[str, str] = {}
        for n, artifact in enumerate(artifacts):
            if not isinstance(artifact, Mapping) or set(artifact) != {"path", "sha256"}:
                raise RoutingError(f"{where}.artifacts[{n}] must contain exactly path and sha256")
            apath = _safe_relative(artifact["path"], f"{where}.artifacts[{n}].path")
            if apath in artifact_map:
                raise RoutingError(f"duplicate artifact path in {where}: {apath}")
            artifact_map[apath] = _digest(artifact["sha256"], f"{where}.artifacts[{n}].sha256")
        if artifact_map.get(relpath) != expected_sha:
            raise RoutingError(f"{where} primary path/checksum must appear in artifacts")
        score_rowlog = route["score_rowlog"]
        if score_rowlog is not None and _safe_relative(score_rowlog, f"{where}.score_rowlog") not in artifact_map:
            raise RoutingError(f"{where}.score_rowlog must be pinned in artifacts")

        if route["source_kind"] == "envelope_candidate":
            matches = [c for c in candidates if isinstance(c, Mapping) and all(c.get(k) == route[k] for k in
                       ("eval_id", "physical_eval_id", "arm", "root", "path", "result_key", "score", "total"))]
            if len(matches) != 1 or matches[0].get("complete") is not True or matches[0].get("present") != route["total"] or matches[0].get("scored") != route["total"]:
                raise RoutingError(f"{where} is not one complete exact envelope candidate")
            pinned = {a.get("path"): a.get("sha256") for a in matches[0].get("artifact_sha256", []) if isinstance(a, Mapping)}
            if pinned != artifact_map:
                raise RoutingError(f"{where} artifact pins differ from source envelope")

        root = Path(route["root"])
        if not root.is_absolute() or root.is_symlink() or not root.is_dir():
            raise RoutingError(f"{where}.root must be an existing absolute non-symlink directory")
        for apath, digest in artifact_map.items():
            source = root / apath
            _regular(source, f"{where} artifact")
            if _sha256(source) != digest:
                raise RoutingError(f"source checksum mismatch: {source}")
        count, population, schema_digest = _validate_jsonl(root / relpath, route)
        if count != route["row_count"] or population != route["item_population_sha256"] or schema_digest != route["item_schema_sha256"]:
            raise RoutingError(f"pinned item population or schema mismatch for {route['eval_id']}")
        verified.append(route)
    return manifest, verified


def materialize(manifest_path: Path, output: Path) -> tuple[Path, Path]:
    if output.exists() or output.is_symlink():
        raise RoutingError(f"refusing to replace output: {output}")
    manifest, routes = validate_manifest(manifest_path)
    staging = output.with_name(f".{output.name}.staging-{os.getpid()}")
    if staging.exists():
        raise RoutingError(f"staging path already exists: {staging}")
    try:
        staging.mkdir(parents=True)
        provenance_routes: list[dict[str, Any]] = []
        scores: dict[str, Any] = {}
        for route in routes:
            destination = staging / "arms" / route["eval_id"]
            destination.mkdir(parents=True)
            copied: list[dict[str, Any]] = []
            for artifact in route["artifacts"]:
                source = Path(route["root"]) / artifact["path"]
                target = destination / PurePosixPath(artifact["path"]).name
                shutil.copyfile(source, target, follow_symlinks=False)
                if _sha256(target) != artifact["sha256"]:
                    raise RoutingError(f"post-copy checksum mismatch: {target}")
                copied.append({"path": str(target.relative_to(staging)), "sha256": artifact["sha256"]})
            scores[route["eval_id"]] = {"score": route["score"]}
            provenance_routes.append({
                "eval_id": route["eval_id"], "arm": route["arm"], "source_kind": route["source_kind"],
                "source_root": route["root"], "source_path": route["path"], "source_sha256": route["sha256"],
                "result_key": route["result_key"], "physical_eval_id": route["physical_eval_id"],
                "item_count": route["total"], "source_row_count": route["row_count"],
                "item_population_sha256": route["item_population_sha256"],
                "item_schema_sha256": route["item_schema_sha256"],
                "artifacts": copied,
            })
        scorecard = {"format": SCORECARD_FORMAT, "scores": scores}
        scorecard_bytes = _canonical(scorecard)
        scorecard_path = staging / "scorecard.json"
        scorecard_path.write_bytes(scorecard_bytes)
        provenance = {
            "format": PROVENANCE_FORMAT,
            "manifest_path": manifest_path.name,
            "manifest_sha256": _sha256(manifest_path),
            "envelope": manifest["envelope"],
            "scorecard_path": "scorecard.json",
            "scorecard_sha256": hashlib.sha256(scorecard_bytes).hexdigest(),
            "routes": provenance_routes,
        }
        provenance_path = staging / "provenance.json"
        provenance_path.write_bytes(_canonical(provenance))
        try:
            compare(scorecard_path)
        except GateError as exc:
            raise RoutingError(f"materialized scorecard is not gate-compatible: {exc}") from exc
        staging.rename(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return output / "scorecard.json", output / "provenance.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        _, routes = validate_manifest(args.manifest)
        if args.verify_only:
            print(f"verified {len(routes)} complete benchmark routes")
        else:
            scorecard, provenance = materialize(args.manifest, args.output)
            print(f"scorecard={scorecard}\nprovenance={provenance}")
    except RoutingError as exc:
        print(f"benchmark routing error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
