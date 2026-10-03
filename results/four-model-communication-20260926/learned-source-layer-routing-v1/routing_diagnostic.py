"""Post-training parent/fixed/routed diagnostics with shared teachers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence


ROLES = ("parent", "fixed", "routed")


class RoutingDiagnosticError(RuntimeError):
    """Endpoint fixation, teacher sharing, or diagnostic evidence changed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _append(stream: Any, value: Mapping[str, Any]) -> None:
    stream.write(json.dumps(dict(value), sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


class TeacherReferenceStore:
    """Persist each native teacher once so all three endpoints share it."""

    def __init__(self, torch: Any, root: Path) -> None:
        if root.exists() or root.is_symlink():
            raise RoutingDiagnosticError("teacher reference destination exists")
        root.mkdir(parents=True, exist_ok=False)
        self.torch = torch
        self.root = root
        self.records: dict[str, dict[str, Any]] = {}

    def write(self, key: str, teacher: Any) -> None:
        if key in self.records or not key or any(
            not (character.isalnum() or character in "-_:") for character in key
        ):
            raise RoutingDiagnosticError("teacher reference identity changed")
        logits = teacher.logits.detach().float().cpu().clone()
        if logits.ndim != 3 or logits.shape[0] != 1 or not bool(self.torch.isfinite(logits).all()):
            raise RoutingDiagnosticError("teacher logits are not finite [1,tokens,vocab]")
        path = self.root / f"{len(self.records):03d}.pt"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            self.torch.save({"logits": logits}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        self.records[key] = {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
            "shape": list(logits.shape),
            "dtype": str(logits.dtype),
        }

    def load(self, key: str, device: Any) -> Any:
        record = self.records.get(key)
        if (
            not isinstance(record, Mapping)
            or _sha256(Path(record["path"])) != record["sha256"]
            or Path(record["path"]).stat().st_size != record["bytes"]
        ):
            raise RoutingDiagnosticError("teacher reference binding changed")
        value = self.torch.load(record["path"], map_location="cpu", weights_only=True)
        logits = value.get("logits")
        if (
            not isinstance(logits, self.torch.Tensor)
            or list(logits.shape) != record["shape"]
            or str(logits.dtype) != record["dtype"]
            or not bool(self.torch.isfinite(logits).all())
        ):
            raise RoutingDiagnosticError("teacher reference content changed")
        return SimpleNamespace(logits=logits.to(device))

    def publish_index(self, path: Path) -> dict[str, Any]:
        value = {
            "schema": "learned-source-layer-routing-teacher-references/v1",
            "references": len(self.records),
            "records": self.records,
            "shared_across_checkpoint_roles": list(ROLES),
            "quality_certified": False,
        }
        with path.open("x") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        return value


def _variant_pair(pair: Any, variant: str) -> tuple[Any, Any]:
    if variant == "original":
        return pair.original, pair.counterfactual
    if variant == "counterfactual":
        return pair.counterfactual, pair.original
    raise RoutingDiagnosticError("diagnostic variant changed")


def run_diagnostics(
    torch: Any,
    output: Path,
    prepared: Mapping[str, Any],
    pair_metadata: Sequence[Any],
    *,
    pair_loader: Callable[[str], Any],
    endpoint_loaders: Mapping[str, Callable[[], Any]],
    runtime: Any,
    pair_train: Any,
    routing_stage: Any,
    parameter_manifest: Callable[[Any], Mapping[str, Any]],
    endpoint_evidence: Mapping[str, Mapping[str, Any]],
    canonical_sha256: Callable[[Any], str],
) -> dict[str, Any]:
    """Run all diagnostics only after both trained endpoints are immutable."""

    valid_evidence = True
    for role in ROLES:
        record = endpoint_evidence.get(role, {})
        if not isinstance(record, Mapping):
            valid_evidence = False
            continue
        expected_step = 116 if role == "parent" else 128
        expected_arm = "broad" if role == "parent" else role
        valid_evidence = valid_evidence and (
            record.get("fixed") is True
            and record.get("role") == role
            and record.get("step") == expected_step
            and record.get("arm") == expected_arm
            and isinstance(record.get("sha256"), str)
            and len(record["sha256"]) == 64
            and all(character in "0123456789abcdef" for character in record["sha256"])
            and isinstance(record.get("parameter_manifest"), Mapping)
        )
    routing_stage.validate_prepared(prepared, canonical_sha256)
    expected_case_ids = [row["case_id"] for row in prepared["pairs"]]
    actual_case_ids = [pair.case_id for pair in pair_metadata]
    if (
        set(endpoint_loaders) != set(ROLES)
        or set(endpoint_evidence) != set(ROLES)
        or not valid_evidence
        or len(pair_metadata) != 64
        or actual_case_ids != expected_case_ids
        or len(set(actual_case_ids)) != 64
        or not output.is_dir()
        or any((output / name).exists() for name in (
            "diagnostic.jsonl", "teacher-references", "teacher-index.json", "diagnostic-summary.json"
        ))
    ):
        raise RoutingDiagnosticError("endpoints are not fixed or diagnostic output exists")
    metadata = {pair.case_id: pair for pair in pair_metadata}
    directions = prepared.get("directions")
    if len(metadata) != 64 or not isinstance(directions, list) or len(directions) != 128:
        raise RoutingDiagnosticError("diagnostic metadata inventory changed")

    teachers = TeacherReferenceStore(torch, output / "teacher-references")
    # This is the first internal-validation content access, after endpoint fixation.
    for case_id in [row["case_id"] for row in prepared["pairs"]]:
        with pair_loader(case_id) as pair:
            if pair.case_id != case_id:
                raise RoutingDiagnosticError("teacher pair identity changed")
            for variant in ("original", "counterfactual"):
                matching, _ = _variant_pair(pair, variant)
                teacher = routing_stage.teacher_reference(runtime, matching)
                teachers.write(f"{case_id}:{variant}:teacher", teacher)
                del teacher, matching
        del pair
    teacher_index = teachers.publish_index(output / "teacher-index.json")
    if teacher_index["references"] != 128:
        raise RoutingDiagnosticError("shared teacher inventory changed")

    rows = []
    with (output / "diagnostic.jsonl").open("x") as stream:
        for role in ROLES:
            with endpoint_loaders[role]() as adapter:
                before = dict(parameter_manifest(adapter))
                if before != endpoint_evidence[role]["parameter_manifest"]:
                    raise RoutingDiagnosticError(f"{role} loaded endpoint differs from evidence")
                device = next(adapter.parameters()).device
                for direction in directions:
                    case_id = direction["case_id"]
                    with pair_loader(case_id) as pair:
                        matching, crossed = _variant_pair(pair, direction["variant"])
                        teacher = teachers.load(direction["teacher_reference_key"], device)
                        with torch.no_grad():
                            row = routing_stage.diagnose_direction(
                                torch,
                                pair_train,
                                runtime,
                                adapter,
                                matching,
                                crossed,
                                checkpoint_role=role,
                                teacher=teacher,
                            )
                        if (
                            row["case_id"] != case_id
                            or row["variant"] != direction["variant"]
                            or row["split"] != direction["split"]
                            or row["category"] != direction["category"]
                        ):
                            raise RoutingDiagnosticError("diagnostic row identity changed")
                        _append(stream, row)
                        rows.append(row)
                        del teacher, matching, crossed
                    del pair
                after = dict(parameter_manifest(adapter))
                if after != before:
                    raise RoutingDiagnosticError(f"{role} adapter changed during diagnostics")
    counts = {
        role: sum(row["checkpoint_role"] == role for row in rows) for role in ROLES
    }
    if counts != {role: 128 for role in ROLES}:
        raise RoutingDiagnosticError("diagnostic role coverage changed")
    summary = {
        "schema": "learned-source-layer-routing-diagnostic/v1",
        "rows": 384,
        "directions": 128,
        "checkpoint_roles": list(ROLES),
        "rows_by_role": counts,
        "teacher_references": 128,
        "teacher_forwards": 128,
        "mapped_forwards": 1152,
        "mapped_forwards_per_direction_role": 3,
        "internal_validation_read_after_endpoints_fixed": True,
        "endpoint_evidence": dict(endpoint_evidence),
        "quality_certified": False,
        "promotion_allowed": False,
    }
    with (output / "diagnostic-summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return summary


__all__ = [
    "ROLES",
    "RoutingDiagnosticError",
    "TeacherReferenceStore",
    "run_diagnostics",
]
