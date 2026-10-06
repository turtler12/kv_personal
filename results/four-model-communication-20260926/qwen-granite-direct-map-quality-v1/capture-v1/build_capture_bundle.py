"""Build the reviewed direct-map-quality fresh-DEV capture payload."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import stat
import tarfile
from types import ModuleType
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
N_CAPTURE = CAMPAIGN / "qwen-granite-cache-supervision-v1/capture-v1"
N_UPLOAD = N_CAPTURE / "upload-v1"
GENERALIZATION = CAMPAIGN / "qwen-granite-generalization-v1"
HELPER_ROOT = GENERALIZATION / "upload-v1"
FIT_CONFIG = GENERALIZATION / "protocol-gh200-v1.json"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-direct-map-quality-v1/capture-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
BASE_PROTOCOL_SHA256 = (
    "465f0471fe1ff91b04507dc44ceb2adf9bd55f42bdadc381b9064b77835ea1ac"
)
FIT_CONFIG_SHA256 = "b4fdc2dbc898dd73f3b434c4d4c35764ef68ca442cb6d7229008b9bfe7e5418e"
HELPERS = (
    "roster_runtime",
    "resource_guard",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
)
FEASIBILITY_FILES = {
    "feasibility-config.json": "d076b5458ab3405bc9a359aa62257442dcce85c325df8bf6887a64328a081c28",
    "feasibility-independent-acceptance-v1.json": "98a4ac657488c7b6a7f52dc4ab56d5d3c2a2fef835a882613d4739ae036261d5",
    "feasibility-result.json": "da83f5b5cafd9183e03eef967b0d3677cbb24951aab5cc33af8b4af550c3ed05",
    "feasibility-physical-closure-v1.json": "a4a2c7a08fe85509207bc38789a02a25e39db890e9f06e72001f9fc55d48ec9f",
}
REVIEWED = (
    "build_capture_runtime.py",
    "test_build_capture_runtime.py",
    "build_capture_collector.py",
    "test_build_capture_collector.py",
    "build_capture_bundle.py",
    "test_build_capture_bundle.py",
    "operate_capture.py",
)
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


class BuildError(RuntimeError):
    pass


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


class Snapshots:
    def __init__(self) -> None:
        self._values: dict[Path, tuple[bytes, tuple[int, int, int, int]]] = {}

    def get(self, path: Path, expected: str | None = None) -> bytes:
        if path not in self._values:
            try:
                descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            except OSError as error:
                raise BuildError(f"missing regular prerequisite: {path}") from error
            try:
                before = os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode):
                    raise BuildError("regular prerequisite required")
                chunks: list[bytes] = []
                while chunk := os.read(descriptor, 1 << 20):
                    chunks.append(chunk)
                after = os.fstat(descriptor)
            finally:
                os.close(descriptor)
            current = path.lstat()
            raw = b"".join(chunks)
            if (
                _identity(before) != _identity(after)
                or _identity(after) != _identity(current)
                or len(raw) != after.st_size
            ):
                raise BuildError("prerequisite changed during read")
            self._values[path] = raw, _identity(after)
        raw = self._values[path][0]
        if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
            raise BuildError(f"pinned prerequisite changed: {path.name}")
        return raw

    def revalidate(self) -> None:
        for path, (_, expected) in self._values.items():
            if _identity(path.lstat()) != expected:
                raise BuildError(f"prerequisite changed after validation: {path}")


def _object(raw: bytes, label: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise BuildError(label + " must be an object")
    return value


def _same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise BuildError(label + " flags changed")


def _module(path: Path, raw: bytes, name: str) -> ModuleType:
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(path))
    if spec is None:
        raise BuildError("module specification failed")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _validate_cohort(
    cases: Mapping[str, Any],
    accepted: Mapping[str, Any],
    cases_binding: Mapping[str, Any],
) -> tuple[int, int, int, str]:
    _false_flags(cases, "cohort")
    _false_flags(accepted, "cohort acceptance")
    rows, ordered = cases.get("validation_cases"), cases.get("validation_ids")
    if (
        cases.get("schema") != "qwen-granite-direct-map-quality-cases/v1"
        or not isinstance(rows, list)
        or not isinstance(ordered, list)
        or len(rows) != 64
        or len(ordered) != 64
        or len(set(ordered)) != 64
        or len({row.get("article_sha256") for row in rows}) != 64
        or accepted.get("schema")
        != "qwen-granite-direct-map-quality-cohort-independent-acceptance/v1"
        or accepted.get("verdict") != "ACCEPT_FROZEN_DIRECT_MAP_QUALITY_COHORT"
        or accepted.get("approved") is not True
        or accepted.get("validation_case_count") != 64
        or accepted.get("validation_article_count") != 64
        or not _same(accepted.get("data"), cases_binding)
    ):
        raise BuildError("frozen direct-map cohort changed")
    tokens = sum(int(row["render_checks"]["qwen3"]["prefix_tokens"]) for row in rows)
    raw_bytes = tokens * 36 * 2048 * 4
    serialized = math.ceil(raw_bytes * 1.10) + 64 * (2 << 20)
    order = cases.get("validation_order_sha256")
    if (
        type(tokens) is not int
        or tokens <= 0
        or cases.get("source_prefix_tokens_total") != tokens
        or cases.get("projected_source_capture_raw_bytes") != raw_bytes
        or cases.get("storage_projection", {}).get("source_serialized_bytes_maximum")
        != serialized
        or accepted.get("source_prefix_tokens_total") != tokens
        or accepted.get("projected_source_capture_raw_bytes") != raw_bytes
        or accepted.get("source_serialized_bytes_maximum") != serialized
        or not isinstance(order, str)
        or len(order) != 64
    ):
        raise BuildError("frozen direct-map cohort capacity changed")
    return tokens, raw_bytes, serialized, order


def _validate_proposal(
    proposal: bytes, review: Mapping[str, Any], proposal_binding: Mapping[str, Any]
) -> None:
    _false_flags(review, "proposal review")
    if (
        hashlib.sha256(proposal).hexdigest()
        != "4da9de447b331cc6326f4a5bc9d9ae9434b41fdc735f781ba018f7f4776b4797"
        or review.get("schema_version") != 1
        or review.get("verdict") != "APPROVE_PROSPECTIVE_CPU_PREFLIGHT"
        or review.get("gpu_authorized_by_this_receipt") is not False
        or not _same(review.get("proposal"), proposal_binding)
    ):
        raise BuildError("prospective proposal review changed")


def _validate_code_review(review: Mapping[str, Any], snapshots: Snapshots) -> None:
    _false_flags(review, "code review")
    files = review.get("files")
    if (
        review.get("schema")
        != "qwen-granite-direct-map-quality-source-capture-code-review/v1"
        or review.get("verdict")
        != "APPROVE_DERIVED_SOURCE_ONLY_CAPTURE_AND_ONE_SHOT_COLLECTOR"
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or not isinstance(files, Mapping)
        or set(files) != set(REVIEWED)
    ):
        raise BuildError("exact source-capture code review is absent")
    for name in REVIEWED:
        raw = snapshots.get(ROOT / name)
        if not _same(files[name], binding(raw, (ROOT / name).resolve())):
            raise BuildError("reviewed source changed: " + name)


def assemble() -> tuple[dict[str, Any], dict[str, bytes], Snapshots]:
    snapshots = Snapshots()
    proposal_path = STUDY / "PROPOSAL.md"
    review_path = STUDY / "proposal-independent-review-v1.json"
    cases_path = STUDY / "cohort-v1/data-v1/cases-v1.json"
    acceptance_path = STUDY / "cohort-v1/cohort-independent-acceptance-v1.json"
    code_review_path = ROOT / "code-review-v1.json"
    proposal = snapshots.get(proposal_path)
    proposal_review_raw = snapshots.get(review_path)
    cases_raw = snapshots.get(cases_path)
    acceptance_raw = snapshots.get(acceptance_path)
    code_review_raw = snapshots.get(code_review_path)
    proposal_review = _object(proposal_review_raw, "proposal review")
    cases = _object(cases_raw, "cohort")
    accepted = _object(acceptance_raw, "cohort acceptance")
    code_review = _object(code_review_raw, "code review")
    proposal_binding = binding(proposal, proposal_path.resolve())
    cases_binding = binding(cases_raw, cases_path.resolve())
    _validate_proposal(proposal, proposal_review, proposal_binding)
    tokens, raw_bytes, serialized, order = _validate_cohort(
        cases, accepted, cases_binding
    )
    _validate_code_review(code_review, snapshots)

    runtime_module = _module(
        ROOT / "build_capture_runtime.py",
        snapshots.get(ROOT / "build_capture_runtime.py"),
        "direct_map_capture_runtime_builder",
    )
    runtime = runtime_module.build_capture_runtime(
        data_sha256=hashlib.sha256(cases_raw).hexdigest(),
        acceptance_sha256=hashlib.sha256(acceptance_raw).hexdigest(),
    )
    collector_module = _module(
        ROOT / "build_capture_collector.py",
        snapshots.get(ROOT / "build_capture_collector.py"),
        "direct_map_capture_collector_builder",
    )
    base_collector = snapshots.get(
        N_CAPTURE / "collect_capture.py", collector_module.BASE_SHA256
    )
    collector = collector_module.derive_collector(
        base_collector,
        source_tokens=tokens,
        source_raw_bytes=raw_bytes,
        serialized_maximum=serialized,
        order_sha256=order,
    )

    payloads: dict[str, bytes] = {
        **runtime,
        "collect_capture.py": collector,
        "operate_capture.py": snapshots.get(ROOT / "operate_capture.py"),
        "PROPOSAL.md": proposal,
        "proposal-independent-review-v1.json": proposal_review_raw,
        "fresh-dev-cases-v1.json": cases_raw,
        "fresh-dev-independent-acceptance-v1.json": acceptance_raw,
        "code-review-v1.json": code_review_raw,
    }
    for name, digest in FEASIBILITY_FILES.items():
        payloads[name] = snapshots.get(N_UPLOAD / name, digest)

    fit_raw = snapshots.get(FIT_CONFIG, FIT_CONFIG_SHA256)
    fit = _object(fit_raw, "accepted generalization config")
    helper_bindings: dict[str, dict[str, Any]] = {}
    for name in HELPERS:
        raw = snapshots.get(HELPER_ROOT / f"{name}.py")
        expected = fit.get("helpers", {}).get(name)
        if not _same(expected, binding(raw, Path(str(expected.get("path", ""))))):
            raise BuildError("accepted helper changed: " + name)
        staged_name = f"{name}.py"
        payloads[staged_name] = raw
        helper_bindings[name] = binding(raw, REMOTE / staged_name)
    manifest_raw = snapshots.get(HELPER_ROOT / "roster-manifest-v1.json")
    if not _same(
        fit.get("manifest"),
        binding(manifest_raw, Path(str(fit.get("manifest", {}).get("path", "")))),
    ):
        raise BuildError("accepted model manifest changed")

    def staged(name: str) -> dict[str, Any]:
        return binding(payloads[name], REMOTE / name)

    config = {
        "schema": "qwen-granite-direct-map-quality-source-capture-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": helper_bindings,
        "fresh_dev_cases": staged("fresh-dev-cases-v1.json"),
        "fresh_dev_acceptance": staged("fresh-dev-independent-acceptance-v1.json"),
        "feasibility_acceptance": staged("feasibility-independent-acceptance-v1.json"),
        "feasibility_result": staged("feasibility-result.json"),
        "feasibility_physical_closure": staged("feasibility-physical-closure-v1.json"),
        "manifest": fit["manifest"],
        "proposal": staged("PROPOSAL.md"),
        "proposal_review": staged("proposal-independent-review-v1.json"),
        "feasibility_config": staged("feasibility-config.json"),
        "code": {
            "driver": staged("capture_phase.py"),
            "launcher": staged("launch_capture.py"),
        },
        "cuda": fit["cuda"],
        "lock": fit["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "model": fit["models"]["source"],
        "capture": {
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": tokens,
            "total_raw_bytes": raw_bytes,
            "new_source_tokens": tokens,
            "new_raw_bytes": raw_bytes,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 64,
            "new_bytes_maximum": 64 << 30,
            "serialized_bytes_maximum": serialized,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": dict(FLAGS),
    }
    phase = _module(
        Path("capture_phase.py"),
        payloads["capture_phase.py"],
        "direct_map_capture_phase",
    )
    phase.validate_config(config)
    if set(payloads) != {
        "capture_phase.py",
        "launch_capture.py",
        "collect_capture.py",
        "operate_capture.py",
        "PROPOSAL.md",
        "proposal-independent-review-v1.json",
        "fresh-dev-cases-v1.json",
        "fresh-dev-independent-acceptance-v1.json",
        "feasibility-config.json",
        "feasibility-independent-acceptance-v1.json",
        "feasibility-result.json",
        "feasibility-physical-closure-v1.json",
        "code-review-v1.json",
        *(f"{name}.py" for name in HELPERS),
    }:
        raise BuildError("exact pre-protocol payload inventory changed")
    return config, payloads, snapshots


def _json(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def _archive(files: Mapping[str, bytes]) -> bytes:
    output = io.BytesIO()
    with gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for name, raw in sorted(files.items()):
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                info.mode = 0o644
                info.mtime = 0
                archive.addfile(info, io.BytesIO(raw))
    return output.getvalue()


def _write_all(descriptor: int, raw: bytes) -> None:
    offset = 0
    while offset < len(raw):
        written = os.write(descriptor, raw[offset:])
        if written <= 0:
            raise OSError("short write")
        offset += written


def _publish_file(path: Path, raw: bytes) -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        _write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def build(*, output_root: Path = ROOT) -> dict[str, Any]:
    outputs = {
        "protocol": output_root / "protocol-gh200-v1.json",
        "stage": output_root / "upload-v1",
        "manifest": output_root / "upload-manifest-v1.json",
        "archive": output_root / "code-config-data-v1.tar.gz",
        "collector": output_root / "collect_capture.py",
        "receipt": output_root / "bundle-receipt-v1.json",
    }
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("capture bundle output already exists")
    config, files, snapshots = assemble()
    protocol_raw = _json(config)
    if (
        hashlib.sha256(snapshots.get(N_UPLOAD / "protocol-gh200-v1.json")).hexdigest()
        != BASE_PROTOCOL_SHA256
    ):
        raise BuildError("accepted base protocol changed")
    files = {**files, "protocol-gh200-v1.json": protocol_raw}
    if len(files) != 20:
        raise BuildError("exact 20-member payload required")
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, REMOTE / name) for name, raw in sorted(files.items())
        },
    }
    manifest_raw = _json(manifest)
    archive_raw = _archive(files)
    receipt = {
        "config": binding(protocol_raw, outputs["protocol"].resolve()),
        "manifest": binding(manifest_raw, outputs["manifest"].resolve()),
        "archive": binding(archive_raw, outputs["archive"].resolve()),
        "files": len(files),
        "new_tensor_files": 0,
        "new_tensor_bytes": 0,
        **FLAGS,
    }
    receipt_raw = _json(receipt)
    snapshots.revalidate()
    output_root.mkdir(parents=True, exist_ok=True)
    stage = outputs["stage"]
    stage.mkdir()
    try:
        for name, raw in sorted(files.items()):
            _publish_file(stage / name, raw)
        _publish_file(outputs["protocol"], protocol_raw)
        _publish_file(outputs["manifest"], manifest_raw)
        _publish_file(outputs["archive"], archive_raw)
        _publish_file(outputs["collector"], files["collect_capture.py"])
        _publish_file(outputs["receipt"], receipt_raw)
    except BaseException:
        # Outputs are one-shot review artifacts; leave partial state explicit.
        raise
    return receipt


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
