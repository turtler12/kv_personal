# pyright: reportMissingImports=false
"""Fail-closed contracts for the prospective VoiceBench Ultravox evaluation.

This module keeps manifest and Parquet *metadata* validation separate from the
one function that opens a selected row. Importing it never imports PyArrow,
Torch, Transformers, or a dataset loader.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

DATASET_ID = "hlt-lab/voicebench"
DATASET_REVISION = "b02edcef1330480be3a11bd6f7434ac32f05ad08"
MANIFEST_SCHEMA = "ultravox-audio-prospective-sample/v1"
SELECTION_PREFIX = "ultravox-audio-20260831-v1"
SUBSETS = ("mmsu", "bbh", "ifeval")
ROWS_PER_SUBSET = 64
SELECTION_SHA_RE = re.compile(r"[0-9a-f]{64}")

REQUIRED_COLUMNS: Mapping[str, frozenset[str]] = {
    "mmsu": frozenset({"audio", "prompt", "reference", "question_id"}),
    "bbh": frozenset({"audio", "prompt", "reference", "id"}),
    "ifeval": frozenset(
        {"audio", "key", "prompt", "instruction_id_list", "kwargs"}
    ),
}


@dataclass(frozen=True, slots=True)
class FrozenFile:
    relative_path: str
    byte_count: int
    row_count: int
    sha256: str


@dataclass(frozen=True, slots=True)
class FrozenRow:
    subset: str
    relative_path: str
    offset: int
    identity: str
    selection_sha256: str


@dataclass(frozen=True, slots=True)
class FrozenSample:
    manifest_path: Path
    manifest_sha256: str
    materialized_at_utc: str
    files: tuple[FrozenFile, ...]
    rows: tuple[FrozenRow, ...]

    def files_for(self, subset: str) -> tuple[FrozenFile, ...]:
        return tuple(file for file in self.files if file.relative_path.startswith(f"{subset}/"))

    def rows_for(self, subset: str) -> tuple[FrozenRow, ...]:
        return tuple(row for row in self.rows if row.subset == subset)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selection_sha256(subset: str, identity: str) -> str:
    return hashlib.sha256(
        f"{SELECTION_PREFIX}|{subset}|{identity}".encode()
    ).hexdigest()


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _safe_relative_path(value: Any, subset: str) -> str:
    if not isinstance(value, str):
        raise ValueError("manifest file path must be a string")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or "\\" in value
        or ".." in path.parts
        or path.parts[:1] != (subset,)
        or len(path.parts) != 2
        or path.suffix != ".parquet"
    ):
        raise ValueError(f"unsafe or out-of-subset Parquet path: {value!r}")
    return value


def _parse_identity(value: Any, subset: str) -> tuple[str, int]:
    if not isinstance(value, str) or ":" not in value:
        raise ValueError(f"invalid row identity: {value!r}")
    relative, offset_text = value.rsplit(":", 1)
    relative = _safe_relative_path(relative, subset)
    if not offset_text.isascii() or not offset_text.isdigit():
        raise ValueError(f"invalid row offset in identity: {value!r}")
    return relative, int(offset_text)


def _selected_from_file_metadata(
    subset: str, files: Iterable[FrozenFile]
) -> tuple[tuple[str, str], ...]:
    candidates = []
    for file in files:
        for offset in range(file.row_count):
            identity = f"{file.relative_path}:{offset}"
            candidates.append((identity, selection_sha256(subset, identity)))
    candidates.sort(key=lambda item: (item[1], item[0]))
    return tuple(candidates[:ROWS_PER_SUBSET])


def load_frozen_sample(path: Path) -> FrozenSample:
    """Load and fully validate the metadata-only selection manifest.

    Selection is recomputed from file row counts, so a manifest cannot silently
    substitute a hand-picked identity while retaining a valid per-row hash.
    """

    manifest_path = path.expanduser().resolve()
    raw = manifest_path.read_bytes()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid frozen manifest JSON: {error}") from error
    root = _mapping(payload, "manifest")

    expected_scalars = {
        "schema_version": MANIFEST_SCHEMA,
        "content_opened": False,
        "metadata_only": True,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "selection_prefix": SELECTION_PREFIX,
        "rows_per_subset": ROWS_PER_SUBSET,
    }
    for field, expected in expected_scalars.items():
        if root.get(field) != expected:
            raise ValueError(
                f"manifest {field} must be {expected!r}, got {root.get(field)!r}"
            )
    materialized = root.get("materialized_at_utc")
    if not isinstance(materialized, str) or not materialized:
        raise ValueError("manifest materialized_at_utc must be a non-empty string")

    subsets = _mapping(root.get("subsets"), "manifest subsets")
    if set(subsets) != set(SUBSETS):
        raise ValueError(f"manifest subsets must be exactly {list(SUBSETS)!r}")

    all_files: list[FrozenFile] = []
    all_rows: list[FrozenRow] = []
    seen_paths: set[str] = set()
    seen_identities: set[str] = set()
    for subset in SUBSETS:
        section = _mapping(subsets[subset], f"subset {subset}")
        raw_files = section.get("files")
        raw_rows = section.get("selected_rows")
        if not isinstance(raw_files, list) or not raw_files:
            raise ValueError(f"{subset} files must be a non-empty list")
        if not isinstance(raw_rows, list) or len(raw_rows) != ROWS_PER_SUBSET:
            raise ValueError(
                f"{subset} selected_rows must contain exactly {ROWS_PER_SUBSET} rows"
            )

        subset_files: list[FrozenFile] = []
        for ordinal, value in enumerate(raw_files):
            item = _mapping(value, f"{subset} file {ordinal}")
            relative = _safe_relative_path(item.get("path"), subset)
            if relative in seen_paths:
                raise ValueError(f"duplicate manifest file path: {relative}")
            seen_paths.add(relative)
            digest = item.get("sha256")
            if not isinstance(digest, str) or SELECTION_SHA_RE.fullmatch(digest) is None:
                raise ValueError(f"invalid SHA-256 for {relative}")
            file = FrozenFile(
                relative_path=relative,
                byte_count=_integer(item.get("bytes"), f"{relative} bytes", minimum=1),
                row_count=_integer(item.get("rows"), f"{relative} rows", minimum=1),
                sha256=digest,
            )
            subset_files.append(file)
            all_files.append(file)

        available = _integer(
            section.get("available_rows"), f"{subset} available_rows", minimum=1
        )
        if available != sum(file.row_count for file in subset_files):
            raise ValueError(f"{subset} available_rows does not match file row counts")
        if available < ROWS_PER_SUBSET:
            raise ValueError(f"{subset} has fewer than {ROWS_PER_SUBSET} available rows")

        subset_rows: list[FrozenRow] = []
        file_counts = {file.relative_path: file.row_count for file in subset_files}
        for ordinal, value in enumerate(raw_rows):
            item = _mapping(value, f"{subset} selected row {ordinal}")
            identity = item.get("identity")
            relative, offset = _parse_identity(identity, subset)
            if relative not in file_counts or offset >= file_counts[relative]:
                raise ValueError(f"selected identity is outside manifest file bounds: {identity}")
            if identity in seen_identities:
                raise ValueError(f"duplicate selected identity: {identity}")
            seen_identities.add(identity)
            expected_digest = selection_sha256(subset, identity)
            if item.get("selection_sha256") != expected_digest:
                raise ValueError(f"selection hash mismatch for {identity}")
            subset_rows.append(
                FrozenRow(subset, relative, offset, identity, expected_digest)
            )

        observed = tuple((row.identity, row.selection_sha256) for row in subset_rows)
        expected = _selected_from_file_metadata(subset, subset_files)
        if observed != expected:
            raise ValueError(
                f"{subset} selected rows are not the frozen deterministic selection"
            )
        all_rows.extend(subset_rows)

    return FrozenSample(
        manifest_path=manifest_path,
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        materialized_at_utc=materialized,
        files=tuple(all_files),
        rows=tuple(all_rows),
    )


def audit_dataset_metadata(
    sample: FrozenSample, data_root: Path, *, verify_file_hashes: bool = True
) -> dict[str, Any]:
    """Verify local files, Parquet footer metadata, and schemas without reading rows."""

    import pyarrow.parquet as pq

    root = data_root.expanduser().resolve()
    expected_paths = {file.relative_path for file in sample.files}
    observed_paths = {
        path.relative_to(root).as_posix()
        for subset in SUBSETS
        for path in (root / subset).glob("*.parquet")
    }
    if observed_paths != expected_paths:
        missing = sorted(expected_paths - observed_paths)
        extra = sorted(observed_paths - expected_paths)
        raise ValueError(f"dataset file set mismatch; missing={missing}, extra={extra}")

    schemas: dict[str, list[str]] = {}
    for file in sample.files:
        path = (root / file.relative_path).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"manifest file escapes or is absent from data root: {file.relative_path}")
        if path.stat().st_size != file.byte_count:
            raise ValueError(f"byte-count mismatch for {file.relative_path}")
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != file.row_count:
            raise ValueError(f"Parquet row-count mismatch for {file.relative_path}")
        names = set(parquet.schema_arrow.names)
        subset = file.relative_path.split("/", 1)[0]
        missing_columns = REQUIRED_COLUMNS[subset] - names
        if missing_columns:
            raise ValueError(
                f"{file.relative_path} is missing columns {sorted(missing_columns)!r}"
            )
        schemas[file.relative_path] = sorted(names)
        if verify_file_hashes and sha256_file(path) != file.sha256:
            raise ValueError(f"file SHA-256 mismatch for {file.relative_path}")

    return {
        "manifest_sha256": sample.manifest_sha256,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "metadata_only": True,
        "file_count": len(sample.files),
        "selected_row_count": len(sample.rows),
        "selected_by_subset": {
            subset: len(sample.rows_for(subset)) for subset in SUBSETS
        },
        "schemas": schemas,
        "file_hashes_verified": verify_file_hashes,
    }


def read_selected_row(data_root: Path, row: FrozenRow) -> dict[str, Any]:
    """Open one selected row during the explicitly unlocked final run.

    Parquet only offers row-group reads. This locates the containing row group,
    returns exactly one row to the caller, and discards the rest of that group.
    Callers must run :func:`audit_dataset_metadata` before invoking this function.
    """

    import pyarrow.parquet as pq

    path = data_root.expanduser().resolve() / row.relative_path
    parquet = pq.ParquetFile(path)
    remaining = row.offset
    for row_group in range(parquet.num_row_groups):
        count = parquet.metadata.row_group(row_group).num_rows
        if remaining < count:
            columns = sorted(REQUIRED_COLUMNS[row.subset])
            table = parquet.read_row_group(row_group, columns=columns).slice(remaining, 1)
            records = table.to_pylist()
            if len(records) != 1:
                raise RuntimeError(f"failed to materialize selected identity {row.identity}")
            return records[0]
        remaining -= count
    raise IndexError(f"selected identity is outside Parquet metadata bounds: {row.identity}")


def provisional_score(subset: str, output: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """Return transparent, deliberately non-official task scoring.

    IFEval requires its official instruction registry. BBH tasks have
    task-specific answer extraction. Those dependencies are not silently
    approximated as campaign acceptance metrics.
    """

    if subset == "mmsu":
        prediction_match = re.search(r"(?<![A-Z])[ABCD](?![A-Z])", output.upper())
        prediction = prediction_match.group(0) if prediction_match else None
        reference = str(record["reference"]).strip().upper()
        return {
            "status": "scored",
            "metric": "multiple_choice_letter_accuracy",
            "prediction": prediction,
            "reference": reference,
            "success": prediction == reference,
        }
    if subset == "bbh":
        prediction = " ".join(output.strip().casefold().split())
        reference = " ".join(str(record["reference"]).strip().casefold().split())
        return {
            "status": "provisional",
            "metric": "normalized_full_string_exact_match",
            "prediction": prediction,
            "reference": reference,
            "success": prediction == reference,
            "limitation": "not VoiceBench/BBH task-specific answer extraction",
        }
    if subset == "ifeval":
        return {
            "status": "unscored",
            "metric": None,
            "success": None,
            "limitation": "official IFEval instruction registry is not integrated",
        }
    raise ValueError(f"unsupported prospective subset: {subset}")
