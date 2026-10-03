"""Additive compressed capture storage for a future diversity experiment."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator, Mapping, Sequence


SCHEMA = "cross-family-compressed-captures/v1"
ENTRY_KEYS = {
    "index", "case_id", "path", "codec", "source", "target",
    "source_tokens", "target_tokens",
}
IDENTITY_KEYS = {
    "source", "target", "train_cases_sha256", "checkpoint_sha256",
    "alignment", "source_attention", "ordered_case_ids_sha256",
}


def ordered_case_ids_sha256(case_ids: Sequence[str]) -> str:
    return hashlib.sha256(
        json.dumps(list(case_ids), separators=(",", ":")).encode()
    ).hexdigest()


def _identity(value: Mapping[str, Any], case_ids: Sequence[str]) -> dict[str, Any]:
    result = dict(value)
    if set(result) != IDENTITY_KEYS:
        raise ValueError(f"capture identity must contain exactly {sorted(IDENTITY_KEYS)}")
    for name in ("source", "target", "alignment", "source_attention"):
        if not isinstance(result[name], str) or not result[name]:
            raise ValueError(f"capture identity {name} is invalid")
    for name in ("train_cases_sha256", "checkpoint_sha256", "ordered_case_ids_sha256"):
        if not isinstance(result[name], str) or len(result[name]) != 64:
            raise ValueError(f"capture identity {name} is invalid")
    if result["ordered_case_ids_sha256"] != ordered_case_ids_sha256(case_ids):
        raise ValueError("ordered case identity differs from expected cases")
    return result


def _relative_file(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("compressed shard path is invalid")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("compressed shard path escapes capture root")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("compressed shard path escapes capture root")
    return path


def _entry(raw: Mapping[str, Any], *, path: str, codec_metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "index": raw["index"], "case_id": raw["case_id"], "path": path,
        "codec": dict(codec_metadata), "source": raw["source"], "target": raw["target"],
        "source_tokens": raw["source_tokens"], "target_tokens": raw["target_tokens"],
    }


class CommittedCaptureWriteError(RuntimeError):
    """A compressed shard committed, but codec-owned temp cleanup failed."""

    committed = True

    def __init__(self, entry: dict[str, Any], codec_error: Any) -> None:
        super().__init__(f"compressed capture committed for {entry['case_id']}; cleanup failed")
        self.entry = entry
        self.codec_error = codec_error
        self.destination = codec_error.destination
        self.temporary = codec_error.temporary
        self.codec_metadata = codec_error.metadata
        self.verified_raw_metadata = {
            "bytes": entry["codec"]["raw"]["bytes"],
            "sha256": entry["codec"]["raw"]["sha256"],
        }
        self.reason = "codec temporary cleanup failed after destination commit"


class CommittedCaptureIntegrityError(RuntimeError):
    """A codec-published shard disagrees with independently verified raw metadata."""

    committed = True

    def __init__(self, destination: Path, codec_metadata: Any,
                 verified_raw_metadata: Mapping[str, Any], reason: str) -> None:
        super().__init__(f"compressed capture committed at {destination}; {reason}")
        self.destination = destination
        self.codec_metadata = codec_metadata
        self.verified_raw_metadata = dict(verified_raw_metadata)
        self.reason = reason


class CompressedCaptureWriter:
    """Write one raw capture at a time and retain only exclusive compressed shards."""

    def __init__(
        self, root: Path, *, expected_case_ids: Sequence[str], identity: Mapping[str, Any],
        geometry: Any, codec: ModuleType, capture_data: ModuleType, torch_module: ModuleType,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(self.root)
        self.shards = self.root / "shards"
        self.shards.mkdir(exist_ok=False)
        self.case_ids = tuple(expected_case_ids)
        if not self.case_ids or any(not isinstance(item, str) or not item for item in self.case_ids):
            raise ValueError("expected case IDs are invalid")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("expected case IDs are duplicated")
        self.identity = _identity(identity, self.case_ids)
        self.geometry, self.codec, self.capture_data, self.torch = (
            geometry, codec, capture_data, torch_module,
        )
        self.entries: list[dict[str, Any]] = []

    def append(self, capture: Mapping[str, Any], *, case_id: str) -> dict[str, Any]:
        index = len(self.entries)
        if index >= len(self.case_ids) or case_id != self.case_ids[index]:
            raise ValueError("capture differs from frozen case order")
        descriptor, name = tempfile.mkstemp(prefix=f".raw-{index:05d}-", suffix=".pt",
                                             dir=self.root)
        os.close(descriptor)
        raw_path = Path(name)
        destination = self.shards / f"{index:05d}.pt.zlib"
        try:
            self.torch.save(dict(capture), raw_path)
            raw = self.capture_data.capture_manifest_entry(
                raw_path, root=self.root, index=index, case_id=case_id,
                capture=capture, geometry=self.geometry,
            )
            relative = str(destination.relative_to(self.root))
            try:
                codec_metadata = self.codec.encode_file(raw_path, destination)
            except self.codec.CommittedCaptureCleanupError as error:
                committed_entry = _entry(raw, path=relative, codec_metadata=error.metadata)
                raise CommittedCaptureWriteError(committed_entry, error) from error
            try:
                matches_raw = (codec_metadata["raw"]["bytes"] == raw["bytes"]
                               and codec_metadata["raw"]["sha256"] == raw["sha256"])
            except (KeyError, TypeError) as error:
                raise CommittedCaptureIntegrityError(
                    destination, codec_metadata, raw, "codec returned malformed metadata",
                ) from error
            if not matches_raw:
                raise CommittedCaptureIntegrityError(
                    destination, codec_metadata, raw,
                    "codec raw metadata differs from verified capture",
                )
            entry = _entry(raw, path=relative, codec_metadata=codec_metadata)
            self.entries.append(entry)
            return dict(entry)
        finally:
            raw_path.unlink(missing_ok=True)

    def build_manifest(self) -> dict[str, Any]:
        if len(self.entries) != len(self.case_ids):
            raise ValueError("compressed capture set is incomplete")
        return {"schema": SCHEMA, "identity": dict(self.identity),
                "captures": [dict(entry) for entry in self.entries]}


class CompressedCaptureStore:
    """Open one verified decoded capture while its mmap-backed consumer runs."""

    def __init__(
        self, manifest_path: Path, *, expected_case_ids: Sequence[str],
        expected_identity: Mapping[str, Any], geometry: Any, scratch_dir: Path,
        codec: ModuleType, capture_data: ModuleType, torch_module: ModuleType,
    ) -> None:
        self.manifest_path, self.root = Path(manifest_path), Path(manifest_path).parent
        self.case_ids = tuple(expected_case_ids)
        self.identity = _identity(expected_identity, self.case_ids)
        manifest = json.loads(self.manifest_path.read_text())
        if not isinstance(manifest, dict) or set(manifest) != {"schema", "identity", "captures"}:
            raise ValueError("compressed manifest fields are invalid")
        if manifest["schema"] != SCHEMA or manifest["identity"] != self.identity:
            raise ValueError("compressed manifest schema or identity changed")
        entries = manifest["captures"]
        if not isinstance(entries, list) or len(entries) != len(self.case_ids):
            raise ValueError("compressed manifest count differs from expected cases")
        seen_paths: set[str] = set()
        self.entries: tuple[dict[str, Any], ...] = tuple(entries)
        for index, (entry, case_id) in enumerate(zip(self.entries, self.case_ids, strict=True)):
            if (not isinstance(entry, dict) or set(entry) != ENTRY_KEYS
                    or entry["index"] != index or entry["case_id"] != case_id):
                raise ValueError("compressed manifest order or fields changed")
            if entry["path"] in seen_paths:
                raise ValueError("compressed manifest repeats a shard path")
            seen_paths.add(entry["path"])
            path = _relative_file(self.root, entry["path"])
            compressed = entry.get("codec", {}).get("compressed", {})
            if path.stat().st_size != compressed.get("bytes"):
                raise ValueError("compressed shard size differs from manifest")
        self.scratch = Path(scratch_dir)
        if not self.scratch.is_dir():
            raise FileNotFoundError(self.scratch)
        self.geometry, self.codec, self.capture_data, self.torch = (
            geometry, codec, capture_data, torch_module,
        )

    def __len__(self) -> int:
        return len(self.entries)

    @contextmanager
    def open_verified(self, index: int) -> Iterator[dict[str, Any]]:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self):
            raise IndexError("compressed capture index is out of range")
        entry = self.entries[index]
        path = _relative_file(self.root, entry["path"])
        capture: dict[str, Any] | None = None
        loaded: Any = None
        with self.codec.decode_to_verified_spool(path, entry["codec"], spool_dir=self.scratch) as raw:
            try:
                loaded = self.torch.load(raw, map_location="cpu", weights_only=True, mmap=True)
                if not isinstance(loaded, dict):
                    raise ValueError("decoded capture is not a dictionary")
                capture = loaded
                verified = self.capture_data.capture_manifest_entry(
                    raw, root=raw.parent, index=index, case_id=entry["case_id"],
                    capture=capture, geometry=self.geometry,
                )
                expected_raw = entry["codec"]["raw"]
                if (verified["bytes"] != expected_raw["bytes"]
                        or verified["sha256"] != expected_raw["sha256"]
                        or any(verified[name] != entry[name] for name in
                               ("source", "target", "source_tokens", "target_tokens"))):
                    raise ValueError("decoded capture geometry or raw identity differs from manifest")
                yield capture
            finally:
                capture = None
                loaded = None
                gc.collect()


__all__ = [
    "CommittedCaptureIntegrityError", "CommittedCaptureWriteError",
    "CompressedCaptureStore", "CompressedCaptureWriter",
    "SCHEMA", "ordered_case_ids_sha256",
]
