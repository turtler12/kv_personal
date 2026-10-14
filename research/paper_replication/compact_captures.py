"""Compact completed HeteroFold v3 captures without changing tensor values.

Older capture writers serialized small tensor views while retaining their full
context-length backing storage.  This utility clones only those logical views
and atomically replaces verified files.  Directories without the metadata.pt
commit marker are active/partial captures and are deliberately ignored.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


def _same_tensor(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (left.shape == right.shape and left.dtype == right.dtype
            and torch.equal(left, right))


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and _same_tensor(left, right))
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (isinstance(left, Mapping) and isinstance(right, Mapping)
                and left.keys() == right.keys()
                and all(_same_value(left[key], right[key]) for key in left))
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (type(left) is type(right) and len(left) == len(right)
                and all(_same_value(a, b) for a, b in zip(left, right, strict=True)))
    return type(left) is type(right) and left == right


def _clone_layer(record: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(record)
    native = dict(record["native"])
    native["q"] = native["q"].clone()
    result["native"] = native
    return result


def _clone_metadata(record: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(record)
    result["native_front"] = {
        kind: [tensor.clone() for tensor in tensors]
        for kind, tensors in record["native_front"].items()}
    return result


def _verified_replace(path: Path, compact: Mapping[str, Any], *, metadata: bool) -> int:
    temporary = path.with_suffix(path.suffix + ".compact.tmp")
    torch.save(compact, temporary)
    restored = torch.load(temporary, map_location="cpu", weights_only=False)
    if not _same_value(compact, restored):
        raise RuntimeError(f"capture payload changed during compaction: {path}")
    if metadata:
        if (restored.get("format") != compact.get("format")
                or restored.get("signature") != compact.get("signature")):
            raise RuntimeError(f"metadata identity changed during compaction: {path}")
    size = temporary.stat().st_size
    os.replace(temporary, path)
    return size


def compact_capture_directory(path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    metadata_path = path / "metadata.pt"
    if not metadata_path.is_file():
        return {"path": str(path), "status": "skipped_without_commit_marker"}
    metadata = torch.load(metadata_path, map_location="cpu", weights_only=False)
    if metadata.get("format") != "heterofold-capture-v3":
        return {"path": str(path), "status": "skipped_unknown_format"}
    layers = sorted(path.glob("layer-*.pt"))
    if not layers:
        raise RuntimeError(f"committed capture has no layer shards: {path}")
    files = [metadata_path, *layers]
    before = sum(item.stat().st_size for item in files)
    if dry_run:
        return {"path": str(path), "status": "eligible", "bytes_before": before,
                "files": len(files)}

    # Rewrite layer shards first. metadata.pt remains the original commit marker
    # until every shard has been atomically replaced and verified.
    after = 0
    for layer_path in layers:
        record = torch.load(layer_path, map_location="cpu", weights_only=False)
        after += _verified_replace(layer_path, _clone_layer(record), metadata=False)
        del record
    after += _verified_replace(metadata_path, _clone_metadata(metadata), metadata=True)
    return {"path": str(path), "status": "compacted", "files": len(files),
            "bytes_before": before, "bytes_after": after,
            "bytes_reclaimed": before - after}


def compact_capture_root(root: Path, *, dry_run: bool = False) -> dict[str, Any]:
    if not root.is_dir():
        raise ValueError(f"capture root is not a directory: {root}")
    results = [compact_capture_directory(path, dry_run=dry_run)
               for path in sorted(item for item in root.iterdir() if item.is_dir())]
    return {"format": "heterofold-capture-compaction-v1", "root": str(root.resolve()),
            "dry_run": dry_run, "results": results,
            "bytes_reclaimed": sum(int(item.get("bytes_reclaimed", 0)) for item in results)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    report = compact_capture_root(args.capture_root, dry_run=args.dry_run)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, args.report)
    print(text, end="")


if __name__ == "__main__":
    main()
