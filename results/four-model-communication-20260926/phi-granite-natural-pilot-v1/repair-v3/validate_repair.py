"""Thin integration boundary around the frozen fresh-initialization helper."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from cuda_fp64_ridge import repaired_adapter_class, validation_record, write_validation


class DurableJournal:
    """Exclusive JSONL sink that fsyncs every pre-gate evidence event."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.stream = path.open("x")
        self.count = 0

    def emit(self, row: Mapping[str, Any]) -> None:
        json.dump(dict(row), self.stream, sort_keys=True, allow_nan=False)
        self.stream.write("\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.count += 1

    def close(self) -> None:
        self.stream.close()

    def binding(self) -> dict[str, Any]:
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        return {
            "path": str(self.path),
            "bytes": self.path.stat().st_size,
            "sha256": digest,
            "events": self.count,
        }


def validate_all_layers(
    pairs: Sequence[Mapping[str, Any]],
    *,
    predeclared: Sequence[Mapping[str, Any]],
    training_case_ids: Collection[str],
    output: Path,
    fresh: Any,
    adapter_class: Any,
    rendering: Any,
    torch: Any,
    seed: int = 2026100103,
) -> tuple[Any, dict[str, Any]]:
    """Run the unchanged helper with the repaired solver and persist 40 summaries."""

    sink: dict[str, Any] = {}
    journal = DurableJournal(output.with_name("layer-evidence.jsonl"))
    repaired = repaired_adapter_class(adapter_class, torch, sink, journal.emit)
    try:
        adapter, proof = fresh.init_from_paired_captures(
            pairs,
            predeclared=predeclared,
            training_case_ids=training_case_ids,
            adapter_class=repaired,
            rendering=rendering,
            torch=torch,
            seed=seed,
        )
    finally:
        journal.close()
    record = validation_record(sink, proof)
    record["durable_layer_journal"] = journal.binding()
    if record["durable_layer_journal"]["events"] != 120:
        raise ValueError("durable layer journal must contain three events per layer")
    write_validation(output, record)
    return adapter, record


__all__ = ["DurableJournal", "validate_all_layers"]
