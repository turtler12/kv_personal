"""Materialize the preregistered VoiceBench nightly-final row identities.

Only Parquet metadata is read. Audio, prompts, references, and labels remain
unopened. Run this after development candidates are selected and before any
prospective evaluation process reads row content.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

DATASET_ID = "hlt-lab/voicebench"
DATASET_REVISION = "b02edcef1330480be3a11bd6f7434ac32f05ad08"
SELECTION_PREFIX = "ultravox-audio-20260831-v1"
SUBSETS = ("mmsu", "bbh", "ifeval")
ROWS_PER_SUBSET = 64


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_score(subset: str, identity: str) -> str:
    value = f"{SELECTION_PREFIX}|{subset}|{identity}".encode()
    return hashlib.sha256(value).hexdigest()


def choose_rows(
    subset: str, identities: Iterable[str], count: int = ROWS_PER_SUBSET
) -> list[dict[str, str]]:
    rows = [
        {"identity": identity, "selection_sha256": row_score(subset, identity)}
        for identity in identities
    ]
    if len(rows) < count:
        raise ValueError(f"{subset} has only {len(rows)} rows; need {count}")
    return sorted(rows, key=lambda row: (row["selection_sha256"], row["identity"]))[
        :count
    ]


def parquet_identities(data_root: Path, subset: str) -> tuple[list[str], list[dict]]:
    import pyarrow.parquet as pq

    identities = []
    files = []
    paths = sorted((data_root / subset).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no Parquet files found for {subset}")
    for path in paths:
        relative = path.relative_to(data_root).as_posix()
        row_count = pq.ParquetFile(path).metadata.num_rows
        identities.extend(f"{relative}:{offset}" for offset in range(row_count))
        files.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "rows": row_count,
                "sha256": sha256(path),
            }
        )
    return identities, files


def materialize(data_root: Path) -> dict:
    subsets = {}
    for subset in SUBSETS:
        identities, files = parquet_identities(data_root, subset)
        subsets[subset] = {
            "available_rows": len(identities),
            "selected_rows": choose_rows(subset, identities),
            "files": files,
        }
    return {
        "schema_version": "ultravox-audio-prospective-sample/v1",
        "materialized_at_utc": datetime.now(timezone.utc).isoformat(),
        "content_opened": False,
        "metadata_only": True,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "selection_prefix": SELECTION_PREFIX,
        "rows_per_subset": ROWS_PER_SUBSET,
        "subsets": subsets,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = materialize(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "subsets": list(SUBSETS)}))


if __name__ == "__main__":
    main()
