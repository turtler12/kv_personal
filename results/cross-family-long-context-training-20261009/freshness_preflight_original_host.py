#!/usr/bin/env python3
"""Original-host freshness selection and final v4 attestation.

The selector receives only hash-only candidate rows.  It loads prior identities
in place through the immutable historical auditor and never writes them out.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time
from typing import Any


CANDIDATE_SCHEMA = "scale72-long-context-freshness-candidate-projection/v1"
SELECTION_SCHEMA = "scale72-long-context-freshness-selection/v1"
PREPARATION_SCHEMA = "scale72-long-context-preparation/v4"
PREPARATION_PROJECTION_SCHEMA = "scale72-long-context-fresh-identity-projection/v4"
SPLITS = {"smoke": 2, "train": 64, "development": 64, "final": 64}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    path.chmod(0o400)


def digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def load_historical_auditor(path: Path, expected_sha256: str) -> Any:
    require(digest(expected_sha256) and sha(path) == expected_sha256, "historical auditor source differs")
    spec = importlib.util.spec_from_file_location("_historical_freshness_auditor", path)
    require(spec is not None and spec.loader is not None, "historical auditor import unavailable")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(callable(module.historical_union) and callable(module.verify_host), "historical auditor ABI differs")
    return module


def validate_candidates(document: dict[str, Any]) -> list[dict[str, Any]]:
    require(document.get("schema_version") == CANDIDATE_SCHEMA and set(document) == {
        "schema_version", "candidates", "candidate_projection_sha256", "candidate_payload_sha256", "splits",
        "candidate_bases", "candidate_identities", "source_sha256", "cpu_only", "cuda_initialized",
        "model_parameters_loaded", "private_case_text_or_tokens_in_projection"}, "candidate projection schema differs")
    rows = document["candidates"]
    require(isinstance(rows, list) and len(rows) == 1552 and hash_json(rows) == document["candidate_projection_sha256"],
            "candidate row count/hash differs")
    require(document["candidate_bases"] == 1552 and document["candidate_identities"] == 3104
            and document["cpu_only"] is True and all(document[key] is False for key in (
                "cuda_initialized", "model_parameters_loaded", "private_case_text_or_tokens_in_projection")),
            "candidate provenance differs")
    expected = {name: {"seed": seed, "required": count, "candidates": total}
                for name, (seed, count, total) in {"smoke": (2026101201, 2, 16), "train": (2026101202, 64, 512),
                                                    "development": (2026101203, 64, 512), "final": (2026101204, 64, 512)}.items()}
    require(document["splits"] == expected, "candidate seeds/counts differ")
    for row in rows:
        require(set(row) == {"split", "candidate_index", "base_id_sha256", "original_identity_sha256", "wrong_identity_sha256"}
                and row["split"] in SPLITS and type(row["candidate_index"]) is int and row["candidate_index"] >= 0
                and all(digest(row[key]) for key in ("base_id_sha256", "original_identity_sha256", "wrong_identity_sha256"))
                and row["original_identity_sha256"] != row["wrong_identity_sha256"], "unsafe candidate row")
    return rows


def select(rows: list[dict[str, Any]], old: set[str]) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    selected, used, counts = [], set(), {}
    for split, required in SPLITS.items():
        history_rejected = duplicate_rejected = 0
        for candidate in (row for row in rows if row["split"] == split):
            pair = {candidate["original_identity_sha256"], candidate["wrong_identity_sha256"]}
            if pair & old:
                history_rejected += 1
                continue
            if pair & used:
                duplicate_rejected += 1
                continue
            if sum(row["split"] == split for row in selected) < required:
                index = sum(row["split"] == split for row in selected)
                selected.append({"split": split, "base_index": index, "candidate_index": candidate["candidate_index"],
                                 "base_id_sha256": candidate["base_id_sha256"],
                                 "original_identity_sha256": candidate["original_identity_sha256"],
                                 "wrong_identity_sha256": candidate["wrong_identity_sha256"],
                                 "filler_placement": index % 3})
                used.update(pair)
        counts[split] = {"selected": sum(row["split"] == split for row in selected),
                         "historical_rejected": history_rejected, "duplicate_rejected": duplicate_rejected}
        require(counts[split]["selected"] == required, "candidate pool has insufficient fresh identities")
    require(len(selected) == 194 and len(used) == 388, "selection coverage differs")
    return selected, counts


def run_selection(*, root: Path, candidate_projection: Path, output: Path,
                  historical_auditor: Path, historical_auditor_sha256: str) -> dict[str, Any]:
    auditor = load_historical_auditor(historical_auditor, historical_auditor_sha256)
    auditor.verify_host(root)
    require(output.absolute() == output.resolve() and not output.exists(), "new output required")
    document = read(candidate_projection)
    rows = validate_candidates(document)
    output.mkdir(mode=0o700)
    selector_sha256 = sha(Path(__file__).resolve())
    write_new(output / "RESERVED.json", {"schema_version": SELECTION_SCHEMA, "status": "reserved", "started_at": time.time(),
        "candidate_projection_sha256": sha(candidate_projection), "historical_auditor_sha256": historical_auditor_sha256,
        "selector_source_sha256": selector_sha256})
    old, history = auditor.historical_union(root)
    selected, counts = select(rows, old)
    result = {"schema_version": SELECTION_SCHEMA, "status": "selected", "candidate_projection_sha256": sha(candidate_projection),
              "candidate_projection_rows_sha256": document["candidate_projection_sha256"], "selected": selected,
              "selection_sha256": hash_json(selected), "selection_counts": counts, "fresh_bases": 194,
              "fresh_identities": 388, "historical_overlap": 0, "internal_split_overlap": 0,
              "historical_union_sha256": history["historical_union_sha256"], "excluded_identities": history["excluded_identities"],
              "old_registry_exported": False, "old_identity_values_exported": False,
              "selector_source_sha256": selector_sha256, "reservation_sha256": sha(output / "RESERVED.json"), "finished_at": time.time()}
    write_new(output / "SELECTION.json", result)
    write_new(output / "DONE.json", {"schema_version": SELECTION_SCHEMA, "status": "selected", "selection_sha256": sha(output / "SELECTION.json"),
        "candidate_projection_sha256": sha(candidate_projection), "fresh_bases": 194, "fresh_identities": 388,
        "selector_source_sha256": selector_sha256, "reservation_sha256": sha(output / "RESERVED.json"), "finished_at": time.time()})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--candidate-projection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-auditor", type=Path, required=True)
    parser.add_argument("--historical-auditor-sha256", required=True)
    args = parser.parse_args()
    run_selection(root=args.root, candidate_projection=args.candidate_projection, output=args.output,
                  historical_auditor=args.historical_auditor, historical_auditor_sha256=args.historical_auditor_sha256)


if __name__ == "__main__":
    main()
