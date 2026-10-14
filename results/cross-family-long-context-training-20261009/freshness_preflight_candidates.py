#!/usr/bin/env python3
"""CPU-only A100-side candidate generation for freshness filtering.

This produces a hash-only projection for transfer to the original host and
retains the private, short base payload locally.  It deliberately performs no
long-context extension or model-weight loading.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import prepare_campaign as campaign  # noqa: E402 - campaign-local import after path bootstrap


SCHEMA = "scale72-long-context-freshness-preflight/v1"
PROJECTION_SCHEMA = "scale72-long-context-freshness-candidate-projection/v1"
SPLITS = {"smoke": (2026101201, 2, 16), "train": (2026101202, 64, 512),
          "development": (2026101203, 64, 512), "final": (2026101204, 64, 512)}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    path.chmod(0o400)


def candidate_rows(helper: Any, generator: Any, target_tokenizer: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate fixed candidate pools; collisions are retained for the old-host filter."""

    rows, payload = [], []
    for split, (seed, required, count) in SPLITS.items():
        bases = generator(target_tokenizer, seed, count, 8, stable_history=True, system_prompt=helper.SYSTEM_PROMPT)
        require(len(bases) == count, "candidate generator count differs")
        for index, base in enumerate(bases):
            original, wrong = helper._validate_base(base)
            candidate_id = f"{split}-{seed}-{index:04d}"
            row = {"split": split, "candidate_index": index,
                   "base_id_sha256": hashlib.sha256(candidate_id.encode()).hexdigest(),
                   "original_identity_sha256": original, "wrong_identity_sha256": wrong}
            rows.append(row)
            private = copy.deepcopy(base)
            private.update(candidate_id=candidate_id, split=split, candidate_index=index,
                           original_identity=original, wrong_identity=wrong)
            payload.append(private)
        require(required <= count, "candidate pool smaller than required selection")
    require(len(rows) == 1552 and len(payload) == len(rows), "fixed candidate count differs")
    return rows, payload


def projection(rows: list[dict[str, Any]], *, payload_sha256: str, source_sha256: dict[str, str]) -> dict[str, Any]:
    expected = {name: {"seed": seed, "required": required, "candidates": count}
                for name, (seed, required, count) in SPLITS.items()}
    return {"schema_version": PROJECTION_SCHEMA, "candidates": rows, "candidate_projection_sha256": hash_json(rows),
            "candidate_payload_sha256": payload_sha256, "splits": expected, "candidate_bases": 1552,
            "candidate_identities": 3104, "source_sha256": source_sha256, "cpu_only": True,
            "cuda_initialized": False, "model_parameters_loaded": False,
            "private_case_text_or_tokens_in_projection": False}


def validate_projection(document: Any) -> list[dict[str, Any]]:
    require(isinstance(document, dict) and document.get("schema_version") == PROJECTION_SCHEMA,
            "candidate projection schema differs")
    rows = document.get("candidates")
    require(isinstance(rows, list) and len(rows) == 1552 and document.get("candidate_projection_sha256") == hash_json(rows),
            "candidate projection row binding differs")
    assert isinstance(rows, list)
    for row in rows:
        require(isinstance(row, dict) and set(row) == {"split", "candidate_index", "base_id_sha256", "original_identity_sha256", "wrong_identity_sha256"},
                "candidate projection row differs")
    return rows


def run(*, output: Path, source_model: Path, target_model: Path, public_manifest: Path, eos_ids: list[int]) -> dict[str, Any]:
    campaign.verify_cpu()
    require(output.absolute() == output.resolve() and not output.exists(), "new output required")
    bindings = campaign.verify_model_files(public_manifest, source_model, target_model, eos_ids)
    helper, generator = campaign.load_helpers(HERE)
    _, target = campaign.load_tokenizers(source_model, target_model, eos_ids)
    output.mkdir(mode=0o700)
    private = output / "private"
    private.mkdir(mode=0o700)
    sources = {name: sha(HERE / name) for name in ("freshness_preflight_candidates.py", "prepare_campaign.py", "prepare_cases.py")}
    write_new(output / "RESERVED.json", {"schema_version": SCHEMA, "started_at": time.time(), "source_sha256": sources,
                                           "tokenizer_bindings": bindings, "candidate_pools": SPLITS})
    try:
        rows, payload = candidate_rows(helper, generator, target)
        payload_path = private / "candidate-bases.jsonl"
        with payload_path.open("x") as stream:
            for base in payload:
                stream.write(json.dumps(base, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        payload_path.chmod(0o400)
        document = projection(rows, payload_sha256=sha(payload_path), source_sha256=sources)
        write_new(output / "candidate-projection.json", document)
        done = {key: value for key, value in document.items() if key != "candidates"}
        done.update(schema_version=SCHEMA, status="candidates_ready", projection_sha256=sha(output / "candidate-projection.json"),
                    reservation_sha256=sha(output / "RESERVED.json"), finished_at=time.time())
        write_new(output / "DONE.json", done)
        campaign.verify_cpu()
        return done
    except BaseException as error:
        write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "error_type": type(error).__name__,
                    "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(), "reservation_sha256": sha(output / "RESERVED.json")})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("output", "source-model", "target-model", "public-manifest"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--eos-id", type=int, action="append", required=True)
    args = parser.parse_args()
    run(output=args.output, source_model=args.source_model, target_model=args.target_model,
        public_manifest=args.public_manifest, eos_ids=args.eos_id)


if __name__ == "__main__":
    main()
