#!/usr/bin/env python3
"""Prepare v4 selected fresh bases using immutable v3 case-writing mechanics.

The original v3 scripts are read-only.  This wrapper regenerates the candidate
pool, validates the original-host hash-only selection, then injects fixed bases
into v3 ``write_cases`` without changing its tokenization or extension rules.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterator

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import freshness_preflight_candidates as candidates  # noqa: E402 - local immutable campaign modules
import prepare_campaign as campaign  # noqa: E402 - local immutable campaign modules


# Keep terminal artifacts compatible with the immutable original-host full
# auditor. V4-only seed and selection provenance belongs in config.json.
SCHEMA = campaign.SCHEMA
PROJECTION_SCHEMA = campaign.PROJECTION_SCHEMA
CONFIG_SCHEMA = "scale72-long-context-preparation-config/v4"
SOURCE_VERSION = "long-context-preparation-src-v4"
SOURCE_FILES = {"prepare_campaign_v4.py", "freshness_preflight_candidates.py", "freshness_preflight_original_host.py",
                "prepare_campaign.py", "prepare_cases.py", "cross_family_prefill.py"}
SELECTION_SCHEMA = "scale72-long-context-freshness-selection/v1"
SPLITS = {"smoke": (2026101201, 2), "train": (2026101202, 64),
          "development": (2026101203, 64), "final": (2026101204, 64)}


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


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def source_path(name: str) -> Path:
    return HERE / name


def verify_v4_source_manifest(path: Path, expected_sha256: str) -> dict[str, str]:
    require(campaign.is_digest(expected_sha256) and sha(path) == expected_sha256, "v4 source manifest hash differs")
    manifest = read(path)
    files = manifest.get("files") if isinstance(manifest, dict) else None
    require(isinstance(files, dict) and manifest.get("version") == SOURCE_VERSION and set(files) == SOURCE_FILES,
            "v4 source manifest schema/inventory differs")
    assert isinstance(files, dict)
    require(all(campaign.is_digest(digest) and sha(source_path(name)) == digest for name, digest in files.items()),
            "v4 source manifest bytes differ")
    return files


def verify_selection_chain(*, selection_path: Path, done_path: Path, done_sha256: str, reservation_path: Path,
                           selector_source: Path, selector_source_sha256: str, candidate_projection_sha256: str) -> dict[str, Any]:
    require(campaign.is_digest(done_sha256) and sha(done_path) == done_sha256, "selection DONE hash differs")
    require(campaign.is_digest(selector_source_sha256) and sha(selector_source) == selector_source_sha256,
            "reviewed selector source hash differs")
    selection, done, reservation = read(selection_path), read(done_path), read(reservation_path)
    require(selection.get("schema_version") == SELECTION_SCHEMA and selection.get("status") == "selected"
            and done.get("schema_version") == SELECTION_SCHEMA and done.get("status") == "selected"
            and reservation.get("schema_version") == SELECTION_SCHEMA and reservation.get("status") == "reserved",
            "selection chain schema/status differs")
    require(done.get("selection_sha256") == sha(selection_path) and done.get("reservation_sha256") == sha(reservation_path)
            and done.get("candidate_projection_sha256") == candidate_projection_sha256
            and selection.get("reservation_sha256") == sha(reservation_path)
            and selection.get("candidate_projection_sha256") == candidate_projection_sha256,
            "selection DONE/reservation/candidate binding differs")
    selected = selection.get("selected")
    require(isinstance(selected, list) and len(selected) == 194 and selection.get("selection_sha256") == hash_json(selected),
            "selection rows/hash differ")
    require(all(value.get("selector_source_sha256") == selector_source_sha256 for value in (selection, done, reservation)),
            "selection source validator binding differs")
    require(selection.get("fresh_bases") == 194 and selection.get("fresh_identities") == 388
            and selection.get("historical_overlap") == 0 and selection.get("internal_split_overlap") == 0
            and selection.get("old_registry_exported") is False and selection.get("old_identity_values_exported") is False,
            "selection freshness proof differs")
    return selection


def reproduce_candidates(helper: Any, generator: Any, target: Any) -> tuple[list[dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    rows, payload = candidates.candidate_rows(helper, generator, target)
    require(len(rows) == len(payload) == 1552, "candidate reproduction count differs")
    result = {}
    for row, base in zip(rows, payload, strict=True):
        require((base["split"], base["candidate_index"]) not in result
                and row["original_identity_sha256"] == base["original_identity"]
                and row["wrong_identity_sha256"] == base["wrong_identity"], "candidate reproduction binding differs")
        result[(base["split"], base["candidate_index"])] = base
    return rows, result


def chosen_bases(selection: dict[str, Any], reproduced: dict[tuple[str, int], dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    require(selection.get("schema_version") == SELECTION_SCHEMA and selection.get("status") == "selected", "selection schema differs")
    rows = selection.get("selected")
    require(isinstance(rows, list) and len(rows) == 194 and selection.get("selection_sha256") == hash_json(rows),
            "selection row binding differs")
    assert isinstance(rows, list)
    output: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLITS}
    seen = set()
    for row in rows:
        require(set(row) == {"split", "base_index", "candidate_index", "base_id_sha256", "original_identity_sha256",
                             "wrong_identity_sha256", "filler_placement"} and row["split"] in SPLITS, "selection row differs")
        split, index = row["split"], row["base_index"]
        base = reproduced.get((split, row["candidate_index"]))
        require(base is not None and index == len(output[split]) and row["filler_placement"] == index % 3,
                "selection order/placement differs")
        assert base is not None
        candidate_id = base["candidate_id"]
        require(row["base_id_sha256"] == hashlib.sha256(candidate_id.encode()).hexdigest()
                and row["original_identity_sha256"] == base["original_identity"]
                and row["wrong_identity_sha256"] == base["wrong_identity"], "selection identity binding differs")
        pair = {base["original_identity"], base["wrong_identity"]}
        require(not pair & seen, "selected identities repeat")
        seen.update(pair)
        selected = copy.deepcopy(base)
        seed, _ = SPLITS[split]
        selected.update(id=f"{split}-{seed}-{index:04d}", base_id=f"{split}-{seed}-{index:04d}",
                        split=split, base_index=index, filler_placement=index % 3, generation_seed=seed)
        output[split].append(selected)
    require(all(len(output[name]) == count for name, (_, count) in SPLITS.items()) and len(seen) == 388,
            "selected split coverage differs")
    return output


def expected_identity_rows(fixed: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [{"split": split, "base_index": base["base_index"],
             "base_id_sha256": hashlib.sha256(base["base_id"].encode()).hexdigest(),
             "original_identity_sha256": base["original_identity"], "wrong_identity_sha256": base["wrong_identity"],
             "filler_placement": base["filler_placement"]}
            for split in SPLITS for base in fixed[split]]


@contextlib.contextmanager
def injected_fixed_bases(fixed: dict[str, list[dict[str, Any]]]) -> Iterator[None]:
    """Scoped dependency injection into immutable v3 write_cases, restored always."""

    previous = campaign.fixed_bases
    campaign.fixed_bases = lambda _helper, _generator, _target: copy.deepcopy(fixed)
    try:
        yield
    finally:
        campaign.fixed_bases = previous


def run(*, output: Path, candidate_output: Path, selection_path: Path, source_model: Path,
        target_model: Path, public_manifest: Path, source_manifest: Path, source_manifest_sha256: str,
        selection_done: Path, selection_done_sha256: str, selection_reservation: Path,
        selector_source: Path, selector_source_sha256: str, eos_ids: list[int], workers: int = 1) -> dict[str, Any]:
    campaign.verify_cpu()
    require(output.absolute() == output.resolve() and not output.exists(), "new output required")
    candidate_projection = candidate_output / "candidate-projection.json"
    payload_path = candidate_output / "private" / "candidate-bases.jsonl"
    candidate_done = candidate_output / "DONE.json"
    document, done = read(candidate_projection), read(candidate_done)
    candidates.validate_projection(document)
    require(done.get("status") == "candidates_ready" and done.get("projection_sha256") == sha(candidate_projection)
            and document["candidate_payload_sha256"] == sha(payload_path), "candidate artifact binding differs")
    selection = verify_selection_chain(selection_path=selection_path, done_path=selection_done,
        done_sha256=selection_done_sha256, reservation_path=selection_reservation,
        selector_source=selector_source, selector_source_sha256=selector_source_sha256,
        candidate_projection_sha256=sha(candidate_projection))
    manifest_files = verify_v4_source_manifest(source_manifest, source_manifest_sha256)
    input_hashes = {"candidate_projection_sha256": sha(candidate_projection), "candidate_payload_sha256": sha(payload_path),
                    "candidate_done_sha256": sha(candidate_done), "selection_sha256": sha(selection_path),
                    "selection_done_sha256": sha(selection_done), "selection_reservation_sha256": sha(selection_reservation),
                    "selector_source_sha256": sha(selector_source), "source_manifest_sha256": sha(source_manifest)}
    bindings = campaign.verify_model_files(public_manifest, source_model, target_model, eos_ids)
    helper, generator = campaign.load_helpers(HERE)
    source, target = campaign.load_tokenizers(source_model, target_model, eos_ids)
    reproduced_rows, reproduced = reproduce_candidates(helper, generator, target)
    require(reproduced_rows == document["candidates"]
            and hash_json(reproduced_rows) == document["candidate_projection_sha256"],
            "candidate projection is not reproducible from the fixed v4 seeds")
    fixed = chosen_bases(selection, reproduced)
    output.mkdir(mode=0o700)
    runtime = {"preparation_workers": workers, "process_start_method": "spawn" if workers > 1 else "serial",
               "maximum_pending_tasks": 2 * workers if workers > 1 else 1, "shared_tokenizer_threads": False}
    sources = manifest_files
    config = {"schema_version": CONFIG_SCHEMA, "selection_sha256": sha(selection_path), "selected_rows_sha256": selection["selection_sha256"],
              "selection_done_sha256": sha(selection_done), "selection_reservation_sha256": sha(selection_reservation),
              "selector_source_sha256": sha(selector_source), "candidate_projection_sha256": sha(candidate_projection),
              "candidate_payload_sha256": sha(payload_path), "splits": {name: {"seed": seed, "bases": count} for name, (seed, count) in SPLITS.items()},
              "budgets": list(campaign.BUDGETS), "max_new_tokens": 8, "source": bindings["source"]["path"], "target": bindings["target"]["path"],
              "tokenizer_bindings": bindings, "public_model_manifest_sha256": campaign.PUBLIC_MANIFEST_SHA256,
              "target_generation_eos_ids": eos_ids, "target_runtime_config": campaign.RUNTIME_TARGET,
              "source_manifest_sha256": source_manifest_sha256, "source_files_sha256": sources, "runtime": runtime,
              "historical_freshness_policy": {"required_original_host_audit": True, "expected_excluded_identities": 2326,
                  "historical_union_sha256": campaign.HISTORICAL_UNION_SHA256,
                  "extension_generation_audit_sha256": campaign.EXTENSION_AUDIT_SHA256,
                  "required_preflight_selection": True, "selection_is_outcome_independent": True},
              "placement_policy": "selected base_index % 3, shared across all budgets", "no_generation_or_geometry_retries": True,
              "no_model_or_training_outcome_used_for_selection": True}
    write_new(output / "RESERVED.json", {"schema_version": SCHEMA, "started_at": time.time(), **input_hashes,
        "source_sha256": sources, "runtime": runtime, "config_content_sha256": hash_json(config)})
    try:
        write_new(output / "config.json", config)
        with injected_fixed_bases(fixed):
            identities, private_artifacts, summary = campaign.write_cases(
                output, helper, generator, source, target, eos_ids, workers=workers,
                worker_paths=(HERE, source_model, target_model),
            )
        require(identities == expected_identity_rows(fixed) and len(identities) == 194,
                "actual prepared identities differ from old-host selection")
        require(input_hashes == {"candidate_projection_sha256": sha(candidate_projection), "candidate_payload_sha256": sha(payload_path),
            "candidate_done_sha256": sha(candidate_done), "selection_sha256": sha(selection_path), "selection_done_sha256": sha(selection_done),
            "selection_reservation_sha256": sha(selection_reservation), "selector_source_sha256": sha(selector_source),
            "source_manifest_sha256": sha(source_manifest)}, "candidate/selection/source bytes changed during preparation")
        require(verify_v4_source_manifest(source_manifest, source_manifest_sha256) == manifest_files
                and campaign.verify_model_files(public_manifest, source_model, target_model, eos_ids) == bindings,
                "source or tokenizer bytes changed during preparation")
        require(verify_selection_chain(selection_path=selection_path, done_path=selection_done,
            done_sha256=selection_done_sha256, reservation_path=selection_reservation,
            selector_source=selector_source, selector_source_sha256=selector_source_sha256,
            candidate_projection_sha256=sha(candidate_projection)) == selection,
            "selection chain changed during preparation")
        campaign.verify_cpu()
        projection = {"schema_version": PROJECTION_SCHEMA, "identities": identities, "identity_projection_sha256": hash_json(identities),
                      "fresh_bases": 194, "fresh_identities": 388,
                      "private_artifacts_sha256": private_artifacts, "summary": summary, "config_sha256": sha(output / "config.json"),
                      "source_manifest_sha256": source_manifest_sha256, "reservation_sha256": sha(output / "RESERVED.json"), "runtime": runtime,
                      "cpu_only": True, "cuda_initialized": False, "model_parameters_loaded": False,
                      "prior_private_cases_read": False, "historical_freshness": "pending", "old_registry_transferred": False,
                      "private_case_text_or_tokens_in_projection": False}
        write_new(output / "projection.json", projection)
        terminal = {key: value for key, value in projection.items() if key != "identities"}
        terminal.update(schema_version=SCHEMA, status="prepared_pending_freshness", training_admissible=False,
                        projection_sha256=sha(output / "projection.json"), finished_at=time.time())
        write_new(output / "DONE.json", terminal)
        campaign.verify_cpu()
        return terminal
    except BaseException as error:
        write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "error_type": type(error).__name__,
                    "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(), "reservation_sha256": sha(output / "RESERVED.json")})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("output", "candidate-output", "selection", "selection-done", "selection-reservation", "selector-source", "source-model", "target-model", "public-manifest", "source-manifest"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--eos-id", type=int, action="append", required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--selection-done-sha256", required=True)
    parser.add_argument("--selector-source-sha256", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(output=args.output, candidate_output=args.candidate_output, selection_path=args.selection,
        source_model=args.source_model, target_model=args.target_model, public_manifest=args.public_manifest,
        source_manifest=args.source_manifest, source_manifest_sha256=args.source_manifest_sha256,
        selection_done=args.selection_done, selection_done_sha256=args.selection_done_sha256,
        selection_reservation=args.selection_reservation, selector_source=args.selector_source,
        selector_source_sha256=args.selector_source_sha256,
        eos_ids=args.eos_id, workers=args.workers)


if __name__ == "__main__":
    main()
