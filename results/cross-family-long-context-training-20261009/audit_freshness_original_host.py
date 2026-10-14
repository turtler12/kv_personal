"""Original-host CPU audit of a new hash-only factual-identity projection.

The prior registry and training schedule are read only in place. This audit emits
counts, input/source hashes and a preparation-bound attestation, never old IDs,
text, token arrays or tensors. An artifact SHA is a binding, not a signature.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from collections import Counter
from types import ModuleType
from typing import Any

ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
MACHINE_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
SCHEMA = "scale72-long-context-original-host-freshness/v1"
PROJECTION_SCHEMA = "scale72-long-context-fresh-identity-projection/v1"
PREPARATION_SCHEMA = "scale72-long-context-preparation/v1"
SOURCE_VERSION = "long-context-freshness-audit-src-v1"
HISTORICAL_UNION_SHA256 = "bfbe5510baeee746808e4496e9f94404ca7c48c1e6799e27ea18850caf616aac"
LEGACY_MANIFEST_SHA256 = "af8dea922885e04a458917f6b35c88ec7b98a52a166d2b8b578726b5fe80972f"
LEGACY_HELPER_SHA256 = "610326680143221f72b8f184519716ca846684b228ceb403f2fd16e5e5d6a759"
EXTENSION_AUDIT_SHA256 = "50c262591e18259d13fdab57e5c17cb648a8a040d660221b34510dc63bb9a0f4"
EXTENSION_CPU_SHA256 = "4a2d1738423886740a75523fb7138fb1d8f4bca65f46af1079e9e1962110d248"
SPLITS = {"smoke": 2, "train": 64, "development": 64, "final": 64}
PROJECTION_KEYS = {"schema_version", "identities", "identity_projection_sha256", "fresh_bases", "fresh_identities",
                   "config_sha256", "source_manifest_sha256", "private_artifacts_sha256", "summary", "reservation_sha256",
                   "cpu_only", "cuda_initialized", "model_parameters_loaded", "prior_private_cases_read",
                   "historical_freshness", "old_registry_transferred", "private_case_text_or_tokens_in_projection", "runtime"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def is_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def write_new(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        stream.write((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
    path.chmod(0o400)


def verify_host(root: Path) -> None:
    require(root == ROOT and root.resolve() == root, "original canonical root required")
    require(sha(Path("/etc/machine-id")) == MACHINE_SHA256, "original host identity differs")
    require(Path(sys.executable).absolute() == root / "runtime-v2/bin/python", "original pinned CPU interpreter required")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA must be hidden")
    torch = sys.modules.get("torch")
    require(torch is None or not torch.cuda.is_initialized(), "CUDA initialized")


def verify_sources(path: Path, expected_sha256: str) -> dict[str, Any]:
    require(is_digest(expected_sha256) and sha(path) == expected_sha256, "auditor source manifest differs")
    source = read(path)
    require(source.get("version") == SOURCE_VERSION and set(source.get("files", {})) == {"audit_freshness_original_host.py"},
            "auditor source inventory differs")
    require(Path(__file__).resolve() == path.parent.resolve() / "audit_freshness_original_host.py"
            and source["files"]["audit_freshness_original_host.py"] == sha(Path(__file__)), "auditor source changed")
    return source


def historical_union(root: Path) -> tuple[set[str], dict[str, Any]]:
    manifest_path = root / "context-extension-src-v1/deployment-manifest.json"
    helper_path = manifest_path.parent / "prepare_context_extension_v1.py"
    require(sha(manifest_path) == LEGACY_MANIFEST_SHA256 and sha(helper_path) == LEGACY_HELPER_SHA256,
            "immutable old exclusion helper changed")
    require(read(manifest_path)["files"][helper_path.name] == LEGACY_HELPER_SHA256, "old helper manifest binding differs")
    helper_bytes = helper_path.read_bytes()
    require(hashlib.sha256(helper_bytes).hexdigest() == LEGACY_HELPER_SHA256, "old helper changed before loading")
    helper = ModuleType("_frozen_context_extension_exclusions")
    helper.__file__ = str(helper_path)
    exec(compile(helper_bytes, str(helper_path), "exec"), helper.__dict__)
    before = helper.verify_inputs(root)
    old, old_proof, _ = helper.load_exclusions(root)
    require(old == sorted(set(old)) and len(old) == 2196 and hash_json(old) == HISTORICAL_UNION_SHA256,
            "historical 2196-identity union differs")
    audit_path = root / "context-extension-v1/prepare/generation-audit.json"
    cpu_path = root / "context-extension-v1/audit/CPU-proof.json"
    require(sha(audit_path) == EXTENSION_AUDIT_SHA256 and sha(cpu_path) == EXTENSION_CPU_SHA256,
            "completed extension identity proof changed")
    audit, cpu = read(audit_path), read(cpu_path)
    require(audit.get("validation_passed") is True and cpu.get("validation_passed") is True
            and cpu.get("generation_audit_sha256") == EXTENSION_AUDIT_SHA256
            and audit["exclusions"]["excluded_identities_sha256"] == HISTORICAL_UNION_SHA256
            and cpu.get("excluded_identities_sha256") == HISTORICAL_UNION_SHA256
            and cpu.get("fresh_exclusion_overlap") == 0, "extension exclusion verification differs")
    rows = audit["case_projection"]
    require(len(rows) == 195 and hash_json(rows) == audit["case_projection_sha256"], "extension projection differs")
    extension = {row[key] for row in rows for key in ("original_identity_sha256", "wrong_identity_sha256")}
    require(len(extension) == 130 and all(is_digest(value) for value in extension) and not extension.intersection(old),
            "extension identity coverage or old overlap differs")
    union = set(old) | extension
    require(len(union) == 2326, "complete old identity union differs")
    require(helper.verify_inputs(root) == before and sha(helper_path) == LEGACY_HELPER_SHA256
            and sha(manifest_path) == LEGACY_MANIFEST_SHA256 and sha(audit_path) == EXTENSION_AUDIT_SHA256
            and sha(cpu_path) == EXTENSION_CPU_SHA256, "old input bytes changed during audit")
    return union, {"historical_union_sha256": HISTORICAL_UNION_SHA256, "historical_identities": 2196,
                   "extension_generation_audit_sha256": EXTENSION_AUDIT_SHA256, "extension_cpu_proof_sha256": EXTENSION_CPU_SHA256,
                   "extension_identities": 130, "excluded_identities": 2326, "excluded_union_sha256": hash_json(sorted(union)),
                   "legacy_source_manifest_sha256": LEGACY_MANIFEST_SHA256, "legacy_helper_sha256": LEGACY_HELPER_SHA256,
                   "historical_input_sha256": before,
                   "old_private_schedule_read_in_place": old_proof["private_training_schedule_read_for_identity_exclusion"],
                   "old_final_data_bytes_read": False, "old_registry_exported": False}


def validate_projection(projection: dict[str, Any], done: dict[str, Any], projection_sha256: str) -> set[str]:
    require(set(projection) == PROJECTION_KEYS and projection.get("schema_version") == PROJECTION_SCHEMA,
            "unexpected or missing safe projection field")
    require(done.get("schema_version") == PREPARATION_SCHEMA and done.get("status") == "prepared_pending_freshness"
            and done.get("training_admissible") is False and done.get("projection_sha256") == projection_sha256,
            "preparation terminal binding differs")
    for field in PROJECTION_KEYS - {"schema_version", "identities"}:
        require(done.get(field) == projection[field], "projection/terminal metadata differs")
    require(type(projection["fresh_bases"]) is int and projection["fresh_bases"] == 194
            and type(projection["fresh_identities"]) is int and projection["fresh_identities"] == 388,
            "fresh base/identity count differs")
    require(projection["cpu_only"] is True and projection["historical_freshness"] == "pending"
            and all(projection[key] is False for key in ("cuda_initialized", "model_parameters_loaded", "prior_private_cases_read",
                    "old_registry_transferred", "private_case_text_or_tokens_in_projection")), "preparation scope flags differ")
    runtime = projection["runtime"]
    require(set(runtime) == {"preparation_workers", "process_start_method", "maximum_pending_tasks", "shared_tokenizer_threads"}
            and type(runtime["preparation_workers"]) is int and 1 <= runtime["preparation_workers"] <= 16,
            "preparation runtime inventory/count differs")
    workers = runtime["preparation_workers"]
    require(runtime["process_start_method"] == ("spawn" if workers > 1 else "serial")
            and type(runtime["maximum_pending_tasks"]) is int
            and runtime["maximum_pending_tasks"] == (2 * workers if workers > 1 else 1)
            and runtime["shared_tokenizer_threads"] is False, "bounded worker runtime differs")
    for field in ("config_sha256", "source_manifest_sha256", "reservation_sha256", "identity_projection_sha256"):
        require(is_digest(projection[field]), "invalid projection binding digest")
    artifacts = projection["private_artifacts_sha256"]
    require(set(artifacts) == {f"private/{split}-cases.jsonl" for split in SPLITS}
            and all(is_digest(value) for value in artifacts.values()), "private artifact hash-only inventory differs")
    require(set(projection["summary"]) == set(SPLITS), "summary split inventory differs")
    for split, count in SPLITS.items():
        stats = projection["summary"][split]
        expected_counts = {"bases": count, "factual_identities": 2 * count, "contexts": 20 * count,
                           "questions": 160 * count, "supervised_tokens": 320 * count}
        require(set(stats) == set(expected_counts) | {"placement_counts", "per_budget"}
                and all(type(stats[key]) is int and stats[key] == value for key, value in expected_counts.items()),
                "summary count or approved field inventory differs")
        placements = {str(key): value for key, value in sorted(Counter(index % 3 for index in range(count)).items())}
        require(stats["placement_counts"] == placements
                and all(type(value) is int for value in stats["placement_counts"].values()), "placement summary differs")
        require(set(stats["per_budget"]) == {str(value) for value in (8192, 16384, 32768, 49152, 65536)},
                "summary budget inventory differs")
        for budget, geometry in stats["per_budget"].items():
            require(set(geometry) == {"contexts", "source_tokens", "target_prefix_tokens", "max_question_suffix_tokens", "unused_budget_tokens"}
                    and type(geometry["contexts"]) is int and geometry["contexts"] == count * 4,
                    "summary context geometry differs")
            for field in ("source_tokens", "target_prefix_tokens", "max_question_suffix_tokens", "unused_budget_tokens"):
                interval = geometry[field]
                require(set(interval) == {"min", "max"} and all(type(value) is int for value in interval.values())
                        and 0 <= interval["min"] <= interval["max"], "summary scalar range differs")
            require(geometry["source_tokens"]["max"] <= 131072
                    and geometry["target_prefix_tokens"]["max"] < int(budget)
                    and geometry["max_question_suffix_tokens"]["min"] > 0, "summary context capacity differs")
    rows = projection["identities"]
    require(isinstance(rows, list) and len(rows) == 194 and hash_json(rows) == projection["identity_projection_sha256"],
            "identity projection digest/count differs")
    expected = [(split, index) for split, count in SPLITS.items() for index in range(count)]
    identifiers, bases = set(), set()
    for row, (split, index) in zip(rows, expected, strict=True):
        require(set(row) == {"split", "base_index", "base_id_sha256", "original_identity_sha256", "wrong_identity_sha256", "filler_placement"},
                "identity row may contain only approved hash/count fields")
        require(row["split"] == split and type(row["base_index"]) is int and row["base_index"] == index
                and type(row["filler_placement"]) is int and row["filler_placement"] == index % 3,
                "split order or outcome-independent placement differs")
        require(is_digest(row["base_id_sha256"]) and row["base_id_sha256"] not in bases, "base identifier repeats")
        bases.add(row["base_id_sha256"])
        pair = [row["original_identity_sha256"], row["wrong_identity_sha256"]]
        require(all(is_digest(value) for value in pair) and len(set(pair)) == 2 and not identifiers.intersection(pair),
                "new factual identities repeat across bases/splits")
        identifiers.update(pair)
    require(Counter(row["split"] for row in rows) == Counter(SPLITS) and len(identifiers) == 388,
            "split coverage differs")
    return identifiers


def run(*, root: Path, projection_path: Path, done_path: Path, output: Path,
        source_manifest: Path, source_manifest_sha256: str) -> dict[str, Any]:
    verify_host(root)
    source = verify_sources(source_manifest, source_manifest_sha256)
    hashes = {"projection_sha256": sha(projection_path), "preparation_done_sha256": sha(done_path)}
    projection, done = read(projection_path), read(done_path)
    fresh = validate_projection(projection, done, hashes["projection_sha256"])
    require(output.absolute() == output.resolve() and not output.exists(), "new canonical audit output required")
    output.mkdir(mode=0o700)
    write_new(output / "RESERVED.json", {"schema_version": SCHEMA, "started_at": time.time(), **hashes,
                                       "source_manifest_sha256": source_manifest_sha256})
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        old, history = historical_union(root)
        overlap = fresh.intersection(old)
        require(not overlap, "new factual identities overlap previous experiments")
        require(sha(projection_path) == hashes["projection_sha256"] and sha(done_path) == hashes["preparation_done_sha256"]
                and verify_sources(source_manifest, source_manifest_sha256) == source, "fresh preparation/source changed")
        verify_host(root)
        result = {"schema_version": SCHEMA, "validation_passed": True, "status": "passed", **hashes, **history,
                  "identity_projection_sha256": projection["identity_projection_sha256"],
                  "fresh_preparation_source_manifest_sha256": projection["source_manifest_sha256"],
                  "config_sha256": projection["config_sha256"], "fresh_bases": 194, "fresh_identities": 388,
                  "split_bases": SPLITS, "historical_overlap": 0, "internal_split_overlap": 0,
                  "source_manifest_sha256": source_manifest_sha256, "auditor_sha256": sha(Path(__file__)),
                  "reservation_sha256": sha(output / "RESERVED.json"), "finished_at": time.time(),
                  "cpu_only": True, "cuda_initialized": False, "model_parameters_loaded": False,
                  "new_private_cases_read": False, "new_token_payloads_read": False,
                  "artifact_hash_is_cryptographic_signature": False}
        write_new(output / "ATTESTATION.json", result)
        write_new(output / "DONE.json", {"schema_version": SCHEMA, "status": "passed", "validation_passed": True,
                  "attestation_sha256": sha(output / "ATTESTATION.json"), **hashes,
                  "reservation_sha256": sha(output / "RESERVED.json"), "finished_at": time.time()})
        return result
    except BaseException as error:
        write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "finished_at": time.time(),
                  "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                  "reservation_sha256": sha(output / "RESERVED.json"), **hashes})
        raise
    finally:
        sys.dont_write_bytecode = previous_bytecode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    for name in ("projection", "preparation-done", "output", "source-manifest"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    args = parser.parse_args()
    try:
        result = run(root=args.root, projection_path=args.projection, done_path=args.preparation_done,
                     output=args.output, source_manifest=args.source_manifest, source_manifest_sha256=args.source_manifest_sha256)
    except BaseException as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__,
                          "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()}), file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps({key: result[key] for key in ("validation_passed", "fresh_identities", "excluded_identities", "historical_overlap")}))


if __name__ == "__main__":
    main()
