"""Project frozen stored identities on the original host; never open final.json.

The private registry remains on that host. Only DONE/receipt metadata may be
retrieved. This helper neither generates examples nor imports model libraries.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
OUTPUT = "training-identity-registry-v1"
SCHEMA = "scale72-training-identity-registry/v1"
LOCK_ENV = "SCALE72_IDENTITY_REGISTRY_LOCK_FD"
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
BASES = {"train": 128, "dev": 16, "test": 64, "warmup": 4}
BUCKETS = (128, 256, 512, 1024)
DATA_HASHES = {
    "train.json": "81895b15a43d7ab86b35f4481ab68c0ef997263927502900dbbd586d8e994856",
    "dev.json": "0c806a4250870c3581b17b45514d98fc4c0d87b704102d7759349e90063cdd91",
    "test.json": "f6a463750e86d046ef26911a99892f30de88e7a5d40ab57062d95101424fbe4a",
    "warmup.json": "97d26a6349050249e01a41f795f8f1cbc2fbb4cd379d55faec43919da54de832",
    # Metadata-only anchor; this filename is never passed to a file reader.
    "final.json": "97f8b615d45791e67a40ee88943d4314c6b2feedd3b017c7f502f7fcb5ab57eb",
}
METADATA_HASHES = {
    "src-v9/deployment-manifest.json": "1d36e5c8b4902213ce48499c7dd96ead8ac412a5070c43a6161a9ba9c276428e",
    "src-v9/research/router/research/real_kv_transfer/cross_family_scale72.py": "2c2c37359a591ae4ebb49f7d5c76e83775fb77325321a81578719695291e78db",
    "src-v9/research/router/research/real_kv_transfer/cross_family_speed_experiments.py": "81887e2e7e807995012123fba9f712e0cc4f2257e972a6632a9c7f03601ea15d",
    "src-v9/validate_prepared_v8.py": "15b281e50f02418ad0ba55420cbbbab3c209821b6be5b2ddeef9cce32a6dd808",
    "campaign-v10/config.json": "a922615518cfe66e3a5dc36a6b71eda60514b68daa5b7651a18f23a7cb73305e",
    "campaign-v10/data/hashes.json": "daee76ef45f1bc1b1232f35165afd1d85fcc7d7edb2967d413fc3eee5ffe8f06",
    "campaign-v10/prepare/DONE.json": "ab747b98d44992bdf032702c6ea5f5853669fa9375d4a2c7193da0d4535b2d3e",
    "campaign-v10/prepare/independent-tokenizer-audit.json": "ad9a20efdc4c947edeb333469912531b5fee828778fb6fe625fa43d6e779c5ec",
}
HISTORICAL = "src-v9/historical-excluded-identities.json"
HISTORICAL_SHA256 = "405afc5dfd4b4fd265725df1b7787c3d6a08bc77ad082e38af2e622255c85f5b"
INPUT_HASHES = {**METADATA_HASHES, HISTORICAL: HISTORICAL_SHA256,
    **{f"campaign-v10/data/{split}.json": DATA_HASHES[f"{split}.json"] for split in BASES}}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def exact(actual: Any, expected: Any, message: str) -> None:
    require(canonical(actual) == canonical(expected), message)


def is_sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def project_identities(splits: dict[str, Any], historical: Any) -> tuple[list[str], dict[str, Any]]:
    """Only stored identity/structural fields affect this pure projection."""
    require(set(splits) == set(BASES), "projection split inventory differs")
    require(isinstance(historical, list) and len(historical) == 1004
            and all(is_sha(value) for value in historical) and len(set(historical)) == 1004,
            "historical identity registry differs")
    owners: dict[str, tuple[str, str]] = {}
    counts = {}
    for split, base_count in BASES.items():
        rows = splits[split]
        require(isinstance(rows, list) and len(rows) == base_count * 4, "frozen split row count differs")
        groups: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
        seen_rows: set[str] = set()
        for row in rows:
            require(isinstance(row, dict), "frozen row must be an object")
            base, row_id, bucket = row.get("base_id"), row.get("id"), row.get("bucket")
            original, wrong = row.get("original_identity"), row.get("wrong_identity")
            require(isinstance(base, str) and bool(base) and isinstance(row_id, str) and bool(row_id)
                    and row_id not in seen_rows and type(bucket) is int and bucket in BUCKETS,
                    "frozen structural identity fields differ")
            require(is_sha(original) and is_sha(wrong) and original != wrong, "stored factual identities differ")
            seen_rows.add(row_id)
            groups[base].append((bucket, original, wrong))
            for value in (original, wrong):
                require(value not in owners or owners[value] == (split, base), "factual identities overlap bases or splits")
                owners[value] = (split, base)
        require(len(groups) == base_count, "frozen base count differs")
        for group in groups.values():
            require(Counter(item[0] for item in group) == Counter(BUCKETS)
                    and len({item[1] for item in group}) == len({item[2] for item in group}) == 1,
                    "base identity or bucket coverage drifts across frozen variants")
        counts[split] = {"rows": len(rows), "bases": len(groups), "identities": base_count * 2}
    current = set(owners)
    require(len(current) == 424, "current identity coverage differs")
    overlap = current & set(historical)
    require(not overlap, "current identities conflict with bound historical exclusion proof")
    registry = sorted(current | set(historical))
    return registry, {"splits": counts, "current_identities": len(current), "historical_identities": len(historical),
        "historical_current_overlap": len(overlap), "registry_identities": len(registry), "stored_identity_fields_only": True}


def verify_metadata(metadata: dict[str, Any]) -> None:
    manifest = metadata["src-v9/deployment-manifest.json"]
    require(manifest.get("version") == "src-v9" and isinstance(manifest.get("files"), dict), "frozen source manifest differs")
    for name, sha256 in {**METADATA_HASHES, HISTORICAL: HISTORICAL_SHA256}.items():
        if name.startswith("src-v9/") and name != "src-v9/deployment-manifest.json":
            require(manifest["files"].get(name.removeprefix("src-v9/")) == sha256, "frozen derivation source differs")
    config = metadata["campaign-v10/config.json"]
    exact(config.get("excluded_identities"), {"path": str(ROOT / HISTORICAL), "sha256": HISTORICAL_SHA256}, "historical source binding differs")
    require(config.get("train_count") == 128 and config.get("train_buckets") == list(BUCKETS)
            and config.get("source_code_sha256", {}).get("cross_family_scale72.py") == METADATA_HASHES[
                "src-v9/research/router/research/real_kv_transfer/cross_family_scale72.py"], "frozen data producer differs")
    exact(metadata["campaign-v10/data/hashes.json"], DATA_HASHES, "frozen dataset hash manifest differs")
    done = metadata["campaign-v10/prepare/DONE.json"]
    expected = {"config_sha256": METADATA_HASHES["campaign-v10/config.json"],
        "data_hash_manifest_sha256": METADATA_HASHES["campaign-v10/data/hashes.json"],
        "excluded_identities_sha256": HISTORICAL_SHA256, "excluded_identity_count": 1004,
        "frozen_identity_count": 424, "gpu_used": False}
    exact({key: done.get(key) for key in expected}, expected, "preparation receipt differs")
    proof = metadata["campaign-v10/prepare/independent-tokenizer-audit.json"]
    expected = {"schema_version": "scale72-residual-only-preparation-validation/v1", "validation_passed": True,
        "gpu_used": False, "rows_per_split": {**{name: n * 4 for name, n in BASES.items()}, "final": 256},
        "total_frozen_rows_checked": 1104, "frozen_identities": 424, "historical_exclusions": 1004,
        "config_sha256": METADATA_HASHES["campaign-v10/config.json"], "evaluation_data_byte_identical": True,
        "audit_script_sha256": METADATA_HASHES["src-v9/validate_prepared_v8.py"]}
    exact({key: proof.get(key) for key in expected}, expected, "existing identity reconstruction proof differs")
    exact(proof.get("protocol_metadata", {}).get("data_hashes"), DATA_HASHES, "proof dataset binding differs")


def safe(root: Path, relative: str) -> Path:
    path = root / relative
    require(not Path(relative).is_absolute() and ".." not in Path(relative).parts and path.resolve() == path,
            "input/output path is not canonical")
    return path


def require_cpu_host_lock(root: Path) -> int:
    require(root == ROOT and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "canonical original-host CPU execution required")
    require(Path(sys.executable).absolute() == ROOT / "runtime-v2/bin/python", "pinned CPU interpreter required")
    require(digest(Path("/etc/machine-id").read_bytes()) == MACHINE_ID_SHA256, "original-host machine identity differs")
    torch = sys.modules.get("torch")
    require(torch is None or not torch.cuda.is_initialized(), "CUDA is already initialized")
    value = os.environ.get(LOCK_ENV, "")
    require(value.isdecimal(), "inherited campaign lock descriptor required")
    descriptor = int(value)
    actual, expected = os.fstat(descriptor), safe(root, "h100-campaign.lock").stat()
    require((actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino), "inherited campaign lock inode differs")
    with safe(root, "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise ValueError("campaign lock is not held")
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return actual.st_ino


def write_new(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        stream.write(canonical(value))
    path.chmod(0o444)


def run(root: Path = ROOT) -> dict[str, Any]:
    lock_inode = require_cpu_host_lock(root)
    script = Path(__file__).resolve()
    require(script.is_relative_to(root), "registry helper must be deployed inside the campaign root")
    script_sha = digest(script.read_bytes())
    output = safe(root, OUTPUT)
    output.mkdir(exist_ok=False)
    reservation = {"schema_version": SCHEMA, "status": "reserved", "started_at": time.time(),
        "machine_id_sha256": MACHINE_ID_SHA256, "lock_inode": lock_inode, "script_sha256": script_sha,
        "input_sha256": INPUT_HASHES, "cpu_only": True}
    write_new(output / "RESERVED.json", reservation)
    try:
        inputs, metadata = {}, {}
        splits = {}
        historical = None
        for relative, expected in INPUT_HASHES.items():
            raw = safe(root, relative).read_bytes()
            require(digest(raw) == expected, "frozen input hash differs: " + relative)
            inputs[relative] = {"sha256": expected, "file_bytes": len(raw), "read_passes": 1, "bytes_read": len(raw)}
            if relative in METADATA_HASHES:
                if relative.endswith(".json"):
                    metadata[relative] = json.loads(raw)
            elif relative == HISTORICAL:
                historical = json.loads(raw)
            else:
                splits[Path(relative).stem] = json.loads(raw)
        verify_metadata(metadata)
        registry, counts = project_identities(splits, historical)
        # No semantic text field is consulted; release parsed private examples.
        del splits, historical
        for relative, expected in INPUT_HASHES.items():
            raw = safe(root, relative).read_bytes()
            require(digest(raw) == expected, "frozen input changed during projection: " + relative)
            inputs[relative]["read_passes"] += 1
            inputs[relative]["bytes_read"] += len(raw)
        require(digest(script.read_bytes()) == script_sha, "registry helper changed during projection")
        require(require_cpu_host_lock(root) == lock_inode, "CPU admission or inherited lock changed during projection")
        write_new(output / "registry.json", registry)
        result = {"schema_version": SCHEMA, "status": "complete", "validation_passed": True,
            "finished_at": time.time(), "script_sha256": script_sha,
            "reservation_sha256": digest((output / "RESERVED.json").read_bytes()),
            "registry_sha256": digest((output / "registry.json").read_bytes()), **counts,
            "input_artifacts": inputs, "cpu_only": True, "cuda_initialized": False,
            "final_identities_covered_by_test_superset": True,
            "final_coverage_basis": "Pinned V10 preparation source and independent proof; current stored identities reproduce all424 existing identities.",
            "final_file_hash_from_metadata_only": DATA_HASHES["final.json"], "final_file_rehashed": False,
            "held_out_development_file_bytes_read_for_exclusion": inputs["campaign-v10/data/dev.json"]["bytes_read"],
            "held_out_test_file_bytes_read_for_exclusion": inputs["campaign-v10/data/test.json"]["bytes_read"],
            "held_out_text_materialized_by_json_parser": True, "held_out_text_fields_inspected": False,
            "held_out_identities_used_only_for_exclusion": True, "held_out_based_ranking": False,
            "training_on_held_out_examples": False, "final_data_bytes_read": False, "final_file_bytes_read": 0,
            "model_inference_performed": False, "model_outcomes_accessed": False, "private_payloads_exported": False,
            "registry_must_remain_on_original_host": True, "prefixes_answers_tokens_or_raw_ids_emitted": False}
        write_new(output / "DONE.json", result)
        output.chmod(0o555)
        return result
    except BaseException as error:
        write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "finished_at": time.time(),
            "script_sha256": script_sha, "error_type": type(error).__name__, "error_sha256": digest(str(error).encode()),
            "reservation_sha256": digest((output / "RESERVED.json").read_bytes())})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = run(args.root.resolve())
    print(json.dumps({key: result[key] for key in ("validation_passed", "registry_sha256", "registry_identities")}))


if __name__ == "__main__":
    main()
