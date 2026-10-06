from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

import build_training_identity_registry_v1 as registry

HERE = Path(__file__).resolve().parent


def identity(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def fixture_inputs() -> tuple[dict[str, Any], list[str]]:
    historical = [identity(f"historical-{n}") for n in range(1004)]
    splits = {
        split: [
            {
                "id": f"{split}-{base}-{bucket}",
                "base_id": f"{split}-{base}",
                "bucket": bucket,
                "original_identity": identity(f"{split}-{base}-original"),
                "wrong_identity": identity(f"{split}-{base}-wrong"),
                "prefix": "PRIVATE",
                "wrong_prefix": "PRIVATE",
                "answer": "PRIVATE",
            }
            for base in range(count)
            for bucket in registry.BUCKETS
        ]
        for split, count in registry.BASES.items()
    }
    return splits, historical


def test_projection_complete_and_sorted() -> None:
    values, counts = registry.project_identities(*fixture_inputs())
    assert len(values) == len(set(values)) == 1428
    assert values == sorted(values)
    assert counts["current_identities"] == 424
    assert counts["splits"]["test"] == {"bases": 64, "rows": 256, "identities": 128}
    assert "PRIVATE" not in json.dumps((values, counts))


@pytest.mark.parametrize(
    "mutation",
    [
        "historical_duplicate",
        "historical_overlap",
        "historical_invalid",
        "missing_split",
        "duplicate_row",
        "duplicate_base_identity",
        "split_overlap",
        "missing_row",
        "invalid_identity",
        "same_identity",
        "bucket_bool",
        "bucket_duplicate",
        "cross_variant_identity",
    ],
)
def test_projection_refuses_invalid_coverage(mutation: str) -> None:
    splits, historical = fixture_inputs()
    row = splits["train"][0]
    if mutation == "historical_duplicate":
        historical[0] = historical[1]
    elif mutation == "historical_overlap":
        historical[0] = row["original_identity"]
    elif mutation == "historical_invalid":
        historical[0] = "not-sha"
    elif mutation == "missing_split":
        del splits["test"]
    elif mutation == "duplicate_row":
        splits["train"][1]["id"] = row["id"]
    elif mutation == "duplicate_base_identity":
        splits["train"][4]["original_identity"] = row["original_identity"]
    elif mutation == "split_overlap":
        splits["test"][0]["original_identity"] = row["original_identity"]
    elif mutation == "missing_row":
        splits["warmup"].pop()
    elif mutation == "invalid_identity":
        row["original_identity"] = "bad"
    elif mutation == "same_identity":
        row["wrong_identity"] = row["original_identity"]
    elif mutation == "bucket_bool":
        row["bucket"] = True
    elif mutation == "bucket_duplicate":
        row["bucket"] = 256
    elif mutation == "cross_variant_identity":
        row["original_identity"] = identity("new-variant")
    with pytest.raises(ValueError):
        registry.project_identities(splits, historical)


def test_projection_never_consults_semantic_text() -> None:
    class StoredFieldsOnly(dict):
        def get(self, key: str, default: Any = None) -> Any:
            assert key in {
                "base_id",
                "id",
                "bucket",
                "original_identity",
                "wrong_identity",
            }
            return super().get(key, default)

    splits, historical = fixture_inputs()
    projected = {
        name: [StoredFieldsOnly(row) for row in rows] for name, rows in splits.items()
    }
    assert registry.project_identities(
        projected, historical
    ) == registry.project_identities(splits, historical)


def real_metadata() -> dict[str, Any]:
    metadata = {}
    for name, expected in registry.METADATA_HASHES.items():
        if not name.endswith(".json"):
            continue
        path = (
            HERE / "deployment-manifest-v9.json"
            if name.startswith("src-v9/")
            else HERE / "remote-evidence" / name
        )
        raw = path.read_bytes()
        assert registry.digest(raw) == expected
        metadata[name] = json.loads(raw)
    return metadata


def test_existing_metadata_proves_final_test_derivation_without_final_read() -> None:
    registry.verify_metadata(real_metadata())
    assert "campaign-v10/data/final.json" not in registry.INPUT_HASHES
    assert len(registry.INPUT_HASHES) == 13


@pytest.mark.parametrize(
    "mutation",
    ["proof_failed", "final_hash", "proof_source", "final_count", "config", "manifest"],
)
def test_proof_metadata_mutations(mutation: str) -> None:
    metadata = real_metadata()
    proof = metadata["campaign-v10/prepare/independent-tokenizer-audit.json"]
    if mutation == "proof_failed":
        proof["validation_passed"] = 1
    elif mutation == "final_hash":
        proof["protocol_metadata"]["data_hashes"]["final.json"] = "a" * 64
    elif mutation == "proof_source":
        proof["audit_script_sha256"] = "a" * 64
    elif mutation == "final_count":
        proof["rows_per_split"]["final"] = 255
    elif mutation == "config":
        metadata["campaign-v10/config.json"]["excluded_identities"]["sha256"] = "a" * 64
    else:
        metadata["src-v9/deployment-manifest.json"]["files"][
            "validate_prepared_v8.py"
        ] = "a" * 64
    with pytest.raises(ValueError):
        registry.verify_metadata(metadata)


@pytest.fixture
def run_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    splits, historical = fixture_inputs()
    inputs = {
        registry.HISTORICAL: historical,
        **{f"campaign-v10/data/{name}.json": rows for name, rows in splits.items()},
    }
    pins = {}
    for name, value in inputs.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = registry.canonical(value)
        path.write_bytes(raw)
        pins[name] = registry.digest(raw)
    script = tmp_path / "source/build_training_identity_registry_v1.py"
    script.parent.mkdir()
    script.write_text("# synthetic source fixture\n")
    monkeypatch.setattr(registry, "__file__", str(script))
    monkeypatch.setattr(registry, "INPUT_HASHES", pins)
    monkeypatch.setattr(registry, "require_cpu_host_lock", lambda _: 123)
    monkeypatch.setattr(registry, "verify_metadata", lambda _: None)
    return tmp_path


def test_exclusive_run_truthful_io_and_no_final_or_text_export(
    run_fixture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = []
    original_read = Path.read_bytes

    def checked_read(path: Path) -> bytes:
        assert path.name != "final.json"
        reads.append(path)
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", checked_read)
    result = registry.run(run_fixture)
    for name, item in result["input_artifacts"].items():
        assert reads.count(run_fixture / name) == item["read_passes"] == 2
        assert item["bytes_read"] == 2 * item["file_bytes"]
    assert result["held_out_development_file_bytes_read_for_exclusion"] > 0
    assert result["held_out_test_file_bytes_read_for_exclusion"] > 0
    assert (
        result["final_data_bytes_read"] is False
        and result["final_file_bytes_read"] == 0
    )
    output = run_fixture / registry.OUTPUT
    for path in output.iterdir():
        assert "PRIVATE" not in path.read_text()
        assert "train-0-" not in path.read_text()
    assert (
        registry.digest((output / "registry.json").read_bytes())
        == result["registry_sha256"]
    )
    with pytest.raises(FileExistsError):
        registry.run(run_fixture)
    # Restore fixture permissions so temporary cleanup remains portable.
    output.chmod(0o755)


def test_hash_mismatch_preserves_failed_attempt(run_fixture: Path) -> None:
    path = run_fixture / "campaign-v10/data/test.json"
    path.write_text("PRIVATE CHANGED INPUT")
    with pytest.raises(ValueError, match="hash differs"):
        registry.run(run_fixture)
    output = run_fixture / registry.OUTPUT
    assert (output / "FAILED.json").exists()
    assert (
        not (output / "registry.json").exists() and not (output / "DONE.json").exists()
    )
    assert "PRIVATE" not in (output / "FAILED.json").read_text()
    with pytest.raises(FileExistsError):
        registry.run(run_fixture)


def test_input_changed_after_projection_is_refused(
    run_fixture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = registry.project_identities

    def mutated(
        splits: dict[str, Any], historical: Any
    ) -> tuple[list[str], dict[str, Any]]:
        result = original(splits, historical)
        (run_fixture / "campaign-v10/data/train.json").write_text("[]")
        return result

    monkeypatch.setattr(registry, "project_identities", mutated)
    with pytest.raises(ValueError, match="changed during projection"):
        registry.run(run_fixture)
    assert not (run_fixture / registry.OUTPUT / "DONE.json").exists()


def test_canonical_paths_and_unadmitted_host_refuse(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="canonical"):
        registry.safe(tmp_path, "../escape")
    with pytest.raises(ValueError, match="original-host"):
        registry.require_cpu_host_lock(tmp_path)


def test_inherited_lock_and_raw_newline_machine_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    monkeypatch.setattr(
        registry.sys, "executable", str(tmp_path / "runtime-v2/bin/python")
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    raw = b"machine-id-with-newline\n"
    monkeypatch.setattr(registry, "MACHINE_ID_SHA256", registry.digest(raw))
    original = Path.read_bytes
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda path: raw if path == Path("/etc/machine-id") else original(path),
    )
    lock_path = tmp_path / "h100-campaign.lock"
    with lock_path.open("a+") as lock:
        monkeypatch.setenv(registry.LOCK_ENV, str(lock.fileno()))
        with pytest.raises(ValueError, match="not held"):
            registry.require_cpu_host_lock(tmp_path)
        registry.fcntl.flock(
            lock.fileno(), registry.fcntl.LOCK_EX | registry.fcntl.LOCK_NB
        )
        assert (
            registry.require_cpu_host_lock(tmp_path) == os.fstat(lock.fileno()).st_ino
        )
        monkeypatch.setattr(registry, "MACHINE_ID_SHA256", registry.digest(raw.strip()))
        with pytest.raises(ValueError, match="machine identity"):
            registry.require_cpu_host_lock(tmp_path)
