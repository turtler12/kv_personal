from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import ALL_EVALS
from campaigns.qwen38_flagship_hillclimb_20261122.materialize_final_contract import (
    EXCLUDED_EVAL,
    FORMAT,
    SUPERSET_EVAL,
    ContractError,
    materialize,
)


def _bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2) + "\n").encode()


def _item(name: str) -> dict[str, str]:
    return {"doc": f"doc:{name}", "id": f"item:{name}", "prompt_sha256": hashlib.sha256(name.encode()).hexdigest()}


def _entry(items: list[dict[str, str]], *, requested_n: int | None = None, skipped: int = 0) -> dict[str, object]:
    return {
        "items": items,
        "items_sha256": hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "n": len(items),
        "requested_n": len(items) if requested_n is None else requested_n,
        "skipped": skipped,
    }


def _source(tmp_path: Path) -> tuple[Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    evals = list(ALL_EVALS)
    evals.insert(evals.index(SUPERSET_EVAL), EXCLUDED_EVAL)
    manifest = {
        "schema_version": 1,
        "datasets": {eval_id.removesuffix("@off"): {"n": 1} for eval_id in reversed(evals)},
        "item_lock": "original item lock",
    }
    shared = _item("math-prefix")
    lock_evals = {eval_id: _entry([_item(eval_id)]) for eval_id in reversed(evals)}
    lock_evals[EXCLUDED_EVAL] = _entry([shared])
    lock_evals[SUPERSET_EVAL] = _entry([shared, _item("math-suffix")])
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_bytes(_bytes(manifest))
    item_lock = {
        "schema_version": 2,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "selection": {
            "kind": "pair_items_of",
            "pipeline": "configs/pipelines/qwen3.5-4b-q38-taskmaps-frozen-parity-20261122.toml",
            "pair": "qwen3.5-4b__qwen3.8-27b",
        },
        "evals": lock_evals,
    }
    item_lock_path = tmp_path / "item-lock.json"
    item_lock_path.write_bytes(_bytes(item_lock))
    return manifest_path, item_lock_path


def test_materializes_exact_canonical_contract_deterministically(tmp_path: Path) -> None:
    manifest_path, item_lock_path = _source(tmp_path)
    outputs = []
    for directory in (tmp_path / "one", tmp_path / "two"):
        output_manifest = directory / "manifest.json"
        output_lock = directory / "item-lock.json"
        materialize(manifest_path, item_lock_path, output_manifest, output_lock)
        outputs.append((output_manifest.read_bytes(), output_lock.read_bytes()))

    assert outputs[0] == outputs[1]
    manifest = json.loads(outputs[0][0])
    item_lock = json.loads(outputs[0][1])
    assert list(manifest["datasets"]) == [eval_id.removesuffix("@off") for eval_id in ALL_EVALS]
    assert list(item_lock["evals"]) == list(ALL_EVALS)
    assert EXCLUDED_EVAL not in item_lock["evals"]
    assert item_lock["manifest_sha256"] == hashlib.sha256(outputs[0][0]).hexdigest()
    for payload in (manifest, item_lock):
        derivation = payload["derivation"]
        assert derivation["format"] == FORMAT
        assert derivation["canonical_evals"] == list(ALL_EVALS)
        assert derivation["exclusions"] == [
            {
                "comparison": "ordered item id and prompt_sha256",
                "eval_id": EXCLUDED_EVAL,
                "reason": "redundant exact prefix subset of retained parity_math500@off",
                "retained_eval_id": SUPERSET_EVAL,
                "verified_prefix_items": 1,
            }
        ]


def test_rejects_nonmatching_math_prefix_without_outputs(tmp_path: Path) -> None:
    manifest_path, item_lock_path = _source(tmp_path)
    lock = json.loads(item_lock_path.read_text())
    lock["evals"][EXCLUDED_EVAL] = _entry([_item("different")])
    item_lock_path.write_bytes(_bytes(lock))
    output_manifest = tmp_path / "out" / "manifest.json"
    output_lock = tmp_path / "out" / "item-lock.json"

    with pytest.raises(ContractError, match="not an exact id/prompt-digest prefix"):
        materialize(manifest_path, item_lock_path, output_manifest, output_lock)

    assert not output_manifest.exists()
    assert not output_lock.exists()


def test_rejects_unbound_source_and_existing_output(tmp_path: Path) -> None:
    manifest_path, item_lock_path = _source(tmp_path)
    manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")
    with pytest.raises(ContractError, match="does not bind"):
        materialize(manifest_path, item_lock_path, tmp_path / "a.json", tmp_path / "b.json")

    manifest_path, item_lock_path = _source(tmp_path / "fresh")
    existing = tmp_path / "existing.json"
    existing.write_text("do not replace\n")
    with pytest.raises(ContractError, match="both output paths must be new"):
        materialize(manifest_path, item_lock_path, existing, tmp_path / "new.json")
    assert existing.read_text() == "do not replace\n"


def test_real_frozen_contract_has_verified_math_prefix(tmp_path: Path) -> None:
    source = Path("campaigns/frozen_scoring_parity_20261122")
    output_manifest = tmp_path / "manifest.json"
    output_lock = tmp_path / "item-lock.json"
    materialize(source / "manifest.json", source / "item-lock.json", output_manifest, output_lock)

    lock = json.loads(output_lock.read_text())
    assert list(lock["evals"]) == list(ALL_EVALS)
    assert lock["derivation"]["exclusions"][0]["verified_prefix_items"] == 200


def test_schema_v2_preserves_executable_selection_and_counts(tmp_path: Path) -> None:
    manifest_path, item_lock_path = _source(tmp_path)
    lock = json.loads(item_lock_path.read_text())
    for entry in lock["evals"].values():
        entry["requested_n"] = entry["n"] + 2
        entry["skipped"] = 2
    item_lock_path.write_bytes(_bytes(lock))

    output_manifest = tmp_path / "out" / "manifest.json"
    output_lock = tmp_path / "out" / "item-lock.json"
    materialize(manifest_path, item_lock_path, output_manifest, output_lock)

    derived = json.loads(output_lock.read_text())
    assert derived["schema_version"] == 2
    assert derived["selection"] == lock["selection"]
    assert sum(entry["n"] for entry in derived["evals"].values()) == len(ALL_EVALS) + 1
    expected_items = lock["evals"][SUPERSET_EVAL]["items"]
    expected_hash = hashlib.sha256(json.dumps(expected_items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert derived["evals"][SUPERSET_EVAL]["items_sha256"] == expected_hash


def test_rejects_legacy_schema_v1_lock(tmp_path: Path) -> None:
    manifest_path, item_lock_path = _source(tmp_path)
    lock = json.loads(item_lock_path.read_text())
    lock["schema_version"] = 1
    lock.pop("selection")
    for entry in lock["evals"].values():
        entry.pop("requested_n")
        entry.pop("skipped")
    item_lock_path.write_bytes(_bytes(lock))
    with pytest.raises(ContractError, match="schema_version must be 2"):
        materialize(manifest_path, item_lock_path, tmp_path / "manifest.out", tmp_path / "lock.out")


def test_schema_v2_rejects_missing_selection_provenance(tmp_path: Path) -> None:
    manifest_path, item_lock_path = _source(tmp_path)
    lock = json.loads(item_lock_path.read_text())
    lock.pop("selection")
    item_lock_path.write_bytes(_bytes(lock))
    with pytest.raises(ContractError, match="selection provenance"):
        materialize(manifest_path, item_lock_path, tmp_path / "manifest.out", tmp_path / "lock.out")
