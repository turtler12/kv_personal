from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch


SCRIPT = Path(__file__).with_name("capture_reuse.py")
SPEC = importlib.util.spec_from_file_location("capture_reuse", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
REUSE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = REUSE
SPEC.loader.exec_module(REUSE)

GEOMETRY = REUSE.CaptureGeometry(1, 2, 1, 3)
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(root)),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def make_capture_root(tmp_path: Path):
    capture_root = tmp_path / "previous" / "capture"
    shards = capture_root / "shards"
    shards.mkdir(parents=True)
    entries = []
    case_ids = []
    for index in range(128):
        case_id = f"train-{index:03d}"
        tokens = index % 4 + 1
        value = {
            "source": torch.arange(tokens * 2, dtype=torch.bfloat16).reshape(1, tokens, 2),
            "target": torch.arange(tokens * 3, dtype=torch.bfloat16).reshape(1, tokens, 3),
            "source_tokens": tokens + 7,
            "target_tokens": tokens,
        }
        shard = shards / f"{index:05d}.pt"
        torch.save(value, shard)
        entries.append(REUSE._DATA.capture_manifest_entry(
            shard, root=capture_root, index=index, case_id=case_id,
            capture=value, geometry=GEOMETRY,
        ))
        case_ids.append(case_id)
    train_path = tmp_path / "train-cases.json"
    train_cases = [{"id": case_id} for case_id in case_ids]
    train_path.write_text(json.dumps(train_cases))
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"frozen checkpoint")
    identity = {
        "alignment": "overlap",
        "checkpoint_sha256": sha256(checkpoint_path),
        "source": "/models/source",
        "source_attention": "sdpa",
        "target": "/models/target",
        "train_cases_sha256": REUSE._canonical_sha256(train_cases),
    }
    manifest_path = capture_root / "capture-manifest.json"
    manifest_path.write_text(json.dumps({
        "schema": REUSE._DATA.CAPTURE_SCHEMA,
        "identity": identity,
        "captures": entries,
    }))
    done_path = capture_root / "DONE.json"
    done_path.write_text(json.dumps({
        "captures": 128, "manifest_sha256": sha256(manifest_path), "stage": "capture",
    }))
    exit_path = capture_root / "exit.json"
    exit_path.write_text(json.dumps({
        "exit_code": 0, "stage": "capture", "status": "done",
    }))
    protocol_path = tmp_path / "old-protocol.json"
    protocol_path.write_text(json.dumps({
        "training": {"alignment": "overlap", "source_attention": "sdpa"},
        "checkpoint": {**binding(checkpoint_path, tmp_path), "step": 512},
        "models": {
            "source": {"path": "/models/source"},
            "target": {"path": "/models/target"},
        },
        "data": {"train_cases": binding(train_path, tmp_path)},
    }))
    bindings = {
        "manifest": binding(manifest_path, tmp_path),
        "done": binding(done_path, tmp_path),
        "exit": binding(exit_path, tmp_path),
        "protocol": binding(protocol_path, tmp_path),
    }
    return capture_root, case_ids, identity, bindings


def validate(tmp_path: Path, capture_root: Path, case_ids, identity, bindings, **changes):
    arguments = {
        "capture_root": capture_root,
        "expected_case_ids": case_ids,
        "geometry": GEOMETRY,
        "expected_identity": identity,
        "expected_bindings": bindings,
        "binding_root": tmp_path,
    }
    arguments.update(changes)
    return REUSE.validate_reusable_capture(**arguments)


def test_validates_all_128_shards_and_returns_durable_receipt_without_writes(tmp_path):
    capture_root, case_ids, identity, bindings = make_capture_root(tmp_path)
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))
    receipt = validate(tmp_path, capture_root, case_ids, identity, bindings)
    after = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))

    assert before == after
    assert receipt["schema"] == "cross-family-capture-reuse-receipt/v1"
    assert receipt["capture_root"] == str(capture_root.resolve())
    assert receipt["capture_manifest"] == str((capture_root / "capture-manifest.json").resolve())
    assert receipt["capture_count"] == 128
    assert receipt["capture_identity"] == identity
    assert receipt["lifecycle"] == {
        "exit_code": 0,
        "done_captures": 128,
        "done_manifest_sha256": bindings["manifest"]["sha256"],
    }
    json.dumps(receipt)


def test_fails_closed_on_shard_drift_or_wrong_geometry(tmp_path):
    capture_root, case_ids, identity, bindings = make_capture_root(tmp_path)
    shard = capture_root / "shards" / "00073.pt"
    payload = bytearray(shard.read_bytes())
    payload[len(payload) // 2] ^= 1
    shard.write_bytes(payload)
    with pytest.raises(ValueError, match="SHA-256 differ"):
        validate(tmp_path, capture_root, case_ids, identity, bindings)

    capture_root, case_ids, identity, bindings = make_capture_root(tmp_path / "geometry")
    wrong_geometry = REUSE.CaptureGeometry(1, 99, 1, 3)
    with pytest.raises(ValueError, match="shape differs"):
        validate(
            tmp_path / "geometry", capture_root, case_ids, identity, bindings,
            geometry=wrong_geometry,
        )


@pytest.mark.parametrize("failure", ["exit", "done", "manifest", "protocol"])
def test_lifecycle_manifest_and_protocol_are_exactly_bound(tmp_path, failure):
    capture_root, case_ids, identity, bindings = make_capture_root(tmp_path)
    if failure == "exit":
        (capture_root / "exit.json").write_text(json.dumps({
            "exit_code": 1, "stage": "capture", "status": "failed",
        }))
        bindings["exit"] = binding(capture_root / "exit.json", tmp_path)
        match = "successful completion"
    elif failure == "done":
        (capture_root / "DONE.json").write_text(json.dumps({
            "captures": 127,
            "manifest_sha256": bindings["manifest"]["sha256"],
            "stage": "capture",
        }))
        bindings["done"] = binding(capture_root / "DONE.json", tmp_path)
        match = "complete capture manifest"
    elif failure == "manifest":
        manifest = capture_root / "capture-manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b" ")
        match = "manifest bytes or SHA-256"
    else:
        protocol = tmp_path / "old-protocol.json"
        value = json.loads(protocol.read_text())
        value["checkpoint"]["sha256"] = "d" * 64
        protocol.write_text(json.dumps(value))
        bindings["protocol"] = binding(protocol, tmp_path)
        match = "checkpoint bytes or SHA-256"
    with pytest.raises(ValueError, match=match):
        validate(tmp_path, capture_root, case_ids, identity, bindings)


def test_rejects_identity_or_binding_inventory_substitution(tmp_path):
    capture_root, case_ids, identity, bindings = make_capture_root(tmp_path)
    wrong_identity = dict(identity, source_attention="eager")
    with pytest.raises(ValueError, match="manifest identity"):
        validate(
            tmp_path, capture_root, case_ids, identity, bindings,
            expected_identity=wrong_identity,
        )
    bindings["extra"] = bindings["done"]
    with pytest.raises(ValueError, match="contain exactly"):
        validate(tmp_path, capture_root, case_ids, identity, bindings)
