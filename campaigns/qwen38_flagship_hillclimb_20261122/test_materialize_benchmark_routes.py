from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import materialize_benchmark_routes as routing
from campaigns.qwen38_flagship_hillclimb_20261122.competitor_gap_gate import GateError, verify_routing_provenance


def _write(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value, indent=2) + "\n")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(routing, "_target_ids", lambda: ("eval-a",))
    root = tmp_path / "root"
    result = root / "results" / "a.jsonl"
    result.parent.mkdir(parents=True)
    header = {"header": {"result_key": "key-a", "eval_id": "eval-a", "arm_label": "native:test"}}
    rows = [header, {"id": "item-1", "score": 1}, {"id": "item-2", "score": 0}]
    result.write_text("".join(json.dumps(row) + "\n" for row in rows))
    population = hashlib.sha256(b"item-1\nitem-2\n").hexdigest()
    schema = hashlib.sha256(b"id\nscore\n").hexdigest()
    candidate = {
        "eval_id": "eval-a", "physical_eval_id": "eval-a", "arm": "native:test",
        "root": str(root), "path": "results/a.jsonl", "result_key": "key-a",
        "score": "0.5", "total": 2, "present": 2, "scored": 2, "complete": True,
        "artifact_sha256": [{"path": "results/a.jsonl", "sha256": _sha(result)}],
    }
    envelope = _write(tmp_path / "envelope.json", {"candidates": [candidate]})
    route = {
        "eval_id": "eval-a", "source_kind": "envelope_candidate", "arm": "native:test",
        "root": str(root), "path": "results/a.jsonl", "sha256": _sha(result), "score": "0.5",
        "total": 2, "physical_eval_id": "eval-a", "result_key": "key-a", "score_rowlog": None,
        "artifacts": candidate["artifact_sha256"], "row_count": 2,
        "item_population_sha256": population, "item_schema_sha256": schema,
    }
    return _write(tmp_path / "manifest.json", {
        "format": routing.MANIFEST_FORMAT,
        "envelope": {"path": "envelope.json", "sha256": _sha(envelope)},
        "routes": [route],
    })


def test_materializes_exact_arm_deterministically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(routing, "compare", lambda path: ())
    scorecard, provenance = routing.materialize(manifest, tmp_path / "out")
    assert json.loads(scorecard.read_text()) == {
        "format": routing.SCORECARD_FORMAT, "scores": {"eval-a": {"score": "0.5"}}
    }
    proof = json.loads(provenance.read_text())
    assert proof["routes"][0]["item_count"] == 2
    assert proof["routes"][0]["item_population_sha256"]
    verify_routing_provenance(scorecard, provenance)


def test_rejects_item_oracle_checksum_and_population_tampering(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = _fixture(tmp_path, monkeypatch)
    payload = json.loads(manifest.read_text())
    payload["item_routes"] = {"item-1": "arm-a"}
    _write(manifest, payload)
    with pytest.raises(routing.RoutingError, match="exactly"):
        routing.validate_manifest(manifest)

    manifest = _fixture(tmp_path / "second", monkeypatch)
    payload = json.loads(manifest.read_text())
    payload["routes"][0]["item_population_sha256"] = "0" * 64
    _write(manifest, payload)
    with pytest.raises(routing.RoutingError, match="population or schema mismatch"):
        routing.validate_manifest(manifest)


def test_gate_provenance_binding_rejects_scorecard_change(tmp_path: Path) -> None:
    scorecard = _write(tmp_path / "scorecard.json", {
        "format": routing.SCORECARD_FORMAT, "scores": {"eval-a": {"score": "0.6"}}
    })
    provenance = _write(tmp_path / "provenance.json", {
        "format": routing.PROVENANCE_FORMAT, "scorecard_sha256": _sha(scorecard),
        "routes": [{"eval_id": "eval-a"}],
    })
    verify_routing_provenance(scorecard, provenance)
    scorecard.write_text(scorecard.read_text().replace("0.6", "0.7"))
    with pytest.raises(GateError, match="checksum mismatch"):
        verify_routing_provenance(scorecard, provenance)
