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


def test_explicit_substitution_does_not_require_envelope_membership(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = _fixture(tmp_path, monkeypatch)
    payload = json.loads(manifest.read_text())
    payload["routes"][0]["source_kind"] = "explicit_substitution"
    envelope_path = tmp_path / payload["envelope"]["path"]
    _write(envelope_path, {"candidates": []})
    payload["envelope"]["sha256"] = _sha(envelope_path)
    _write(manifest, payload)

    _, routes = routing.validate_manifest(manifest)
    assert routes[0]["source_kind"] == "explicit_substitution"


def test_improved_manifest_changes_only_verified_bcb_and_math_routes() -> None:
    directory = Path(__file__).parent
    baseline = json.loads((directory / "BENCHMARK_ROUTING_MANIFEST_20261124.json").read_text())
    improved = json.loads((directory / "BENCHMARK_ROUTING_MANIFEST_IMPROVED_20261124.json").read_text())

    assert improved["format"] == baseline["format"]
    assert improved["envelope"] == baseline["envelope"]
    assert len(improved["routes"]) == 13
    changed = [new for old, new in zip(baseline["routes"], improved["routes"], strict=True) if old != new]
    assert [route["eval_id"] for route in changed] == ["parity_bcb100@off", "parity_math500@off"]

    bcb, math = changed
    assert (bcb["source_kind"], bcb["result_key"], bcb["score"]) == (
        "explicit_substitution", "5d85bec52d19e9e0", "0.56"
    )
    assert bcb["sha256"] == "ea24019d0d4f3aea934c962b93a4b53144c9bd209e047869915aca207bd7a64a"
    assert (bcb["row_count"], bcb["item_population_sha256"], bcb["item_schema_sha256"]) == (
        100,
        "8403d8fbf12e61712f15242a8bd729884a6498b45c627455352d70de8a53fc7a",
        "d2155f8a1d41fba5246535a204df642f1dddaa7a0be37d04ae0643695add07c7",
    )
    assert (math["source_kind"], math["result_key"], math["score"]) == (
        "explicit_substitution", "math500-format-37154c117fb37608", "0.870"
    )
    assert math["sha256"] == "8a8d5c5f77742aee81a59e1797eda1c017c793746227a0e33e6e4b6a59cc0d73"
    assert (math["row_count"], math["item_population_sha256"], math["item_schema_sha256"]) == (
        500,
        "1a277b209f497292da53bd1fcfbabe5a77fb4fdb409a5289792b72bc1856ee09",
        "4d1bd0d50bf0142b06a5b8d0360ecb467b31d3a767654f30d100677385352579",
    )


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
