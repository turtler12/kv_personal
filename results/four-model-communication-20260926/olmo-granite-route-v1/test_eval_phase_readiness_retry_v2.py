from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any, Mapping

import pytest


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
RETRY_ROOT = (
    "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
    "evaluation-readiness-retry-v2/attempt-v1"
)


def _load() -> Any:
    path = HERE / "eval_phase_readiness_retry_v2.py"
    spec = importlib.util.spec_from_file_location("route_eval_readiness_retry_v2", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = _load()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _binding(path: Path, remote: str) -> dict[str, Any]:
    return {"path": remote, "bytes": path.stat().st_size, "sha256": _sha(path)}


def _actual_config(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    source = HERE / "evaluation-readiness-retry-v1/protocol-h100-v1.json"
    config = json.loads(source.read_text())
    config["output_root"] = RETRY_ROOT
    config["code"]["driver"] = _binding(
        HERE / "eval_phase_readiness_retry_v2.py",
        RETRY_ROOT.rsplit("/attempt-v1", 1)[0] + "/code-v1/eval_phase.py",
    )
    path = tmp_path / "protocol-h100-v1.json"
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    return config, path


class ActualMetadataResolver:
    """Resolve bound metadata by exact bytes/SHA; never inspect tensor contents."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        driver = HERE / "eval_phase_readiness_retry_v2.py"
        self.cache: dict[tuple[int, str], Path] = {
            (
                int(config["code"]["driver"]["bytes"]),
                str(config["code"]["driver"]["sha256"]),
            ): driver
        }
        self.fit_physical = json.loads((HERE / "fit-physical-closure-v1.json").read_text())
        self.training_physical = json.loads(
            (
                HERE
                / "training-admission-retry-v1/training-physical-closure-v1.json"
            ).read_text()
        )

    def check(self, record: Mapping[str, Any]) -> Path:
        key = (int(record["bytes"]), str(record["sha256"]))
        cached = self.cache.get(key)
        if cached is not None:
            assert cached.stat().st_size == key[0]
            assert _sha(cached) == key[1]
            return cached
        name = Path(str(record["path"])).name
        candidates = []
        for path in RESULTS.rglob(name):
            if (
                path.is_file()
                and not path.is_symlink()
                and path.stat().st_size == key[0]
                and _sha(path) == key[1]
            ):
                candidates.append(path)
        assert candidates, f"no local mirror for bound metadata {record}"
        candidates.sort(key=lambda path: ("retrieved" not in str(path), len(str(path))))
        self.cache[key] = candidates[0]
        return candidates[0]

    def stat_check(self, record: Mapping[str, Any]) -> Path:
        remote = str(record["path"])
        accepted = (
            self.fit_physical.get("tensor_bindings", {}).get(remote) == record
            or self.training_physical.get("endpoint") == record
        )
        assert accepted, f"tensor lacks accepted physical binding: {record}"
        return Path(remote)


def _validate_actual(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    manifest_mutator: Any | None = None,
) -> dict[str, Any]:
    config, config_path = _actual_config(tmp_path)
    resolver = ActualMetadataResolver(config)
    if manifest_mutator is not None:
        manifest_path = resolver.check(config["source_manifest"])
        manifest = json.loads(manifest_path.read_text())
        manifest_mutator(manifest)
        mutated = tmp_path / "combined-manifest.json"
        mutated.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        config["source_manifest"] = _binding(
            mutated, str(config["source_manifest"]["path"])
        )
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        resolver.cache[
            (
                int(config["source_manifest"]["bytes"]),
                str(config["source_manifest"]["sha256"]),
            )
        ] = mutated
    monkeypatch.setattr(subject, "check", resolver.check)
    monkeypatch.setattr(subject, "stat_check", resolver.stat_check)
    return subject.validate_config(config, config_path, _sha(config_path))


def test_v2_has_only_frozen_study_split_and_output_root_deltas() -> None:
    original = (HERE / "eval_phase_readiness_retry.py").read_text()
    retry = (HERE / "eval_phase_readiness_retry_v2.py").read_text()
    old_split = 'source_by_id[donor[c["id"]]]["study_split"] != "validation"'
    new_split = (
        'source_by_id[donor[c["id"]]]["study_split"] != "candidate_validation"'
    )
    old_root = (
        "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
        "evaluation-readiness-retry-v1/attempt-v1"
    )
    assert original.count(old_split) == 1
    assert original.count(old_root) == 1
    assert retry == original.replace(old_split, new_split).replace(
        old_root, RETRY_ROOT
    )


def test_actual_frozen_metadata_completes_full_validate_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    validated = _validate_actual(monkeypatch, tmp_path)
    assert len(validated["dev"]) == 64
    assert {
        validated["source_by_id"][case["id"]]["study_split"]
        for case in validated["dev"]
    } == {"candidate_validation"}
    assert all(
        validated["source_by_id"][validated["donor"][case["id"]]][
            "study_split"
        ]
        == "candidate_validation"
        for case in validated["dev"]
    )


def test_actual_metadata_replay_rejects_old_validation_label(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = json.loads((HERE / "data-v1/cases-v1.json").read_text())
    donor_id = data["validation_cases"][1]["id"]

    def mutate(manifest: dict[str, Any]) -> None:
        row = next(record for record in manifest["records"] if record["case_id"] == donor_id)
        row["study_split"] = "validation"

    with pytest.raises(subject.EvaluationPhaseError, match="wrong-source donor"):
        _validate_actual(monkeypatch, tmp_path, manifest_mutator=mutate)


def test_actual_data_and_capture_use_candidate_validation_exactly() -> None:
    data = json.loads((HERE / "data-v1/cases-v1.json").read_text())
    manifest = json.loads(
        (HERE / "retrieved-capture-v1/run-v1/source/combined-manifest.json").read_text()
    )
    validation_ids = [row["id"] for row in data["validation_cases"]]
    source = {row["case_id"]: row for row in manifest["records"]}
    assert len(validation_ids) == 64
    assert all(row["study_split"] == "candidate_validation" for row in data["validation_cases"])
    assert all(source[case_id]["study_split"] == "candidate_validation" for case_id in validation_ids)
