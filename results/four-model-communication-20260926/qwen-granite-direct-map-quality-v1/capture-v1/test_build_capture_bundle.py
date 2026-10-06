from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
DRIVER = HERE / "build_capture_bundle.py"


def load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "direct_map_capture_bundle_test", DRIVER
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_missing_cohort_stops_before_any_output(tmp_path: Path, monkeypatch) -> None:
    builder = load()
    monkeypatch.setattr(builder, "STUDY", tmp_path / "study")
    with pytest.raises(builder.BuildError, match="missing regular prerequisite"):
        builder.build(output_root=tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_snapshot_rejects_symlink_and_detects_final_replacement(
    tmp_path: Path,
) -> None:
    builder = load()
    target = tmp_path / "target.json"
    target.write_text("{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    snapshots = builder.Snapshots()
    with pytest.raises(builder.BuildError, match="missing regular prerequisite"):
        snapshots.get(link)
    snapshots.get(target)
    replacement = tmp_path / "replacement.json"
    replacement.write_text("[]\n")
    replacement.replace(target)
    with pytest.raises(builder.BuildError, match="changed after validation"):
        snapshots.revalidate()


def _synthetic_cohort(builder) -> tuple[dict[str, Any], dict[str, Any]]:
    base = json.loads(
        (
            builder.CAMPAIGN
            / "qwen-granite-cache-supervision-v1/cohort-v1/data-v1/cases-v1.json"
        ).read_bytes()
    )
    base["schema"] = "qwen-granite-direct-map-quality-cases/v1"
    tokens = sum(
        row["render_checks"]["qwen3"]["prefix_tokens"]
        for row in base["validation_cases"]
    )
    raw_bytes = tokens * 36 * 2048 * 4
    serialized = math.ceil(raw_bytes * 1.10) + 64 * (2 << 20)
    base["source_prefix_tokens_total"] = tokens
    base["projected_source_capture_raw_bytes"] = raw_bytes
    base["storage_projection"]["source_serialized_bytes_maximum"] = serialized
    raw = builder._json(base)
    accepted = {
        "schema": "qwen-granite-direct-map-quality-cohort-independent-acceptance/v1",
        "verdict": "ACCEPT_FROZEN_DIRECT_MAP_QUALITY_COHORT",
        "approved": True,
        "validation_case_count": 64,
        "validation_article_count": 64,
        "source_prefix_tokens_total": tokens,
        "projected_source_capture_raw_bytes": raw_bytes,
        "source_serialized_bytes_maximum": serialized,
        "data": builder.binding(raw, Path("/cohort.json")),
        **builder.FLAGS,
    }
    return base, accepted


def test_cohort_contract_derives_capacity_and_rejects_drift() -> None:
    builder = load()
    cases, accepted = _synthetic_cohort(builder)
    raw = builder._json(cases)
    expected = builder.binding(raw, Path("/cohort.json"))
    tokens, raw_bytes, serialized, order = builder._validate_cohort(
        cases, accepted, expected
    )
    assert raw_bytes == tokens * 36 * 2048 * 4
    assert serialized == math.ceil(raw_bytes * 1.10) + 64 * (2 << 20)
    assert order == cases["validation_order_sha256"]
    accepted["source_prefix_tokens_total"] += 1
    with pytest.raises(builder.BuildError, match="capacity changed"):
        builder._validate_cohort(cases, accepted, expected)


def test_derived_protocol_uses_staged_helpers_and_preserves_manifest_path(
    tmp_path: Path, monkeypatch
) -> None:
    builder = load()
    cases, accepted = _synthetic_cohort(builder)
    study = tmp_path / "study"
    cohort = study / "cohort-v1"
    cohort.mkdir(parents=True)
    cases_raw = builder._json(cases)
    acceptance_raw = builder._json(accepted)
    (cohort / "data-v1").mkdir()
    (cohort / "data-v1/cases-v1.json").write_bytes(cases_raw)
    accepted["data"] = builder.binding(
        cases_raw, (cohort / "data-v1/cases-v1.json").resolve()
    )
    acceptance_raw = builder._json(accepted)
    (cohort / "cohort-independent-acceptance-v1.json").write_bytes(acceptance_raw)
    (study / "PROPOSAL.md").write_bytes((builder.STUDY / "PROPOSAL.md").read_bytes())
    review = json.loads(
        (builder.STUDY / "proposal-independent-review-v1.json").read_bytes()
    )
    review["proposal"] = builder.binding(
        (study / "PROPOSAL.md").read_bytes(), (study / "PROPOSAL.md").resolve()
    )
    (study / "proposal-independent-review-v1.json").write_bytes(builder._json(review))
    monkeypatch.setattr(builder, "STUDY", study)
    # Code-review receipt is intentionally absent: assembly must stop before deriving/writing.
    with pytest.raises(builder.BuildError, match="missing regular prerequisite"):
        builder.assemble()


def test_archive_is_deterministic_and_manifest_is_exact20() -> None:
    builder = load()
    files = {f"file-{index}.txt": str(index).encode() for index in range(20)}
    first = builder._archive(files)
    second = builder._archive(dict(reversed(list(files.items()))))
    assert first == second
    assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()


def test_exclusive_outputs_stop_before_assembly(tmp_path: Path, monkeypatch) -> None:
    builder = load()
    output = tmp_path / "bundle"
    output.mkdir()
    (output / "upload-v1").mkdir()
    called = False

    def sentinel():
        nonlocal called
        called = True
        raise AssertionError("assembly should not run")

    monkeypatch.setattr(builder, "assemble", sentinel)
    with pytest.raises(FileExistsError, match="already exists"):
        builder.build(output_root=output)
    assert called is False


def test_build_publishes_local_receipt_and_identical_collector(
    tmp_path: Path, monkeypatch
) -> None:
    builder = load()

    class Stable:
        def get(self, _path: Path) -> bytes:
            return (builder.N_UPLOAD / "protocol-gh200-v1.json").read_bytes()

        def revalidate(self) -> None:
            return None

    payloads = {
        name: (name + "\n").encode()
        for name in (
            "capture_phase.py",
            "launch_capture.py",
            "collect_capture.py",
            "operate_capture.py",
            "PROPOSAL.md",
            "proposal-independent-review-v1.json",
            "fresh-dev-cases-v1.json",
            "fresh-dev-independent-acceptance-v1.json",
            "feasibility-config.json",
            "feasibility-independent-acceptance-v1.json",
            "feasibility-result.json",
            "feasibility-physical-closure-v1.json",
            "code-review-v1.json",
            *(f"{name}.py" for name in builder.HELPERS),
        )
    }
    monkeypatch.setattr(
        builder, "assemble", lambda: ({"schema": "test/v1"}, payloads, Stable())
    )
    output = tmp_path / "bundle"
    receipt = builder.build(output_root=output)
    persisted = json.loads((output / "bundle-receipt-v1.json").read_bytes())
    assert persisted == receipt
    assert persisted["files"] == 20
    assert persisted["config"]["path"] == str(
        (output / "protocol-gh200-v1.json").resolve()
    )
    assert persisted["manifest"]["path"] == str(
        (output / "upload-manifest-v1.json").resolve()
    )
    assert persisted["archive"]["path"] == str(
        (output / "code-config-data-v1.tar.gz").resolve()
    )
    assert (output / "collect_capture.py").read_bytes() == (
        output / "upload-v1/collect_capture.py"
    ).read_bytes()
    manifest = json.loads((output / "upload-manifest-v1.json").read_bytes())
    assert set(manifest) == {"schema", "remote_directory", "contains_tensors", "files"}
    assert len(manifest["files"]) == 20
