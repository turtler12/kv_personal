from __future__ import annotations
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any
import pytest

HERE = Path(__file__).resolve().parent


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load(HERE / "build_evaluation_bundle.py", "matched_builder_test")
producer = load(HERE / "evaluate_phase.py", "matched_producer_contract")


def resolved(tmp_path: Path) -> dict[str, Any]:
    keys = (
        "plan",
        "prospective_inputs",
        "plan_approval",
        "data",
        "data_acceptance",
        "capture_acceptance",
        "capture_result",
        "capture_physical_closure",
        "source_manifest",
        "repeat_training_acceptance",
        "repeat_training_result",
        "repeat_training_physical_closure",
        "repeat_pass_endpoint_02496_metadata",
        "fresh_training_acceptance",
        "fresh_training_result",
        "fresh_training_physical_closure",
        "fresh_coverage_endpoint_02496_metadata",
        "endpoint_frozen",
    )
    paths = {k: tmp_path / f"{k}.json" for k in keys}
    snapshots = {}
    for k, p in paths.items():
        raw = (json.dumps({"key": k}) + "\n").encode()
        snapshots[p] = (raw, subject.binding(raw, p))
    for name in (
        *subject.CODE.values(),
        "compare_matched_fresh.py",
        "evaluation-code-review-v1.json",
    ):
        p = subject.ROOT / name
        snapshots[p] = (name.encode(), subject.binding(name.encode(), p))
    repeat_checkpoint = {"path": "/accepted/repeat.pt", "bytes": 11, "sha256": "a" * 64}
    fresh_checkpoint = {
        "path": "/future/training-budget-contract-v1/fresh.pt",
        "bytes": 12,
        "sha256": "b" * 64,
    }
    values: dict[str, Any] = {k: {"key": k} for k in keys}
    values["repeat_pass_endpoint_02496_metadata"] = {"checkpoint": repeat_checkpoint}
    values["fresh_coverage_endpoint_02496_metadata"] = {"checkpoint": fresh_checkpoint}

    def stat(path: str) -> dict[str, Any]:
        return {
            "path": path,
            "bytes": 1,
            "device": 1,
            "inode": 2,
            "mtime_ns": 3,
        }

    values["repeat_training_physical_closure"] = {
        "endpoint_stat": stat(repeat_checkpoint["path"]),
        "seeded_control_stat": stat("/seed.pt"),
    }
    values["fresh_training_physical_closure"] = {
        "endpoint_stat": stat(fresh_checkpoint["path"])
    }
    base = {
        "helpers": {},
        "fit_physical_closure": {"sha256": "c" * 64},
        "fit_acceptance": {"path": "/fit/a", "bytes": 1, "sha256": "d" * 64},
        "fit_result": {"path": "/fit/r", "bytes": 1, "sha256": "e" * 64},
        "seeded_untrained_checkpoint": {
            "path": "/seed.pt",
            "bytes": 1,
            "sha256": "f" * 64,
        },
        "seeded_untrained_metadata": {
            "path": "/seed.json",
            "bytes": 1,
            "sha256": "0" * 64,
        },
        "accepted_target_model_manifest": {
            "path": "/model.json",
            "bytes": 1,
            "sha256": "1" * 64,
        },
        "manifest": {},
        "cuda": {},
        "lock": {},
        "models": {},
        "dimensions": {},
    }
    bindings = {k: snapshots[p][1] for k, p in paths.items()}
    return {
        "paths": paths,
        "values": values,
        "bindings": bindings,
        "base": base,
        "snapshots": snapshots,
    }


def test_protocol_matches_exact_producer_top_and_future_endpoint_binding(
    tmp_path: Path,
) -> None:
    config, sources, derived = subject.protocol(resolved(tmp_path))
    assert set(config) == producer.TOP_KEYS
    assert config["schema"] == producer.CONFIG_SCHEMA
    assert config["timeout_seconds"] == 1800 and config["inner_timeout_seconds"] == 1680
    assert (
        config["fresh_coverage_endpoint_02496_checkpoint"]["path"]
        == "/future/training-budget-contract-v1/fresh.pt"
    )
    assert (
        config["repeat_pass_endpoint_02496_checkpoint"]["path"] == "/accepted/repeat.pt"
    )
    assert config["output_root"].endswith(
        "/qwen-granite-matched-fresh-coverage-v1/evaluation-v1/attempt-v1"
    )
    assert all("/" not in name for name in {*sources, *derived})
    assert not any(name.endswith(".pt") for name in sources)


def test_checkpoint_anchors_are_three_stat_only_files(tmp_path: Path) -> None:
    config, _, derived = subject.protocol(resolved(tmp_path))
    anchors = json.loads(derived["checkpoint-stat-identities-v1.json"])
    assert anchors["historical_files_hashed"] == 0
    assert len(anchors["files"]) == 3
    assert [row["path"] for row in anchors["files"]] == [
        "/accepted/repeat.pt",
        "/future/training-budget-contract-v1/fresh.pt",
        "/seed.pt",
    ]
    assert (
        config["checkpoint_stat_identities"]["sha256"]
        == subject.binding(
            derived["checkpoint-stat-identities-v1.json"],
            subject.REMOTE / "checkpoint-stat-identities-v1.json",
        )["sha256"]
    )


def test_inputs_fail_closed_before_any_build_outputs() -> None:
    with pytest.raises((FileNotFoundError, ValueError)):
        subject.inputs()
    for name in (
        "upload-v1",
        "protocol-gh200-v1.json",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    ):
        assert not (HERE / name).exists()


def test_frozen_plan_and_all_accepted_evidence_are_required() -> None:
    assert (
        subject.PLAN_SHA256
        == "a55bd4d7e502d457cc3c2c7d5a01cfad3ca1a4b9d0969af37204ac95f7228901"
    )
    assert (
        subject.PROSPECTIVE_SHA256
        == "00db67450e8f04b9fadca7de6d0b1774afa29ff2a1eefa76353a8852d40cdb5e"
    )
    prospective = json.loads(
        (subject.STUDY / "prospective-inputs-v1.json").read_bytes()
    )
    assert len(prospective["accepted_evidence_bindings"]) == 45
    subject.false_flags(prospective, "prospective inputs")
    changed = dict(prospective)
    changed["qualification_allowed"] = True
    with pytest.raises(ValueError, match="qualification flags"):
        subject.false_flags(changed, "prospective inputs")


def test_read_bound_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        subject.read_bound(link)


def test_actual_frozen_inputs_complete_the_producer_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Recompute only a temporary review in memory; all scientific metadata is real.
    original = subject.read_bound

    def read(path: Path) -> tuple[bytes, dict[str, Any]]:
        raw, binding = original(path)
        if path == HERE / "evaluation-code-review-v1.json":
            review = json.loads(raw)
            review["files"] = {
                name: original(HERE / name)[1] for name in subject.REVIEWED
            }
            raw = (json.dumps(review, indent=2, sort_keys=True) + "\n").encode()
            return raw, subject.binding(raw, path)
        return raw, binding

    monkeypatch.setattr(subject, "read_bound", read)
    actual = subject.inputs()
    config, sources, derived = subject.protocol(actual)
    assert set(config) == producer.TOP_KEYS
    assert len(sources) + len(derived) + 1 == 25
    assert (
        config["fit_physical_closure"]["sha256"]
        == "00d1da66511d4747a4bd7d1ed0dcd041040759d83aa24f2483b81ea41dbd2a49"
    )
    assert (
        config["fit_acceptance"]["sha256"]
        == "e7f594f835cc76899f6f5612c03d61a76e6ac9a479f6e80e2c53bbd0997bc28c"
    )
    assert (
        config["fresh_coverage_endpoint_02496_checkpoint"]["sha256"]
        == "b682a83ec6e989abffc7a028f1930fb979fb75b367ce7814894275ff3d04530b"
    )
    assert (
        config["seeded_untrained_checkpoint"]
        == actual["base"]["seeded_untrained_checkpoint"]
    )
