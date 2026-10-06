import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import pytest

P = Path(__file__).with_name("build_evaluation_bundle.py")
spec = importlib.util.spec_from_file_location("repeat_eval_builder_tested", P)
assert spec and spec.loader
builder = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = builder
spec.loader.exec_module(builder)
Q = Path(__file__).with_name("evaluate_phase.py")
phase_spec = importlib.util.spec_from_file_location("repeat_eval_phase_for_builder", Q)
assert phase_spec and phase_spec.loader
phase = importlib.util.module_from_spec(phase_spec)
sys.modules[phase_spec.name] = phase
phase_spec.loader.exec_module(phase)


def test_protocol_matches_exact_producer_top_and_actual_dev(tmp_path, monkeypatch):
    paths = {}
    for key in builder.paths():
        path = tmp_path / (key + (".txt" if key in {"plan", "comparator"} else ".json"))
        path.write_text("x" if path.suffix == ".txt" else "{}")
        paths[key] = path
    actual = builder.STUDY / "data-v1/fresh-dev-cases-v1.json"
    assert len(json.loads(actual.read_text())["case_ids"]) == 64
    paths["fresh_dev_cases"] = actual
    values = {key: {} for key, path in paths.items() if path.suffix == ".json"}
    values["accepted_endpoint_01536_metadata"] = {
        "checkpoint": {"path": "/accepted.pt", "bytes": 1, "sha256": "a" * 64}
    }
    values["repeat_endpoint_02496_metadata"] = {
        "checkpoint": {"path": "/repeat.pt", "bytes": 1, "sha256": "b" * 64}
    }

    def identity(path):
        return {"path": path, "bytes": 1, "device": 1, "inode": 1, "mtime_ns": 1}

    values["coverage_training_physical_closure"] = {
        "endpoint_stat": identity("/accepted.pt"),
        "seeded_control_stat": identity("/seed.pt"),
    }
    values["repeat_training_physical_closure"] = {
        "endpoint_stat": identity("/repeat.pt")
    }
    base = json.loads(builder.BASE.read_text())
    base["seeded_untrained_checkpoint"] = {
        "path": "/seed.pt",
        "bytes": 1,
        "sha256": "c" * 64,
    }
    base["seeded_untrained_metadata"] = {
        "path": "/seed.json",
        "bytes": 1,
        "sha256": "d" * 64,
    }
    snapshots = {
        path.resolve(): builder.read_bound(path) for path in paths.values()
    }
    for path in (builder.AMENDMENT, builder.FAILURE, builder.CLARIFICATION):
        snapshots[path] = builder.read_bound(path)
    for name in (*builder.CODE.values(), "compare_repeat_pass.py"):
        snapshots[(builder.ROOT / name).resolve()] = builder.read_bound(
            builder.ROOT / name
        )
    review = tmp_path / "evaluation-code-review-v1.json"
    review.write_text("{}")
    snapshots[(builder.ROOT / "evaluation-code-review-v1.json").resolve()] = builder.read_bound(review)
    config, sources, derived = builder.protocol(
        {
            "base": base,
            "paths": paths,
            "values": values,
            "snapshots": snapshots,
        }
    )
    assert set(config) == phase.TOP_KEYS
    assert config["repeat_pass_endpoint_02496_checkpoint"]["path"] == "/repeat.pt"
    assert (config["timeout_seconds"], config["inner_timeout_seconds"]) == (2400, 2280)
    assert set(config["code"]) == {"driver", "launcher", "collector"}
    assert json.loads(derived["checkpoint-stat-identities-v1.json"])[
        "historical_files_hashed"
    ] == 0
    assert all("/" not in name for name in sources | derived)
    payload = {**sources, **derived}
    assert {
        "retry-amendment-v1.json",
        "previous-failure-evidence-v1.json",
        "previous-failure-clarification-v1.json",
    } <= set(payload)
    memory = io.BytesIO()
    with tarfile.open(fileobj=memory, mode="w") as archive:
        for name, raw in sorted(payload.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    memory.seek(0)
    with tarfile.open(fileobj=memory, mode="r") as archive:
        assert archive.getnames() == sorted(payload)
        for name, expected in payload.items():
            stream = archive.extractfile(name)
            assert stream is not None and stream.read() == expected
    config_path = tmp_path / "protocol-gh200-v1.json"
    config_path.write_text(json.dumps(config, sort_keys=True))
    monkeypatch.setattr(phase, "check", lambda _record: Path(str(phase.__file__)))
    monkeypatch.setattr(phase, "stat_check", lambda _record: Path(str(phase.__file__)))
    monkeypatch.setattr(
        phase, "validate_prerequisites", lambda _config: {"actual_dev_cases": 64}
    )
    claimed = hashlib.sha256(config_path.read_bytes()).hexdigest()
    assert phase.validate_config(config, config_path, claimed) == {
        "actual_dev_cases": 64
    }


def test_inputs_fail_closed_before_future_acceptances(monkeypatch, tmp_path):
    monkeypatch.setattr(builder, "STUDY", tmp_path)
    try:
        builder.inputs()
    except (FileNotFoundError, ValueError):
        pass
    else:
        raise AssertionError("builder accepted absent prerequisites")


def test_snapshot_rejects_final_component_symlink(tmp_path):
    target = tmp_path / "target.json"
    target.write_text("{}")
    link = tmp_path / "evidence.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        builder.snapshot_file(link, {})


def test_retry_lineage_exact_and_strict_zero_clarified():
    snapshots = {}

    def snapshot(path):
        return builder.snapshot_file(path, snapshots)

    amendment = json.loads(builder.AMENDMENT.read_bytes())
    failure = json.loads(builder.FAILURE.read_bytes())
    clarification = json.loads(builder.CLARIFICATION.read_bytes())
    builder.validate_retry(
        amendment,
        failure,
        clarification,
        snapshot(builder.AMENDMENT)[1],
        snapshot(builder.FAILURE)[1],
        snapshot(builder.CLARIFICATION)[1],
        snapshot,
    )
    changed = json.loads(json.dumps(amendment))
    changed["failed_output"]["strict_zero_receipt_produced"] = False
    with pytest.raises(ValueError, match="amendment"):
        builder.validate_retry(
            changed,
            failure,
            clarification,
            snapshot(builder.AMENDMENT)[1],
            snapshot(builder.FAILURE)[1],
            snapshot(builder.CLARIFICATION)[1],
            snapshot,
        )


def _record(path):
    return {"path": str(path), "bytes": 1, "sha256": "a" * 64}


def _accepted_fixture():
    bindings = {}
    values = {}
    cases = {"case_ids_sha256": "d" * 64, **builder.FLAGS}
    bindings["fresh_dev_cases"] = _record("fresh.json")
    values["fresh_dev_cases"] = cases
    values["fresh_dev_acceptance"] = {
        "schema": "qwen-granite-repeat-pass-fresh-dev-independent-acceptance/v1",
        "verdict": "ACCEPT_FROZEN_FRESH_DEV_COHORT",
        "approved": True,
        "candidate": bindings["fresh_dev_cases"],
        "cases": 64,
        "final_dev_frozen": True,
        "ordered_case_ids_sha256": "d" * 64,
        **builder.FLAGS,
    }
    phases = (
        (
            "dev_capture", "qwen-granite-repeat-pass-source-capture",
            "ACCEPT_VALID_REPEAT_PASS_SOURCE_CAPTURE_PHASE",
            "PASS_REPEAT_PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        ),
        (
            "repeat_training", "qwen-granite-repeat-pass-training",
            "ACCEPT_VALID_REPEAT_PASS_TRAINING_PHASE",
            "PASS_REPEAT_PASS_TRAINING_PHYSICAL_CLOSURE",
        ),
        (
            "coverage_training", "qwen-granite-coverage-960-training",
            "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE",
            "PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE",
        ),
    )
    for prefix, schema, verdict, physical_verdict in phases:
        bindings[prefix + "_result"] = _record(prefix + "-result.json")
        bindings[prefix + "_physical_closure"] = _record(prefix + "-physical.json")
        values[prefix + "_result"] = {"config_sha256": prefix, **builder.FLAGS}
        values[prefix + "_physical_closure"] = {
            "schema": schema + "-physical-closure/v1",
            "verdict": physical_verdict,
            "config": {"sha256": prefix},
            "result": bindings[prefix + "_result"],
            "strict_zero_cleanup": True,
            "contains_tensors": False,
            **builder.FLAGS,
        }
        values[prefix + "_acceptance"] = {
            "schema": schema + "-independent-acceptance/v1",
            "verdict": verdict,
            "approved": True,
            "config_sha256": prefix,
            "result": bindings[prefix + "_result"],
            "physical_closure": bindings[prefix + "_physical_closure"],
            **builder.FLAGS,
        }
    for key in ("train_fit_result", "train_fit_physical_closure", "train_fit_selection", "train_fit_source_manifest"):
        bindings[key] = _record(key + ".json")
    values["train_fit_result"] = {
        "schema": "qwen-granite-1536-train-fit-result/v1", **builder.FLAGS
    }
    values["train_fit_physical_closure"] = {
        "schema": "qwen-granite-1536-train-fit-physical-closure/v1",
        "verdict": "PASS_TRAIN_FIT_PHYSICAL_CLOSURE",
        "result": bindings["train_fit_result"], **builder.FLAGS,
    }
    values["train_fit_acceptance"] = {
        "schema": "qwen-granite-1536-train-fit-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_TRAIN_FIT_DIAGNOSTIC", "approved": True,
        "result": bindings["train_fit_result"],
        "physical_closure": bindings["train_fit_physical_closure"], **builder.FLAGS,
    }
    values["train_fit_data_acceptance"] = {
        "schema": "qwen-granite-1536-train-fit-data-independent-acceptance/v1",
        "verdict": "ACCEPT_FROZEN_TRAIN_FIT_COHORT",
        "selection": bindings["train_fit_selection"],
        "operative_source_manifest": bindings["train_fit_source_manifest"],
        **builder.FLAGS,
    }
    return values, bindings


def test_prerequisites_reject_missing_or_rebound_acceptance():
    values, bindings = _accepted_fixture()
    builder.validate_prerequisites(values, bindings)
    missing = dict(values)
    missing.pop("repeat_training_acceptance")
    try:
        builder.validate_prerequisites(missing, bindings)
    except KeyError:
        pass
    else:
        raise AssertionError("missing acceptance passed")
    changed = {key: dict(value) for key, value in values.items()}
    changed["dev_capture_acceptance"]["result"] = {**_record("other.json"), "sha256": "b" * 64}
    try:
        builder.validate_prerequisites(changed, bindings)
    except ValueError:
        pass
    else:
        raise AssertionError("rebound acceptance passed")
