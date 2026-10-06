from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).parent
BASE_EVAL = ROOT.parent / "qwen-granite-coverage-960-v1/evaluation-v1"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


phase = load("train_fit_phase_under_test", ROOT / "train_fit_phase.py")


def binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": phase.sha256(path),
    }


def write(path: Path, value: Any) -> dict[str, Any]:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return binding(path)


def metadata_resolver(base: Any, extra: list[Path]) -> tuple[Any, dict[str, Any]]:
    candidates = list(extra)
    for folder in (
        BASE_EVAL,
        BASE_EVAL.parent / "training-v1",
        BASE_EVAL.parent / "capture-v1",
        BASE_EVAL.parent / "data-v1",
        ROOT.parent / "qwen-granite-coverage-extension-v1",
        ROOT.parent / "qwen-granite-generalization-v1",
    ):
        candidates.extend(
            path
            for path in folder.rglob("*")
            if path.is_file()
            and not path.is_symlink()
            and path.suffix in {".json", ".jsonl", ".py", ".md"}
        )
    by_sha: dict[str, Path] = {}
    for path in dict.fromkeys(candidates):
        by_sha.setdefault(phase.sha256(path), path)

    def resolve(record: dict[str, Any]) -> Path:
        path = by_sha.get(record["sha256"])
        if path is None or path.stat().st_size != record["bytes"]:
            raise phase.TrainFitError("test resolver lacks " + str(record.get("path")))
        return path

    anchor = json.loads(
        (BASE_EVAL / "upload-v1/checkpoint-stat-identities-v1.json").read_text()
    )
    stats = {row["path"]: row for row in anchor["files"]}
    base.check = resolve
    base.stat_check = lambda record: Path(record["path"])
    base.stat_identity = lambda path: stats[str(path)]
    return resolve, stats


def test_actual_metadata_contract_validates_without_train_or_dev_tensor_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = load("accepted_eval_for_train_fit_test", BASE_EVAL / "eval_phase.py")
    selection = ROOT / "data-v1/selection-v1.json"
    source = ROOT / "data-v1/operative-source-manifest-v1.json"
    dependencies = ROOT / "data-v1/dependency-bindings-v1.json"
    comparator = ROOT / "compare_train_fit.py"
    staged_base_driver = tmp_path / "base-eval-phase.py"
    staged_base_driver.write_bytes((BASE_EVAL / "eval_phase.py").read_bytes())
    launcher = tmp_path / "launch.py"
    collector = tmp_path / "collect.py"
    launcher.write_text("# launcher\n")
    collector.write_text("# collector\n")
    acceptance_path = ROOT / "data-v1/data-independent-acceptance-v1.json"
    acceptance = binding(acceptance_path)
    review = write(
        tmp_path / "code-review.json",
        {
            "schema": "qwen-granite-1536-train-fit-code-review/v1",
            "verdict": "APPROVE_FIXED_TRAIN_FIT_RUNTIME",
            "approved": True,
            "driver": binding(ROOT / "train_fit_phase.py"),
            "launcher": binding(launcher),
            "collector": binding(collector),
            "comparator": binding(comparator),
            "plan": binding(ROOT / "PLAN.md"),
            "prospective_inputs": binding(ROOT / "prospective-inputs-v1.json"),
            "data_acceptance": acceptance,
            "base_driver": binding(staged_base_driver),
            "base_config": binding(BASE_EVAL / "protocol-gh200-v1.json"),
            **FLAGS,
        },
    )
    base_config = BASE_EVAL / "protocol-gh200-v1.json"
    config = {
        "schema": phase.CONFIG_SCHEMA,
        "worker_id": "gh200",
        "seed": phase.SEED,
        "base_driver": binding(staged_base_driver),
        "base_config": binding(base_config),
        "selection": binding(selection),
        "operative_source_manifest": binding(source),
        "dependencies": binding(dependencies),
        "data_acceptance": acceptance,
        "plan": binding(ROOT / "PLAN.md"),
        "prospective_inputs": binding(ROOT / "prospective-inputs-v1.json"),
        "prospective_plan_review": binding(ROOT / "prospective-plan-review-v1.json"),
        "preparer_review": binding(ROOT / "data-preparer-review-v1.json"),
        "code_review": review,
        "comparator": binding(comparator),
        "code": {
            "driver": binding(ROOT / "train_fit_phase.py"),
            "launcher": binding(launcher),
            "collector": binding(collector),
        },
        "output_root": phase.OUTPUT_ROOT,
        "timeout_seconds": phase.TIMEOUT,
        "inner_timeout_seconds": phase.INNER_TIMEOUT,
        "flags": FLAGS,
    }
    config_path = tmp_path / "protocol-gh200-v1.json"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    resolve, _stats = metadata_resolver(
        base,
        [
            selection,
            source,
            dependencies,
            acceptance_path,
            Path(review["path"]),
            comparator,
            launcher,
            collector,
            ROOT / "train_fit_phase.py",
            ROOT / "PLAN.md",
            ROOT / "prospective-inputs-v1.json",
            ROOT / "prospective-plan-review-v1.json",
            ROOT / "data-preparer-review-v1.json",
            base_config,
            BASE_EVAL / "eval_phase.py",
            staged_base_driver,
        ],
    )
    internal_driver_path = json.loads(base_config.read_text())["code"]["driver"]["path"]

    def path_sensitive_resolve(record: dict[str, Any]) -> Path:
        if record.get("path") == str(staged_base_driver):
            return staged_base_driver
        if record.get("path") == internal_driver_path:
            return BASE_EVAL / "eval_phase.py"
        return resolve(record)

    base.check = path_sensitive_resolve
    loaded_paths: list[Path] = []

    def load_base(_name: str, path: Path) -> Any:
        loaded_paths.append(path)
        return base

    monkeypatch.setattr(phase, "check", path_sensitive_resolve)
    monkeypatch.setattr(phase, "load_module", load_base)
    validated = phase.validate_config(config, config_path, phase.sha256(config_path))
    assert len(validated["cases"]) == 64
    assert set(validated["source_by_id"]) == set(validated["donor"])
    assert list(validated["base_validation"]["checkpoint_stats"].values()) == list(
        _stats.values()
    )
    assert loaded_paths == [BASE_EVAL / "eval_phase.py"]


def test_validate_config_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text("{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(phase.TrainFitError, match="bound file missing"):
        phase.check(
            {
                "path": str(link),
                "bytes": target.stat().st_size,
                "sha256": phase.sha256(target),
            }
        )


def test_evaluate_candidate_uses_train_sources_and_preserves_row_contract(
    tmp_path: Path,
) -> None:
    cases = []
    records = []
    sources = {}
    donors = {}
    for bucket in ("short", "long"):
        for quartile in ("q1", "q2", "q3", "q4"):
            group = []
            for index in range(8):
                case_id = f"{bucket}-{quartile}-{index}"
                group.append(case_id)
                cases.append(
                    {
                        "id": case_id,
                        "prefix_bucket": bucket,
                        "granite_prefix_quantile_stratum": quartile,
                    }
                )
                records.append({"case_id": case_id, "marker": case_id})
                sources[case_id] = {
                    "case_id": case_id,
                    "file": {"path": f"/{case_id}.pt"},
                }
            for index, case_id in enumerate(group):
                donors[case_id] = group[(index + 1) % len(group)]

    class Base:
        loads: list[str] = []

        @staticmethod
        def stat_check(record: dict[str, Any]) -> Path:
            return Path(record["path"])

        @staticmethod
        def stat_identity(path: Path) -> dict[str, Any]:
            return {
                "path": str(path),
                "device": 1,
                "inode": 2,
                "mtime_ns": 3,
                "bytes": 4,
            }

        @classmethod
        def load_source(cls, record: dict[str, Any], _torch: Any) -> dict[str, Any]:
            cls.loads.append(record["case_id"])
            return {"source": record["case_id"]}

        @staticmethod
        def normalized_row(raw: dict[str, Any], bucket: str) -> dict[str, Any]:
            return {**raw, "prefix_bucket": bucket}

        @staticmethod
        def append(path: Path, value: dict[str, Any]) -> None:
            with path.open("a") as stream:
                stream.write(json.dumps(value, sort_keys=True) + "\n")

        @staticmethod
        def write(path: Path, value: Any) -> dict[str, Any]:
            return write(path, value)

        @staticmethod
        def binding(path: Path) -> dict[str, Any]:
            return binding(path)

        @staticmethod
        def resource_row(_config: Any, _torch: Any, stage: str) -> dict[str, Any]:
            return {"stage": stage}

    class Torch:
        cuda = SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None)

    def measure(
        _runtime: Any,
        case: dict[str, Any],
        _data: Any,
        _unused: Any,
        loaded: dict[str, Any],
        _refs: Any,
        _adapter: Any,
        _untrained: Any,
        donor: str,
        _config: Any,
        _mods: Any,
        _torch: Any,
    ) -> dict[str, Any]:
        assert set(loaded) == {case["id"], donor}
        return {"case_id": case["id"], "arms": {"mapped": {}, "native_cached": {}}}

    manifest = {
        "tensor_count": 0,
        "finite": True,
        "tensors": [],
        "manifest_sha256": "x",
    }
    mods = {
        "fit_probe": SimpleNamespace(
            _manifest=lambda *_args: manifest, _measure=measure
        )
    }
    inputs = {
        "cases": cases,
        "source_by_id": sources,
        "donor": donors,
        "selection": {"records": records},
    }
    output = tmp_path / "evaluation"
    output.mkdir()
    resources = tmp_path / "resources.jsonl"
    result = phase.evaluate_candidate(
        "current_endpoint_00576",
        object(),
        object(),
        object(),
        Base,
        {},
        inputs,
        {},
        output,
        mods,
        Torch,
        resources,
        object(),
    )
    rows = [
        json.loads(line)
        for line in (output / "current_endpoint_00576-measurements.jsonl")
        .read_text()
        .splitlines()
    ]
    assert result["rows"] == 64
    assert len(rows) == 64
    assert {row["scope"] for row in rows} == {"training_fit_diagnostic"}
    assert [row["selection"] for row in rows] == records
    assert len(Base.loads) == 128
