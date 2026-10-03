"""CPU-only portable-input and frozen-protocol regression checks."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


plan_module = module("cuda_plan_tested", HERE / "cuda_plan.py")


@pytest.fixture(scope="module")
def portable(tmp_path_factory: Any) -> tuple[dict[str, Any], Any]:
    root = tmp_path_factory.mktemp("portable-frozen")
    inventory = json.loads((HERE / "portable-input-inventory.json").read_text())
    for entry in inventory["portable_files"]:
        destination = root / entry["portable_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(entry["source_path"])
    files, aliases = plan_module.inventory_records(inventory, root)
    original = json.loads((root / plan_module.ORIGINAL_PLAN).read_text())
    bindings = {name: plan_module.relocate(record, files, aliases) for name, record in original["bindings"].items()}
    plan = {
        "bindings": bindings, "portable_files": files, "path_aliases": aliases,
        "source_capture": original["source_capture"],
        "protocol_path": bindings["protocol"]["path"],
    }
    scorer = module("frozen_scorer_portable_test", Path(bindings["scorer.py"]["path"]))
    return plan, scorer


def test_inventory_exact_and_complete(portable: tuple[dict[str, Any], Any]) -> None:
    plan, _ = portable
    assert plan_module.file_sha(HERE / "portable-input-inventory.json") == plan_module.INVENTORY_SHA
    assert len(plan["portable_files"]) == 52
    assert sum(record["bytes"] for record in plan["portable_files"].values()) == 408_162_575
    for name, record in plan["portable_files"].items():
        plan_module.check(record, name)


def test_portable_bundle_identical_to_original_loader(portable: tuple[dict[str, Any], Any]) -> None:
    plan, scorer = portable
    original = scorer.load_protocol(HERE.parent / "protocol-v4.json")
    moved = plan_module.read_bundle(plan, scorer)
    assert moved == original
    protocol, selection, tokenization = moved
    assert len(selection["cases"]) == 32
    assert len(protocol["inventory"]["primary"]) + len(protocol["inventory"]["auxiliary"]) == 384
    assert protocol["thresholds"] == scorer.THRESHOLDS
    assert tokenization["runtime"]["dtype"] == "float16"


def test_relocate_rejects_unbound_and_changed_references(portable: tuple[dict[str, Any], Any]) -> None:
    plan, _ = portable
    original = {"path": "/unbound/file", "sha256": "0" * 64}
    with pytest.raises(plan_module.PlanError, match="unmapped"):
        plan_module.relocate(original, plan["portable_files"], plan["path_aliases"])
    path = next(iter(plan["path_aliases"]))
    with pytest.raises(plan_module.PlanError, match="differs"):
        plan_module.relocate({**original, "path": path}, plan["portable_files"], plan["path_aliases"])


@pytest.mark.parametrize("bad", ["/absolute", "../escape", "a/../../escape"])
def test_portable_relative_paths_confined(bad: str, tmp_path: Path) -> None:
    entry = {"portable_path": bad, "sha256": "0" * 64, "bytes": 0, "recorded_path_aliases": []}
    with pytest.raises(plan_module.PlanError, match="unsafe"):
        plan_module.inventory_records({"portable_files": [entry]}, tmp_path)


def test_projection_changes_only_declared_paths(portable: tuple[dict[str, Any], Any]) -> None:
    plan, _ = portable
    original_config = json.loads(Path(plan["bindings"]["config"]["path"]).read_text())
    original_manifest = json.loads(Path(plan["bindings"]["manifest"]["path"]).read_text())
    config_before, manifest_before = copy.deepcopy(original_config), copy.deepcopy(original_manifest)
    paths = {"qwen3": "/remote/qwen", "phi3": "/remote/phi"}
    reference = {"path": "/remote/runtime-manifest.json", "sha256": "a" * 64}
    config, manifest = plan_module.projected_views(original_config, original_manifest, paths, reference)
    expected_config, expected_manifest = copy.deepcopy(original_config), copy.deepcopy(original_manifest)
    for alias in paths:
        expected_config["models"][alias]["path"] = paths[alias]
        expected_manifest["models"][alias]["path"] = paths[alias]
    expected_config["arguments"]["manifest"] = reference["path"]
    expected_config["manifest_sha256"] = reference["sha256"]
    assert config == expected_config and manifest == expected_manifest
    assert original_config == config_before and original_manifest == manifest_before
    assert manifest["device"] == "mps" and manifest["dtype"] == "float16"
    assert plan_module.PINNED["recipient_execution_dtype"] == "float32"


def test_binding_detects_content_change(tmp_path: Path) -> None:
    path = tmp_path / "bound"
    path.write_bytes(b"first")
    record = plan_module.binding(path, sized=True)
    plan_module.check(record, "fixture")
    path.write_bytes(b"other")
    with pytest.raises(plan_module.PlanError, match="hash changed"):
        plan_module.check(record, "fixture")


def test_review_requires_matching_independent_acceptance(tmp_path: Path) -> None:
    plan = {"plan_sha256": "a" * 64, "additive_files": {"cuda_plan.py": {"sha256": "b" * 64}}}
    review = {
        "schema": "counterfactual-cuda-fp32-launch-review/v1", "plan_sha256": plan["plan_sha256"],
        "additive_sha256": {"cuda_plan.py": "b" * 64}, "independent_review": True,
        "implementation_accepted": True, "quality_certified": False, "promotion_allowed": False,
        "network_allowed": False, "training_allowed": False,
    }
    path = tmp_path / "review.json"
    path.write_text(json.dumps(review))
    assert plan_module.validate_review(plan, path) == review
    for key, wrong in [("plan_sha256", "c" * 64), ("independent_review", False), ("quality_certified", True), ("implementation_accepted", False), ("network_allowed", True), ("training_allowed", True)]:
        path.write_text(json.dumps({**review, key: wrong}))
        with pytest.raises(plan_module.PlanError, match="review"):
            plan_module.validate_review(plan, path)


def test_no_gpu_or_model_import_to_validate_portability() -> None:
    import ast
    tree = ast.parse((HERE / "cuda_plan.py").read_text())
    imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert not any(name and name.split(".")[0] in {"torch", "transformers"} for name in imported)


def test_environment_records_pinned_jinja2_version() -> None:
    recorded = plan_module.environment()
    assert recorded["packages"]["Jinja2"] == plan_module.JINJA2_VERSION == "3.1.6"


@pytest.fixture
def complete_plan(portable: tuple[dict[str, Any], Any], tmp_path: Path, monkeypatch: Any) -> tuple[Path, dict[str, Any]]:
    partial, _ = portable
    bundle = Path(next(iter(partial["portable_files"].values()))["path"]).parent
    monkeypatch.setitem(plan_module.CUDA, "lock_path", str(tmp_path / ".cuda.lock"))
    # The builder is production-identical; test only its portable projection,
    # without requiring CUDA packages or reading 15 GB of public GPU weights.
    original_validate = plan_module.validate_plan
    monkeypatch.setattr(plan_module, "validate_plan", lambda path: original_validate(path, verify_models=False, verify_environment=False))
    output = tmp_path / "view" / "plan.json"
    plan = plan_module.prepare_plan(
        inventory_path=HERE / "portable-input-inventory.json", bundle=bundle,
        model_root=tmp_path / "models", additive_root=HERE,
        release_path=HERE.parent.parent / "cuda-native-parity-plan-v1/experiment-release-cuda-v4.json",
        output=output,
    )
    monkeypatch.setattr(plan_module, "validate_plan", original_validate)
    return output, plan


def test_complete_portable_plan_round_trip(complete_plan: tuple[Path, dict[str, Any]]) -> None:
    path, plan = complete_plan
    assert plan_module.validate_plan(path, verify_models=False, verify_environment=False) == plan
    assert plan["bindings"]["config"]["path"] != plan["config_path"]
    assert plan["bindings"]["manifest"]["path"] != plan["manifest_path"]


@pytest.mark.parametrize("jinja2", [None, "3.0.3", "3.1.5", "3.2.0"])
def test_complete_plan_rejects_unpinned_jinja2_before_execution(
    complete_plan: tuple[Path, dict[str, Any]],
    monkeypatch: Any,
    jinja2: str | None,
) -> None:
    path, plan = complete_plan
    remote_environment = copy.deepcopy(plan["environment"])
    remote_environment["python"] = "3.10.12"
    remote_environment["implementation"] = "CPython"
    remote_environment["packages"]["torch"] = "2.7.0"
    remote_environment["packages"]["transformers"] = "4.57.3"
    if jinja2 is None:
        remote_environment["packages"].pop("Jinja2", None)
    else:
        remote_environment["packages"]["Jinja2"] = jinja2
    plan["environment"] = remote_environment
    plan["plan_sha256"] = plan_module.canonical(
        {key: value for key, value in plan.items() if key != "plan_sha256"}
    )
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(plan_module, "environment", lambda: remote_environment)
    with pytest.raises(plan_module.PlanError, match="environment"):
        plan_module.validate_plan(path, verify_models=False, verify_environment=True)


def test_complete_plan_accepts_exact_pinned_jinja2_environment(
    complete_plan: tuple[Path, dict[str, Any]], monkeypatch: Any
) -> None:
    path, plan = complete_plan
    remote_environment = copy.deepcopy(plan["environment"])
    remote_environment["python"] = "3.10.12"
    remote_environment["implementation"] = "CPython"
    remote_environment["packages"]["torch"] = "2.7.0"
    remote_environment["packages"]["transformers"] = "4.57.3"
    remote_environment["packages"]["Jinja2"] = plan_module.JINJA2_VERSION
    plan["environment"] = remote_environment
    plan["plan_sha256"] = plan_module.canonical(
        {key: value for key, value in plan.items() if key != "plan_sha256"}
    )
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(plan_module, "environment", lambda: remote_environment)
    assert plan_module.validate_plan(
        path, verify_models=False, verify_environment=True
    ) == plan


@pytest.mark.parametrize("changed", ["dtype", "budget", "tests", "frozen_binding", "runtime_view", "lock"])
def test_complete_plan_rejects_rehashed_mutations(complete_plan: tuple[Path, dict[str, Any]], changed: str) -> None:
    path, plan = complete_plan
    if changed == "dtype":
        plan["recipient_execution_dtype"] = "float16"
    elif changed == "budget":
        plan["budgets"]["spool_bytes"] += 1
    elif changed == "tests":
        del plan["additive_files"]["test_cuda_device.py"]
    elif changed == "frozen_binding":
        plan["bindings"]["checkpoint"]["sha256"] = "0" * 64
    elif changed == "runtime_view":
        config_path = Path(plan["config_path"])
        value = json.loads(config_path.read_text())
        value["arguments"]["device"] = "unapproved"
        config_path.write_text(json.dumps(value))
        plan["runtime_views"]["config"] = plan_module.binding(config_path, sized=True)
    else:
        plan["lock"]["inode"] += 1
    plan["plan_sha256"] = plan_module.canonical({key: value for key, value in plan.items() if key != "plan_sha256"})
    path.write_text(json.dumps(plan))
    with pytest.raises(plan_module.PlanError):
        plan_module.validate_plan(path, verify_models=False, verify_environment=False)
